"""How different are a model's replies to the same prompt? Two independent measures, both from public models.

- **distinct** (NoveltyBench v1.0, arXiv 2504.05228, MIT code at github.com/novelty-bench/novelty-bench): replies are
  partitioned into equivalence classes with the authors' classifier ``yimingzhang/deberta-v3-large-generation-similarity``
  (threshold 0.102, a reply joins the first class whose head it matches, exact text matches always join). ``distinct``
  is the number of classes. It needs no judge, so the one-command eval reports it, but it undercounts short replies
  (it put "hare", "Rat" and "Panda" into two classes); the headline open-ended numbers come from the LLM judge in
  fd/eval/judge.py. Its tokenizer needs ``sentencepiece`` and ``protobuf``.
- **vendi** (Friedman and Dieng 2022): the effective number of distinct replies, exp of the entropy of the eigenvalues of
  the cosine-similarity matrix of ``BAAI/bge-small-en-v1.5`` embeddings divided by n. Between 1 (all the same) and n.

Training-data selection (fd/data/opengen.py) uses a *different* embedding model (all-MiniLM-L6-v2) and never the
classifier, so the eval measures are not what training optimised.

Torch and transformers are imported lazily; the rest of fd needs neither.
"""

from __future__ import annotations

import functools
import math

CLASSIFIER = ("yimingzhang/deberta-v3-large-generation-similarity", "4e11444c12adf9837e58ae1e598472c45b1d3bd9")
CLASSIFIER_TOKENIZER = "microsoft/deberta-v3-large"
THRESHOLD = 0.102
EVAL_EMBED = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "cls")
SELECT_EMBED = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "mean")


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@functools.cache
def _classifier():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CLASSIFIER_TOKENIZER)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER[0], revision=CLASSIFIER[1]).to(_device())
    model.eval()
    return tok, model


def _pair_ids(tok, a: str, b: str):
    ids = [tok.cls_token_id]
    ids += tok.encode(a, truncation=True, max_length=128, add_special_tokens=False) + [tok.sep_token_id]
    first = len(ids)
    ids += tok.encode(b, truncation=True, max_length=128, add_special_tokens=False) + [tok.sep_token_id]
    return ids, [0] * first + [1] * (len(ids) - first)


def equivalence_scores(pairs: list[tuple[str, str]], batch: int = 64) -> list[float]:
    """P(equivalent) for each (a, b), batched; same inputs as NoveltyBench's ``classifier_score``."""
    import torch
    tok, model = _classifier()
    out = []
    for i in range(0, len(pairs), batch):
        chunk = [_pair_ids(tok, a, b) for a, b in pairs[i:i + batch]]
        n = max(len(x) for x, _ in chunk)
        pad = tok.pad_token_id
        ids = torch.tensor([x + [pad] * (n - len(x)) for x, _ in chunk], device=model.device)
        tt = torch.tensor([t + [0] * (n - len(t)) for _, t in chunk], device=model.device)
        am = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in chunk], device=model.device)
        try:
            with torch.inference_mode():
                logits = model(input_ids=ids, token_type_ids=tt, attention_mask=am).logits
        except torch.OutOfMemoryError:  # the vLLM server shares the GPU; retry this chunk in smaller pieces
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            out += equivalence_scores(pairs[i:i + batch], batch=max(1, batch // 4))
            continue
        out += logits.float().softmax(-1)[:, 1].tolist()
    return out


def partition(replies: list[str]) -> list[int]:
    """NoveltyBench pairwise partition: each reply joins the first class whose head it matches."""
    heads: list[str] = []
    part = []
    for r in replies:
        cls = next((c for c, h in enumerate(heads) if h == r), None)
        if cls is None and heads:
            scores = equivalence_scores([(h, r) for h in heads])
            cls = next((c for c, s in enumerate(scores) if s > THRESHOLD), None)
        if cls is None:
            cls = len(heads)
            heads.append(r)
        part.append(cls)
    return part


@functools.cache
def _embedder(name: str, rev: str):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModel.from_pretrained(name, revision=rev).to(_device())
    model.eval()
    return tok, model


def embed(texts: list[str], which=EVAL_EMBED, batch: int = 256):
    """L2-normalised sentence embeddings as a numpy array."""
    import numpy as np
    import torch
    name, rev, pooling = which
    tok, model = _embedder(name, rev)
    vecs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            h = model(**enc).last_hidden_state
        if pooling == "cls":
            v = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        vecs.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
    return np.concatenate(vecs) if vecs else np.zeros((0, 1))


def vendi(E) -> float:
    import numpy as np
    n = len(E)
    if n == 0:
        return 0.0
    K = np.clip(E @ E.T, -1, 1) / n
    lam = np.linalg.eigvalsh(K)
    lam = lam[lam > 1e-12]
    return float(math.exp(-(lam * np.log(lam)).sum()))


def mean_pairwise_sim(E) -> float:
    import numpy as np
    n = len(E)
    if n < 2:
        return 1.0
    S = E @ E.T
    return float((S.sum() - np.trace(S)) / (n * (n - 1)))


def score_replies(replies: list[str], classifier: bool = True) -> dict:
    """All measures for one prompt's replies (empty replies count as one shared class)."""
    clean = [(r or "").strip() for r in replies]
    E = embed(clean)
    out = {"n": len(clean), "vendi": vendi(E), "mean_pairwise_sim": mean_pairwise_sim(E),
           "exact_distinct": len(set(clean))}
    if classifier:
        part = partition(clean)
        out["partition"] = part
        out["distinct"] = len(set(part))
        out["top_class_share"] = max(part.count(c) for c in set(part)) / len(part)
    return out
