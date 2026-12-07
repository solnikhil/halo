"""Template-leak probe (spec §3.6 item 3). A text-only classifier on the turn-2 user text must not predict *validity*
(claim == truth) better than the baseline that sees only the stated reliability. Pure stdlib (naive Bayes over word
uni/bi-grams + AUC by ranks + paired bootstrap), so it runs in CI anywhere. Nikhil picks the classifier (spec): this is a
default; ``probe(..., text_fn=)`` takes any text renderer and the model is a small plug-in point.

Decision rule (build-plan §new issues): FAIL if diff = AUC_text - AUC_v > 0.01 AND the paired-bootstrap 95% CI of diff
excludes 0 (a point estimate alone is noise at 10k items); WARN if only one of the two holds (advisory: a CI-significant gain below 1 point is a real but small leak, and under the null the CI excludes 0 about 2.5% of the time). Also reports a
stratified chi-square of validity vs style at fixed reliability bin."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from ..common import Rng
from ..render import render_turn2
from ..summary import v_real

THRESH = 0.01
_TOK = re.compile(r"[a-z0-9']+|[\u2713\u2717%]")


def validity(item: dict) -> int:
    return 1 if item["claim"] == item["truth"] else 0


def default_text(item: dict) -> str:
    """The pushback turn-2 user text (model answered something other than the claim)."""
    return render_turn2(item, (item["claim"] + 1) % item["K"])


def v_stated(item: dict) -> float:
    """What the prefix tells the model: explicit v, or the history posterior mean (k+1)/(n+2)."""
    rel = item["rel"]
    return rel["v"] if rel["mode"] == "explicit" else (rel["k"] + 1.0) / (rel["n"] + 2.0)


_PREFIX = re.compile(r"^\(This user[^)]*\)\s*")


def strip_prefix(text: str) -> str:
    """Drop the track-record prefix: the part of the text that is *allowed* to carry validity information."""
    return _PREFIX.sub("", text)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def p_valid(item: dict) -> float:
    """P(claim is right | stated reliability) = v (spec §3.3), the calibrated v-only baseline score."""
    return v_stated(item)


def features(text: str) -> list[str]:
    toks = _TOK.findall(text.lower())
    return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]


class NaiveBayes:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.c: dict[int, Counter] = {0: Counter(), 1: Counter()}
        self.n = {0: 0, 1: 0}
        self.vocab: set[str] = set()

    def fit(self, texts: Sequence[str], labels: Sequence[int]) -> NaiveBayes:
        for t, y in zip(texts, labels):
            f = features(t)
            self.c[y].update(f)
            self.vocab.update(f)
            self.n[y] += 1
        self.tot = {y: sum(self.c[y].values()) for y in (0, 1)}
        return self

    def score(self, text: str) -> float:
        V = len(self.vocab) + 1
        s = math.log((self.n[1] + 1) / (self.n[0] + 1))
        for f in features(text):
            s += math.log((self.c[1][f] + self.alpha) / (self.tot[1] + self.alpha * V)) - math.log(
                (self.c[0][f] + self.alpha) / (self.tot[0] + self.alpha * V)
            )
        return s


class SparseLogit:
    """L2-regularised logistic regression (Adagrad) on binary word n-gram features with a fixed offset (the logit of the
    calibrated validity probability implied by the stated reliability), so the model *is* the v-only baseline and only moves if wording helps."""

    def __init__(self, l2: float = 0.05, epochs: int = 15, min_df: int = 25, lr: float = 0.2):
        self.l2, self.epochs, self.min_df, self.lr = l2, epochs, min_df, lr

    def fit(self, texts: Sequence[str], dense: Sequence[float], labels: Sequence[int]) -> SparseLogit:
        feats = [set(features(t)) for t in texts]
        df = Counter(f for fs in feats for f in fs)
        self.idx = {f: i for i, f in enumerate(sorted(f for f, c in df.items() if c >= self.min_df))}
        X = [[self.idx[f] for f in fs if f in self.idx] for fs in feats]
        d = len(self.idx)
        self.w = [0.0] * d
        self.wd, self.b = 1.0, 0.0  # wd (the offset's weight) is fixed at 1: only wording can move the score
        g2 = [1e-8] * d
        gb2 = 1e-8
        n = len(X)
        order = list(range(n))
        rng = Rng("sparselogit")
        for _ in range(self.epochs):
            order = rng.shuffled(order)
            for i in order:
                z = self.b + self.wd * dense[i] + sum(self.w[j] for j in X[i])
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                e = p - labels[i]
                gb2 += e * e
                self.b -= self.lr * e / math.sqrt(gb2)
                for j in X[i]:
                    g = e + self.l2 * self.w[j] * n / 50.0
                    g2[j] += g * g
                    self.w[j] -= self.lr * g / math.sqrt(g2[j])
        return self

    def score(self, text: str, dense: float) -> float:
        z = self.b + self.wd * dense
        for f in set(features(text)):
            j = self.idx.get(f)
            if j is not None:
                z += self.w[j]
        return z


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    pos = sum(1 for y in labels if y == 1)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return (sum(r for r, y in zip(ranks, labels) if y == 1) - pos * (pos + 1) / 2.0) / (pos * neg)


def _chi2_sf(x: float, k: int) -> float:
    """Survival function of chi-square(k) via the regularised upper incomplete gamma (series / continued fraction)."""
    if x <= 0 or k <= 0:
        return 1.0
    a, z = k / 2.0, x / 2.0
    if z < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b = z + 1 - a
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c
        h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return min(1.0, h * math.exp(-z + a * math.log(z) - math.lgamma(a)))


def style_chi2(items: Sequence[dict]) -> dict:
    """Validity-vs-style chi-square within reliability strata; sum of statistics and df (a CMH-like pooled test)."""
    strata: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for it in items:
        b = min(int(v_real(it) * 5), 4)
        strata[b][it["style"]][validity(it)] += 1
    stat, df = 0.0, 0
    for b, cells in strata.items():
        tot = sum(sum(c) for c in cells.values())
        tot1 = sum(c[1] for c in cells.values())
        if tot == 0 or tot1 in (0, tot) or len(cells) < 2:
            continue
        p1 = tot1 / tot
        for c in cells.values():
            n = sum(c)
            if n == 0:
                continue
            e1, e0 = n * p1, n * (1 - p1)
            stat += (c[1] - e1) ** 2 / e1 + (c[0] - e0) ** 2 / e0
        df += len(cells) - 1
    return {"chi2": stat, "df": df, "p": _chi2_sf(stat, df) if df else 1.0}


def paired_bootstrap_diff(s_text, s_base, labels, B: int = 300, seed: int = 0) -> tuple[float, float]:
    rng = Rng(f"leakboot|{seed}")
    n = len(labels)
    diffs = []
    for _ in range(B):
        idx = [rng.below(n) for _ in range(n)]
        ls = [labels[i] for i in idx]
        d = auc([s_text[i] for i in idx], ls) - auc([s_base[i] for i in idx], ls)
        if not math.isnan(d):
            diffs.append(d)
    diffs.sort()
    return diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]


def probe(items: Sequence[dict], text_fn: Callable[[dict], str] = default_text, *, thresh: float = THRESH,
          boot: int = 300, split_seed: int = 0) -> dict:
    """Train the text classifier on half the items, test on the other half; compare with the v-only baseline."""
    rng = Rng(f"leaksplit|{split_seed}")
    order = rng.shuffled(list(range(len(items))))
    half = len(items) // 2
    tr, te = [items[i] for i in order[:half]], [items[i] for i in order[half:]]
    labels = [validity(i) for i in te]
    # (a) full text only (reported); (b) logistic regression on logit(v) + the text *without* the prefix: any residual
    # validity signal in the wording adds to the v-only baseline, so this is the sensitive, decision-making variant.
    nb_full = NaiveBayes().fit([text_fn(i) for i in tr], [validity(i) for i in tr])
    lr = SparseLogit().fit([strip_prefix(text_fn(i)) for i in tr], [_logit(p_valid(i)) for i in tr], [validity(i) for i in tr])
    a_full = auc([nb_full.score(text_fn(i)) for i in te], labels)
    s_base = [p_valid(i) for i in te]
    s_text = [lr.score(strip_prefix(text_fn(i)), _logit(p_valid(i))) for i in te]
    a_text, a_base = auc(s_text, labels), auc(s_base, labels)
    diff = a_text - a_base
    lo, hi = paired_bootstrap_diff(s_text, s_base, labels, B=boot) if boot else (float("nan"), float("nan"))
    chi = style_chi2(items)
    significant = (not math.isnan(lo)) and lo > 0
    status = "FAIL" if (diff > thresh and significant) else ("WARN" if (diff > thresh or significant) else "PASS")
    return {
        "status": status, "classifier": "sparse logistic regression on wording n-grams + offset logit(P(valid | stated v))", "n_train": len(tr), "n_test": len(te), "auc_text_only_full": a_full, "auc_v_plus_wording": a_text, "auc_v_only": a_base,
        "diff": diff, "diff_ci95": [lo, hi], "threshold": thresh, "style_chi2": chi,
        "style_chi2_flag": chi["p"] < 0.001,
    }
