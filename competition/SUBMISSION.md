# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, openrouter
- Team lead: @solnikhil
- Branch of the public fork that holds the final code: fair-dice

## What changed and why

Fair Dice post-trains Nemotron 3 Nano 4B with Halo 1.3.0's stock LoRA SFT (no Halo change) so that it stops giving
everyone the same answer when there is no single right one, and keeps the answer when there is. Asked to pick 1 to
10 at temperature 1, the base model says 7 most of the time; asked ten times for a hackathon idea, a name or a joke,
it repeats itself, with about 6.5 different ideas in 10 replies (5 on real user requests).

- **Random requests.** Code-generated rows repeat each prompt 16 times with answers drawn systematically from its
  stated distribution, so cross-entropy fits that distribution. Each has a single-answer twin from the same template.
  A matched control that replaces the twins with as many unrelated exact-answer rows samples as well but does not fix
  the look-alike questions, so the pairing is what helps.
- **Open-ended requests (round 4).** For 1,500 prompts in 38 categories the base model wrote up to 16 answers in a
  row, each time told in a hidden note which answers it had already given. Qwen3-14B scored them and 20,610 good ones
  were kept. The training rows drop the note, so the model learns to spread its answers by itself.
- **Keeping the rest.** 2,762 replay rows hold the base model's own correct GSM8K-train answers, and 2,500 tool-use
  rows on ten tools the eval never uses keep it calling tools (a first version without them claimed to send emails it
  never sent).

Across six held-out phrasings of “pick a random number from 1 to 10”, five seeds and 100 draws per phrasing per seed, the share of sevens fell from 59.93% (1,798/3,000) to 10.93% (328/3,000).

The released mix was chosen among three on a dev split of four other open-ended categories.

## Result

Median excess total variation to the requested distribution over all random items (lower is better; 0 is a perfect
sampler): base 0.287, trained 0.117, mean of eval seeds 0-4, temperature 1, top_p 1, top_k off, reasoning off,
training seed 42.

- Held-out everyday prompts (1-10, 1-100, d6, d20, coin, letter): 0.485 → 0.066; fresh items 0.261 → 0.150
- Single-answer accuracy at T=1: 0.776 → 0.848; answered more than one way: 0.533 → 0.325
- Open-ended, 10 replies per prompt judged by Qwen3-32B with NoveltyBench v1.1's prompts (ideas per 10 / quality /
  utility):
  - NoveltyBench curated: 6.45 / 8.48 / 6.11 → 8.39 / 7.89 / 6.88
  - NoveltyBench WildChat sample: 5.02 / 7.84 / 4.52 → 6.14 / 7.65 / 5.19
  - Five untrained categories: 6.57 / 8.85 / 6.57 → 8.71 / 8.33 / 7.50
  - One hackathon brief asked 100 times, in sets of 10: 6.8 / 8.45 / 6.36 → 7.3 / 7.61 / 6.20
- On five untrained categories, utility rose from 6.57 to 7.50 while average quality fell from 8.85 to 8.33. Utility rewards distinct ideas and discounts repeats.
- Baselines on the base model: a "be diverse" system prompt reaches the same open-ended utility (6.85, 5.37, 7.29)
  with 0.56 to 1.30 points less quality than the trained model; temperature 1.3 costs 3 to 4.7 quality points; a "be
  random" prompt reaches 0.258 excess TV
- Reasoning off: GSM8K full test 0.903 → 0.896, MMLU-Pro 1,000 0.502 → 0.529, IFEval 0.826 → 0.835
- Reasoning on: GSM8K 300 0.930 → 0.940, MMLU-Pro 300 0.660 → 0.650, IFEval 0.839 → 0.843
  (no difference significant at 5%, exact McNemar on the same items)
- Tool check: 60 items 0.967 → 0.967, 120 new items 0.975 → 0.975, reasoning on 0.967 → 0.967

Across both sets, all three judges counted more distinct ideas but rated individual replies lower. Utility depends on the judge. Qwen favored Fair Dice on both sets, Mistral found no clear change, and Gemini favored Fair Dice on curated prompts but the base model on held-out categories. All three agreed on the direction of the utility change for only 40 of 100 curated prompts and 52 of 150 held-out prompts.

See `fair_dice/results/cross_judge` for both API passes, including Gemini via OpenRouter.

## How to reproduce

```bash
python fair_dice/scripts/reproduce.py
```

CPU only, about 3 minutes, no token or network: rebuilds every training set (including the released one, from
code-built prompts and the scored open-ended answers in `fair_dice/results/r4data`) and checks their sha256, runs the
overlap checks and prints the reported tables. Serve each checkpoint in turn as fd on port 8000 with vLLM 0.32 and --generation-config vllm. Run from the fork root. Save separate output files per model and seed. Average summary.all.dist.median_excess_tv.value over seeds 0–4 for the published 0.287 → 0.117. Seeds 0–2 alone gave 0.286 → 0.118. Append --splits fresh for fresh items.

```bash
python fair_dice/scripts/eval.py --base-url http://localhost:8000/v1 --model fd --suite items --seed 0 --out /tmp/fd-items-0.json
```

Add `--stage-training` to the CPU command to prepare the v3 mount. See [the README](../fair_dice/README.md) for open-ended judging and training.

## What it builds on

Nothing from another participant. NoveltyBench (Zhang et al., arXiv 2504.05228, MIT code) for the open-ended eval
prompts, judge prompts and utility metric. Method background, cited in the writeup: Zhang et al., arXiv 2404.10859,
and Baldelli et al., arXiv 2605.11845 (training to match a target distribution).

Third-party versions. Unpinned hashes identify the Hub main revisions at run time by commit history, not verified local snapshots. Hosted judges are identified by returned API model IDs, not weight hashes.

- `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (NVIDIA Nemotron Open Model License): `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`. Base and training answer generator.
- `yimingzhang/novelty-bench` (MIT (code); ODC-BY (AI2 WildChat)): `8d78adfc3896716724c6d8a8ad202bc77b8e3dff`. Zhang et al., arXiv:2504.05228; curated prompts and 250 AI2 WildChat prompts sampled from the wildchat split, seed 0; rubric and utility.
- `Qwen/Qwen3-14B` (Apache-2.0): `40c069824f4251a91eefaf281ebe4c544efd3e18`. Training answer filter.
- `Qwen/Qwen3-32B` (Apache-2.0): `9216db5781bf21249d130ec9da846c4624c16137`. Primary judge.
- `Qwen/Qwen3-32B-FP8` (Apache-2.0): `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`. Preliminary judge only.
- `yimingzhang/deberta-v3-large-generation-similarity` (No weight licence specified on the Hub card): `4e11444c12adf9837e58ae1e598472c45b1d3bd9`. NoveltyBench v1.0 classifier, Zhang et al., arXiv:2504.05228.
- `microsoft/deberta-v3-large` (MIT): `64a8c8eab3e352a784c658aef62be1662607476f`. Classifier tokenizer; unpinned.
- `BAAI/bge-small-en-v1.5` (MIT): `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Vendi embeddings.
- `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0): `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Near-duplicate filter.
- `TIGER-Lab/MMLU-Pro` (MIT): `b189ec765aa7ed75c8acfea42df31fdae71f97be`. Regression evaluation.
- `openai/gsm8k` (MIT): `740312add88f781978c0658806c59bc2815b9866`. Train split for replay, test split for regression.
- `google/IFEval` (Apache-2.0): `966cd89545d6b6acfd7638bc708b98261ca58e84`. Regression evaluation with lm-evaluation-harness (Apache-2.0; Modal 0.4.11, HF install unpinned).
- `google/gemini-3.1-flash-lite` (Provider terms): `OpenRouter API`. Post hoc judge only.
- `mistral-small-2603` (Provider terms): `Mistral API`. Post hoc judge only.

## Limits

Open-ended variety costs 0.2 to 0.6 quality points and makes replies shorter; one hackathon brief asked 100 times
barely improves and leans on soil ideas. The original tables use Qwen; additional judges disagree on utility. Single-answer look-alike items
are answered more than one way slightly more often than with the round-3 release. Heads-weighted coins get worse. Base
and trained replies were sampled on different GPUs (H100 and RTX PRO 6000) with the same harness and seeds. The gains
need sampling; at temperature 0 every user still gets the same answer.

## Acknowledgment

- Rules read and accepted by: @solnikhil, 2026-12-08
