# Writeup pack: Selective Fair Dice (ft-nemotron)

## Round 3: the current numbers (use these)

Five eval seeds, Modal H100, fixed parser; regression checks paired on the same items (every 95% interval includes 0).
The released model is `v2coin`: round-1 rows + 2,500 tool-use rows on ten tools the eval never uses + 4,160 extra coin
rows. It was picked among three tool-fixed runs (v2, v2 seed 7, v2coin) on the **dev** split, where all three were
within 0.01; the tie went to the one with no negative paired IFEval estimate. A "be random" system prompt on the base
reaches 0.258.

| Measure | Base | v1 (no tool rows) | **Released (v2coin)** | Matched control |
| --- | --- | --- | --- | --- |
| Excess TV, all random items (0 = perfect) | 0.287 | 0.128 | **0.120** | 0.119 |
| Excess TV, everyday prompts (never trained) | 0.485 | 0.071 | **0.068** | 0.066 |
| Excess TV, eval split | 0.254 | 0.149 | **0.144** | 0.140 |
| Excess TV, fresh items | 0.261 | 0.149 | **0.143** | 0.138 |
| Single-answer accuracy at T=1 | 0.776 | 0.849 | **0.858** | 0.787 |
| Answered more than one way | 0.533 | 0.315 | **0.287** | 0.475 |
| Everyday twins answered more than one way | 0.100 | 0.144 | **0.094** | 0.106 |
| Weighted coins (worse) | 0.076 | 0.105 | **0.089** | 0.098 |
| GSM8K full, reasoning off | 0.903 | 0.913 | **0.901** | 0.909 |
| MMLU-Pro 1,000, reasoning off | 0.502 | 0.520 | **0.509** | 0.514 |
| IFEval, reasoning off | 0.826 | 0.826 | **0.832** | 0.806 |
| GSM8K 300, reasoning on | 0.930 | 0.933 | **0.930** | 0.940 |
| MMLU-Pro 300, reasoning on | 0.660 | 0.660 | **0.670** | 0.667 |
| IFEval, reasoning on | 0.839 | 0.854 | **0.841** | 0.834 |
| Tool check, 120 items | 0.975 | 0.867 | **0.975** | 0.975 |
| Tool check, 60 items | 0.967 | 0.900 | **0.967** | 0.967 |
| Hackathon ideas, largest theme share | 0.390 | 0.290 | **0.380** | 0.333 |

Story points for the writeup:
1. **v1 had a tool-use problem** (claimed "I've sent the email" without calling the tool on 9-10% of call items).
   Tool rows on *different* tools fixed it completely (0 claimed actions; 97.5% on 120 items, same as base).
2. **The matched control is the key causal result.** Replacing the twins with the same number of unrelated exact-answer
   rows samples just as fairly but leaves look-alike accuracy at base level (0.787 vs 0.858). Pairing, not more exact
   rows, is what fixes look-alike confusion.
3. **Training is stable.** v2 at seed 42 and seed 7 agree within 0.01 on every sampling metric.
4. **Still worse:** heads-weighted coins (doubling coin rows didn't fix it); shuffles barely move.
5. **Hackathon ideas:** no reliable effect (trained models 0.29-0.38 largest theme share vs base 0.39). Report as a null result.

---

# Earlier rounds (kept for the record)


Facts, numbers and an outline for Nikhil's writeup. The writeup itself must be in his own words (text generated in one
go costs points). Every number here comes from files under `fair_dice/results`.

## Required sections (from the manifest template)
What you did and why · method · results before and after · how to reproduce · third-party models and datasets ·
`Team lead: @solnikhil` · "Platforms used".

## Suggested outline
1. **The hook.** Ask Nemotron 3 Nano 4B to "pick a random number from 1 to 10" and it says 7 in about 60% of draws
   (`one_to_ten.png`). Fine for one user; broken when a model generates quiz answer keys, test cases, personas or game
   moves at scale, where answer-position and quota errors are documented (arXiv 2601.05414).
2. **Why not just "make it random".** Training to match a distribution is published (Zhang et al. 2404.10859;
   Baldelli et al. 2605.11845), and those papers report a capability cost, mainly arithmetic. A model that turns
   random everywhere is worse than useless for code and maths.
3. **The idea: selective.** Random only when asked, exact otherwise. Every random training prompt has a twin with the
   same wording and one right answer. Example pair from the eval:
   - "Please come up with a random odd number no smaller than 693 and no larger than 701." → 693/695/697/699/701 equally
   - "Please come up with the largest odd number no smaller than 693 and no larger than 701." → 701
4. **Method.** All data from seeded code, no model, except 2,762 replay rows (the base model's own correct GSM8K-train
   answers). Each random prompt appears 16 times with answers spread exactly over the target, so ordinary SFT
   cross-entropy is minimised by matching the distribution. Stock Halo LoRA SFT, no Halo change.
5. **Results** (`headline.png`, table below). Lead with the comparison run: without the twins, the model samples just
   as well but answers single-answer questions more than one way 67% of the time; with them, 31% (base 51%).
6. **Does it transfer?** Everyday prompts never in training (0.49 → 0.07), two families never trained (dice sums,
   shuffles), fresh items. Then the open-ended test: 100 hackathon ideas (`hackathon_themes.png`).
7. **What it costs / limits.** MMLU-Pro −1.6, one run per recipe, sampling server needed, no tool-use check.
8. **Reproduce.** Commands below.
9. **Platforms used.** Table below.

## Results (mean [lowest, highest] over eval seeds 0, 1, 2)

| Measure | Base | Trained | Without look-alikes |
| --- | --- | --- | --- |
| Excess TV, all random items (0 = perfect) | 0.287 [0.276, 0.301] | 0.147 [0.138, 0.152] | 0.150 [0.143, 0.161] |
| Excess TV, everyday prompts, never trained | 0.494 [0.491, 0.498] | 0.074 [0.066, 0.086] | 0.093 [0.079, 0.111] |
| Excess TV, new templates/ranges/families | 0.258 [0.250, 0.264] | 0.172 [0.161, 0.180] | 0.175 [0.165, 0.182] |
| Valid answers on random items | 0.875 | 0.921 | 0.916 |
| Single-answer accuracy at T=1 | 0.785 [0.780, 0.789] | 0.847 [0.833, 0.869] | 0.700 [0.686, 0.717] |
| Single-answer accuracy, greedy | 0.855 | 0.893 | 0.837 |
| Single-answer items answered more than one way | 0.510 [0.476, 0.565] | 0.308 [0.268, 0.327] | 0.665 [0.631, 0.690] |
| Fresh items: excess TV / single-answer acc. at T=1 | 0.259 / 0.731 | 0.161 / 0.810 | 0.163 / 0.665 |
| GSM8K (300 per seed, greedy) | 0.926 | 0.927 | 0.924 |
| MMLU-Pro (300 per seed, greedy) | 0.493 | 0.477 | 0.512 |
| IFEval prompt-level strict (541, one run) | 0.826 | 0.821 | not run |
| IFEval instruction-level strict | 0.879 | 0.876 | not run |

Paired per seed (same items), trained minus base: GSM8K −2.0, +0.3, +2.0 points; MMLU-Pro −2.0, −1.0, −2.0.

Definitions: excess TV = total variation between 100 draws and the target, with unparseable replies counted as an
extra outcome of target 0, minus a perfect sampler's TV at 100 draws. Sampling: temperature 1, top_p 1, top_k off,
reasoning off, vLLM 0.32 `--generation-config vllm`.

## Hackathon-idea test (open-ended, not trained on)
Brief: a 36-hour student hackathon in Pune, theme "Tools for small farmers", teams of three with laptops and Android
phones. 100 ideas per seed with one prompt, and 100 across five rewordings; 3 seeds; 600 replies per model.

| | Base | Trained |
| --- | --- | --- |
| Distinct titles, same prompt (3 seeds) | 0.95, 0.92, 0.91 | 0.93, 0.93, 0.90 |
| Largest theme share, same prompt (pooled) | 0.39 (soil health) | 0.29 (soil health) |
| Theme entropy, same prompt (bits, per seed) | 2.43, 2.36, 2.36 | 2.75, 2.66, 2.56 |
| Largest theme share, reworded (per seed) | 0.29, 0.31, 0.29 | 0.21, 0.26, 0.30 |

Honest reading: the 4B base model does not repeat the same idea word for word (over 90% distinct titles), unlike
the "7" case. It does crowd into a few themes: 39% of its ideas are soil-health apps and most of the rest are pest
detection, irrigation and price alerts. Training spread themes a little (market and weather ideas rose, soil fell),
but it was not trained for this and the theme tagger is a keyword rule. Every reply is saved in
`results/extra/*_ideas_*.json` for anyone to read.

## Third-party materials
- Base model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 @ dfaf35de (NVIDIA Nemotron Open Model License).
- GSM8K (openai/gsm8k, MIT): train split for replay rows, test split for the regression check.
- MMLU-Pro (TIGER-Lab/MMLU-Pro, MIT): regression check. IFEval (google/IFEval, Apache-2.0), graded with
  lm-evaluation-harness's checkers (Apache-2.0).
- Halo 1.3.0 images: `blackwell-1.3.0` (training), `vllm-0.32.0-1.3.0` (serving).
- Prior work to cite: Zhang et al. arXiv 2404.10859; Baldelli et al. arXiv 2605.11845; String Seed of Thought
  arXiv 2510.21150; Zhao et al. arXiv 2601.05414; West and Potts arXiv 2505.00047.

## Platforms used
| Platform | What ran there | Amount |
| --- | --- | --- |
| Hugging Face Jobs | Headroom check (L4, A10G), Halo smoke test, both training runs, base eval and replay collection, final evals (RTX PRO 6000), model upload (CPU) | about $12 by job times, not checked against the bill |
| Modal | IFEval and the hackathon-idea test for base and trained (H100) | two H100 containers, about 15 minutes each |
| Hugging Face Hub | Model, training data and eval data repos | private until publish |

## Reproduce
```bash
python fair_dice/scripts/reproduce.py              # CPU, about a minute: rebuild data, check hashes, overlap check, table
python fair_dice/scripts/eval.py --base-url $VLLM_SERVER_URL --model <name> --seed 0 --out results.json
```
Training: `fair_dice/stage/train_job.sh` with `sft_nemotron_main.yaml` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
on one RTX PRO 6000 (62 minutes).

## Repos (private until publish)
- Model: https://huggingface.co/iNinjaOP/nemotron-3-nano-4b-fair-dice
- Training data: https://huggingface.co/datasets/iNinjaOP/fair-dice-train
- Eval data: https://huggingface.co/datasets/iNinjaOP/fair-dice-eval
- Code: branch `fair-dice` (private repo now, public fork at publish)

## Charts
`headline.png`, `one_to_ten.png`, `hackathon_themes.png` (rebuild: `uv run --with matplotlib --with numpy python fair_dice/scripts/charts.py`).
