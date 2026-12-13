# Do other judges agree?

Across both sets, all three judges counted more distinct ideas but rated individual replies lower. Utility depends on the judge. Qwen favored Fair Dice on both sets, Mistral found no clear change, and Gemini favored Fair Dice on curated prompts but the base model on held-out categories. All three agreed on the direction of the utility change for only 40 of 100 curated prompts and 52 of 150 held-out prompts.

| Set | Judge | Ideas / 10 | Quality | Utility [95% interval] |
| --- | --- | --- | --- | --- |
| Curated | Qwen3-32B | +1.94 | -0.59 | +0.77 [+0.36, +1.19] |
| Curated | Mistral Small 4 | +0.78 | -0.70 | -0.07 [-0.44, +0.31] |
| Curated | Gemini 3.1 Flash Lite | +1.69 | -0.40 | +0.57 [+0.23, +0.91] |
| Held-out categories | Qwen3-32B | +2.14 | -0.52 | +0.93 [+0.59, +1.27] |
| Held-out categories | Mistral Small 4 | +1.06 | -0.60 | +0.01 [-0.19, +0.20] |
| Held-out categories | Gemini 3.1 Flash Lite | +1.07 | -1.16 | -0.56 [-0.78, -0.33] |

Post hoc check on the same 5,000 seed-0 replies. Each new judge saw ten shuffled answers from one unnamed model at a time, with no reference scores. Unlike Qwen, it grouped and rated them together using an adapted rubric. I restored the original order before computing utility. Differences are trained minus base; intervals are 95% paired prompt bootstraps (10,000 draws), not variation across training runs. Six held-out pairs include Qwen's original fallback grouping. WildChat was not sent to either API. Model and rubric effects cannot be separated.

From the repository root, Python 3.11+ with NumPy, no API keys:

`python fair_dice/results/cross_judge/judge_report.py fair_dice/results/r4judge`
