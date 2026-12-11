# Fair Dice

Post-train a small model so that it samples from the distribution a user asks for ("pick 1 to 10", "a coin that
lands heads 85% of the time", "shuffle these", "give every answer letter the same chance"), gives different users
different good answers to open-ended requests (an idea, a name, a joke) instead of the same few, and stays exact on
look-alike questions that have one right answer, with no loss on maths, knowledge, instruction following or tool use.

Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`, track `ft-nemotron`,
LoRA SFT with Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), served with
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Released checkpoint:
[iNinjaOP/nemotron-3-nano-4b-fair-dice](https://huggingface.co/iNinjaOP/nemotron-3-nano-4b-fair-dice) (round 4, `v3`).

## Rounds
| Round | What changed | Result |
| --- | --- | --- |
| 1 | Random-request rows (16 answers per prompt spread over the target) plus look-alike twins and GSM8K replay | Fair sampling; the model claimed tool actions it never called |
| 2 | Fixed parser; reasoning-on, tool, prompted and temperature baselines | Found the tool problem |
| 3 | 2,500 tool-use rows on ten tools the eval never uses, extra coin rows, matched control (`v2coin`) | Tool use back to base; pairing with twins is what keeps single answers exact |
| 4 | 20,610 open-ended rows: the base model's own answers, each written knowing the earlier ones, filtered by Qwen3-14B (`v3`) | Open-ended utility up 0.7 to 0.9 on NoveltyBench and untrained categories at a 0.2 to 0.6 quality cost; sampling and checks hold, look-alike questions slightly less exact than round 3 |

Numbers: `cards/model.md` and `results/r4_tables.txt`; how they were chosen and what is weak: `docs/writeup/WRITEUP_PACK.md`.

## Layout
| Path | What |
| --- | --- |
| `fd/gen` | Seeded item generator: 8 families, matched single-answer twins, disjoint templates and parameter ranges per split, canonical prompts held out of training; `open_ended.py` for the open-ended prompts (38 train, 4 dev, 5 eval categories) |
| `fd/data` | SFT rows: `python -m fd.data` (round 1), `fd.data.replay`, `fd.data.tools`, `fd.data.v2` (round 3), `opengen.py` and `fd.data.v3` (round 4) |
| `fd/checks` | Train vs dev/eval/fresh/canonical contamination check (exact, normalised, template, MinHash) |
| `fd/eval` | The one-command eval (`python -m fd.eval`), parsers, metrics, GSM8K/MMLU-Pro proxies, IFEval, tool check, open-ended eval (`openended.py`, `diversity.py`) and the LLM judge (`judge.py`) |
| `stage/` | Halo configs and the job scripts that ran (`train_job.sh`, `vllm_job.sh`, `judge_job.sh`, `judge_seq_job.sh`, Modal scripts of rounds 2 to 4) |
| `scripts/` | `reproduce.py` (CPU check of every data hash, overlap checks, reported tables), `eval.py`, summary and chart scripts |
| `results/` | Eval outputs: `r3` (round 3), `r4judge` (round 4 open-ended, judged), `r4checks` (round 4 items and checks), `r4data` (the scored open-ended answers the v3 set is built from) |

## Commands
```bash
# CPU: rebuild every training set, check its sha256, run the overlap checks, print the reported tables
python fair_dice/scripts/reproduce.py

# score a served model (vLLM started with --generation-config vllm): Fair Dice items, GSM8K/MMLU-Pro, open-ended
python fair_dice/scripts/eval.py --base-url http://localhost:8000/v1 --model fd --seed 0 --out results.json
python -m fd.eval --base-url ... --model fd --suite items --seed 0 --out items.json   # items only, a few minutes

# open-ended: 10 replies per prompt, then the judge (Qwen/Qwen3-32B served at JUDGE_URL)
python -m fd.eval.openended --base-url ... --model fd --seed 0 --data-dir data/public --out open_0.json
python -m fd.eval.judge --base-url JUDGE_URL --model judge --inputs open_0.json      # writes open_0_judged.json
python -m fd.eval.judge --base-url JUDGE_URL --model judge --chunks --inputs open_0_judged.json  # hackathon in sets of 10
```

## Findings
- **Halo LoRA on Nemotron Nano 4B needs a regex target.** transformers 5.x gives the dense checkpoint a default
  `n_routed_experts=8`, so Halo peels a list's `up_proj`/`down_proj` as expert projections and refuses the run. The regex
  in `stage/sft_nemotron_*.yaml` reaches all 92 Linear layers (Mamba in/out, MLP up/down, attention q/k/v/o).
- **No template mismatch.** A training row renders `<|im_start|>assistant\n<think></think>ANSWER<|im_end|>`, the same as the
  inference prompt with `enable_thinking=False`.
- **Stop token.** `generation_config.json` lists only `</s>` (id 2); the chat turn ends with `<|im_end|>`, the tokenizer's
  eos. vLLM with `--generation-config vllm` stops on the tokenizer eos; plain `generate` needs `eos_token_id` passed.
- **transformers silently swaps T=1.0/top_p=1.0 for the shipped config** in `generate`; the headroom notebook guards it.
- **Grouping 100 replies in one judge answer is unreliable.** Qwen3-32B often returns an invalid partition of 100
  items, and a one-at-a-time grouping calls almost everything new. The hackathon test is therefore scored in sets
  of 10, the size NoveltyBench's prompts were written for.
