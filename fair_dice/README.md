# Selective Fair Dice

Post-train a small model to sample from the distribution a user asks for ("pick 1 to 10", "a coin that lands heads 85%
of the time", "shuffle these", "give every answer letter the same chance") while staying exact on look-alike questions
that have one right answer, with no loss on maths and knowledge. Plan and prior art: `docs/ideas/RECOMMENDATION.md`.

Model: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` @ `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`, track `ft-nemotron`,
LoRA SFT with Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`), served with
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.

## Layout
| Path | What |
| --- | --- |
| `fd/gen` | Seeded item generator: 8 families, matched single-answer twins, disjoint templates and parameter ranges per split, canonical prompts held out of training |
| `fd/data` | SFT rows (`python -m fd.data`) and replay rows from the base model's correct GSM8K-train answers (`python -m fd.data.replay`) |
| `fd/checks` | Train vs dev/eval/fresh/canonical contamination check (exact, normalised, template, MinHash) |
| `fd/eval` | The one-command eval (`python -m fd.eval`), parsers, metrics, GSM8K/MMLU-Pro proxies, `report` table |
| `stage/` | Halo configs and the HF Jobs scripts that ran (`smoke_job.sh`, `train_job.sh`, `vllm_job.sh`) |
| `notebooks/` | Base-model headroom check (Colab notebook and the HF Jobs script made from it) |
| `results/` | Downloaded eval outputs |

## Commands
```bash
# data (CPU)
python -m fd.gen --split train --seed 0 --n 3000 --out stage/train_items.jsonl
python -m fd.data --items stage/train_items.jsonl --replay replay.jsonl --k-single 8 --out stage/train_main.jsonl
python -m fd.checks ...            # see fd/checks/__main__.py

# eval a served model (vLLM started with --generation-config vllm)
python -m fd.eval.fetch --dest data/public
python -m fd.eval --base-url http://localhost:8000/v1 --model fd --seed 0 --out results.json
python -m fd.eval.report results.json
```

## Findings so far
- **Halo LoRA on Nemotron Nano 4B needs a regex target.** transformers 5.x gives the dense checkpoint a default
  `n_routed_experts=8`, so Halo peels a list's `up_proj`/`down_proj` as expert projections and refuses the run. The regex
  in `stage/sft_nemotron_*.yaml` reaches all 92 Linear layers (Mamba in/out, MLP up/down, attention q/k/v/o).
- **No template mismatch.** A training row renders `<|im_start|>assistant\n<think></think>ANSWER<|im_end|>`, the same as the
  inference prompt with `enable_thinking=False`.
- **Stop token.** `generation_config.json` lists only `</s>` (id 2); the chat turn ends with `<|im_end|>`, the tokenizer's
  eos. vLLM with `--generation-config vllm` stops on the tokenizer eos; plain `generate` needs `eos_token_id` passed.
- **transformers silently swaps T=1.0/top_p=1.0 for the shipped config** in `generate`; the headroom notebook guards it.
