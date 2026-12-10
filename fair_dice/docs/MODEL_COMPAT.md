# Model Compatibility Notes: Selective Fair Dice

Prepared from read-only inspection of:
- Halo checkout `C:/Users/Nikhil/halo-private` at tag `v1.3.0` (`14a6ce3199ce22005bd683e8f60c67391637b4bc`) and competition branch tip `halo/competition` (`f46dfdbb0bd1217101ed308fd449485d0602d01e`, Halo `1.3.1`).
- Competition guide `C:/Users/Nikhil/halo-calibrated-yielding/research/guide.txt`.
- Hugging Face Hub repositories fetched directly on 2026-12-10:
  - `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (SHA `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`)
  - `Qwen/Qwen3-4B-Instruct-2507` (SHA `cdbee75f17c01a7cc42f958dc650907174af0554`)
- Upstream `huggingface/transformers` (`src/transformers/models/nemotron_h/configuration_nemotron_h.py`).

Draft untested SFT configs modelled on Halo's shipped recipes live beside this file:
- [`sft_nemotron_3_nano_4b.yaml`](sft_nemotron_3_nano_4b.yaml)
- [`sft_qwen3_4b.yaml`](sft_qwen3_4b.yaml)

---

## Executive Comparison

| Question | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (`ft-nemotron`) | `Qwen/Qwen3-4B-Instruct-2507` (`ft-hf`) |
| --- | --- | --- |
| **Architecture** | 3.97B **dense** Mamba-2/MLP/GQA hybrid (`model_type: nemotron_h`, 42 layers: 21 Mamba-2, 17 gateless `relu2` MLP, 4 Attention; `tie_word_embeddings: false`) | 4.0B **dense** Transformer (`model_type: qwen3`, 36 layers, GQA 32Q/8KV, SwiGLU MLP; `tie_word_embeddings: true`) |
| **Halo 1.3.0 / 1.3.1 LoRA-SFT on 1x RTX PRO 6000 96 GB** | **Plausible by code inspection, unvalidated end to end.** Fits 96 GB (~8 GB bf16 weights); requires `attn_implementation: sdpa` (or `flash_attention_2`). Must smoke-test legacy `config.json` (`hybrid_override_pattern`, `auto_map`) and `causal-conv1d` on sm_120. | **Yes (lowest risk).** Halo's reference dense model with shipped LoRA recipe (25.4 GiB peak at batch 4) and an explicit HF Jobs RTX PRO 6000 launch command (`--attn_implementation=sdpa`). |
| **LoRA target modules (MLP + Mamba / Attention)** | Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`; Mamba: `in_proj`, `out_proj` (**never** `conv1d`); MLP: `up_proj`, `down_proj` (standard PEFT, not peeled because dense). | Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`; MLP: `gate_proj`, `up_proj`, `down_proj` (no Mamba layers). |
| **Track eligibility** | **Eligible for `ft-nemotron`** (`guide.txt:862`: "Any Nemotron model"; `halo/competition:README.md:128`). | **Eligible for `ft-hf`** (`guide.txt:856-857`; `halo/competition:README.md:129`). |
| **vLLM in Halo image (`v0.32.0`) — base & merged LoRA** | **Expected to work, unvalidated on this checkpoint.** Model card requires `vllm>=0.15.1` (`--trust-remote-code --mamba_ssm_cache_dtype float32`); Halo's `merge_peft_adapters.py` folds attention+Mamba+MLP LoRA in memory. Smoke-test `export_source_config_schema` + vLLM V2 runner. | **Yes.** Model card requires `vllm>=0.8.5`. Both merged checkpoint and runtime `--enable-lora` work on Halo's vLLM 0.32.0. Always start with `--generation-config vllm`. |
| **Shipped `generation_config.json` & reasoning** | `temperature: 1.0, top_p: 0.95` (no `top_k`). Hybrid reasoning model: `chat_template.jinja:12,198-204` defaults to `enable_thinking=True`; pass `enable_thinking=False` to disable. | `temperature: 0.7, top_p: 0.8, top_k: 20, do_sample: true`. Non-thinking only (`README.md:35`); no `<think>` blocks. |

---

## Halo Runtime Pins (`v1.3.0` vs `halo/competition` / `1.3.1`)

Checked in `C:/Users/Nikhil/halo-private` (`uv.lock`, `Dockerfile.vllm`, `human-docs/supported-matrix.md`, `README.md`):

| Component | `v1.3.0` (`14a6ce31`) | `halo/competition` = `1.3.1` (`f46dfdbb`) | Citation |
| --- | --- | --- | --- |
| `transformers` (trainer image) | `5.24.1` | `5.26.0` | `uv.lock`; `halo/competition:README.md:71`; `human-docs/supported-matrix.md:12` |
| `peft` | `0.22.0` | `0.22.0` | `uv.lock`; `human-docs/supported-matrix.md:15` |
| `trl` | `1.14.2` | `1.14.2` | `uv.lock`; `human-docs/supported-matrix.md:13` |
| `torch` | `2.11.0+cu130` | `2.11.0+cu130` | `uv.lock`; `human-docs/supported-matrix.md:11` |
| `causal-conv1d` | `1.6.2.post1` | `1.6.2.post1` | `uv.lock` |
| vLLM release image | `vllm/vllm-openai:v0.32.0` (`transformers==5.19.0`) | `vllm/vllm-openai:v0.32.0` (`transformers==5.19.0`, `VLLM_USE_V2_MODEL_RUNNER=1`) | `Dockerfile.vllm:9,14,22,52` |
| Docker images | `halo:{blackwell,hopper}-1.3.0` | `halo:{blackwell,hopper}-1.3.1` | `halo/competition:README.md:71,108` |

> [!IMPORTANT]
> Judges rerun each submission in the image of the release that `competition/submission.yaml`'s `base_commit` sits on (`halo/competition:README.md:71`; `competition/submission.yaml:47-48`). A new branch started from the tip of `competition` uses Halo `1.3.1` (`whitehalo==1.3.1` and `halo:blackwell-1.3.1`).

---

## Model 1: `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (`ft-nemotron`)

### 1. Can Halo 1.3.0 / 1.3.1 LoRA-SFT it on one RTX PRO 6000 96 GB?

**Verdict: Architecturally supported by Halo's code path and well within 96 GB VRAM, but completely unvalidated on this exact checkpoint and GPU. Run a 5–20 step smoke + merge + vLLM serve job before committing.**

**What is verified in Halo and on Hugging Face:**
1. **Checkpoint geometry (dense, not MoE):** From `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/config.json` (SHA `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`):
   - `model_type: "nemotron_h"`, `architectures: ["NemotronHForCausalLM"]`, `torch_dtype: "bfloat16"`, `vocab_size: 131072`, `hidden_size: 3136`, `intermediate_size: 12544`, `num_hidden_layers: 42`, `tie_word_embeddings: false`, `pad_token_id: 0` (`<unk>`).
   - 3.97B total parameters (`README.md:140`), ~7.9 GB in bf16.
   - `hybrid_override_pattern: "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"` -> **21 Mamba-2 (`M`), 17 MLP (`-`), 4 Attention (`*`)** layers, with **no routed-expert fields** (`num_experts` / `n_routed_experts` / `num_local_experts` are absent).
   - No expert parallelism is needed (single-GPU DP/LoRA).
2. **RTX PRO 6000 (compute capability 12.x) requirements:**
   - Auto-selected FlashAttention-4 does not run on compute capability 12.x (`v1.3.0:human-docs/supported-matrix.md:29`; `halo/competition:human-docs/supported-matrix.md:32`; `halo/competition:README.md:94`).
   - Must explicitly set `attn_implementation: sdpa` (or `flash_attention_2`) on `halo:blackwell-1.3.0` / `halo:blackwell-1.3.1`.
   - Expert parallelism is unavailable on RTX PRO 6000 because DeepEP requires NVLink (`halo/competition:human-docs/supported-matrix.md:32`; `human-docs/huggingface-jobs.md:282-284`), which does not block single-GPU dense Nano 4B.
   - Halo explicitly marks RTX PRO 6000 as "not validated" (`human-docs/supported-matrix.md:32`; `human-docs/huggingface-jobs.md:284`).
3. **Halo `nemotron_h` family patches (both 1.3.0 and 1.3.1):**
   - `apply_family_patches` triggers `apply_nemotron_h_patches()` whenever `model_type_matches(model_config, "nemotron_h")` (`v1.3.0:halo/model_loading/model_preparation.py:199`; `halo/competition:halo/model_loading/model_preparation.py:204-205`).
   - `apply_nemotron_h_patches()` (`v1.3.0:halo/models/families/nemotron_h.py:288-334`; `halo/competition:halo/models/families/nemotron_h.py:289-332`):
     - Replaces `mamba2_chunk_scan` with `_document_chunk_scan` (per-group, per-document scan using `seq_idx` with fp32 autocast disabled so packed rows do not bleed across documents; `nemotron_h.py:167-208`). Note: the fp32 PyTorch scan is the throughput bottleneck (`agent-docs/models/nemotron-h.md:94-105`), though Nano 4B sequences for Fair Dice are very short.
     - Pins `mamba2_split_conv1d_scan_combined` off (`_no_fused_scan`, `v1.3.0:199`; `halo/competition:207`) so `mamba-ssm` cannot bypass LoRA adapters on `in_proj`/`out_proj` or reject `seq_idx`.
     - Wraps `NemotronHMamba2Mixer.forward` to fail loud if `conv1d` is wrapped by LoRA (`_patch_mamba_mixer`, `v1.3.0:205-225`; `halo/competition:213-230`).
     - Wraps `peft.tuners.tuners_utils._check_lora_target_modules_mamba` to permit LoRA on `out_proj` for `model_type == "nemotron_h"` (`_patch_peft_mamba_target_check`, `v1.3.0:239-250`; `halo/competition:240-255`).
   - **1.3.0 vs 1.3.1 delta on Nemotron-H:**
     - In `v1.3.0` (`transformers 5.24.1`), `_patch_mamba_mixer` also patched `NemotronHMamba2Mixer.__init__` to force `self.time_step_limit = tuple(config.time_step_limit)` because upstream clamped at `time_step_min=0.001` (`v1.3.0:halo/models/families/nemotron_h.py:206-214`).
     - In `1.3.1` (`transformers 5.26.0`), upstream adopted `time_step_limit` natively so Halo dropped the `__init__` patch and added `resolve_kernels_wrapped` on `mamba2_chunk_scan` (`halo/competition:halo/models/families/nemotron_h.py:167, 213-226`; `agent-docs/models/nemotron-h.md:90`).
     - Both releases register `nemotron_h` conversion overrides (`backbone.` -> `model.`) in `halo/models/upstream/conversion_overrides.py:55-63` and Liger RMSNorm + FLCE support (skipping gated RMSNorm and SwiGLU) in `halo/model_loading/liger/family_specs.py:184-193`.
4. **Online/async RL status (irrelevant for SFT):** Online and async GRPO are refused for all `nemotron_h` models via `NEMOTRON_H.weight_sync_refusal` (`v1.3.0:halo/models/moe/family_specs.py:365-380`; `halo/competition:halo/models/moe/family_specs.py:430-445`). SFT is unaffected.

**Risks / unverified items that MUST be checked in the smoke job:**
1. **No shipped Halo recipe or GPU test for Nano 4B:** Halo's recipes (`examples/sft/nemotron_h/*.yaml`) and GPU validation only cover MoE releases (`Nemotron-3.5-Lightning-30B-A3B-BF16` and `Nemotron-3.5-Super-VL-120B-A12B-BF16`) at `ep8` on 8x H200/B300 (`agent-docs/models/nemotron-h.md:3-5, 11, 50-68`).
2. **Legacy `config.json` schema (`hybrid_override_pattern` + `auto_map` + `time_step_min`):** Nano 4B ships `hybrid_override_pattern` and `auto_map` (`transformers_version: "4.53.0"`), whereas Lightning/Super VL ship `layers_block_type`. Upstream `transformers` `NemotronHConfig` includes backward-compatibility conversion of `hybrid_override_pattern` -> `layers_block_type` (`configuration_nemotron_h.py:169-174`), so native `trust_remote_code: false` load is expected to work. However, on export/merge, `NEMOTRON_H.exports_source_config_schema=True` (`v1.3.0:family_specs.py:369`; `halo/competition:family_specs.py:434`) invokes `export_source_config_schema` (`halo/checkpoint/config_export.py:203-246`), which re-parses the carried `config.json` and raises `ValueError` if `carried != exported` (lines 236-243). Verify that full export/merge passes this round-trip check on Nano 4B's config.
3. **`causal-conv1d` 1.6.2.post1 on sm_120 (RTX PRO 6000):** `causal_conv1d` runs on CUDA in Nemotron-H's Mamba layers (`agent-docs/models/nemotron-h.md:92`); its kernel compatibility on RTX PRO 6000 is unvalidated in Halo.
4. **Padding token:** `config.json` sets `pad_token_id: 0` (`<unk>`), while `tokenizer_config.json` leaves `pad_token` unset (defaulting to eos `<|im_end|>`). Set `pad_token: <unk>` as in `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml:79` (`agent-docs/models/nemotron-h.md:155`).
5. **Chat template mismatch between training rows and `enable_thinking=False` inference:** Verified in `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/chat_template.jinja`:
   - `add_generation_prompt=True` with `enable_thinking=False` appends `<|im_start|>assistant\n<think></think>` (lines 198-203).
   - A training assistant turn without tool calls renders as `<|im_start|>assistant\n{content}<|im_end|>\n` (lines 161-162) — it does **not** auto-prepend `<think></think>` unless `content` itself begins with `<think></think>`.
   - Therefore, for reasoning-off SFT, either prefix training assistant `content` with `<think></think>` and keep `assistant_message_template: "<|im_start|>assistant\n"` (or `"<|im_start|>assistant\n<think></think>"` if you want loss only after the empty think tag), and inspect rendered token masks before the full run.

### 2. Which LoRA target modules reach the MLP and Mamba layers?

Verified directly from `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/modeling_nemotron_h.py` and Halo's PEFT setup:

| Block kind | Layer count (of 42) | Module class | `lora_target_modules` entries | Notes & citations |
| --- | :---: | --- | --- | --- |
| **Mamba-2** | 21 | `NemotronHMamba2Mixer` | `in_proj`, `out_proj` | `modeling_nemotron_h.py:440,511,521`. **Do NOT target `conv1d`** (`nn.Conv1d`): mixer reads `conv1d.weight` directly, refused by both PEFT and Halo (`nemotron_h.py:213-227`; `agent-docs/models/nemotron-h.md:178`). `out_proj` is allowed inside Halo via `_patch_peft_mamba_target_check` (`nemotron_h.py:240-255`; `agent-docs/models/nemotron-h.md:179`). |
| **MLP (dense)** | 17 | `NemotronHMLP` | `up_proj`, `down_proj` | `modeling_nemotron_h.py:794,814-815`. Gateless `relu2` MLP (no `gate_proj`). Because Nano 4B is dense, `has_routed_experts(config)` (`halo/models/moe/config_fields.py:47-51,95-96`) returns `False`, so `split_expert_lora_targets` (`halo/model_loading/parallel/peft_setup.py:45-63`, identical in `v1.3.0` and `1.3.1`) returns `None` and leaves `up_proj`/`down_proj` for standard PEFT `nn.Linear` wrapping. |
| **Attention** | 4 | `NemotronHAttention` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `modeling_nemotron_h.py:861-864`. GQA (40Q / 8KV, `head_dim=128`, no RoPE). |

Complete target list covering all 42 layers:
`[q_proj, k_proj, v_proj, o_proj, in_proj, out_proj, up_proj, down_proj]`.

*(Note: `configs/nemotron_sft_smoke.yaml` in this repo omitted `up_proj` and `down_proj`, so it adapted only Attention + Mamba and left all 17 MLP layers frozen.)*

### 3. Is Nemotron-3-Nano-4B eligible for `ft-nemotron`?

**Yes.**
- `research/guide.txt:858-862` (FAQ: *"Which models count for each partner track?"*): `| ft-nemotron | Any Nemotron model |`.
- `halo/competition:README.md:128`: `| opt-nemotron, ft-nemotron | NVIDIA | Nemotron |`.
- `halo/competition:competition/submission.yaml:24-25`: `ft-nemotron` is a listed post-training track.
- `research/guide.txt:666`: competition compute credits may be spent on any track.

### 4. Can vLLM in the Halo image serve Nemotron-3-Nano-4B, and a merged LoRA?

- **Halo vLLM image:** Both `v1.3.0` and `1.3.1` build `halo:vllm-0.32.0` from `vllm/vllm-openai:v0.32.0` (`Dockerfile.vllm:14, 22`) with `transformers==5.19.0` (`Dockerfile.vllm:9`) and `VLLM_USE_V2_MODEL_RUNNER=1` (`Dockerfile.vllm:52`).
- **Base model:**
  - `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/README.md:231-258` states `vllm>=0.15.1` is required (`0.32.0 >= 0.15.1`) and launches with `--trust-remote-code --mamba_ssm_cache_dtype float32` (plus optional tool/reasoning parser flags).
  - Halo's `agent-docs/models/nemotron-h.md:48, 199` confirms vLLM `0.32.0` booted and answered prompts for Nemotron-H Lightning and Super VL exports with `--mamba-ssm-cache-dtype float32`.
  - **For Fair Dice eval:** launch vLLM with `--generation-config vllm` so shipped `top_p: 0.95` is not silently applied, and pass `chat_template_kwargs={"enable_thinking": False}` (or render prompts with `enable_thinking=False`).
  - **Unverified:** Dense Nano 4B has not been booted on Halo's exact `halo:vllm-0.32.0` container (with `VLLM_USE_V2_MODEL_RUNNER=1`) or on RTX PRO 6000 — must verify in the smoke job.
- **Merged LoRA:**
  - **Always merge before serving.** Outside Halo, stock PEFT refuses to load an unmerged adapter containing `out_proj` on `nemotron_h` (`agent-docs/models/nemotron-h.md:179`, referencing `peft#4254`), and vLLM runtime LoRA (`--enable-lora`) on Mamba projections is unvalidated in Halo.
  - Because dense Nano 4B adapters contain no native EP expert LoRA (`find_expert_lora_adapter_shape(adapter_dir) is None`), Halo's `scripts/after_training/merge_peft_adapters.py` takes the **in-memory merge path** (`halo/checkpoint/tools/adapter_merge.py:486, 517`). Before loading the adapter, `apply_adapter` calls `apply_family_patches(model.config, None)` (`adapter_merge.py:268`, identical in `v1.3.0` and `1.3.1`), which patches PEFT's Mamba check to accept `out_proj`, merges attention + Mamba + MLP LoRA deltas cleanly into bf16 weights, and exports a standalone `NemotronHForCausalLM` checkpoint.
  - Once merged, the weights match base Nano 4B's schema, so vLLM serves it identically to the base checkpoint (subject to verifying `export_source_config_schema` output in the smoke test).

---

## Model 2: `Qwen/Qwen3-4B-Instruct-2507` (`ft-hf`)

### 1. Can Halo 1.3.0 / 1.3.1 LoRA-SFT it on one RTX PRO 6000 96 GB?

**Verdict: Yes — lowest-risk option in Halo.**
- `Qwen/Qwen3-4B-Instruct-2507` (SHA `cdbee75f17c01a7cc42f958dc650907174af0554`, `model_type: qwen3`, `architectures: ["Qwen3ForCausalLM"]`, 36 layers, 4.0B total / 3.6B non-embedding parameters, `tie_word_embeddings: true`) is Halo's **reference dense family** (`v1.3.0:human-docs/models.md:34`; `halo/competition:human-docs/models.md:37`; `agent-docs/models/qwen3.md:11`).
- Shipped LoRA recipe `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` (identical on `v1.3.0` and `1.3.1`) peaks at **25.4 GiB** allocated at `per_device_train_batch_size: 4` and **12.8 GiB** at batch 1 (`qwen3-4b-ultrachat-lora.yaml:2-3`) — trivial on 96 GB.
- Halo documents an **exact Hugging Face Jobs command for `Qwen/Qwen3-4B-Instruct-2507` LoRA SFT on `rtx-pro-6000`** with `--attn_implementation=sdpa` (`v1.3.0:human-docs/huggingface-jobs.md:275-296`; `halo/competition:human-docs/huggingface-jobs.md:280-302`).
- Works identically on Halo `1.3.0` and `1.3.1` (stock `Qwen3ForCausalLM`, no family patches).
- Note: `tie_word_embeddings: true` (`config.json`); keeping `embed_tokens` and `lm_head` out of `lora_target_modules` avoids adapter-merge untying (`halo/checkpoint/tools/adapter_merge.py:296-317`).
- Non-thinking only (`Qwen/Qwen3-4B-Instruct-2507/README.md:35`): does not emit `<think>` blocks; `assistant_message_template: "<|im_start|>assistant\n"` matches `tokenizer_config.json` chat template lines 26 & 60 directly.

### 2. Which LoRA target modules reach the MLP and Mamba layers?

`Qwen3-4B-Instruct-2507` is a pure dense Transformer (**no Mamba layers**). Exact modules verified from `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml:21-28`:
- **Attention (36 layers, GQA 32Q/8KV):** `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **MLP (36 layers, SwiGLU):** `gate_proj`, `up_proj`, `down_proj`

### 3. Is Qwen3-4B-Instruct-2507 eligible for `ft-hf`?

**Yes.**
- `research/guide.txt:856-857`: *"Can I train a model that isn't on the partner list? Yes, in ft-hf. You then compete with everyone else there and aren't eligible for the model partners' prizes."*
- `halo/competition:README.md:129`: `ft-hf` = *"any other model on the Hub"*.

### 4. Can vLLM in the Halo image serve Qwen3-4B-Instruct-2507, and a merged LoRA?

**Yes (both merged and unmerged).**
- `Qwen/Qwen3-4B-Instruct-2507/README.md:126-133` requires `vllm>=0.8.5`; Halo ships `vllm 0.32.0` (`Dockerfile.vllm:14`).
- **Merged LoRA:** `scripts/after_training/merge_peft_adapters.py` merges attention + MLP LoRA into a standalone bf16 `Qwen3ForCausalLM` checkpoint (`halo/checkpoint/tools/adapter_merge.py:465-537`), servable directly by `vllm serve <merged_dir>` with no `--enable-lora` flags.
- **Unmerged LoRA (optional):** Also supported by Halo's vLLM 0.32.0 via `--enable-lora --max-lora-rank 64 --lora-modules <name>=<adapter_dir>` (`human-docs/checkpoints.md:154-192`; `agent-docs/reference/checkpoints.md:351-366`), though a merged standalone checkpoint is cleaner for final submission.
- **Critical serving caveat:** `Qwen/Qwen3-4B-Instruct-2507/generation_config.json` ships `temperature: 0.7, top_p: 0.8, top_k: 20, do_sample: true`, and vLLM applies `generation_config.json` by default (`agent-docs/infrastructure/rollout-servers.md:38-42`). Always start vLLM with `--generation-config vllm` and pass `temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0` per request.

---

## Verified vs Assumed Summary

- **Verified by inspecting files / Hub raw JSONs / code:**
  - All Halo file paths, line numbers, package pins (`uv.lock`), Dockerfiles, `NEMOTRON_H` patches, `split_expert_lora_targets` dense bypass, `merge_peft_adapters.py` in-memory merge path, `export_source_config_schema`, and RTX PRO 6000 `sdpa` requirement on both `v1.3.0` and `halo/competition` (1.3.1).
  - Exact track eligibility rules in `research/guide.txt`, `halo/competition:README.md`, and `competition/submission.yaml`.
  - Exact architectures, SHAs, `config.json`, `generation_config.json`, `tokenizer_config.json`, `chat_template.jinja` (`enable_thinking=False` switch), and `modeling_nemotron_h.py` linear layer names on Hugging Face Hub for both models.
  - Upstream `transformers` `NemotronHConfig` backward-compatibility conversion of `hybrid_override_pattern`.
- **Unverified (requires a live GPU smoke run — ~$1–2 on 1x RTX PRO 6000):**
  - Actual load, 5–20 step SFT backward, `causal-conv1d` sm_120 execution, `export_source_config_schema` round-trip, adapter merge, and vLLM `0.32.0` (`VLLM_USE_V2_MODEL_RUNNER=1`) serving of `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` on RTX PRO 6000.
  - Actual throughput (tok/s) and peak VRAM of both models on RTX PRO 6000 (not measured in Halo docs).
