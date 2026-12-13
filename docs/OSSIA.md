# `mlx_lm.ossia` — QLoRA DPO, SimPO, and Verifier-Hooked GRPO on Apple Silicon

`mlx-lm-ossia` is a drop-in MIT fork of
[`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) (base commit
`ab9fe474e9e2bb5ce876c519ff576d0d71f06bde`). Existing `mlx_lm` APIs, CLI
commands, and adapter formats remain unchanged.

The `mlx_lm.ossia` package provides QLoRA post-training built directly on MLX
and the fork's four core primitives (`grad_checkpoint`, `disable_adapters`,
`batch_generate(..., include_stop_tokens=True)`, and the chunked Gated DeltaNet
training recurrence), designed for 16 GiB Apple Silicon unified memory.

## Installation

Install directly from this repository:

```bash
pip install "git+https://github.com/midopa-dept/mlx-lm-ossia.git"
```

Or install in editable mode from a local clone:

```bash
git clone https://github.com/midopa-dept/mlx-lm-ossia.git
cd mlx-lm-ossia
pip install -e .
```

All `mlx_lm` imports continue to work identically, and the CLI is exposed as
`mlx_lm.ossia`, `mlx_lm ossia`, or `python -m mlx_lm.ossia.cli`.

## Quick Start (CLI)

Every trainer quantizes full-precision models in-memory by default (`--bits 4`,
pass `--bits 0` to keep full precision or use an already-quantized model),
attaches LoRA adapters, and writes standard `mlx-lm` adapter directories
(`adapters.safetensors` + `adapter_config.json`).

### 1. Offline DPO

Dataset format (`prefs.jsonl`):

```json
{"prompt": "Summarize the rule in one sentence.", "chosen": "...", "rejected": "..."}
{"messages": [{"role": "user", "content": "Compute 17 + 25."}], "chosen": "42", "rejected": "41"}
```

Run offline DPO (or DPO+NLL / RPO with `--rpo-alpha > 0`, v3 content-hashed
reference caching, and immutable-generation resumable checkpoints):

```bash
mlx_lm.ossia dpo \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --data prefs.jsonl \
  --output ./adapters/dpo \
  --bits 4 --rank 16 --lora-scale 2.0 \
  --beta 0.1 --rpo-alpha 0.0 \
  --lr 5e-5 --batch-size 1 --grad-accum 4 --epochs 1 \
  --cache-limit-gb 1.0 \
  --ref-cache ./runs/dpo_ref_cache.json \
  --checkpoint-dir ./runs/dpo_ckpt --save-every-steps 10 --max-hours 7.0
```

To resume an interrupted run from its last checkpoint, pass the **same**
training, LoRA, dataset, and seed flags (you may extend budget flags such as
`--epochs`, `--max-steps`, or `--max-hours`; `--output`, `--checkpoint-dir`,
and `--ref-cache` must be disjoint paths):

```bash
mlx_lm.ossia dpo \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --data prefs.jsonl \
  --output ./adapters/dpo \
  --bits 4 --rank 16 --lora-scale 2.0 \
  --beta 0.1 --rpo-alpha 0.0 \
  --lr 5e-5 --batch-size 1 --grad-accum 4 --epochs 1 \
  --cache-limit-gb 1.0 \
  --ref-cache ./runs/dpo_ref_cache.json \
  --checkpoint-dir ./runs/dpo_ckpt \
  --resume-from ./runs/dpo_ckpt
```

Resumable checkpoint and deadline flags (`--checkpoint-dir`,
`--save-every-steps`, `--resume-from`, `--max-hours`) apply to `dpo` and
`simpo`. Specifying `--max-hours` or `--save-every-steps > 0` requires
`--checkpoint-dir`.

### 2. Reference-Free SimPO

```bash
mlx_lm.ossia simpo \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --data prefs.jsonl \
  --output ./adapters/simpo \
  --bits 4 --rank 16 --lora-scale 2.0 \
  --beta 2.0 --gamma 1.0 --lr 5e-5 --batch-size 1 --grad-accum 4 --epochs 1
```

### 3. Verifier-Hooked GRPO

Dataset format (`prompts.jsonl`): each JSON object contains `"prompt"` or
`"messages"` plus any ground-truth fields consumed by the verifier:

```json
{"system": "Return ONLY JSON: {\"answer\": <int>}", "prompt": "What is 27 * 14?", "answer": 378}
```

Run online GRPO with a builtin verifier (`exact_json`, `arithmetic`) or any
`module.path:callable`:

```bash
mlx_lm.ossia grpo \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --data prompts.jsonl \
  --verifier exact_json \
  --output ./adapters/grpo \
  --bits 4 --rank 16 --lora-scale 2.0 \
  --group-size 4 --max-completion-tokens 128 \
  --temperature 0.8 --kl-beta 0.04 --lr 2e-5
```

### 4. End-to-End Smoke Verification

Run a self-contained offline verification covering DPO, SimPO, GRPO, and
standard `mlx_lm.load` adapter reload:

```bash
mlx_lm.ossia smoke \
  --model /path/to/Llama-3.2-1B-Instruct \
  --output ./runs/smoke \
  --dpo-steps 12 --simpo-steps 10 \
  --grpo-prompts 8 --grpo-group-size 4 --grpo-max-tokens 48
```

Note: `smoke_summary.json` records the model/output paths and device metadata
passed on the command line; redact local paths before sharing raw smoke logs.

### 5. Using Saved Adapters with Upstream `mlx-lm` Tools

Saved adapters require no conversion:

```bash
mlx_lm.generate \
  --model /path/to/Llama-3.2-1B-Instruct \
  --adapter-path ./adapters/grpo \
  --prompt "What is 27 * 14?"

mlx_lm.fuse \
  --model /path/to/Llama-3.2-1B-Instruct \
  --adapter-path ./adapters/grpo \
  --save-path ./fused-model
```

## Custom Verifier Hook API

A verifier is any Python callable matching:

```python
VerifierFn = Callable[[dict[str, Any], str], float]
```

It receives the original dataset record dict (`sample`) and the decoded
completion string with trailing EOS tokens stripped (`completion`), and returns
a finite scalar reward.

Example custom module (`my_verifiers.py`):

```python
import re

def regex_verifier(sample: dict, completion: str) -> float:
    expected = sample["expected_regex"]
    return 1.0 if re.search(expected, completion) else 0.0
```

Pass it on the CLI via `--verifier my_verifiers:regex_verifier`, or directly in
Python:

```python
from mlx_lm.ossia import (
    GRPOConfig,
    LoRAConfig,
    apply_lora,
    enable_grad_checkpoint,
    load_quantized_model,
    save_adapter,
    train_grpo,
)

model, tokenizer, _ = load_quantized_model("meta-llama/Llama-3.2-1B-Instruct", bits=4)
lora_cfg = LoRAConfig(rank=16, scale=2.0, dropout=0.0, num_layers=-1)
apply_lora(model, lora_cfg)
enable_grad_checkpoint(model)

result = train_grpo(
    model,
    tokenizer,
    dataset=[{"prompt": "Say hi.", "expected_regex": r"\bhi\b"}],
    verifier=regex_verifier,
    config=GRPOConfig(group_size=4, max_completion_tokens=64, kl_beta=0.04),
)
save_adapter(model, "./adapters/custom_grpo", lora_cfg)
```

## Memory & Numerical Design

`mlx_lm.ossia` combines fork-level MLX runtime primitives with low-memory
post-training formulations aimed at 16 GiB unified memory:

1. **Fused float32 per-token log-probabilities (`-mx.fast.cross_entropy`)**:
   returns float32 `log P(target | prefix)` without materializing a full
   `[B, L, V]` float32 `log_softmax` tensor, replaces inactive target indices
   with each position's finite `argmax(logits)` (via `mx.stop_gradient`) before
   cross-entropy so Metal backward stays finite even on all-zero masks or
   position-dependent `-inf`-masked vocabularies, and guards masked outputs via
   `mx.where` to avoid `0 * (-inf) = NaN`.
   Unit tests verify parity against float32 `log_softmax` within a `1e-5`
   tolerance on Metal GPU and float32 CPU, while reduced-precision CPU
   (`float16`/`bfloat16`) accumulates in reduced precision; numerical accuracy
   should be verified directly on the target backend.
2. **Allowlisted response-span vocabulary projection (`response_span`)**:
   `split_backbone_and_head(model)` matches an explicit exact-class allowlist
   of verified plain causal LM implementations (`llama`, `qwen2`, `qwen3`,
   `qwen3_next`, unsharded `qwen3_5`, and `afm7`) whose forward pass applies
   no logit scaling, soft-capping, dummy-vocab masking, pre-head width
   scaling, or vocabulary sharding. On allowlisted models, only the enclosing
   batch completion interval `hidden[:, start:end, :]` is projected into the
   vocabulary dimension (intended to avoid projecting prompt tokens on
   long-prompt batches; when prompts in the same batch vary widely in length,
   the batch interval widens to enclose all completions). All other
   architectures—including subclasses and models with custom logit
   post-processing—fall back automatically to full `model(inputs)`.
3. **Chunked Gated DeltaNet training path (`mlx_lm.layers.recurrent`)**:
   replaces the token-by-token backward loop on the `use_kernel=False` training
   branch when `mask is None`, `lower_bound is None`, `allow_neg_eigval=False`,
   `T > 1`, and inputs use standard scalar per-head gates (`a` rank-3, `beta`
   rank-3, `A_log`/`dt_bias` rank-1, as in `qwen3_5` and `qwen3_next`) with a
   differentiable `chunk_size=64` recurrence using float32 local intra-chunk
   decay sums and forward substitution for `(I + A)^{-1}` on finite real inputs. Local segment sums prevent float32 prefix-subtraction
   cancellation on extreme negative log-decays, and forward substitution avoids
   Neumann power-series error on repeated keys when decay and `beta` approach
   1. Chunking reduces sequential recurrence state boundaries from `T` to
   `ceil(T / chunk_size)`; total backward peak memory also depends on
   intermediate intra-chunk buffers and workload shape, and should be profiled
   on target hardware. Inference kernels (`use_kernel=True`) remain unchanged.
   This change is self-contained inside `mlx_lm/layers/recurrent.py` and is a
   clean candidate for upstream contribution by the maintainer.
4. **Offline reference log-probability precomputation & v3 hash-verified caching (DPO)**:
   computes scalar `(ref_chosen_logp, ref_rejected_logp)` once before training
   in no-grad mode, eliminating a second resident reference model during DPO
   updates. Passing `--ref-cache` / `ref_cache_path` writes a version-3 JSON
   cache atomically via unique temp files, tagged with a SHA-256 fingerprint
   binding base model `.args`/`.config` (including nested submodules and scalar
   model attributes), quantization metadata, module classes, non-adapter weight
   bytes, forward split mode, `disable_lora`/`eval_mode`, active LoRA
   weights/scales/dropout, tokenized pairs, normalization, and a
   `payload_sha256` integrity digest over the stored scores. Deterministic
   caching is refused if `eval_mode=False` with any active dropout module
   (LoRA or standalone `nn.Dropout`). Local cache files carry integrity digests
   against accidental corruption and stale reuse, not cryptographic
   provenance—recompute from scratch when provenance is untrusted.
5. **DPO+NLL (RPO), pair-weighted accumulation, & likelihood-displacement telemetry**:
   DPO logs `chosen_delta` (`log pi - log pi_ref` on chosen responses) and
   `rejected_delta` at every step to detect likelihood displacement (on
   reference-free SimPO, these fields are `None` / unavailable). Setting
   `--rpo-alpha > 0` adds `rpo_alpha * mean(-policy_chosen_mean_logps)`—the
   equal-pair-weighted mean of per-token chosen NLL—with exact gradient parity
   across joint and split backward modes. Gradient accumulation weights every
   microbatch's gradients and metrics by its pair count (`len(batch)`) rather
   than microbatch count, preventing bias on unequal final batches.
6. **Exact chain-rule split backward (`split_backward=True`)**:
   computes detached margins in the model's active mode (never switching to
   `eval()`, preserving parity on mode-dependent layers such as Gated DeltaNet)
   and replays MLX global RNG state per branch before running separate chosen
   and rejected backward passes. Holding one branch's logits tensor at a time
   reduces combined chosen+rejected logits peak from `W_chosen + W_rejected` to
   `max(W_chosen, W_rejected)` (approaching half only when chosen and rejected
   response spans have equal width). Gradients match joint backward under
   deterministic forwards or uncheckpointed MLX-PRNG-only stochasticity; for
   custom non-MLX stochastic modules, pass `--no-split-backward`. Because MLX's
   `mx.checkpoint` recomputes forwards during backward without capturing an RNG
   key, combining `grad_checkpoint` with nonzero dropout (LoRA or standalone
   `nn.Dropout`) fails closed with `ValueError` in both split and joint modes
   (use `dropout=0.0` with `grad_checkpoint`, or disable `grad_checkpoint`).
7. **Zero-extra-memory `disable_adapters(model)`**:
   temporarily sets LoRA adapter `scale = 0.0` (with atomic `try/finally`
   restoration and DoRA validation) to evaluate the frozen base reference model
   in place. All LoRA forward paths short-circuit on `self.scale == 0` before
   dropout and low-rank matmuls, eliminating fp16 `0 * inf = NaN` hazards,
   preserving RNG state, and skipping adapter compute during reference passes.
8. **Cache-aware, idempotent `grad_checkpoint`**:
   automatically bypasses `mx.checkpoint` whenever a non-`None` KV cache is
   passed (supporting both named parameters and `*args` wrappers), allowing the
   same checkpointed model to run cached GRPO rollouts and `mlx_lm.generate`
   without unwrapping layers.
9. **Immutable-generation resumable checkpoints & `--max-hours` soft deadline (DPO & SimPO)**:
   `mlx_lm.ossia.checkpoint` validates all adapter and optimizer tensors for
   finiteness and step consistency before writing, stages each save into a new
   immutable `gen-<step>-<id>/` directory with per-file SHA-256 manifests and
   MLX RNG state, fsyncs payloads, and atomically swaps a single `LATEST`
   pointer so prior generations remain intact if a save is interrupted. On
   resume via a checkpoint root (`LATEST`), the pointer's `state_sha256` and
   step are checked against `state.json` (loading a direct generation directory
   verifies `state.json` and payload manifests directly without a `LATEST`
   pointer), followed by base/dataset/config/LoRA identities, file digests, and
   exact adapter/optimizer schemas before mutating live state (resuming an
   already-completed DPO run without pre-attached reference logprobs skips
   costly reference recomputation and its `ref_digest` check while still
   validating all other digests and tensors).
   `--max-hours` is a soft training-loop deadline: timing starts after
   reference precomputation and checkpoint restore, and is checked after each
   completed optimizer step with work remaining (so `--max-hours 0` runs one
   accumulation window unless the run is already complete). Partial gradient
   accumulation windows flush at every epoch boundary so extending a completed
   epoch budget matches continuous multi-epoch training even on unaligned pair
   counts. Matching resume trajectories hold when data, base weights,
   hyperparameters, software/backend versions, and deterministic or
   uncheckpointed MLX-PRNG-only forwards match.
10. **EOS stop-token preservation & Schulman `k3` KL (GRPO)**:
    drives `batch_generate(..., include_stop_tokens=True)` so terminating EOS
    tokens and their pre-sampler model log-probabilities are preserved even on
    single-token completions (GRPO importance ratios use recomputed old-policy
    log-probabilities or detached current scores for `num_iterations == 1`).
    Shared prompt prefixes are prefilled once per group, `k3 = max(expm1(d) - d, 0)`
    clamps `d = log pi_ref - log pi_theta` to `[-20, 20]` for numerical
    stability, and zero-variance reward groups, empty masks, and non-finite
    rewards/gradients are guarded.

### Process Footprint vs. MLX Peak Memory on Apple Silicon

On macOS unified memory, `mx.get_peak_memory()` reports peak **active** MLX
array allocations (displayed by the CLI in binary **GiB**, `2^30` bytes),
whereas OS-level process metrics (`RSS`, `phys_footprint`), MLX's reusable
buffer cache, and Metal wired pages measure overlapping but distinct aspects of
memory usage. When training on variable-length sequences, distinct tensor
shapes can remain resident in MLX's reusable buffer cache even when active
allocations stay modest.

To keep allocator retention bounded on 16 GiB Apple Silicon:
- Call `apply_memory_guard(cache_limit_gb=1.0, wired_limit_mb=0)` (enabled by
  default on the CLI via `--cache-limit-gb 1.0`, measured in decimal **GB**,
  `1e9` bytes; pass `--no-memory-guard` or a larger `--cache-limit-gb` on
  higher-memory machines).
- Capping `--cache-limit-gb` bounds only MLX's reusable buffer cache (not
  active tensor allocations or total OS process footprint). Setting
  `wired_limit_mb=0` disables explicit Metal wiring on Metal GPU and preserves
  that limit across `mlx_lm.generate.wired_limit` and `BatchGenerator` while
  the guard is active (cache-only calls with `wired_limit_mb=None` leave any
  existing wired-limit preservation flag unchanged, and the CLI restores
  previous limits on exit via `restore_memory_guard(state)`).
- Pair the guard with `--checkpoint-dir` and `--max-hours` on long DPO/SimPO
  runs so progress checkpoints cleanly across sessions.

## Historical v0.1 Baseline Smoke Benchmark (Apple M4 16 GiB)

The table below records historical baseline smoke measurements **first
documented in `d007654`** (upstream base `ab9fe474e9e2`) **prior to v0.2
additions** (chunked Gated DeltaNet, response-span projection, RPO, ref
caching, and immutable-generation checkpoints). Paired v0.2 speedup or memory
comparisons are not asserted here.

Hardware & configuration:
- **Device:** Apple M4 (`applegpu_g16g`), 16.0 GiB unified memory (11.84 GiB recommended Metal working set)
- **Model:** `Llama-3.2-1B-Instruct`, 4-bit affine in-memory QLoRA (`group_size=64`, 4.501 bpw)
- **LoRA:** `rank=16`, `scale=2.0`, `dropout=0.0`, all 16 layers (`11,272,192` trainable parameters), `grad_checkpoint` enabled

| Benchmark | Config | Initial → Final Metric | Peak MLX Mem | Throughput | Wall Time |
| --- | --- | --- | ---: | ---: | ---: |
| **Offline DPO** | 12 steps, `beta=0.1`, `B=1`, `split_backward=True`, `seq<=256` | Loss `0.6931 → 0.000038`, Margin `+0.0000 → +10.1662`, Acc `0.00 → 1.00` | **1.085 GiB** | **215.6 tok/s** | `6.81s` (+ `1.37s` ref precompute) |
| **Offline SimPO** | 10 steps, `beta=2.0`, `gamma=1.0`, `B=1`, `split_backward=True`, `seq<=256` | Loss `13.1797 → 0.000138`, Margin `-12.1797 → +9.8848`, Acc `0.00 → 1.00` | **1.085 GiB** | **215.3 tok/s** | `5.68s` (0 ref precompute) |
| **Online GRPO** | 8 prompts, `G=4`, `kl_beta=0.04`, `temp=1.0`, `exact_json` | Mean reward `0.820`, EOS rate `1.00` (32/32), `k3` KL `0.00000 → 0.00544` (`>= 0`), 7/8 nonzero grad steps | **1.076 GiB** | **272–285 tok/s** steady-state decode | `12.72s` (224 gen tok) |
| **Adapter Reload** | `mlx_lm.load(base, adapter_path=grpo_adapter)` | Loaded cleanly, `max_abs(lora_b) = 0.000311`, valid JSON `{"answer": 378}` | — | — | `1.68s` |

These baseline numbers cover short (`seq <= 256`) 1B smoke runs only; larger
models, longer sequences, and v0.2 workloads should be profiled directly on
target hardware.
