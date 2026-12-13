# `mlx_lm.ossia` — QLoRA DPO, SimPO, and Verifier-Hooked GRPO on Apple Silicon

`mlx-lm-ossia` is a drop-in MIT fork of
[`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) (base commit
`ab9fe474e9e2bb5ce876c519ff576d0d71f06bde`). Existing `mlx_lm` APIs, CLI
commands, and adapter formats remain unchanged.

The `mlx_lm.ossia` package provides QLoRA post-training built directly on MLX
and the fork's core primitives (`grad_checkpoint`, `disable_adapters`, and
`batch_generate(..., include_stop_tokens=True)`), designed to run comfortably
within 16GB Apple Silicon unified memory.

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

Run offline DPO (or DPO+NLL / RPO with `--rpo-alpha > 0`, hash-verified
reference caching, and resumable checkpoints):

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

To resume an interrupted run from its last checkpoint:

```bash
mlx_lm.ossia dpo \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --data prefs.jsonl \
  --output ./adapters/dpo \
  --ref-cache ./runs/dpo_ref_cache.json \
  --checkpoint-dir ./runs/dpo_ckpt \
  --resume-from ./runs/dpo_ckpt
```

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
a scalar reward.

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
post-training formulations tailored for 16GB unified memory:

1. **Fused float32 per-token log-probabilities (`-mx.fast.cross_entropy`)**:
   computes exact float32 `log P(target | prefix)` without materializing a full
   `[B, L, V]` float32 `log_softmax` tensor.
2. **Response-span-only vocabulary projection (`response_span`)**:
   `split_backbone_and_head(model)` separates the transformer backbone from the
   output projection (`lm_head` or tied `embed_tokens.as_linear` /
   `embedding.as_linear`) so only completion hidden states
   `hidden[:, start:end, :]` are projected into the vocabulary dimension. On
   large-vocabulary models with long prompts, this substantially reduces logits
   memory and matmul time while cleanly falling back to full `model(inputs)` on
   architectures with custom logit post-processing (such as soft-capping,
   scaling, or sharded vocabulary heads).
3. **Chunked Gated DeltaNet training path (`mlx_lm.layers.recurrent`)**:
   replaces the sequential token-by-token backward loop when `use_kernel=False`
   (e.g., `qwen3_5` and `qwen3_next` during training) with a differentiable
   `chunk_size=64` recurrence using float32 forward substitution for
   `(I + A)^{-1}`. Forward substitution avoids the floating-point cancellation
   issues of Neumann power-series approximations on repeated keys when decay
   and `beta` approach 1, while cutting backward state retention from `O(T)` to
   `O(T / chunk_size)`. This change is self-contained inside
   `mlx_lm/layers/recurrent.py` and is a clean candidate for upstream
   contribution by the maintainer.
4. **Offline reference log-probability precomputation & hash-verified caching (DPO)**:
   computes scalar `(ref_chosen_logp, ref_rejected_logp)` once before training
   in no-grad mode. Passing `--ref-cache` / `ref_cache_path` persists results
   tagged with a SHA-256 fingerprint covering the tokenized pairs, normalization
   mode, and active reference adapter weights so cached references are reused
   safely across runs and invalidated automatically if inputs or adapters
   change.
5. **DPO+NLL (RPO) & likelihood-displacement telemetry**:
   DPO logs `chosen_delta` (`log pi - log pi_ref` on chosen responses) and
   `rejected_delta` at every step to detect likelihood displacement (where both
   chosen and rejected log-probabilities drop together). Setting
   `--rpo-alpha > 0` adds `rpo_alpha * nll_chosen` (per-token mean NLL on chosen
   response tokens) to anchor chosen likelihood, with exact gradient parity in
   both joint and chain-rule split backward modes.
6. **Exact chain-rule split backward (`split_backward=True`)**:
   computes the detached scalar DPO/RPO/SimPO margin first, then runs separate
   chosen and rejected backward passes. Gradients match joint backward (verified
   in unit tests across batch sizes, label smoothing, length normalization, and
   `rpo_alpha`) while halving peak logits memory.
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
9. **Resumable checkpoints & `--max-hours` graceful exit**:
   `mlx_lm.ossia.checkpoint` atomically saves adapter weights, optimizer state,
   and deterministic `(step, epoch, sample_index, seed)` progress so long runs
   can checkpoint periodically (`--save-every-steps`), exit cleanly at a wall-clock
   budget (`--max-hours`), and resume with identical step trajectories.
10. **EOS stop-token preservation & Schulman `k3` KL (GRPO)**:
    drives `batch_generate(..., include_stop_tokens=True)` so EOS tokens and
    their behavior log-probabilities are preserved even on single-token
    terminations, pre-fills shared prompt prefixes once per group, computes
    `k3 = max(expm1(d) - d, 0)` with `d = log pi_ref - log pi_theta`, and guards
    zero-variance reward groups, empty masks, and non-finite rewards/gradients.

### Process Footprint vs. MLX Peak Memory on 16GB Apple Silicon

On macOS unified memory, `mx.get_peak_memory()` reports peak **active** MLX
tensor allocations, whereas the operating system process footprint (RSS /
`phys_footprint`) also includes MLX's reusable **allocator buffer cache** and
any Metal wired memory. When training on variable-length sequences, each new
sequence shape can leave behind distinct cached buffers, causing OS process
footprint to grow to 2x or more of `mx.get_peak_memory()` and triggering memory
pressure or process termination on 16GB machines even when `mx.get_peak_memory()`
looks well within budget.

To keep process footprint predictable on 16GB Apple Silicon:
- Call `apply_memory_guard(cache_limit_gb=1.0, wired_limit_mb=0)` (enabled by
  default on the CLI via `--cache-limit-gb 1.0`; pass `--no-memory-guard` or a
  larger `--cache-limit-gb` on higher-memory machines).
- Capping the allocator cache bounds retained variable-length buffers, while
  setting `wired_limit_mb=0` prevents unintended Metal memory wiring from
  starving macOS during multi-hour runs.
- Pair this with `--checkpoint-dir` and `--max-hours` for long training runs so
  progress is saved atomically and can resume cleanly across sessions.

## Measured Apple M4 16GB Smoke Benchmark

Hardware & configuration:
- **Device:** Apple M4 (`applegpu_g16g`), 16.0 GiB unified memory (11.84 GiB recommended Metal working set)
- **Model:** `Llama-3.2-1B-Instruct`, 4-bit affine in-memory QLoRA (`group_size=64`, 4.501 bpw)
- **LoRA:** `rank=16`, `scale=2.0`, `dropout=0.0`, all 16 layers (`11,272,192` trainable parameters), `grad_checkpoint` enabled

| Benchmark | Config | Initial → Final Metric | Peak MLX Mem | Throughput | Wall Time |
| --- | --- | --- | ---: | ---: | ---: |
| **Offline DPO** | 12 steps, `beta=0.1`, `B=1`, `split_backward=True`, `seq<=256` | Loss `0.6931 → 0.000038`, Margin `+0.0000 → +10.1662`, Acc `0.00 → 1.00` | **1.085 GB** | **215.6 tok/s** | `6.81s` (+ `1.37s` ref precompute) |
| **Offline SimPO** | 10 steps, `beta=2.0`, `gamma=1.0`, `B=1`, `split_backward=True`, `seq<=256` | Loss `13.1797 → 0.000138`, Margin `-12.1797 → +9.8848`, Acc `0.00 → 1.00` | **1.085 GB** | **215.3 tok/s** | `5.68s` (0 ref precompute) |
| **Online GRPO** | 8 prompts, `G=4`, `kl_beta=0.04`, `temp=1.0`, `exact_json` | Mean reward `0.820`, EOS rate `1.00` (32/32), `k3` KL `0.00000 → 0.00544` (`>= 0`), 7/8 nonzero grad steps | **1.076 GB** | **272–285 tok/s** steady-state decode | `12.72s` (224 gen tok) |
| **Adapter Reload** | `mlx_lm.load(base, adapter_path=grpo_adapter)` | Loaded cleanly, `max|lora_b| = 0.000311`, valid JSON `{"answer": 378}` | — | — | `1.68s` |

All three trainers stay near **1.08 GB** peak MLX memory on a 1B model, leaving
ample headroom on 16GB Apple Silicon for longer sequences and larger 3B–4B
QLoRA models.
