# mlx-lm-ossia

A community MIT fork of [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm)
(Copyright © 2023 Apple Inc., MIT License; based on upstream `main` at
[`ab9fe474e9e2`](https://github.com/ml-explore/mlx-lm/commit/ab9fe474e9e2bb5ce876c519ff576d0d71f06bde))
adding 16 GiB Apple Silicon QLoRA post-training (**DPO**, **SimPO**, and
verifier-hooked **GRPO**) and four core runtime primitives while remaining
100% compatible with `import mlx_lm` and standard `mlx-lm` LoRA adapters.

### Additions over upstream `ml-explore/mlx-lm`

* **Cache-aware, idempotent `grad_checkpoint`** (`mlx_lm.tuner.trainer`):
  skips `mx.checkpoint` when a non-`None` KV cache is passed (including `*args`
  wrappers), ignores duplicate wrapping, and preserves eval-mode calibration
  behavior (`dynamic_quant`).
* **EOS stop-token preservation in `batch_generate`** (`mlx_lm.generate`):
  adds `include_stop_tokens: bool = False` so RL rollouts retain terminating
  EOS tokens and their pre-sampler log-probabilities.
* **Zero-extra-memory `disable_adapters` context manager**
  (`mlx_lm.tuner.utils`, `mlx_lm.tuner.lora`, `mlx_lm.models.afm7.layers`):
  atomically disables LoRA layers for base-model reference passes with a
  `scale == 0` short-circuit that skips LoRA matmuls and dropout (avoiding
  fp16 `0 * inf = NaN` and RNG state drift).
* **Chunked Gated DeltaNet training path** (`mlx_lm.layers.recurrent`):
  replaces the token-by-token backward loop on the `use_kernel=False` training
  branch (unmasked scalar-gated inputs with `T > 1`) with a differentiable
  `chunk_size=64` recurrence using float32 local-segment decays and forward
  substitution for `(I + A)^{-1}`, reducing sequential state boundaries from
  `T` to `ceil(T / 64)` on Gated DeltaNet models (`qwen3_5`, `qwen3_next`)
  while leaving inference kernels untouched. This self-contained layer addition
  is also a clean candidate for upstream contribution by the maintainer.
* **`mlx_lm.ossia` post-training package** (`mlx_lm.ossia`, CLI `mlx_lm.ossia`
  / `mlx_lm ossia`): QLoRA offline DPO / DPO+NLL (RPO) with likelihood
  displacement deltas (`chosen_delta`, `rejected_delta`), v2 content-hashed
  reference log-prob caching, exact chain-rule split backward, allowlisted
  response-span vocab projection (with full-forward fallback), reference-free
  SimPO, online verifier-hooked GRPO with Schulman `k3` KL regularization,
  immutable-generation resumable checkpoints and `--max-hours` soft deadlines
  (for DPO and SimPO), and an Apple Silicon unified-memory allocator guard
  (`--cache-limit-gb`). Saved adapters use standard `adapters.safetensors` +
  `adapter_config.json` and load directly with `mlx_lm.load`,
  `mlx_lm.generate`, and `mlx_lm.fuse`.

See **[docs/OSSIA.md](docs/OSSIA.md)** for installation, CLI and Python API
usage, custom verifier hooks, memory architecture, and historical Apple M4
16 GiB baseline smoke results.

---

## MLX LM 

MLX LM is a Python package for generating text and fine-tuning large language
models on Apple silicon with MLX.

Some key features include:

* Integration with the Hugging Face Hub to easily use thousands of LLMs with a
  single command. 
* Support for quantizing and uploading models to the Hugging Face Hub.
* [Low-rank and full model
  fine-tuning](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
  with support for quantized models.
* Distributed inference and fine-tuning with `mx.distributed`

The easiest way to get started is to install the `mlx-lm` package:

**With `pip`**:

```sh
pip install mlx-lm
```

**With `conda`**:

```sh
conda install -c conda-forge mlx-lm
```

### Quick Start

To generate text with an LLM use:

```bash
mlx_lm.generate --prompt "How tall is Mt Everest?"
```

To chat with an LLM use:

```bash
mlx_lm.chat
```

This will give you a chat REPL that you can use to interact with the LLM. The
chat context is preserved during the lifetime of the REPL.

Commands in `mlx-lm` typically take command line options which let you specify
the model, sampling parameters, and more. Use `-h` to see a list of available
options for a command, e.g.:

```bash
mlx_lm.generate -h
```

The default model for generation and chat is
`mlx-community/Llama-3.2-3B-Instruct-4bit`.  You can specify any MLX-compatible
model with the `--model` flag. Thousands are available in the
[MLX Community](https://huggingface.co/mlx-community) Hugging Face
organization.

### Python API

You can use `mlx-lm` as a module:

```python
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Mistral-7B-Instruct-v0.3-4bit")

prompt = "Write a story about Einstein"

messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True,
)

text = generate(model, tokenizer, prompt=prompt, verbose=True)
```

To see a description of all the arguments you can do:

```
>>> help(generate)
```

Check out the [generation
example](https://github.com/ml-explore/mlx-lm/tree/main/examples/generate_response.py)
to see how to use the API in more detail. Check out the [batch generation
example](https://github.com/ml-explore/mlx-lm/tree/main/examples/batch_generate_response.py)
to see how to efficiently generate continuations for a batch of prompts.

The `mlx-lm` package also comes with functionality to quantize and optionally
upload models to the Hugging Face Hub.

You can convert models using the Python API:

```python
from mlx_lm import convert

repo = "mistralai/Mistral-7B-Instruct-v0.3"
upload_repo = "mlx-community/My-Mistral-7B-Instruct-v0.3-4bit"

convert(repo, quantize=True, upload_repo=upload_repo)
```

This will generate a 4-bit quantized Mistral 7B and upload it to the repo
`mlx-community/My-Mistral-7B-Instruct-v0.3-4bit`. It will also save the
converted model in the path `mlx_model` by default.

To see a description of all the arguments you can do:

```
>>> help(convert)
```

#### Streaming

For streaming generation, use the `stream_generate` function. This yields
a generation response object.

For example,

```python
from mlx_lm import load, stream_generate

repo = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
model, tokenizer = load(repo)

prompt = "Write a story about Einstein"

messages = [{"role": "user", "content": prompt}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True,
)

for response in stream_generate(model, tokenizer, prompt, max_tokens=512):
    print(response.text, end="", flush=True)
print()
```

#### Sampling

The `generate` and `stream_generate` functions accept `sampler` and
`logits_processors` keyword arguments. A sampler is any callable which accepts
a possibly batched logits array and returns an array of sampled tokens.  The
`logits_processors` must be a list of callables which take the token history
and current logits as input and return the processed logits. The logits
processors are applied in order.

Some standard sampling functions and logits processors are provided in
`mlx_lm.sample_utils`.

### Command Line

You can also use `mlx-lm` from the command line with:

```
mlx_lm.generate --model mistralai/Mistral-7B-Instruct-v0.3 --prompt "hello"
```

This will download a Mistral 7B model from the Hugging Face Hub and generate
text using the given prompt.

For a full list of options run:

```
mlx_lm.generate --help
```

To quantize a model from the command line run:

```
mlx_lm.convert --model mistralai/Mistral-7B-Instruct-v0.3 -q
```

For more options run:

```
mlx_lm.convert --help
```

You can upload new models to Hugging Face by specifying `--upload-repo` to
`convert`. For example, to upload a quantized Mistral-7B model to the
[MLX Hugging Face community](https://huggingface.co/mlx-community) you can do:

```
mlx_lm.convert \
    --model mistralai/Mistral-7B-Instruct-v0.3 \
    -q \
    --upload-repo mlx-community/my-4bit-mistral
```

Models can also be converted and quantized directly in the
[mlx-my-repo](https://huggingface.co/spaces/mlx-community/mlx-my-repo) Hugging
Face Space.

### Long Prompts and Generations 

`mlx-lm` has some tools to scale efficiently to long prompts and generations:

- A rotating fixed-size key-value cache.
- Prompt caching
- A configurable prefill step size

To use the rotating key-value cache pass the argument `--max-kv-size n` where
`n` can be any integer. Smaller values like `512` will use very little RAM but
result in worse quality. Larger values like `4096` or higher will use more RAM
but have better quality.

Long prompts are read in steps, and the step size sets how many prompt tokens
are processed at once. Smaller steps use less peak memory while the prompt is
read, at some cost to prompt processing speed. To change it pass
`--prefill-step-size n`. The default is `2048`, and `mlx_lm.generate`,
`mlx_lm.chat`, `mlx_lm.server` and `mlx_lm.benchmark` all accept it.

Caching prompts can substantially speedup reusing the same long context with
different queries. To cache a prompt use `mlx_lm.cache_prompt`. For example:

```bash
cat prompt.txt | mlx_lm.cache_prompt \
  --model mistralai/Mistral-7B-Instruct-v0.3 \
  --prompt - \
  --prompt-cache-file mistral_prompt.safetensors
``` 

Then use the cached prompt with `mlx_lm.generate`:

```
mlx_lm.generate \
    --prompt-cache-file mistral_prompt.safetensors \
    --prompt "\nSummarize the above text."
```

The cached prompt is treated as a prefix to the supplied prompt. Also notice
when using a cached prompt, the model to use is read from the cache and need
not be supplied explicitly.

Prompt caching can also be used in the Python API in order to avoid
recomputing the prompt. This is useful in multi-turn dialogues or across
requests that use the same context. See the
[example](https://github.com/ml-explore/mlx-lm/blob/main/examples/chat.py)
for more usage details.

### Supported Models

`mlx-lm` supports thousands of LLMs available on the Hugging Face Hub. If the
model you want to run is not supported, file an
[issue](https://github.com/ml-explore/mlx-lm/issues/new) or better yet, submit
a pull request. Many supported models are available in various quantization
formats in the [MLX Community](https://huggingface.co/mlx-community) Hugging
Face organization.

For some models the tokenizer may require you to enable the `trust_remote_code`
option. You can do this by passing `--trust-remote-code` in the command line.
If you don't specify the flag explicitly, you will be prompted to trust remote
code in the terminal when running the model. 

Tokenizer options can also be set in the Python API. For example:

```python
model, tokenizer = load(
    "qwen/Qwen-7B",
    tokenizer_config={"eos_token": "<|endoftext|>", "trust_remote_code": True},
)
```

### Large Models

> [!NOTE]
    This requires macOS 15.0 or higher to work.

Models which are large relative to the total RAM available on the machine can
be slow. `mlx-lm` will attempt to make them faster by wiring the memory
occupied by the model and cache. This requires macOS 15 or higher to
work.

If you see the following warning message:

> [WARNING] Generating with a model that requires ...

then the model will likely be slow on the given machine. If the model fits in
RAM then it can often be sped up by increasing the system wired memory limit.
To increase the limit, set the following `sysctl`:

```bash
sudo sysctl iogpu.wired_limit_mb=N
```

The value `N` should be larger than the size of the model in megabytes but
smaller than the memory size of the machine.
