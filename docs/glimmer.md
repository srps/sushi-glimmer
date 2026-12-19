# Muse Glimmer 1.5 INT4 on Apple silicon

The installed `sushi-glimmer` command runs the full worker by default.
`sushi-glimmer --native-text` runs the smaller Zig/C++ text server.
Both use the same packed target tensors. The Homebrew Sushi executable
is independent. Building the Zig CLI alone enables just the text path.

## Full worker

The launcher uses the Python environment of `uv tool install --python 3.12 muse-inference==0.1.0rc7`
for the installed Muse ASGI frontend. Its private API is version-specific.
Set `MUSE_PYTHON` if this interpreter lives outside the usual uv tools directory.
The separate MLX worker in `src/glimmer/full` owns inference. It never calls
the ExecuTorch worker or another inference server. The frontend supplies the
OpenAI protocol, Jinja chat rendering, ATEM tool calls, reasoning and streaming
parsers. These dependencies are required when serving in full mode.

After the build and pull below, run the following.

```sh
scripts/install-glimmer.sh
sushi-glimmer --port 12347
```

Use `glimmer_1_5` on `http://127.0.0.1:12347/v1`. Chat supports streaming,
tools, named sessions, stop sequences, seed, top-k, top-p, temperature,
reasoning effort, inline base64 image and MP4 URLs. Tool calls are returned
to the client for execution. Media prompts bypass prefix caching.
The frontend accepts multiple clients. The worker interleaves 512-token
prefill chunks and decode rounds across sessions on one Metal thread.
It does not batch separate requests into one GEMM.

The target uses FP16 activations, packed affine INT4 projections, local
sliding attention and global attention. Five tapped residual streams feed
the INT4 DFlash2 assistant with grouped convolutions and a rank-256 selector
over 16 candidates. Each round evaluates the anchor and proposals together.
The target samples independently and accepts the longest matching prefix.
Only committed K/V and feature rows survive the first mismatch. This is
distribution-preserving for deterministic proposals. It differs from
Meta's sampler, so seeds do not imply matching completions across engines.

The default context ceiling is 131072 tokens. It is a configured limit,
not a tested memory guarantee. Cache entries and sessions keep GPU memory.
Use `--prefix-cache-entries 0`, `--concurrency 1` or a smaller `--context` to
reduce pressure. `--kv-storage q4_gs32_zpf16` or `q4_1` stores global KV
in MLX affine 4-bit groups of 32, unpacking for attention. These options
share one implementation and do not reproduce Meta's Helion kernels.
`--no-dflash` skips the assistant. `--dflash-n-draft` defaults to seven.
`--no-vision` rejects media. The vision path uses a 50-layer encoder,
2D RoPE, spatial merging and a two-layer adapter. MP4 sampling is capped
at 600 frames at 2 fps. Videos need duration and frame count metadata. The worker samples
across the clip, pairs frames and pools each 2×2 spatial neighborhood. Long video and maximum context
have not been validated. This targets local serving, excluding Muse's
client launchers, GPU-specific Helion flags, and CUDA or ROCm backends.

## Full-worker validation

With the default server running, use the installed MLX interpreter.
Pass an optional green MP4 as the second argument to test video.

```sh
py="$HOME/.local/share/sushi-glimmer/venv/bin/python"
"$py" tests/glimmer_full.py 12347
# Build glimmer-logits below first. Stop serving before GPU comparisons.
PYTHONPATH=src/glimmer/full "$py" tests/glimmer_speculative.py "$model" /tmp/glimmer-logits --long
```

For the comparison, run one server at a time. Use
`muse-inference serve --concurrency 1 --prefix-cache-entries 0 --port 12348`
with the Metal INT4 text export and
`sushi-glimmer --no-vision --concurrency 1 --prefix-cache-entries 0 --port 12347`.
Invoke `python3 tests/glimmer_compare.py PORT` separately for each.
The script measures warm wall-clock response times, including reasoning
and control tokens. It checks for 168 prompt tokens, zero cached tokens
and exactly the requested output length. It takes five paired measurements
at each temperature. Decode is estimated as 255 divided by the difference
between median 256-token and single-token times. End-to-end throughput
uses the full 256-token request duration.

## Native text server
This fork adds a single-request MLX backend to the Sushi CLI. It shares Sushi's
Zig HTTP parser, origin checks, connection writer and byte-level tokenizer.
The native decoder calls MLX C++ directly. It does not run a Python server,
call Meta's ExecuTorch service, or require a GGUF or private Sushi pack.

### Build and run

Use Sushi’s normal pinned MLX build, or stage matching libraries from the
Sushi 1.11.1 Homebrew installation on a Mac without a Metal compiler. The
latter requires Xcode Command Line Tools. In a fresh checkout:

```sh
./scripts/fetch-zig.sh
git submodule update --init --depth 1 lib/mlx-src
mkdir -p lib/mlx/include
cp -R "$(brew --prefix sushi)/libexec/lib" lib/mlx/lib
printf 'mlx=64ea011cb65f14d9ce2737e60db9a4ae91ed7441 mlxc=56b2d39fc831f2c0eb5bb94d82ef7191f7b31fa6\n' >lib/mlx/.version
.zig-toolchain/zig build cli-only -Dglimmer=true -Doptimize=ReleaseFast
uv run --python 3.12 --with huggingface_hub scripts/pull-glimmer.py
model="$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4"
zig-out/bin/sushi glimmer --model "$model" --check-tokenizer
zig-out/bin/sushi serve --model "$model" --port 12347
```

The CLI-only build depends on the staged libraries. Keep their version matched
to the MLX headers. The dedicated command accepts any absolute directory
containing the pinned files. Automatic dispatch from serve uses the exact
directory basename above. Other architectures use the original CLI paths.
The Glimmer server binds only to 127.0.0.1. Supported endpoints are GET
/health, GET /v1/models and POST /v1/chat/completions.

```sh
curl -s http://127.0.0.1:12347/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"What is 17 + 25?"}],"reasoning_effort":"low","temperature":0,"max_tokens":512}'
```

### Native design and limits

The [published INT4 layout](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/main/packed_quant_config.json)
stores low-nibble-first codes and FP16 scale and offset per 256 columns.
Each group becomes four MLX affine groups of 64. The codes are reinterpreted
as uint32 and the additive bias is scale times offset. This avoids a dense
weight copy and a second quantization. FP16 bias rounding, activations and
KV differ from Meta's A8/KV4 deployment. Expect numerical variation.
Q/K/V/gate and gate/up projections are joined at load. Prefill runs in
512-token chunks. Local attention uses a 2,048-entry ring during decode.
Global layers grow their caches in blocks. Only the final row runs the head.

The text endpoint accepts user, assistant, system and developer strings.
It splits self and user messages into reasoning_content and content, including
during SSE streaming. Set reasoning_effort to low, medium, high or xhigh.
Supported sampling fields are temperature, top_k, top_p and max_tokens or
max_completion_tokens. The total prompt plus output cap is 32,768 tokens.
Requests run serially with fresh caches. No images, tools, batching, disk
prefix cache, loop adapters, speculative assistant, automatic model discovery
or Sushi dashboard integration. Use the dedicated port for Glimmer alone.

### Native verification

```sh
clang++ -std=c++20 -O2 -Ilib/mlx-src tests/glimmer_model.cpp \
  -Llib/mlx/lib -Wl,-rpath,"$PWD/lib/mlx/lib" -lmlx -o /tmp/glimmer-test
/tmp/glimmer-test
python3 scripts/pull-glimmer.py --verify-only
python3 tests/glimmer_chat.py 12347
```

For an optional private installation run `scripts/install-glimmer.sh` after
the build. It copies the local CLI and runtime to
`~/.local/share/sushi-glimmer` and adds `~/.local/bin/sushi-glimmer`. Start it
with `sushi-glimmer --native-text --port 12347`. This leaves the Homebrew command intact.

To check against the released Jinja template, Hugging Face tokenizer and
a separate dense implementation, use the following from the checkout.
The reference expands one layer at a time and compares two full logit vectors
with a fresh forward pass through mlx-lm. Python is needed only for setup and
testing. The server has no Python dependency.

```sh
/tmp/glimmer-test "$model/model-00003-of-00004.safetensors"
uv run --python 3.12 --with jinja2 --with tokenizers tests/glimmer_tokenizer.py "$model" zig-out/bin/sushi
clang++ -std=c++20 -O2 -Ilib/mlx-src tests/glimmer_logits.cpp \
  -Llib/mlx/lib -Wl,-rpath,"$PWD/lib/mlx/lib" -lmlx -o /tmp/glimmer-logits
uv run --python 3.12 --with mlx-lm==0.32.2 tests/glimmer_reference.py "$model" /tmp/glimmer-logits
```

Append `--long` to the last command for a 2,160-token comparison across
the local window. The pinned tokenizer is required. Sushi prints its generic
legacy pre-tokenizer warning during load, then the Glimmer command installs
the exact isolated split and renders the no-tools chat template. The optional
date is omitted. Set it in a system message if needed.

Run `python3 tests/glimmer_speed.py` with the server on port 12347 for
a short warm speed probe. It estimates decode throughput by dividing 127 by
the difference between median 128-token and 1-token response times, with
three requests per length. Counts include the model's internal channels.
