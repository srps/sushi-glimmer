# Muse Glimmer 1.5 INT4 text on Apple silicon

This fork adds a single-request MLX backend to the Sushi CLI. It shares Sushi's
Zig HTTP parser, origin checks, connection writer and byte-level tokenizer.
The native decoder calls MLX C++ directly. It does not run a Python server,
call Meta's ExecuTorch service, or require a GGUF or private Sushi pack.

## Build and run

Use Sushi's normal pinned MLX build, or stage matching libraries from the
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

## Design and limits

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

## Verification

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
with `sushi-glimmer --port 12347`. This leaves the Homebrew command intact.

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
