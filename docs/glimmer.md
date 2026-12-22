# Muse Glimmer 1.5 INT4 in Sushi

This opt-in Sushi 1.11.1 build serves Glimmer in one native process on Apple silicon.
The command `sushi-glimmer --port 12347` runs the fork's Zig CLI and loads its
C++ extension in process. The extension calls MLX C++ and Metal. There is no
Python interpreter, ExecuTorch worker, model conversion, GGUF or network hop
in the serving path.

## Build and run

Use the repository's pinned Zig and normal MLX build on macOS 26.2 or later.
The following alternative stages Sushi 1.11.1's existing libraries on a Mac
with Xcode Command Line Tools. Use this sequence on a clean checkout only when
Homebrew's `sushi --version` prints 1.11.1. Later releases ship different
libraries, so build MLX with `scripts/build-mlx.sh` instead. Skip staging if
Sushi is already built.

```sh
./scripts/fetch-zig.sh
git submodule update --init --depth 1 lib/mlx-src
mkdir -p lib/mlx/include
cp -R "$(brew --prefix sushi)/libexec/lib" lib/mlx/lib
printf 'mlx=64ea011cb65f14d9ce2737e60db9a4ae91ed7441 mlxc=56b2d39fc831f2c0eb5bb94d82ef7191f7b31fa6\n' >lib/mlx/.version
```

The model downloader checks all four target shards and the assistant.
Building needs Python 3.11+ and a local copy of the pinned Metal INT4 text
export. The export supplies generated kernel code only. The downloaded
safetensors supply all runtime weights.

```sh
uv run --no-project --python 3.12 --with huggingface_hub scripts/pull-glimmer.py
uv tool install --python 3.12 muse-inference==0.1.0rc7
muse-inference pull glimmer_1_5
scripts/build-glimmer-native.sh
scripts/install-glimmer.sh
sushi-glimmer --check-tokenizer
sushi-glimmer --port 12347
```

The installer writes one launcher, `$HOME/.local/bin/sushi-glimmer`, which runs
the build in this checkout. A rebuild takes effect without installing again.
Rerun the installer if the checkout moves. The Homebrew binary is independent.
The launcher accepts `GLIMMER_MODEL` for a custom absolute path. Alternatively
use the checkout directly.

```sh
model="$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4"
zig-out/bin/sushi glimmer --model "$model" --port 12347
# The normal serve entry point also recognizes this model directory.
zig-out/bin/sushi serve --model "$model" --port 12347
```

Run only one server on a given port. Use the OpenAI chat completions endpoint.

```sh
curl -fsS http://127.0.0.1:12347/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"Explain Rust lifetimes in one sentence."}],"reasoning_effort":"low","temperature":0,"max_tokens":512}'
```

### Pinned inputs

- [Target INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) and
  [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928) are separate directories.
  Override the sibling directory with `--assistant DIR`.
- [Metal INT4 text export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text)
  has SHA-256 `43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c`.
  A newer default pull can require fetching this revision explicitly.
- [Kernel preparation](../scripts/prepare-glimmer-helion.py) verifies the export, template,
  JSON header and selected [ExecuTorch source](https://github.com/pytorch/executorch/tree/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574).
  It extracts generated Metal programs and launch metadata from MLXGraph
  FlatBuffers and stages cache kernels, sampling and media helpers.
  Use `scripts/build-glimmer-native.sh --prepare --model DIR --pte FILE`
  for custom paths or to refresh the generated files. Add `--executorch DIR`
  and `--vendor-dir DIR` for offline source preparation. The latter contains
  `json.hpp` and `LICENSE.MIT` from nlohmann/json v3.12.0.
- [SDK preparation](../scripts/prepare-glimmer-mlx.py) stages verified MLX 0.33.0 C++ headers,
  dylibs and the Metal library. The archives are transport for native files.
  Run it with `--wheel-dir DIR` before building offline. Distinct Mach-O install
  names isolate this SDK from the general Sushi MLX backend's older C ABI.
- Generated build inputs live under ignored `lib/glimmer`. See [NOTICE](../NOTICE).
  No weights, SDK libraries or generated third-party kernels are checked in.

## What runs where

| Stage | Muse 0.1.0rc7 for Metal | This fork |
|---|---|---|
| HTTP | Python service, template renderer and response parser | Zig TCP/HTTP and tokenizer callbacks, C++ validation, prompt rendering and streaming |
| Work submission | Multiplexed native worker launched by Muse | Bounded in-process queue and a single Metal scheduling thread |
| Target | ExecuTorch executes the exported MLX graph in the PTE | C++ constructs MLX operations directly from the packed INT4 tensors |
| Linear and attention programs | Exported Helion Metal programs and built-in cache chains | The pinned programs, launched directly via MLX, with device and shape checks |
| Speculation | DFlash2 graph, selected candidate paths and target verification | Five assistant layers in C++, shared embeddings and output head, native path selection and verification |
| Cache | Off-graph, per-sequence staged cache and rewind | Per-owner functional tensor updates, committed positions and copy-on-write snapshots |
| Media | The tested Metal text PTE has no vision graph | Optional lazy vision tower, image and MP4 decoding from inline data |

The [standalone dispatcher](../src/arch/standalone.zig) selects this server
from the [registry](../src/arch/registry.zig) before ordinary Sushi engine
dispatch. This is a dedicated MLX backend in the CLI. It does not implement
the Cooler or guest-library interfaces.

The [Zig bridge](../src/glimmer/bridge.zig) accepts loopback clients, reads requests
and drains JSON or SSE. It loads the extension next to the executable through
three C entry points. [The server](../src/glimmer/native/server.cpp) keeps tokenization,
request validation and network I/O outside the Metal lane. A disconnected client
is dropped at a scheduling boundary. Network writes cannot block all model work.
[Prompt rendering](../src/glimmer/native/prompt.cpp) and [stream handling](../src/glimmer/native/stream.cpp)
implement recipient headers, reasoning, visible text, ATEM function calls,
incremental UTF-8, content stops and usage. The launcher never invokes the earlier
Python implementation in `src/glimmer/full`. Its `worker` uses the `.venv-glimmer`
environment [described below](#validation-and-measurements), or the interpreter
named by `SUSHI_MLX_PYTHON`.

### One scheduler iteration

1. Reserve one anchor token per live decode. [The planner](../src/glimmer/native/schedule.h)
   splits prompts into chunks of at most `512 - concurrency` rows, takes turns
   among owners and spends any remaining budget in another pass. With four
   slots, a 512-token solo prompt fits as 508 + 4 in one physical forward.
   A 513-token prompt takes two forwards of 508 and 5. Four 168-token prompts
   arriving together fit three on the first pass. The last can join live decode.
   This follows the [worker bootstrap](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.cpp)
   and [decode-first scheduler](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/extension/llm/batching/decode_first_scheduler.h).
2. [The target](../src/glimmer/native/engine.cpp) concatenates rows from different requests.
   Embeddings, normalization, Q/K/V/gate projections, output projections,
   gate/up projections and the feed-forward down projection run across the pack.
   Attention reads only that owner's visible keys. Matching shapes can share one
   SDPA invocation with a separate batch dimension per owner. Other shapes use
   per-owner attention. Grouping requests never makes one prompt visible to another.
   MLX 0.33 can change the reduction order of its [split attention kernel](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/scaled_dot_product_attention.cpp#L1038-L1092)
   when the batch dimension changes. On M5 Max, two owners with eight queries
   can share that path for 320 keys. At 321 keys the dispatcher splits them
   to preserve the original 32-key reduction tiles. The matrix projections
   remain shared in both cases.
3. During prefill only finished prompts need next-token scores. A mixed step
   processes each current decode anchor alongside the incoming prompt chunks.
   New tails and current decodes can then share a speculative round.
   Keep newly committed features together through an ordinary anchor.
   Draining them early can change the BF16 result of the assistant's first
   projection. Drain overflow in 512-row pieces and group the remaining
   owners in order up to 512 context rows and 32 owners per draft call.
   These limits come from the draft_forward input shapes of the pinned export.
4. [DFlash2](../src/glimmer/native/draft.cpp) consumes committed features from target
   layers 1, 13, 25, 37 and 49. It runs five bidirectional sliding layers on a
   16-position block per owner, starting with the current anchor. Two-tap
   grouped convolutions never cross block boundaries. The assistant reuses
   the raw target head, keeps 16 candidates per position and adds learned
   rank-256 pairwise transition scores. Seven proposals are requested by default.
5. For a decode-only iteration, four requests with seven proposals make one
   32-row target verification forward. Each owner accepts the consecutive
   proposals equal to its target draws. A mismatch supplies the correction.
   A full match supplies a bonus draw. The last draw remains the next anchor.
   Only the accepted prefix advances that owner's logical cache position.
   A short request can finish or be cancelled while other owners continue.
   See Meta's [MLX executor](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/mlx_executor.cpp)
   and [batching guide](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/BATCHING_SERVING.md).
6. Greedy and filtered requests use the reference's scalar sampling logic.
   Unfiltered sampling uses coupled Gumbel draws keyed by seed, position and
   token ID. A different group of concurrent requests can select different
   numerical kernels. Equal seeds alone cannot guarantee identical continuations
   across every batch shape.

### Kernels and cache

The target has 52 layers, hidden width 6,656, 32 query heads, two KV heads
and head width 128. Thirty-nine local layers use interleaved rotary positions
with a 2,048-token window. Every fourth layer uses full attention without RoPE.
Each local KV ring has 2,559 slots plus 16 when DFlash is enabled. Full-attention
KV starts at 512 rows and doubles toward the context, as Muse's cache does.
A snapshot shares arrays until an update. Compression is
limited to full attention. Quantized KV storage and INT4 model weights are
independent options.

[The dispatcher](../src/glimmer/native/kernels.cpp) handles three kinds of work.

- **Linears.** Group-256 fractional weights implement `(code + offset) × scale`.
  Load time packs Q/K/V and the gate together, reorders Q/K channels and packs
  gate/up together. Target activations are quantized per row to eight-bit
  codes. The NAX branch has 41 exact matrix shapes, including 2–8 rows, 16 rows
  and the single-row vocabulary head. Other sizes use the reference QMV or
  prefill matrix program. A 32-row verification is a real fused batch and falls
  outside the NAX specializations. On GPUs without NAX there are 49 alternate
  shape specializations and an affine MLX fallback with FP16 overflow checks.
- **Attention.** The registry binds the programs listed for the current
  GPU. On M5 Max there are 15 BF16 and 10 Q4 GS32 chains. The M4 family has a
  different registry of 4 BF16 and 11 Q4 GS32 chains. The compressed programs
  depend on the [capture chip's register layout](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4.py).
  Query width, window, storage, start position and physical capacity must all
  match. A short eight-row BF16 verification generally uses MLX SDPA.
  A qualifying compressed chain reads packed K/V directly. Otherwise Sushi
  decodes the needed rows and tries BF16 or SDPA. Q4_1 uses its own codec.
- **Sushi fusions.** Additional Metal code performs packed embedding lookup,
  query/key RMS normalization with optional RoPE and head layout, SwiGLU,
  residual RMS normalization, draft convolutions and Q4_1 cache I/O. Rounding
  boundaries matter. For instance the draft convolution preserves two separately
  rounded products before addition.

The assistant groups only identical history lengths for attention. A shorter
history otherwise needs a padding mask, which can change the selected SDPA
implementation and the draft trajectory. The assistant still shares its
projections, vocabulary ranking and pair scores across requests.

The optional [vision encoder](../src/glimmer/native/vision.cpp) loads the fourth shard
on first use. [Apple image and video decoding](../src/glimmer/native/media.mm)
produces patches, the 50-layer tower processes them, and the adapter maps
the resulting features to target embedding width. They replace media
placeholders during prefill. Media requests bypass prompt and session snapshots.

## Service controls

- `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` and `GET /metrics`.
  Use `session_id` for a named conversation. Reset it with
  `POST /v1/sessions/ID/reset` or remove it with `DELETE /v1/sessions/ID`.
  These two routes refuse a request whose `Origin` is not this server.
  A session name is free again as soon as its request ends, however it ends.
- Defaults are four active requests, a 1 ms idle admission delay, context 131,072,
  a default 16,384-token reply cap and eight prompt entries. Set
  `--prefix-cache-entries 0` for uncached trials. Named sessions have a
  separate entry limit under the shared `--cache-mib` memory budget.
- `--no-dflash` selects the target alone. `--dflash-n-draft 0` requests the
  maximum 15 proposals. Smaller choices keep the trained block size at 16.
- `--kv-storage bf16` is the default uncompressed cache. `fp32` is accepted as
  the Muse flag for no compression. Alternatives are `q4_gs32_zpf16` and `q4_1`.
- `--no-helion` disables both specialized paths. Use `--no-helion-attention`
  or `--no-device-optimized-linears` separately for diagnostics.
- The metrics distinguish `target_calls`, `fused_calls`, `mixed_calls`,
  `fused_draft_calls`, `fused_sdpa`, `helion_linear`, `fallback_linear`,
  `helion_attention` and `q4_attention`. They describe dispatches, not GPU time.
- Scope is local inference. No CUDA, remote media fetching, public network
  listener, authentication, Muse model catalog, or structured-output grammar
  service is provided. The endpoint accepts inline base64 images and MP4 subject
  to resource limits. Error text and stop accounting can differ from Muse's
  asynchronous frontend.

## Validation and measurements

Run the native numerical tests on a quiet Mac. They link against the built
extension. The comparison mode also needs the stock worker, the pinned PTE
and a Python environment for independent oracles. `MUSE_PYTHON` defaults to the
interpreter of the uv-installed tool. `GLIMMER_PTE` selects a nonstandard file.
The dense oracle uses MLX 0.33.0, NumPy and tokenizers. Python is only a build,
test and benchmark dependency.

```sh
uv venv --python 3.12 .venv-glimmer
uv pip install --python .venv-glimmer/bin/python mlx==0.33.0 numpy "tokenizers<1" pillow
export PYTHON="$PWD/.venv-glimmer/bin/python"
scripts/test-glimmer-native.sh /tmp/glimmer-verify all
```

The tests check the exported weight layouts, per-shape numerical tolerances,
fused rounding, cache isolation, snapshot reuse and rejection, prompt fixtures,
and token-for-token answers from the reference worker. The full mode checks
four decoding configurations and 36 prompts each. Live tests need a fresh
server. Stop an existing instance before switching configurations.

```sh
# With sushi-glimmer --port 12347 --prefix-cache-entries 0
python3 tests/glimmer_http.py 12347
# With sushi-glimmer --port 12347 and a fresh cache
"$PYTHON" tests/glimmer_full.py 12347 /path/to/green.mp4
# With the two benchmark ports free
scripts/gpu-lock.sh run glimmer-bench --max-min 45 -- \
  scripts/bench-glimmer-pair.sh /tmp/glimmer-pair --tokens 256 --warmup 80 \
  --concurrency 1 2 4 --temperature 0 1 --repeats 6
python3 tests/glimmer_report.py /tmp/glimmer-pair
```

An additional [source and live worker comparison](../tests/glimmer_reference/run.sh)
targets the M5 Max. It runs the official ExecuTorch MLX interpreter in a
separate test program. It checks the PTE and the archives for the pinned
ExecuTorch and FlatBuffers 25.12.19 revisions. The interpreter takes one
MLX 0.33 API adjustment, an empty optional parameter to quantized_matmul.
It uses the same MLX SDK as the fork. The packaged worker is unmodified.

Use an absolute `PYTHON` path to Python 3.12 with NumPy. The optional test
also needs CMake and Ninja, or an absolute `FLATC` path to flatc 25.12.19.
Set `ET_ARCHIVE` and `FLAT_ARCHIVE` to absolute local tarball paths to work
offline. The destination must be new and have several GiB available.

```sh
scripts/gpu-lock.sh run glimmer-oracle --max-min 30 -- \
  tests/glimmer_reference/run.sh /tmp/glimmer-reference
```

- Compare every FP32 bit of four owners' last-row target scores and all five
  feature taps at each step. Check 19 packed shapes for each of BF16 and
  Q4 GS32 including heterogeneous prompts, active decode anchors and ring wrap.
- For five fixed admission sequences, compare every draft token, target
  correction and emitted token in the first 256 generated positions using
  the released embedding, assistant and target graphs.
- Separately send the Rust prompts to the installed worker. Infer admission
  steps from the observed token bursts and give Sushi only the prompts and
  arrival order. The test fails if any regenerated token differs. Burst
  grouping uses a 12 ms threshold calibrated for this machine, so check
  the original event times if the control is run under load.

The benchmark warms each concurrency, alternates server order and sends one
burst at a time. It verifies completion length, uncached inputs, timing and
matching request digests. The report pools generated tokens over the sum of
burst wall times, including prefill and HTTP. It also reports time to first
nonempty content or reasoning, hash agreement and memory counters. Large
file-backed PTE mappings and the native loader's private allocations are
accounted differently on macOS. Process footprint alone is unsuitable for
comparing total model memory.

For controls, set `SUSHI_CONTROL_FLAGS='--concurrency 1'` before the GPU
lock command to compare four callers with a serialized copy of the same
build. Use `SUSHI_CONTROL_FLAGS='--no-helion'` to disable device-specific linear and cache dispatch.
For a comparison with compression on both servers, set both
`SUSHI_FLAGS` and `MUSE_FLAGS` to `--kv-storage q4_gs32_zpf16` instead.
Each invocation needs a new output directory. Check the emitted counters
before attributing a speed difference to a particular kernel family.

The optional `--staged` timing control tests the same request bodies with
deliberately different arrival offsets. Subsequent clients queue during
the first Muse prompt. Sushi's faster admission needs clients released at
successive draft calls to reproduce that batching pattern. The overall
interval includes the delay. Inspect the recorded start times, mixed-step
counters, and output digests for every trial. Use default simultaneous
arrivals for the main end-to-end comparison.
