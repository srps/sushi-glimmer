#!/bin/bash
# M5 Max reference checks. Invoke from the checkout under scripts/gpu-lock.sh.
# Requires Python >=3.12, numpy and CMake + Ninja (or FLATC 25.12.19).
set -euo pipefail
repo=$PWD
here=$(cd "$(dirname "$0")" && pwd)
out=$1
test -e "$repo/zig-out/bin/libsushi_glimmer.dylib"
if [ "$(sysctl -n machdep.cpu.brand_string)" != "Apple M5 Max" ]; then echo "Matched M5 Max reference required" >&2; exit 1; fi
m=${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}
pte=${GLIMMER_PTE:-$HOME/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-ExecuTorch/blobs/43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c}
py=$(command -v "${PYTHON:-python3}")
mpy=${MUSE_PYTHON:-$HOME/.local/share/uv/tools/muse-inference/bin/python}
pkg=$("$mpy" -c 'import pathlib,muse_inference; print(pathlib.Path(muse_inference.__file__).parent)')
"$py" -c 'import numpy,sys; assert __debug__ and sys.version_info>=(3,12)'
if [[ "$py" != /* ]]; then py="$PWD/$py"; fi
mkdir "$out"
cd "$out"
et=${ET_ARCHIVE:-$PWD/et.tgz}
fb=${FLAT_ARCHIVE:-$PWD/flat.tgz}
if [ ! -e "$et" ]; then curl -fLsS --retry 2 https://codeload.github.com/pytorch/executorch/tar.gz/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574 -o "$et"; fi
if [ ! -e "$fb" ]; then curl -fLsS --retry 2 https://codeload.github.com/google/flatbuffers/tar.gz/refs/tags/v25.12.19 -o "$fb"; fi
"$py" "$here/prepare.py" "$pte" "$et" "$fb"
if [ -z "${FLATC:-}" ]; then
    taskpolicy -a cmake -S fb -B flat-build -GNinja -DFLATBUFFERS_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
    taskpolicy -a cmake --build flat-build --target flatc -j 4
    FLATC="$PWD/flat-build/flatc"
fi
"$FLATC" --version
"$py" executorch/backends/mlx/serialization/generate.py --flatc "$FLATC"
r=executorch/backends/mlx/runtime
lib="$repo/lib/glimmer"
flags=(-std=c++20 -O1 -g0 -ffunction-sections -fdata-sections -Wno-overlength-strings -Wno-deprecated-declarations -I"$lib" -I"$lib/mlx/include")
ld=(-L"$lib/mlx/lib" -Wl,-rpath,"$lib/mlx/lib" -lmlx_glimmer -framework Metal -framework Foundation -Wl,-dead_strip)
for test in sushi-batch sushi-rounds; do
    taskpolicy -a xcrun clang++ "${flags[@]}" -I"$repo/src/glimmer/native" "$here/$test.cpp" \
        -L"$repo/zig-out/bin" -Wl,-rpath,"$repo/zig-out/bin" -lsushi_glimmer "${ld[@]}" -o "$test"
done
flags=(-I. -I"$r" -Ifb/include -Iexecutorch/runtime/core/portable_type/c10 -DET_LOG_ENABLED=0 -DC10_USING_CUSTOM_GENERATED_MACROS -DET_MLX_ALLOW_CUSTOM_KERNEL_EXECUTION=1 "${flags[@]}")
objs=()
for src in "$r/MLXLoader.cpp" executorch/examples/models/muse-glimmer/helion_kernels/*max_offgraph*cpp; do
    obj="$(basename "$src").o"
    taskpolicy -a xcrun clang++ "${flags[@]}" -c "$src" -o "$obj"
    objs+=("$obj")
done
for test in compare-batch meta-rounds; do
    taskpolicy -a xcrun clang++ "${flags[@]}" "$here/$test.cpp" "${objs[@]}" "${ld[@]}" -o "$test"
done
shasum -a 256 "$repo/zig-out/bin/libsushi_glimmer.dylib" "$repo/lib/glimmer/mlx/lib/libmlx_glimmer.dylib" inputs.jsonl index.json
for t in bf16 q4; do
    mkdir "$t"
    if [ "$t" = bf16 ]; then export FLOAT_CACHE=1; else unset FLOAT_CACHE; fi
    ./compare-batch "$pte" "$t" <inputs.jsonl
    ./sushi-batch "$m" "$t" <inputs.jsonl
    "$py" "$here/check.py" "$t"
done

unset FLOAT_CACHE
"$mpy" "$here/prompts.py"
for test in 1-1 2-2 2-1 4-3 4-1; do
    ./meta-rounds "$pte" <"$test.input" > "$test.meta.jsonl"
    ./sushi-rounds "$m" <"$test.input" > "$test.sushi.jsonl"
    cmp "$test.meta.jsonl" "$test.sushi.jsonl"
    echo "PASS every proposal, correction, emission and final token in $test"
done
"$py" "$here/worker.py" "$pkg" "$pte" >worker.jsonl
"$py" "$here/replay.py" "$m"
