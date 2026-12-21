#!/bin/bash
# Test the same extension that the Zig CLI loads. See docs/glimmer.md.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1
kind=${2:-all}
mkdir -p "$out"
out=$(cd "$out" && pwd)
py=${PYTHON:-python3}
model=${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}
mpy=${MUSE_PYTHON:-$HOME/.local/share/uv/tools/muse-inference/bin/python}
pte=${GLIMMER_PTE:-$HOME/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-ExecuTorch/blobs/43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c}
if [ ! -e zig-out/bin/libsushi_glimmer.dylib ]; then
    echo 'Build the native CLI with scripts/build-glimmer-native.sh first.' >&2
    exit 1
fi
compile() {
    taskpolicy -a xcrun clang++ -std=c++20 -O3 -Ilib/glimmer/mlx/include -Ilib/glimmer \
        -Isrc/glimmer/native -Wno-overlength-strings "tests/glimmer_$1.cpp" \
        -Lzig-out/bin -Wl,-rpath,"$PWD/zig-out/bin" -lsushi_glimmer \
        -Llib/glimmer/mlx/lib -Wl,-rpath,"$PWD/lib/glimmer/mlx/lib" -lmlx_glimmer \
        -framework Foundation -framework Metal -o "$out/$1"
}
case "$kind" in
    all|native|compare|compile) ;;
    *) echo "usage: $0 OUT [all|native|compare|compile]" >&2; exit 2 ;;
esac
pids=""
for test in schedule sessions helion fused engine probe template vision; do
    compile "$test" &
    pids="$pids $!"
done
failed=0
for pid in $pids; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || exit 1
if [ "$kind" = compile ]; then exit 0; fi
if [ "$kind" != compare ]; then
    "$out/schedule" | tee "$out/schedule.log"
    "$out/sessions" | tee "$out/sessions.log"
    "$out/helion" | tee "$out/helion.log"
    "$out/fused" | tee "$out/fused.log"
    for mode in bf16 q4; do
        mkdir -p "$out/$mode" "$out/long-$mode"
        "$out/engine" "$model" "$out/$mode" --batch "$mode" | tee "$out/$mode/engine.log"
        "$out/engine" "$model" "$out/long-$mode" --long "$mode" | tee "$out/long-$mode/engine.log"
        opts=()
        if [ "$mode" = q4 ]; then opts=(--q4); fi
        "$py" tests/glimmer_dense.py "$model" "$out/$mode" ${opts[@]+"${opts[@]}"} | tee "$out/$mode/dense.log"
    done
fi
if [ "$kind" != native ]; then
    package=$("$mpy" -c 'import importlib.util; print(next(iter(importlib.util.find_spec("muse_inference").submodule_search_locations)))')
    "$mpy" tests/glimmer_prompt_fixtures.py "$package/tokenizers/glimmer_1_5" "$out/prompts.json"
    "$out/template" "$out/prompts.json" | tee "$out/template.log"
    "$py" tests/glimmer_weights.py "$model" "$pte" | tee "$out/weights.log"
    for mode in default q4 q4-1 no-dflash; do
        opts=()
        if [ "$mode" != default ]; then opts=("--$mode"); fi
        "$py" tests/glimmer_verify.py --model "$model" --package "$package" \
            --pte "$pte" --probe "$out/probe" --extra-boundaries --fixtures "$out/$mode.inputs" \
            ${opts[@]+"${opts[@]}"} > "$out/$mode.jsonl"
        tail -1 "$out/$mode.jsonl"
    done
fi
