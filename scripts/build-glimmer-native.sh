#!/bin/sh
# Private, opt-in extension for the native Sushi CLI. No Python or ExecuTorch
# runtime is linked. The preparation step reads the MSL and pinned headers.
set -eu
cd "$(dirname "$0")/.."

if [ "${1:-}" != "--dylib" ]; then
    if [ "${1:-}" = "--prepare" ] || [ ! -e lib/glimmer/linears.inc ]; then
        if [ "${1:-}" = "--prepare" ]; then shift; fi
        "${PYTHON:-python3}" scripts/prepare-glimmer-helion.py "$@"
    elif [ "$#" != 0 ]; then
        echo "Usage: $0 [--prepare [--model DIR] [--pte FILE] [--executorch DIR] [--vendor-dir DIR]]" >&2
        exit 2
    fi
    if [ ! -e lib/glimmer/mlx/release ]; then
        "${PYTHON:-python3}" scripts/prepare-glimmer-mlx.py
    fi
    exec taskpolicy -a "${ZIG:-.zig-toolchain/zig}" build cli-only -Dglimmer=true -Doptimize=ReleaseFast
fi
out="$2"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/sushi-glimmer.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
compile() {
    name=$(basename "$1")
    shift_file="$1"
    shift
    xcrun clang++ -std=c++20 -O3 -fPIC -Ilib/glimmer/mlx/include -Ilib/glimmer \
        -Isrc/glimmer/native -Wno-overlength-strings "$@" -c "$shift_file" -o "$tmp/$name.o"
}
pids=""
for file in src/glimmer/native/*.cpp lib/glimmer/m[45]_max_offgraph_*_kernels.cpp; do
    compile "$file" &
    pids="$pids $!"
done
for file in src/glimmer/native/media.mm lib/glimmer/muse_glimmer_video.mm; do
    compile "$file" -fobjc-arc -fblocks -Wno-deprecated-declarations &
    pids="$pids $!"
done
result=0
for job in $pids; do wait "$job" || result=1; done
[ "$result" -eq 0 ] || exit "$result"
xcrun clang++ -dynamiclib -Wl,-install_name,@rpath/libsushi_glimmer.dylib \
    -Wl,-rpath,@loader_path/../../lib/glimmer/mlx/lib -Llib/glimmer/mlx/lib "$tmp/"*.o \
    -lmlx_glimmer -framework Metal -framework Foundation -framework AVFoundation \
    -framework ImageIO -framework CoreGraphics -framework CoreMedia \
    -framework CoreVideo -framework CoreFoundation -o "$out"
