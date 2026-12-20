#!/bin/bash
# Run under scripts/gpu-lock.sh. One caller owns only the processes it starts.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$1
shift
mkdir "$dir"
sp=${SUSHI_PORT:-12347}
mp=${MUSE_PORT:-12348}
model=${GLIMMER_MODEL:-$HOME/.sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4}
s=""
m=""
stop_servers() {
    for pid in "$s" "$m"; do
        if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    for pid in "$s" "$m"; do
        if [ -n "$pid" ]; then wait "$pid" 2>/dev/null || true; fi
    done
}
trap stop_servers EXIT
trap 'exit 1' INT TERM
for port in "$sp" "$mp"; do
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
        echo "Port $port is already occupied." >&2
        exit 1
    fi
done
wait_ready() {
    local pid=$1 port=$2 log=$3
    for ((i=0; i<300; i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then tail -20 "$log" >&2; exit 1; fi
        if curl -fs --max-time 2 "http://127.0.0.1:$port/v1/models" > "$log.models"; then return; fi
        sleep 0.2
    done
    echo "Timeout loading server on $port" >&2
    exit 1
}
common=(--concurrency 4 --prefix-cache-entries 0)
read -r -a sf <<< "${SUSHI_FLAGS:-}"
read -r -a mf <<< "${MUSE_FLAGS:-}"
zig-out/bin/sushi glimmer --model "$model" --port "$sp" "${common[@]}" ${sf[@]+"${sf[@]}"} > "$dir/sushi.log" 2>&1 &
s=$!
wait_ready "$s" "$sp" "$dir/sushi.log"
engines=(--engine "sushi:$sp:$s")
if [ -n "${SUSHI_CONTROL_FLAGS:-}" ]; then
    reference=sushi-control
    read -r -a cf <<< "$SUSHI_CONTROL_FLAGS"
    zig-out/bin/sushi glimmer --model "$model" --port "$mp" "${common[@]}" "${cf[@]}" > "$dir/control.log" 2>&1 &
    m=$!
    wait_ready "$m" "$mp" "$dir/control.log"
else
    reference=muse
    muse-inference serve --port "$mp" "${common[@]}" ${mf[@]+"${mf[@]}"} > "$dir/muse.log" 2>&1 &
    m=$!
    wait_ready "$m" "$mp" "$dir/muse.log"
fi
engines+=(--engine "$reference:$mp:$m")
{
    sw_vers
    sysctl hw.memsize machdep.cpu.brand_string
    git rev-parse HEAD
    git status --porcelain
    shasum -a 256 zig-out/bin/sushi zig-out/bin/libsushi_glimmer.dylib lib/glimmer/mlx/lib/libmlx_glimmer.dylib tests/glimmer_benchmark.py scripts/bench-glimmer-pair.sh
    if [ "$reference" = muse ]; then
        muse-inference --version
        ps -p "$m" -o comm=
    fi
    printf 'Control flags %s\n' "${SUSHI_CONTROL_FLAGS:-}"
    printf 'Sushi flags %s\nMuse flags %s\n' "${SUSHI_FLAGS:-}" "${MUSE_FLAGS:-}"
} > "$dir/system.txt"
python3 -u tests/glimmer_benchmark.py "${engines[@]}" "$@" > "$dir/bursts.jsonl"
curl -fs "http://127.0.0.1:$sp/metrics" > "$dir/metrics.json"

if [ "$reference" = sushi-control ]; then
    curl -fs "http://127.0.0.1:$mp/metrics" > "$dir/control-metrics.json"
fi
python3 tests/glimmer_report.py "$dir" --json > "$dir/summary.json"
