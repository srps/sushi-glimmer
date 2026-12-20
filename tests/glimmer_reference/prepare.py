"""Rebuild the direct packed-graph oracle from pinned source and model files."""

import hashlib
import json
import random
import struct
import sys
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
pte, archive, flat = map(Path, sys.argv[1:])


def check(src, want):
    with src.open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != want:
        raise ValueError(f"{src} has SHA-256 {got}, expected {want}")


check(pte, "43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c")
check(archive, "82b00729f89ad90afe880a6d703d9b726ea1719f63573c303d60d3d08af80c64")
check(flat, "f81c3162b1046fe8b84b9a0dbdd383e24fdbcf88583b9cb6028f90d04d90696a")
with tarfile.open(archive) as tar:
    for member in tar:
        path = member.name.partition("/")[2]
        if member.isfile() and path.startswith(
            (
                "runtime/",
                "extension/llm/cache/",
                "backends/mlx/",
                "examples/models/muse-glimmer/helion_kernels/",
            )
        ):
            member.name = path
            tar.extract(member, path="executorch", filter="data")
with tarfile.open(flat) as tar:
    tar.extractall(filter="data")
Path("flatbuffers-25.12.19").rename("fb")
# MLX 0.33 adds an optional argument before StreamOrDevice in this overload.
f = Path("executorch/backends/mlx/runtime/MLXInterpreter.h")
original = f.read_text()
old = "n.transpose, n.group_size, n.bits, n.mode, s);"
assert original.count(old) == 1
f.write_text(original.replace(old, old.replace("n.mode, s", "n.mode, std::nullopt, s")))

# Resolve the ET12 named segments independently of the Sushi weight loader.
with pte.open("rb") as source:
    data = source.read(192 << 10)
assert data[4:12] == b"ET12eh00"


def get(o, fmt="I"):
    return struct.unpack_from("<" + fmt, data, o)[0]


def field(o, i):
    v = o - get(o, "i")
    x = 4 + i * 2
    d = get(v + x, "H") if x < get(v, "H") else 0
    return o + d if d else 0


def ref(o):
    return o + get(o)


def vector(i):
    v = ref(field(get(0), i))
    return [ref(v + 4 + 4 * j) for j in range(get(v))]


def name(t):
    at = ref(field(t, 0))
    return data[at + 4 : at + 4 + get(at)].decode()


base = get(24, "Q")
spans = [
    (base + (get(field(t, 0), "Q") if field(t, 0) else 0), get(field(t, 1), "Q"))
    for t in vector(4)
]
index = {name(t): spans[get(field(t, 1)) if field(t, 1) else 0] for t in vector(7)}
Path("index.json").write_text(json.dumps(index))

# Pairs of steps straddle row widths, the local 2048-token sliding
# window and the physical 2575-row buffer of the longest owner.
rng = random.Random(271828)
with Path("inputs.jsonl").open("w") as out:
    out.write((here / "mixed.inputs").read_text().rstrip() + "\n")
    for widths in [
        [168, 1, 1, 1],
        [1] * 4,
        [6, 8, 1, 1],
        *([[500, 4, 4, 4]] * 5),
        [16] * 4,
        [1] * 4,
        [8] * 4,
    ]:
        rows = [[rng.randrange(1, 100000) for _ in range(w)] for w in widths]
        print(json.dumps(rows), file=out)
