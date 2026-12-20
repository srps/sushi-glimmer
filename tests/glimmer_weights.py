"""Compare every target/draft tensor used by Sushi with Meta's Metal export.

Do not import the Sushi loader. Read model safetensors and named ET12 data
segments independently and report any differing bytes after layout conversion.
"""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
pte = Path(sys.argv[2])
with pte.open("rb") as file:
    digest = hashlib.file_digest(file, "sha256").hexdigest()
    assert digest == "43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c"
    file.seek(0)
    data = file.read(192 << 10)
assert data[4:12] == b"ET12eh00"


def get(offset, fmt="I"):
    return struct.unpack_from("<" + fmt, data, offset)[0]


def field(address, n):
    table = address - get(address, "i")
    addr = 4 + n * 2
    delta = get(table + addr, "H") if addr < get(table, "H") else 0
    return address + delta if delta else 0


def ref(offset):
    return offset + get(offset)


def entries(address, n):
    vector = ref(field(address, n))
    return [ref(vector + 4 + 4 * i) for i in range(get(vector))]


def name(address):
    i = ref(field(address, 0))
    return data[i + 4 : i + 4 + get(i)].decode()


base = get(24, "Q")
segments = [
    (base + (get(field(t, 0), "Q") if field(t, 0) else 0), get(field(t, 1), "Q"))
    for t in entries(get(0), 4)
]
index = {name(t): segments[get(field(t, 1)) if field(t, 1) else 0] for t in entries(get(0), 7)}
params = {}
for file in [
    *sorted(root.glob("model-0000[123]-of-00004.safetensors")),
    Path(str(root) + "-assistant/model.safetensors"),
]:
    with file.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
    for key, item in header.items():
        if key == "__metadata__":
            continue
        assert key not in params
        dt = {"BF16": "u2", "F16": "f2", "U8": "u1"}[item["dtype"]]
        params[key] = np.memmap(
            file,
            dtype=dt,
            offset=8 + length + item["data_offsets"][0],
            shape=tuple(item["shape"]),
            mode="r",
        )

used = set()


def read(key):
    used.add(key)
    return params[key]


def bf16(a):
    raw = a.astype("f4").view("u4")
    return ((raw + 0x7FFF + ((raw >> 16) & 1)) >> 16).astype("u2")


def f32(a):
    return (a.astype("u4") << 16).view("f4")


errors = []
seen = set()
total = 0


def check(name, a):
    global total
    off, size = index[name]
    assert a.nbytes == size, (name, a.shape, a.nbytes, size)
    b = np.memmap(pte, dtype=a.dtype, offset=off, shape=a.shape, mode="r")
    if not np.array_equal(a, b):
        errors.append((name, int(np.count_nonzero(a != b)), a.size))
    total += a.nbytes
    seen.add(name)


def target(p, parts):
    for suffix, out in (
        ("weight_packed", "codes.unsigned_int4"),
        ("weight_offset", "offset"),
        ("weight_scale", "scale"),
    ):
        arrays = []
        for k in parts:
            a = read(k + "." + suffix)
            if k.endswith((".q_proj", ".k_proj")):
                a = a.reshape(-1, 2, 64, a.shape[1]).swapaxes(1, 2).reshape(a.shape)
            arrays.append(a)
        result = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]
        check(p + "." + out, result)


def affine(name, source, assistant):
    raw = read(source + ".weight_packed")
    s = read(source + ".weight_scale").astype("f4")
    b = read(source + ".weight_offset").astype("f4") * s
    if assistant:
        name += ".parametrizations.weight.original0_q4k_"
        keys = ["packed", "scales", "to_biases"]
        # Binary16 minimum, signed zero point cast to BF16, then the MLX
        # unsigned bias. This is the Q4_K import in extension/llm/export.
        minimum = -b.astype("f2").astype("f4")
        zero = np.divide(minimum, s, where=s != 0, out=np.zeros_like(s))
        signed = f32(bf16(zero - 8))
        s = bf16(s)
        b = bf16(-f32(s) * f32(bf16(signed + 8)))
    else:
        keys = ["codes_int4_to_packed", "codes_int4_scales", "zero_point_to_biases"]
    for key, values in zip(keys, [raw, s.repeat(2, axis=1), b.repeat(2, axis=1)]):
        check(name + key, values)


prefix = "model.language_model."
for i in range(52):
    p = f"23cc/target.layers.{i}."
    k = f"{prefix}layers.{i}."
    for out, key in [
        ("self_attn.qkv_proj_norm", "input_layernorm"),
        ("post_attn_norm", "post_attention_layernorm"),
        ("mlp.norm", "pre_feedforward_layernorm"),
        ("post_ffn_norm", "post_feedforward_layernorm"),
    ]:
        check(p + out + ".weight", f32(bf16(f32(read(k + key + ".weight")) + 1)))
    target(
        p + "self_attn.qkv_proj", [k + "self_attn." + key + "_proj" for key in ("q", "k", "v", "gate")]
    )
    target(p + "self_attn.o_proj", [k + "self_attn.o_proj"])
    target(p + "mlp.gate_up_proj", [k + "mlp.gate_proj", k + "mlp.up_proj"])
    target(p + "mlp.down_proj", [k + "mlp.down_proj"])
    if i % 13 == 12:
        print("checked layers", i + 1, "differences", len(errors), flush=True)
check("23cc/target.output_norm.weight", f32(read(prefix + "norm.weight")))
for graph in ("23cc/", "76aa/"):
    target(graph + "target.lm_head", ["lm_head"])
for graph in ("70ac/", "76aa/"):
    affine(graph + "target.embed_tokens.", prefix + "embed_tokens", False)
for key in sorted(set(params) - used):
    name = "76aa/draft." + key
    if key.endswith("weight_packed"):
        affine(name.removesuffix(".weight_packed"), key.removesuffix(".weight_packed"), True)
    elif not key.endswith(("weight_offset", "weight_scale")):
        if name.endswith("_codebook"):
            name += ".weight"
        check(name, read(key))
print(
    json.dumps(
        {
            "export_sha256": digest,
            "source_tensors": len(params),
            "checked_source_tensors": len(used),
            "named_arrays": len(seen),
            "compared_bytes": total,
            "differing_tensors": len(errors),
            "first_differences": errors[:10],
        }
    )
)
assert len(used) == len(params)
assert not errors
