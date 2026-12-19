"""Compare optimized prefill and decode to dense per-layer mlx-lm, without KV reuse."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.muse_glimmer import DecoderLayer, ModelArgs
from tokenizers import Tokenizer

root = Path(sys.argv[1])
args = ModelArgs.from_dict(json.loads((root / "config.json").read_text()))
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
ids = tok.encode(
    "<|begin_of_text|><|start|>user<|message|>The capital of France is Paris",
    add_special_tokens=False,
).ids
if "--long" in sys.argv:
    ids[3:3] = tok.encode(
        " apple orange pear blue." * 430, add_special_tokens=False
    ).ids
    assert len(ids) > 2049
print("reference input length", len(ids), flush=True)
with tempfile.TemporaryDirectory() as tmp:
    path = tmp + "/scores.npy"
    subprocess.run(
        [sys.argv[2], root, path], input=" ".join(map(str, ids)), text=True, check=True
    )
    actual = mx.load(path)
    mx.eval(actual)

mx.set_cache_limit(2**30)
weights = {}
for shard in sorted(root.glob("model-0000[123]-of-00004.safetensors")):
    weights.update(mx.load(str(shard)))


def dense(name, rows=None):
    def get(suffix):
        x = weights[name + ".weight_" + suffix]
        return x if rows is None else x[rows]

    packed = get("packed")
    codes = mx.stack([packed & 15, packed >> 4], axis=-1).reshape(
        packed.shape[0], -1, 256
    )
    return (
        (
            (codes.astype(mx.float32) + get("offset")[..., None])
            * get("scale")[..., None]
        )
        .reshape(packed.shape[0], -1)
        .astype(mx.float16)
    )


prefix = "model.language_model."
x = mx.fast.rms_norm(
    dense(prefix + "embed_tokens", mx.array(ids))[None], None, args.rms_norm_eps
)
for i in range(args.num_hidden_layers):
    block = DecoderLayer(args, i)
    base = prefix + f"layers.{i}."
    values = []
    for key, tensor in weights.items():
        if key.startswith(base):
            field = key[len(base) :]
            if field.endswith(".weight_packed"):
                values.append(
                    (
                        field.removesuffix("_packed"),
                        dense(key.removesuffix(".weight_packed")),
                    )
                )
            elif field.endswith(".weight"):
                values.append((field, tensor.astype(mx.float16)))
    block.load_weights(values, strict=True)
    window = args.sliding_window if args.layer_types[i] == "sliding_attention" else None
    x = block(x, mask=create_attention_mask(x, window_size=window), cache=None)
    mx.eval(x)
x = mx.fast.rms_norm(
    x[0, -2:], weights[prefix + "norm.weight"].astype(mx.float16), args.rms_norm_eps
)
ref = (x @ dense("lm_head").T).astype(mx.float32)
ref = 20 * mx.tanh(ref * args.output_multiplier / 20)
for a, b in zip(actual, ref):
    cos = (mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()
    print(
        "logit cosine",
        cos,
        "native and reference top IDs",
        a.argmax().item(),
        b.argmax().item(),
    )
    assert cos > 0.995 and a.argmax().item() == b.argmax().item()
