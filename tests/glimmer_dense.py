"""Independent, dense Glimmer 1.5 target check against glimmer_engine.cpp.

No packed GEMM, precomputed caches, MLX quantized layers or engine imports.
Follow the eager packed_8da4w_linear in ExecuTorch. The deployed M5 kernels
accumulate with different rounding than the eager BF16 weight reconstruction.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from tokenizers import Tokenizer

root = Path(sys.argv[1])
evidence = Path(sys.argv[2])
bf = mx.bfloat16
fp = mx.float32
mx.set_cache_limit(2 << 30)
weights = {}
for shard in sorted(root.glob("model-0000[123]-of-00004.safetensors")):
    weights.update(mx.load(str(shard)))
config = json.loads((root / "config.json").read_text())["text_config"]
tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
ids = tokenizer.encode(
    "<|begin_of_text|><|start|>user<|message|>The capital of France is", add_special_tokens=False
).ids


def dense(name, index):
    raw = weights[name + ".weight_packed"][index]
    s = weights[name + ".weight_scale"][index].astype(fp)
    o = weights[name + ".weight_offset"][index].astype(fp)
    q = mx.stack([raw & 15, raw >> 4], axis=-1).reshape(*s.shape, 256).astype(fp)
    return ((q + o[..., None]) * s[..., None]).reshape(len(s), -1).astype(bf)


def linear(x, name):
    x = x.astype(fp)
    scale = (
        mx.maximum(mx.max(mx.abs(x), -1, keepdims=True) * (1 / 127), 2**-24)
        .astype(mx.float16)
        .astype(fp)
    )
    a = (mx.clip(mx.round(x / scale), -127, 127) * scale).astype(bf)
    parts = []
    for start in range(0, len(weights[name + ".weight_scale"]), 8192):
        parts.append(a @ dense(name, slice(start, start + 8192)).T)
        mx.eval(parts[-1])
    return mx.concatenate(parts, axis=-1)


def norm(x, name=None, eps=1e-5, center=True):
    h = x.astype(fp)
    h = h * mx.rsqrt(mx.mean(h * h, axis=-1, keepdims=True) + eps)
    if name is not None:
        gain = weights[name + ".weight"]
        if center:
            gain = (1 + gain.astype(fp)).astype(bf)
        h = h * gain.astype(fp)
    return h.astype(bf)


def rope(x):
    freqs = mx.outer(mx.arange(len(ids)), 500000.0 ** (-mx.arange(0, 128, 2, dtype=fp) / 128))
    a, b = mx.split(x.astype(fp), 2, axis=-1)
    c, s = mx.cos(freqs), mx.sin(freqs)
    return mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(bf)


def q4(x):
    r = x.astype(fp).reshape(*x.shape[:-1], 4, 32)
    lo, hi = mx.min(r, -1, keepdims=True), mx.max(r, -1, keepdims=True)
    scale = (
        mx.maximum(mx.where(hi == lo, mx.abs(lo), hi - lo) / 15, 2**-24).astype(mx.float16).astype(fp)
    )
    off = (lo / scale).astype(mx.float16).astype(fp)
    return ((mx.clip(mx.round(r / scale - off), 0, 15) + off) * scale).reshape(x.shape).astype(bf)


prefix = "model.language_model."
x = norm(dense(prefix + "embed_tokens", mx.array(ids)))
actual = mx.load(str(evidence / "embedded.npy"))
embedding_error = mx.max(mx.abs(actual - x.astype(fp))).item()
print("embedding max abs", embedding_error, flush=True)
assert embedding_error < 0.1
for i, layer in enumerate(config["layer_types"]):
    p = f"{prefix}layers.{i}."
    u = norm(x, p + "input_layernorm")

    def proj(name, u=u, p=p):
        return (
            linear(u, p + "self_attn." + name + "_proj").reshape(len(ids), -1, 128).transpose(1, 0, 2)
        )

    q = (norm(proj("q")).astype(fp) * config["qk_scale_factor"]).astype(bf)
    k, v = norm(proj("k")), proj("v")
    if layer == "sliding_attention":
        q, k = rope(q), rope(k)
    elif "--q4" in sys.argv:
        # The reference groups compressed keys after rotary row interleaving.
        def interleave(t):
            return t.reshape(*t.shape[:-1], 2, 64).swapaxes(-1, -2).reshape(t.shape)

        q, k = interleave(q), interleave(k)
        k, v = q4(k), q4(v)
    # Grouped queries, explicit causal masking and dense softmax.
    scores = (q.astype(fp) @ mx.repeat(k.astype(fp), 16, axis=0).swapaxes(-1, -2)) / 128**0.5
    mask = mx.arange(len(ids))[None, :] <= mx.arange(len(ids))[:, None]
    a = mx.softmax(mx.where(mask, scores, -float("inf")), axis=-1)
    y = (a @ mx.repeat(v.astype(fp), 16, axis=0)).transpose(1, 0, 2).reshape(len(ids), 4096).astype(bf)
    g = linear(u, p + "self_attn.gate_proj")
    x = x + norm(
        linear(y * mx.sigmoid(g), p + "self_attn.o_proj"), p + "post_attention_layernorm", 1e-8
    )
    f = norm(x, p + "pre_feedforward_layernorm")
    gate = linear(f, p + "mlp.gate_proj").astype(fp)
    up = linear(f, p + "mlp.up_proj").astype(fp)
    y = (gate * mx.sigmoid(gate) * up).astype(bf)
    x = x + norm(linear(y, p + "mlp.down_proj"), p + "post_feedforward_layernorm", 1e-8)
    mx.eval(x)
    if i % 13 == 12:
        print("layer", i + 1, flush=True)

raw = linear(norm(x[-1:], prefix + "norm", center=False), "lm_head").astype(fp)
reference = 20 * mx.tanh(raw * config["output_multiplier"] / 20)
actual = mx.load(str(evidence / "target.npy"))
cos = (mx.sum(actual * reference) / (mx.linalg.norm(actual) * mx.linalg.norm(reference))).item()
print("logit cosine", cos, "top ids", actual.argmax().item(), reference.argmax().item(), flush=True)
assert cos > 0.98
assert (
    actual.argmax().item()
    == reference.argmax().item()
    == tokenizer.encode(" Paris", add_special_tokens=False).ids[0]
)
mx.save(str(evidence / "dense.npy"), reference)
