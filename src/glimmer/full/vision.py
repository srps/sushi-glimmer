"""Glimmer ViT-G/14 on MLX. Decode inline media only."""

import base64
import io
import json
import math
from functools import lru_cache
from itertools import product

import mlx.core as mx
import numpy as np
from mlx import nn
from PIL import Image, ImageOps


@lru_cache(maxsize=1)
def load(root):
    raw = mx.load(str(root / "model-00004-of-00004.safetensors"))
    w = {
        k.removeprefix("model."): v.astype(mx.bfloat16)
        if v.dtype in (mx.float16, mx.float32, mx.bfloat16)
        else v
        for k, v in raw.items()
    }
    return w, json.loads((root / "config.json").read_text())["vision_config"][
        "layer_types"
    ]


def grid(height, width, limit, pool):
    scale = min(1 / (28 * pool), math.sqrt(limit / (height * width)))
    h, w = height * scale, width * scale
    candidates = [
        (a, b)
        for a, b in product(
            (math.floor(h), math.ceil(h)), (math.floor(w), math.ceil(w))
        )
        if a * b <= limit and min(a, b) > 0
    ]
    if not candidates:
        return max(1, min(limit, round(h))), max(1, min(limit, round(w)))
    return min(candidates, key=lambda t: abs(t[0] / t[1] - height / width))


def frames(root, first, last, limit, pool=1):
    w, layers = load(root)
    hh, ww = grid(first.height, first.width, limit, pool)
    h, v = hh * 2 * pool, ww * 2 * pool

    def pixels(im):
        im = im.convert("RGB").resize((v * 14, h * 14), Image.Resampling.LANCZOS)
        return (
            np.asarray(im, dtype=np.float32)
            .reshape(h, 14, v, 14, 3)
            .transpose(0, 2, 4, 1, 3)
            .reshape(h * v, -1)
            / 127.5
            - 1
        )

    p = pixels(first)
    patches = mx.array(
        np.concatenate([p, p if last is first else pixels(last)], axis=1)
    ).astype(mx.bfloat16)

    def ln(x, k):
        return mx.fast.layer_norm(x, w[k + ".weight"], w[k + ".bias"], 1e-5)

    def proj(x, k):
        if k + ".weight_packed" in w:
            y = mx.quantized_matmul(
                x,
                w[k + ".weight_packed"].view(mx.uint32),
                w[k + ".weight_scale"].astype(mx.bfloat16),
                w[k + ".weight_min"].astype(mx.bfloat16),
                group_size=32,
                bits=4,
            )
        elif k + ".weight_scale" in w:
            q = w[k + ".weight"]
            y = (
                x
                @ (
                    (
                        q.reshape(q.shape[0], -1, 32).astype(mx.bfloat16)
                        * w[k + ".weight_scale"][..., None]
                    ).reshape(q.shape)
                ).T
            )
        else:
            y = x @ w[k + ".weight"].T
        return y + w.get(k + ".bias", 0)

    y, x = np.indices((h, v)).reshape(2, -1)
    uv = np.stack([x, y], axis=-1) + 1
    freq = (uv[..., None] * 10000 ** (-np.arange(24) / 24)).reshape(-1, 48)
    cos, sin = [
        mx.array(f(freq)).astype(mx.bfloat16)[:, None] for f in (np.cos, np.sin)
    ]

    def rotate(t):
        a, b = mx.split(t, 2, axis=-1)
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    def interp(coords, size):
        pos = (coords + 0.5) * 32 / size - 0.5
        low = np.floor(pos).astype(int)
        return [
            (idx.clip(0, 31), (1 - abs(idx - pos)) * ((idx >= 0) & (idx < 32)))
            for idx in (low, low + 1)
        ]

    table = w["vision_tower.patch_embedder.position_embedding_table.weight"]
    pos = sum(
        table[mx.array(iy * 32 + ix)] * mx.array((wy * wx).astype(np.float32))[:, None]
        for (iy, wy), (ix, wx) in product(interp(y, h), interp(x, v))
    )
    t = ln(
        proj(patches, "vision_tower.patch_embedder.patch_embedding")
        + pos.astype(mx.bfloat16),
        "vision_tower.ln_pre",
    )
    blocks = [
        mx.array(np.flatnonzero((y // 32 == a) & (x // 32 == b)))
        for a in range((h + 31) // 32)
        for b in range((v + 31) // 32)
    ]
    restore = mx.argsort(mx.concatenate(blocks))

    def attn(q, k, val):
        return mx.fast.scaled_dot_product_attention(q, k, val, scale=96**-0.5)

    for i, kind in enumerate(layers):
        base = f"vision_tower.layers.{i}."
        z = ln(t, base + "norm1")
        qkv = []
        for name in "qkv":
            u = proj(z, base + "attn." + name + "_proj").reshape(-1, 16, 96)
            qkv.append((rotate(u) if name != "v" else u).transpose(1, 0, 2)[None])
        if len(blocks) > 1 and kind == "window_attention":
            z = mx.concatenate(
                [attn(*(u[:, :, idx] for u in qkv)) for idx in blocks], axis=2
            )[:, :, restore]
        else:
            z = attn(*qkv)
        t = t + proj(z[0].transpose(1, 0, 2).reshape(-1, 1536), base + "attn.proj")
        t = t + proj(
            nn.gelu(proj(ln(t, base + "norm2"), base + "mlp.fc1")), base + "mlp.fc2"
        )
        if i % 5 == 4:
            mx.eval(t)
    t = ln(t, "vision_tower.ln_post")
    if pool > 1:
        t = t.reshape(hh * 2, pool, ww * 2, pool, 1536).mean(axis=(1, 3))
    z = t.reshape(hh, 2, ww, 2, 1536).transpose(0, 2, 4, 1, 3).reshape(-1, 6144)
    z = nn.gelu(proj(nn.gelu(proj(z, "vision_adapter.fc1")), "vision_adapter.fc2"))
    z = mx.fast.rms_norm(proj(z, "vision_projection"), None, 1e-5).astype(mx.float16)
    mx.eval(z)
    return z


def encode(root, part):
    with Image.open(io.BytesIO(base64.b64decode(part["data"], validate=True))) as image:
        if image.width * image.height > 64000000:
            raise ValueError("image too large")
        image = ImageOps.exif_transpose(image)
        return frames(root, image, image, 4096)


def video(root, part):
    import av

    with av.open(
        io.BytesIO(base64.b64decode(part["data"], validate=True)), format="mp4"
    ) as source:
        stream = source.streams.video[0]
        total = stream.frames
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration
            else (source.duration or 0) / av.time_base
        )
        if not total or not duration:
            raise ValueError("MP4 requires frame count and duration")
        if total > 18000 or total * stream.height * stream.width > 8 * 1024**3:
            raise ValueError("video exceeds decode budget")
        count = max(2, int(min(600, total, duration * 2)) // 2 * 2)
        targets = [i * (total - 1) // (count - 1) for i in range(count)]
        selected = 0
        for index, frame in enumerate(source.decode(video=0)):
            if index >= 18000 or frame.width * frame.height > 16000000:
                raise ValueError("video too large")
            while selected < count and index == targets[selected]:
                if selected % 2 == 0:
                    first = frame.to_image()
                    stamp = index * duration / total
                else:
                    yield stamp, frames(root, first, frame.to_image(), 256, pool=2)
                selected += 1
            if selected == count:
                return
        raise ValueError("truncated video")
