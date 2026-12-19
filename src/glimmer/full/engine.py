"""Packed MLX Glimmer target and DFlash2. State belongs to a request."""

from dataclasses import dataclass, field

import mlx.core as mx

half = mx.float16


def norm(x, w=None, eps=1e-5):
    return mx.fast.rms_norm(x, w, eps)


def rope(x, start):
    return mx.fast.rope(
        x, 128, traditional=False, base=500000.0, scale=1.0, offset=start
    )


def heads(x):
    return x.reshape(1, len(x), -1, 128).transpose(0, 2, 1, 3)


def flatten(x):
    return x.transpose(0, 2, 1, 3).reshape(-1, 4096)


def cat(xs):
    return mx.concatenate(xs, axis=0)


def projection(w, p, *names):
    parts = []
    for name in names or [""]:
        key = p + name
        s = w[key + ".weight_scale"]
        parts.append(
            (
                w[key + ".weight_packed"].view(mx.uint32),
                mx.repeat(s, 4, axis=1),
                mx.repeat(s * w[key + ".weight_offset"], 4, axis=1),
            )
        )
    result = tuple(cat(a) if len(a) > 1 else a[0] for a in zip(*parts))
    mx.eval(*result)
    return result


def linear(x, p):
    return mx.quantized_matmul(x, *p, group_size=64, bits=4)


def mlp(x, b):
    g, u = mx.split(linear(x, b.up), 2, axis=-1)
    return linear(g * mx.sigmoid(g) * u, b.down)


def attention(q, k, v, mask=None, scale=1.0):
    return flatten(
        mx.fast.scaled_dot_product_attention(q, k, v, scale=scale / 128**0.5, mask=mask)
    )


class Block:
    def __init__(self, w, p, draft=False):
        a = p + "self_attn."
        self.o = projection(w, a + "o_proj")
        self.up = projection(w, p + "mlp.", "gate_proj", "up_proj")
        self.down = projection(w, p + "mlp.down_proj")

        def get(name):
            return w[p + name].astype(half)

        self.pre = get("input_layernorm.weight")
        self.post = get("post_attention_layernorm.weight")
        if draft:
            self.q = projection(w, a + "q_proj")
            self.kv = projection(w, a, "k_proj", "v_proj")
            self.qn = get("self_attn.q_norm.weight")
            self.kn = get("self_attn.k_norm.weight")
            self.convs = [
                (
                    get(c + "_conv.base_kernel"),
                    get(c + "_conv.kernel_projection.weight"),
                )
                for c in ("attention", "mlp")
            ]
        else:
            self.qkvg = projection(w, a, "q_proj", "k_proj", "v_proj", "gate_proj")
            self.pre += 1
            self.post += 1
            self.ff = get("pre_feedforward_layernorm.weight") + 1
            self.out = get("post_feedforward_layernorm.weight") + 1


@dataclass
class State:
    offset: int = 0
    cache: list = field(default_factory=list)
    draft: list = field(default_factory=list)
    features: object = None
    scores: object = None


def append(k, v, cache, i, local):
    if cache:
        old = cache[i]
        k, v = [
            mx.concatenate([prev[:, :, -2047:] if local else prev, new], axis=2)
            for prev, new in zip(old, (k, v))
        ]
    return k, v


class Engine:
    def __init__(self, root, draft, storage="fp16"):
        self.storage = storage
        w = {}
        for i in range(1, 4):
            w.update(mx.load(str(root / f"model-{i:05}-of-00004.safetensors")))
        p = "model.language_model."
        self.embed = projection(w, p + "embed_tokens")
        self.head = projection(w, "lm_head")
        self.norm = w[p + "norm.weight"].astype(half)
        self.layers = [Block(w, p + f"layers.{i}.") for i in range(52)]
        self.assistant = None
        if draft:
            self.assistant = Draft(mx.load(str(root) + "-assistant/model.safetensors"))

    def embedding(self, ids):
        return mx.dequantize(*(w[ids] for w in self.embed), group_size=64, bits=4)

    def logits(self, x):
        return 20 * mx.tanh(
            linear(x, self.head).astype(mx.float32) * (0.19611613513818404 / 20)
        )

    def forward(self, s, ids, emb=None):
        x = norm(self.embedding(mx.array(ids))) if emb is None else emb
        n = len(x)
        taps = []
        cache = []
        for i, b in enumerate(self.layers):
            q, k, v, g = mx.split(
                linear(norm(x, b.pre), b.qkvg), [4096, 4352, 4608], axis=-1
            )
            q, k, v = norm(heads(q)), norm(heads(k)), heads(v)
            local = i % 4 != 3
            if local:
                q, k = rope(q, s.offset), rope(k, s.offset)
            # Preserve previously quantized groups. Only new rows are packed.
            if not local and self.storage.startswith("q4"):
                packed = tuple(
                    a for t in (k, v) for a in mx.quantize(t, group_size=32, bits=4)
                )
                if s.cache:
                    packed = tuple(
                        mx.concatenate([prev, new], axis=2)
                        for prev, new in zip(s.cache[i], packed)
                    )
                cache.append(packed)
                k, v = (
                    mx.dequantize(*packed[j : j + 3], group_size=32, bits=4)
                    for j in (0, 3)
                )
            else:
                if not local and self.storage == "fp32":
                    k, v = k.astype(mx.float32), v.astype(mx.float32)
                k, v = append(k, v, s.cache, i, local)
                cache.append((k, v))
                if k.dtype != q.dtype:
                    k, v = k.astype(q.dtype), v.astype(q.dtype)
            mask = "causal" if n > 1 else None
            if local and k.shape[2] > 2048:
                cols = mx.arange(k.shape[2])
                rows = mx.arange(k.shape[2] - n, k.shape[2])[:, None]
                mask = (cols <= rows) & (cols > rows - 2048)
            y = attention(q, k, v, mask, 3.87)
            x = x + norm(linear(y * mx.sigmoid(g), b.o), b.post, 1e-8)
            x = x + norm(mlp(norm(x, b.ff), b), b.out, 1e-8)
            if self.assistant and i in (1, 13, 25, 37, 49):
                taps.append(x)
        return cache, taps, norm(x, self.norm)

    def commit(self, s, result, n, scores):
        cache, taps, _ = result
        excess = result[2].shape[0] - n
        if excess:
            cache = [tuple(t[:, :, :-excess] for t in pair) for pair in cache]
        features = mx.concatenate([t[:n] for t in taps], axis=-1) if taps else None
        return State(s.offset + n, cache, s.draft, features, scores)

    def prefill(self, s, ids, emb=None):
        if self.assistant and s.features is not None:
            s = State(s.offset, s.cache, self.assistant.context(s), None, s.scores)
        result = self.forward(s, ids, emb)
        scores = self.logits(result[2][-1:])[0]
        state = self.commit(s, result, len(result[2]), scores)
        mx.eval(scores, state.cache, state.draft)
        if state.features is not None:
            mx.eval(state.features)
        return state


def convolve(x, kernel, coeff, side):
    c = kernel[side].reshape(1, 2, 416, 16) + coeff[:, side, :, :, None]
    y = x.reshape(-1, 416, 16)
    return (c[:, 0] * y + c[:, 1] * cat([mx.zeros_like(y[:1]), y[:-1]])).reshape(
        x.shape
    )


class Draft:
    def __init__(self, w):
        self.fc = projection(w, "fc")
        self.norm = w["norm.weight"].astype(half)
        self.hidden = w["hidden_norm.weight"].astype(half)
        self.layers = [Block(w, f"layers.{i}.", True) for i in range(5)]
        self.pred, self.succ, self.proj = [
            w["candidate_selector." + k].astype(half)
            for k in (
                "predecessor_codebook",
                "successor_codebook",
                "hidden_projection.weight",
            )
        ]

    def kv(self, b, x, start):
        k, v = mx.split(linear(x, b.kv), 2, axis=-1)
        return rope(norm(heads(k), b.kn), start), heads(v)

    def context(self, s):
        x = norm(linear(s.features, self.fc), self.hidden)
        return [
            append(*self.kv(b, x, s.offset - len(x)), s.draft, i, True)
            for i, b in enumerate(self.layers)
        ]

    def propose(self, model, s, anchor, n):
        ctx = self.context(s)
        x = model.embedding(mx.array([anchor] + [201818] * 15))
        for i, b in enumerate(self.layers):
            for side, (base, proj) in enumerate(b.convs):
                h = norm(x, b.post if side else b.pre)
                coeff = (h @ proj.T).reshape(16, 2, 2, 416)
                h = convolve(h, base, coeff, 0)
                if side:
                    y = mlp(h, b)
                else:
                    q = rope(norm(heads(linear(h, b.q)), b.qn), s.offset)
                    k, v = [
                        mx.concatenate([old[:, :, -2048:], new], axis=2)
                        for old, new in zip(ctx[i], self.kv(b, h, s.offset))
                    ]
                    y = linear(attention(q, k, v), b.o)
                x = x + convolve(y, base, coeff, 1)
        h = norm(x[1 : n + 1], self.norm)
        logits = model.logits(h)
        ids = mx.argpartition(-logits, 15, axis=-1)[:, :16]
        unary = mx.take_along_axis(logits, ids, axis=-1)
        prev = cat([mx.full((1, 16), anchor, dtype=ids.dtype), ids[:-1]])
        pair = (self.pred[prev] * (h @ self.proj.T)[:, None]) @ self.succ[
            ids
        ].transpose(0, 2, 1)
        weights = (pair.astype(mx.float32) + unary[:, None]).tolist()
        choices = ids.tolist()
        p = 0
        result = []
        for row, options in zip(weights, choices):
            p = max(range(16), key=row[p].__getitem__)
            result.append(options[p])
        return ctx, result


def sample(scores, r, key):
    temp = r["temperature"]
    if temp == 0:
        return mx.argmax(scores, axis=-1)
    k = min(r["top_k"] or scores.shape[-1], scores.shape[-1])
    idx = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
    values = mx.take_along_axis(scores, idx, axis=-1) / temp
    order = mx.argsort(-values, axis=-1)
    values = mx.take_along_axis(values, order, axis=-1)
    probs = mx.softmax(values, axis=-1)
    masked = mx.where(
        mx.cumsum(probs, axis=-1) - probs >= r["top_p"], -float("inf"), values
    )
    pick = mx.random.categorical(masked, key=key)[..., None]
    return mx.take_along_axis(idx, mx.take_along_axis(order, pick, axis=-1), axis=-1)[
        ..., 0
    ]


def step(model, s, anchor, r, key, n):
    # Proposals are deterministic. Draw from the actual target distribution
    # at each position and commit through the first mismatch, never past it.
    if n:
        ctx, proposals = model.assistant.propose(model, s, anchor, n)
    else:
        ctx = model.assistant.context(s) if model.assistant else []
        proposals = []
    batch = model.forward(s, [anchor] + proposals)
    logits = model.logits(batch[2])
    tokens = sample(logits, r, key).tolist()
    count = 1
    for x, y in zip(proposals, tokens):
        if x != y:
            break
        count += 1
    out = model.commit(s, batch, count, logits[count - 1])
    out.draft = ctx
    return out, tokens[:count]
