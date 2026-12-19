"""Check full-worker logits against native and replay speculative commits without drafting."""

import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
from engine import Engine, State, step
from tokenizers import Tokenizer

root = Path(sys.argv[1])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
ids = tok.encode(
    "<|begin_of_text|><|start|>user<|message|>The capital of France is Paris",
    add_special_tokens=False,
).ids
if "--long" in sys.argv:
    ids[3:3] = tok.encode(
        " apple orange pear blue." * 430, add_special_tokens=False
    ).ids
with tempfile.TemporaryDirectory() as tmp:
    path = tmp + "/scores.npy"
    subprocess.run(
        [sys.argv[2], root, path], input=" ".join(map(str, ids)), text=True, check=True
    )
    expected = mx.load(path)
    mx.eval(expected)
model = Engine(root, True)
state = State()
for i in range(0, len(ids) - 1, 512):
    state = model.prefill(state, ids[i : min(i + 512, len(ids) - 1)])
last = model.prefill(state, ids[-1:])


def check(a, b):
    cosine = (mx.sum(a * b) / (mx.linalg.norm(a) * mx.linalg.norm(b))).item()
    assert cosine > 0.995, cosine
    return cosine


for a, b in zip([state.scores, last.scores], expected, strict=True):
    print("native logit cosine", check(a, b))
    assert a.argmax().item() == b.argmax().item()

state = last
anchor = state.scores.argmax().item()
counts = []
for _ in range(8):
    after, tokens = step(model, state, anchor, {"temperature": 0}, None, 7)
    counts.append(len(tokens))
    assert after.offset == state.offset + len(tokens)
    # Full replay excludes every rejected draft row. A stale row changes the following logits.
    actual = model.prefill(state, [anchor] + tokens[:-1])
    check(after.scores, actual.scores)
    next_id = tokens[-1]
    check(
        model.prefill(after, [next_id]).scores, model.prefill(actual, [next_id]).scores
    )
    anchor = next_id
    state = after
assert max(counts) > 1 and min(counts) < 8
print("PASS verified tokens per round", counts)
