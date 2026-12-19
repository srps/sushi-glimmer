"""Matched HTTP speed test for one already running engine with caching off."""

import json
import statistics
import sys
import time
import urllib.request

base = "http://127.0.0.1:" + sys.argv[1]


def run(n, temp, seed):
    body = {
        "model": "glimmer_1_5",
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed tutorial on implementing merge sort in Rust with tests and worked examples.",
            }
        ],
        "temperature": temp,
        "seed": seed,
        "max_tokens": n,
        "top_k": 64,
        "top_p": 0.95,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as f:
        result = json.load(f)
    elapsed = time.monotonic() - t
    u = result["usage"]
    assert (
        u["prompt_tokens"] == 168
        and u["completion_tokens"] == n
        and not u["prompt_tokens_details"]["cached_tokens"]
    ), u
    assert result["choices"][0]["finish_reason"] == "length"
    print(
        json.dumps(
            {"temp": temp, "seed": seed, "n": n, "seconds": elapsed, "usage": u}
        ),
        flush=True,
    )
    return elapsed


run(32, 0, 41)
for temp in (0, 1):
    short = []
    long = []
    for seed in range(42, 47):
        short.append(run(1, temp, seed))
        long.append(run(256, temp, seed))
    t = statistics.median(long)
    print(
        json.dumps(
            {
                "temp": temp,
                "decode": 255 / (t - statistics.median(short)),
                "end_to_end": 256 / t,
                "seconds": t,
            }
        ),
        flush=True,
    )
