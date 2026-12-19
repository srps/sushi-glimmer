import json
import statistics
import time
import urllib.request


def task(n, temp):
    payload = {
        "model": "glimmer",
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed tutorial on implementing merge sort in Rust with tests and worked examples.",
            }
        ],
        "temperature": temp,
        "max_tokens": n,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        "http://127.0.0.1:12347/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as r:
        result = json.load(r)
    elapsed = time.monotonic() - t
    print(
        temp,
        result["usage"],
        round(elapsed, 3),
        result["choices"][0]["finish_reason"],
        flush=True,
    )
    assert result["usage"]["completion_tokens"] == n
    return elapsed


task(8, 0)
for temp in (0, 1):
    short = statistics.median(task(1, temp) for _ in range(3))
    long = statistics.median(task(128, temp) for _ in range(3))
    print(
        "approx decode tokens/s",
        round(127 / (long - short), 2),
        "end-to-end",
        round(128 / long, 2),
        flush=True,
    )
