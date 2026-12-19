"""Live offline smoke tests for an already running Sushi Glimmer server."""

import json
import sys
import time
import urllib.error
import urllib.request

base = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8080")
model = "meta-models/Muse-Glimmer-1.5-30B-INT4"
with urllib.request.urlopen(base + "/v1/models") as r:
    assert json.load(r)["data"][0]["id"] == model


def chat(**changes):
    req = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "messages": [
            {"role": "user", "content": "Reply with only the number that is 17 + 25."}
        ],
    }
    req.update(changes)
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(req).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=300)


for changes in [
    {"max_tokens": 0},
    {"model": "unknown"},
    {"tools": [{}]},
    {"reasoning_effort": "bogus"},
    {"top_k": -1},
]:
    try:
        chat(**changes).close()
    except urllib.error.HTTPError as err:
        assert err.code in (400, 404)
    else:
        raise AssertionError(changes)

start = time.monotonic()
with chat() as response:
    data = json.load(response)
    msg = data["choices"][0]["message"]
    answer = msg["content"].strip()
    print(
        "answer",
        repr(answer),
        "usage",
        data["usage"],
        "seconds",
        time.monotonic() - start,
    )
    assert "42" in answer and "<|" not in answer and "to=self" not in answer
with chat(stream=True) as response:
    parts = []
    for line in response:
        if line.strip() == b"data: [DONE]":
            break
        if line.startswith(b"data: "):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            parts.append(delta.get("content", ""))
    else:
        raise AssertionError("missing stream terminator")
    assert "".join(parts).strip() == answer
print("PASS streaming, reset, nonstreaming and rejection cases")

# Force multiple 512-token prefill chunks, window eviction and sampled decode.
with chat(
    messages=[{"role": "user", "content": (" red" * 2100) + "\nName one color."}],
    temperature=1.0,
    top_k=64,
    top_p=0.95,
    max_tokens=12,
) as response:
    data = json.load(response)
    assert data["usage"]["prompt_tokens"] > 2048
    assert data["usage"]["completion_tokens"] > 1
    print("PASS long prompt and sampling", data["usage"])
