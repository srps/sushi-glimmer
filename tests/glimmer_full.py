"""Live checks for sushi-glimmer with default settings and empty prefix cache."""

import base64
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

base = "http://127.0.0.1:" + sys.argv[1]


def chat(content, **kw):
    body = {
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 512,
        "reasoning_effort": "low",
        "temperature": 0,
        **kw,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        if kw.get("stream"):
            chunks = []
            for line in r:
                if line.strip() == b"data: [DONE]":
                    return "".join(chunks)
                if line.startswith(b"data: "):
                    for choice in json.loads(line[6:])["choices"]:
                        chunks.append(choice["delta"].get("content") or "")
            raise AssertionError("incomplete SSE")
        return json.load(r)


def message(r):
    return r["choices"][0]["message"]


def arithmetic(i):
    result = chat(f"Reply only with the result of {i}+20.", session_id=f"probe{i}")
    assert str(i + 20) in message(result)["content"]


with ThreadPoolExecutor(2) as pool:
    list(pool.map(arithmetic, [17, 31]))
prompt = "Reply with only the word hello."
one = chat(prompt, session_id="greeting")
two = chat(prompt, session_id="greeting")
assert (
    two["usage"]["prompt_tokens_details"]["cached_tokens"]
    == one["usage"]["prompt_tokens"]
)
assert message(one)["content"] == message(two)["content"] == chat(prompt, stream=True)
print("PASS sessions, prefix reuse, SSE", flush=True)
tools = [
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
result = chat("Call the weather tool for Lisbon.", tools=tools)
call = message(result)["tool_calls"][0]["function"]
assert call["name"] == "weather" and json.loads(call["arguments"])["city"] == "Lisbon"
assert (
    "3"
    not in message(chat("Write a list of numbers from 1 to 10.", stop=["3"]))["content"]
)
print("PASS tools and stop", flush=True)
for color in ("red", "blue"):
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    result = chat(
        [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "What is the dominant color? Answer in one word."},
        ]
    )
    assert color in message(result)["content"].lower()
print("PASS image inputs", flush=True)
if len(sys.argv) > 2:
    with open(sys.argv[2], "rb") as f:
        url = "data:video/mp4;base64," + base64.b64encode(f.read()).decode()
    result = chat(
        [
            {"type": "video_url", "video_url": {"url": url}},
            {"type": "text", "text": "What color is the video? One word."},
        ]
    )
    assert "green" in message(result)["content"].lower()
    print("PASS green MP4", flush=True)
