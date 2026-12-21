"""Black-box HTTP checks for a fresh native server. The contract cases were
captured from muse-inference 0.1.0rc7. Run --contract-only against either
server. The full test requires native concurrency 4, DFlash and no prefix cache.
"""

import argparse
import concurrent.futures
import http.client
import json
import socket
import struct
import threading
import time
from pathlib import Path

CHAT = "/v1/chat/completions"
base = {"model": "glimmer_1_5", "messages": [{"role": "user", "content": "Say OK"}], "max_tokens": 1}


def body(text, n, **params):
    return {
        **base,
        "max_tokens": n,
        "messages": [{"role": "user", "content": text}],
        "reasoning_effort": "low",
        **params,
    }


def fetch(path=CHAT, data=None, method=None, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request(
            method or ("GET" if data is None else "POST"),
            path,
            None if data is None else json.dumps(data),
            {"Content-Type": "application/json"},
        )
        r = conn.getresponse()
        payload = json.load(r)
        if status is not None and status != r.status:
            raise AssertionError((path, status, r.status, payload.get("error")))
        return payload if status is not None else (r.status, payload)
    finally:
        conn.close()


def metrics():
    return fetch("/metrics")


def wait_for(test, timeout=20):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        m = metrics()
        if test(m):
            return m
        time.sleep(0.02)
    raise AssertionError(("timeout", m))


def contract():
    assert fetch("/health")["status"] == "ok"
    assert fetch("/v1/models")["data"][0]["id"] == "glimmer_1_5"
    path = Path(__file__).with_name("glimmer_contract.jsonl")
    count = 0
    failures = []
    for row in map(json.loads, path.read_text().splitlines()):
        status, result = fetch(data={**base, **row["request"]}, status=None)
        actual = (
            status,
            result.get("error", {}).get("code"),
            result.get("usage", {}).get("completion_tokens"),
        )
        expected = (row["status"], row["code"], row["completion"])
        count += 1
        if actual != expected:
            failures.append((row["request"], actual, expected))
    assert not failures, failures
    for action in ("reset", "closed"):
        name = "unused-api-contract"
        path = "/v1/sessions/" + name + ("/reset" if action == "reset" else "")
        for _ in range(2):
            assert fetch(path, method="POST" if action == "reset" else "DELETE") == {
                action: True,
                "session_id": name,
            }
    print(
        "PASS",
        count,
        "request fixtures, health, model listing and idempotent session controls",
        flush=True,
    )


def raw(method, path, headers=None, data=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        c.request(method, path, None if data is None else json.dumps(data), headers or {})
        r = c.getresponse()
        return r.status, r.getheader("Access-Control-Allow-Origin"), r.read()
    finally:
        c.close()


def browser():
    status, cors, _ = raw("OPTIONS", CHAT, {"Origin": "http://example.com"})
    assert (status, cors) == (204, "*"), (status, cors)
    stream = body("Say OK", 4, stream=True)
    status, cors, payload = raw("POST", CHAT, {"Content-Type": "application/json"}, stream)
    assert (status, cors) == (200, "*") and payload.rstrip().endswith(b"data: [DONE]"), (status, cors)
    reset = "/v1/sessions/browser-guard/reset"
    status, cors, _ = raw("OPTIONS", reset, {"Origin": "http://example.com"})
    assert (status, cors) == (204, None), (status, cors)
    assert raw("POST", reset, {"Origin": "http://example.com"})[0] == 403
    assert raw("DELETE", reset[: -len("/reset")], {"Origin": "http://example.com"})[0] == 403
    assert raw("POST", reset, {"Origin": f"http://127.0.0.1:{port}"})[0] == 200
    print("PASS preflight, streaming CORS and same-origin session controls", flush=True)


def visible_stop():
    # This completion quotes the would-be stop in reasoning before it
    # appears in the answer. Exercise the same prompt in both delivery modes.
    data = body(
        "Write the digits 0123456789 and nothing else.",
        256,
        temperature=0,
        seed=42,
        stop=["456"],
        chat_template_kwargs={"current_date": "2026-12-20"},
    )
    result = fetch(data=data)
    choice = result["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "0123"
    assert "456" in choice["message"]["reasoning_content"]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        data.update(stream=True, stream_options={"include_usage": True})
        c.request("POST", CHAT, json.dumps(data), {"Content-Type": "application/json"})
        response = c.getresponse()
        assert response.status == 200
        frames = []
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data: "):
                frames.append(json.loads(line[6:]))
        else:
            raise AssertionError("incomplete SSE")
        choices = [x for frame in frames for x in frame.get("choices", [])]
        assert choices[-1]["finish_reason"] == "stop"
        for key in ("content", "reasoning_content"):
            assert (
                "".join((x.get("delta") or {}).get(key) or "" for x in choices)
                == choice["message"][key]
            )
        assert any(frame.get("usage") for frame in frames)
    finally:
        c.close()
    print("PASS visible stops preserve reasoning in JSON and SSE", flush=True)


def session():
    req = body("Only reply with the number 987.", 128, session_id="resettable", temperature=0)
    res = fetch(data=req)
    replay = fetch(data=req)

    def cached(row):
        return row["usage"]["prompt_tokens_details"]["cached_tokens"]

    assert not cached(res) and cached(replay) == res["usage"]["prompt_tokens"]
    assert "987" in res["choices"][0]["message"]["content"]
    assert res["choices"] == replay["choices"]
    assert fetch("/v1/sessions/resettable/reset", method="POST")["reset"]
    assert cached(fetch(data=req)) == 0
    assert fetch("/v1/sessions/resettable", method="DELETE")["closed"]
    print("PASS isolated session reuse, reset and delete", flush=True)


def cancelled(stream):
    prior = metrics()["cancelled"]
    sid = "disconnect-" + str(int(stream))
    request = body(
        "Write a long complete tutorial on sorting in Rust.", 1024, session_id=sid, stream=stream
    )
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", CHAT, json.dumps(request), {"Content-Type": "application/json"})
    sock = c.sock
    if stream:
        response = c.getresponse()
        assert response.status == 200 and response.readline().startswith(b"data:")
    wait_for(lambda m: m["active"] > 0)
    conflict = fetch(data=body("Unrelated message.", 1, session_id=sid), status=409)
    assert conflict["error"]["code"] == "session_busy"
    # Reset, not shutdown(SHUT_WR). A half-closed client can still read.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    if stream:
        response.close()
    c.close()
    wait_for(lambda m: m["cancelled"] > prior and m["active"] == 0)
    fetch(data=body("This session is available again.", 1, session_id=sid))
    print("PASS disconnect and immediate session release, stream", stream, flush=True)


def concurrent_requests():
    start = metrics()
    barrier = threading.Barrier(4)

    def run(i):
        req = body(
            f"Return only the number {i + 34} plus 20.", 256, session_id=f"arith{i}", temperature=0
        )
        barrier.wait(timeout=20)
        r = fetch(data=req)
        assert str(i + 54) in r["choices"][0]["message"]["content"]
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(4)))
    m = metrics()
    assert m["max_batch"] == 4 and m["fused_calls"] > start["fused_calls"]
    assert m["fused_sdpa"] > start["fused_sdpa"] and m["fused_draft_calls"] > start["fused_draft_calls"]
    print("PASS four concurrent answers, shared target/draft calls and grouped SDPA", flush=True)
    start = m
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        long = pool.submit(fetch, data=body("Write a complete tutorial on Rust memory lifetimes.", 192))
        wait_for(lambda m: m["draft_calls"] >= start["draft_calls"] + 2 and m["active"] == 1)
        short = fetch(data=body("abc " * 720 + "End with a period.", 9))
        assert short["usage"]["completion_tokens"] == 9
        assert long.result()["usage"]["completion_tokens"] == 192
    m = metrics()
    assert m["mixed_calls"] > start["mixed_calls"] and m["errors"] == start["errors"]
    print(
        "PASS continuous admission, mixed prefill and verification with separate output caps",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port", type=int)
    ap.add_argument("--contract-only", action="store_true")
    args = ap.parse_args()
    port = args.port
    contract()
    visible_stop()
    if not args.contract_only:
        browser()
        session()
        cancelled(False)
        cancelled(True)
        concurrent_requests()
        print(json.dumps(metrics(), sort_keys=True))
