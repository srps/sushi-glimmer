"""Matched HTTP trials against already-running local Glimmer servers.

The caller acquires scripts/gpu-lock.sh. Only one server gets a burst at a
time. Pair order alternates by trial. No prompts or model text in the trace.
"""

import argparse
import concurrent.futures
import ctypes
import datetime
import hashlib
import http.client
import json
import platform
import subprocess
import threading
import time

NAMES = ("merge", "quick", "heap", "bubble", "insertion", "selection", "shell", "radix")


def prompt(slot, padding):
    intro = "This paragraph is context for the task. " * padding
    return (
        intro
        + f"Write a detailed tutorial on implementing {NAMES[slot]} sort in Rust with tests and worked examples."
    )


def process_tree(root):
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True)
    pairs = [tuple(map(int, row.split())) for row in rows.splitlines()]
    result = {root}
    while True:
        more = {p for p, parent in pairs if parent in result} - result
        if not more:
            return sorted(result)
        result.update(more)


def process_memory(pids):
    if platform.system() != "Darwin" or not pids:
        return None, None
    # macOS sys/resource.h, RUSAGE_INFO_V2, ri_phys_footprint. Includes
    # private charged memory, not all file-backed mappings or GPU allocations.
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    data = (ctypes.c_uint64 * 20)()
    total = rss = 0
    for pid in pids:
        if lib.proc_pid_rusage(pid, 2, ctypes.byref(data)) != 0:
            return None, None
        rss += data[8]
        total += data[9]
    return total, rss


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        r = conn.getresponse()
        return json.loads(r.read()) if r.status == 200 else {}
    finally:
        conn.close()


def request(port, slot, padding, n, temperature, seed, barrier, stream):
    params = {
        "model": "glimmer_1_5",
        "messages": [{"role": "user", "content": prompt(slot, padding)}],
        "temperature": temperature,
        "seed": seed,
        "top_p": 0.95,
        "top_k": 64,
        "reasoning_effort": "low",
        "max_tokens": n,
        "stream": stream,
    }
    if stream:
        params["stream_options"] = {"include_usage": True}
    body = json.dumps(params).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    complete = False
    end_reason = usage = first_text = first_frame = None
    answer = []
    reasoning = []
    barrier.wait(timeout=30)
    start = time.monotonic()
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError((resp.status, resp.read()[:500]))
        if stream:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    complete = True
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                if first_frame is None:
                    first_frame = time.monotonic() - start
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    think = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if (text or think) and first_text is None:
                        first_text = time.monotonic() - start
                    answer.append(text)
                    reasoning.append(think)
                    if choice.get("finish_reason"):
                        end_reason = choice["finish_reason"]
        else:
            row = json.load(resp)
            c = row["choices"][0]
            end_reason = c["finish_reason"]
            answer.append(c["message"].get("content") or "")
            reasoning.append(
                c["message"].get("reasoning_content")
                or c["message"].get("reasoning")
                or ""
            )
            usage = row["usage"]
            complete = True
        end = time.monotonic()
    finally:
        conn.close()
    if not (
        usage
        and complete
        and end_reason == "length"
        and usage["completion_tokens"] == n
    ):
        raise AssertionError((complete, end_reason, usage, port))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    if cached or (padding == 0 and usage["prompt_tokens"] != 168):
        raise AssertionError(("unexpected prompt accounting", port, slot, usage))
    if stream and first_text is None:
        raise AssertionError(("no streamed text", port, slot))

    def digest(parts):
        return hashlib.sha256("".join(parts).encode()).hexdigest()

    return {
        "slot": slot,
        "request_sha256": hashlib.sha256(body).hexdigest(),
        "finish_reason": end_reason,
        "start": start,
        "end": end,
        "seconds": end - start,
        "frame_s": first_frame,
        "first_text_s": first_text,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": n,
        "cached_tokens": cached,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        "answer_sha256": digest(answer),
        "reasoning_sha256": digest(reasoning),
    }


class StagedArrival:
    """Secondary control for the admission sequence seen in worker.py.

    The primary simultaneous trial never uses this class. Keep both clients'
    arrival offsets and the entire burst duration, including the stagger.
    """

    def __init__(self, start, port, idx, before):
        self.start = start
        self.port = port
        self.idx = idx
        self.before = before

    def wait(self, timeout):
        self.start.wait(timeout=timeout)
        if self.idx == 0:
            return
        if not self.before:
            # Requests queue while the first prompt runs in the stock worker.
            time.sleep(0.04 + 0.015 * (self.idx - 1))
            return
        # Sushi admits all available prompts at a scheduling boundary. Release
        # each later client during its predecessor's last draft round.
        expected = self.before["draft_calls"] + self.idx + 1
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if metrics(self.port)["draft_calls"] >= expected:
                return
            time.sleep(0.005)
        raise TimeoutError("No DFlash admission point")


def burst(name, port, pids, c, n, temp, seed, padding, stream, staged=False):
    before = metrics(port) if name.startswith("sushi") else {}
    barrier = threading.Barrier(c)
    with concurrent.futures.ThreadPoolExecutor(c) as pool:
        jobs = [
            pool.submit(
                request,
                port,
                i,
                padding,
                n,
                temp,
                seed,
                StagedArrival(barrier, port, i, before) if staged else barrier,
                stream,
            )
            for i in range(c)
        ]
        rows = [f.result() for f in jobs]
    end = max(row["end"] for row in rows)
    start = min(row["start"] for row in rows)
    after = metrics(port) if before else {}
    delta = {
        k: after[k] - before[k]
        for k in (
            "fused_calls",
            "target_calls",
            "fused_rows",
            "target_rows",
            "draft_calls",
            "fused_draft_calls",
            "fused_sdpa",
            "mixed_calls",
            "helion_attention",
            "q4_attention",
            "helion_decoded",
            "sdpa",
            "helion_linear",
            "fallback_linear",
            "proposed",
            "accepted",
            "completed",
            "errors",
            "cancelled",
        )
        if k in before
    }
    if before and (delta["completed"] != c or delta["errors"] or delta["cancelled"]):
        raise AssertionError(("bad server counters", delta))
    if before and c > 1 and before["concurrency"] > 1 and delta["fused_calls"] < 1:
        raise AssertionError("no cross-request target call")
    if (
        before
        and c > 1
        and before["concurrency"] > 1
        and before.get("dflash_n_draft")
        and n > 32
        and not delta["fused_draft_calls"]
    ):
        raise AssertionError("no cross-request draft call")
    if len({r["prompt_tokens"] for r in rows}) != 1:
        raise AssertionError("unequal prompt lengths")
    footprint, rss = process_memory(pids)
    return {
        "engine": name,
        "temperature": temp,
        "seed": seed,
        "concurrency": c,
        "tokens_each": n,
        "padding": padding,
        "prompt_tokens": rows[0]["prompt_tokens"],
        "seconds": end - start,
        "spread_ms": 1000 * (max(r["start"] for r in rows) - start),
        "tps": c * n / (end - start),
        "footprint_bytes_after": footprint,
        "resident_bytes_after": rss,
        "peak_mlx_bytes": after.get("peak_bytes"),
        "delta": delta,
        "requests": rows,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--engine",
        action="append",
        required=True,
        help="NAME:PORT[:PID]. Use a name beginning with sushi for native counters",
    )
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--temperature", type=float, nargs="+", default=[0, 1])
    ap.add_argument(
        "--padding", type=int, default=0, help="repeat a 7-word context sentence"
    )
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--staged",
        action="store_true",
        help="Secondary client-side admission control for stock Muse and native DFlash only",
    )
    args = ap.parse_args()
    if (
        not 0 < min(args.concurrency) <= max(args.concurrency) <= len(NAMES)
        or args.repeats < 1
        or args.tokens < 1
        or args.warmup < 0
    ):
        ap.error("invalid trials or concurrency")
    engines = []
    for value in args.engine:
        name, port, *pid = value.split(":")
        engines.append((name, int(port), process_tree(int(pid[0])) if pid else []))

    if args.staged and (
        {e[0] for e in engines} != {"sushi", "muse"}
        or max(args.concurrency) > 4
        or args.padding
        or args.tokens < 48
        or 0 < args.warmup < 48
    ):
        ap.error(
            "staged control requires Sushi and Muse with <=4 clients, >=48 tokens, no padding"
        )

    def log(**row):
        print(json.dumps(row, separators=(",", ":")), flush=True)

    def now():
        return datetime.datetime.now(datetime.UTC).isoformat()

    log(
        kind="setup",
        time=now(),
        args=vars(args),
        mac=platform.mac_ver()[0],
        pids={n: p for n, _, p in engines},
        settings={n: metrics(port) for n, port, _ in engines if n.startswith("sushi")},
    )
    if args.warmup:
        for c in args.concurrency:
            for e in engines:
                log(
                    kind="warmup",
                    time=now(),
                    **burst(
                        *e,
                        c,
                        args.warmup,
                        0.0,
                        args.seed,
                        args.padding,
                        not args.no_stream,
                        args.staged,
                    ),
                )
    for trial in range(args.repeats):
        for j, temp in enumerate(args.temperature):
            for k, c in enumerate(args.concurrency):
                order = engines if (trial + j + k) % 2 == 0 else list(reversed(engines))
                results = []
                for e in order:
                    row = burst(
                        *e,
                        c,
                        args.tokens,
                        temp,
                        args.seed + trial,
                        args.padding,
                        not args.no_stream,
                        args.staged,
                    )
                    log(kind="trial", time=now(), trial=trial, **row)
                    results.append(row)
                if (
                    len(
                        {
                            tuple(t["request_sha256"] for t in r["requests"])
                            for r in results
                        }
                    )
                    != 1
                ):
                    raise AssertionError("requests differ")
                if len({r["prompt_tokens"] for r in results}) != 1:
                    raise AssertionError("different inputs")
    log(kind="done", time=now())


if __name__ == "__main__":
    main()
