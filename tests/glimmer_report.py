"""Independently check the paired SSE benchmark trace and summarize paired rates.

Run with a trace directory argument. Warmups are checked but never timed.
All rates are generated tokens divided by full burst wall time. Use each
matching pair of bursts as the resampling unit, including all slots.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def interval(sample):
    # Percentile interval for the ratio of two pooled rates. With equal
    # per-burst token counts this is simply sum(B seconds)/sum(A seconds).
    if len(sample) < 2:
        return None
    rng = random.Random(42)
    picks = (
        itertools.product(range(len(sample)), repeat=len(sample))
        if len(sample) <= 6
        else (rng.choices(range(len(sample)), k=len(sample)) for _ in range(20000))
    )
    ratios = sorted(
        sum(sample[i][1] for i in p) / sum(sample[i][0] for i in p) for p in picks
    )
    return [ratios[round(q * (len(ratios) - 1))] for q in (0.025, 0.975)]


def validate(burst, settings, initial):
    requests = burst["requests"]
    users = burst["concurrency"]
    cap = burst["tokens_each"]
    name = burst["engine"]
    require(
        len(requests) == users and [r["slot"] for r in requests] == list(range(users)),
        "incomplete burst",
    )
    for r in requests:
        require(
            r["cached_tokens"] == 0 and r["completion_tokens"] == cap,
            "cache or token count",
        )
        require(r["prompt_tokens"] == burst["prompt_tokens"], "prompt length")
        require(math.isclose(r["seconds"], r["end"] - r["start"]), "duration")
        require(r["finish_reason"] == "length", "early stop")
        if not settings["no_stream"]:
            require(
                0 <= r["frame_s"] <= r["first_text_s"] <= r["seconds"],
                "stream timestamp",
            )
        for key in ("request_sha256", "reasoning_sha256", "answer_sha256"):
            require(len(bytes.fromhex(r[key])) == 32, "invalid SHA-256")
    wall = max(r["end"] for r in requests) - min(r["start"] for r in requests)
    require(
        wall > 0
        and math.isclose(wall, burst["seconds"])
        and math.isclose(users * cap / wall, burst["tps"]),
        "wall time",
    )
    if settings.get("staged") and users > 1:
        launches = [r["start"] for r in requests]
        require(
            launches == sorted(launches)
            and max(launches) < min(r["end"] for r in requests),
            "invalid staged arrivals",
        )
        if name == "sushi":
            require(
                burst["delta"]["mixed_calls"] == users - 1, "missed staged admission"
            )
    if name.startswith("sushi"):
        delta = burst["delta"]
        require(
            not delta["cancelled"]
            and not delta["errors"]
            and delta["completed"] == users,
            "server errors",
        )
        require(
            delta["target_rows"] >= users * (cap + burst["prompt_tokens"] - 1),
            "insufficient target rows",
        )
        require(0 <= delta["accepted"] <= delta["proposed"], "draft counters")
        fused = users > 1 and initial["concurrency"] > 1
        require(fused == (delta["fused_calls"] > 0), "unexpected fusion state")
        if delta["draft_calls"] and fused:
            require(delta["fused_draft_calls"] > 0, "missing fused draft")
        require(
            delta["target_calls"] >= delta["fused_calls"]
            and delta["draft_calls"] >= delta["fused_draft_calls"],
            "bad counters",
        )
    return wall


def summarize(bursts):
    reqs = [req for b in bursts for req in b["requests"]]
    total = sum(r["completion_tokens"] for r in reqs)
    elapsed = sum(b["seconds"] for b in bursts)
    rates = [b["tps"] for b in bursts]
    counters = Counter()
    for b in bursts:
        counters.update(b["delta"])
    ttft = [r["first_text_s"] * 1e3 for r in reqs if r["first_text_s"] is not None]

    def peak(key):
        return max((b[key] for b in bursts if b.get(key) is not None), default=None)

    return {
        "requests": len(reqs),
        "tokens": total,
        "seconds": elapsed,
        "tps": total / elapsed,
        "median_tps": statistics.median(rates),
        "min_tps": min(rates),
        "max_tps": max(rates),
        "median_request_s": statistics.median(r["seconds"] for r in reqs),
        "median_first_text_ms": statistics.median(ttft) if ttft else None,
        "last_first_text_ms": max(ttft, default=None),
        "max_start_skew_ms": peak("spread_ms"),
        "max_footprint_after_bytes": peak("footprint_bytes_after"),
        "max_resident_after_bytes": peak("resident_bytes_after"),
        "mlx_peak_bytes": peak("peak_mlx_bytes"),
        "counters": dict(counters),
    }


def report(folder):
    data = (folder / "bursts.jsonl").read_bytes()
    setup, *bursts, done = list(map(json.loads, data.splitlines()))
    require(setup["kind"] == "setup" and done["kind"] == "done", "incomplete trace")
    settings = setup["args"]
    engines = [e.split(":")[0] for e in settings["engine"]]
    require(len(engines) == len(set(engines)) == 2, "need two engines")
    totals = {name: Counter() for name in setup["settings"]}
    warmups = []
    trial = {}
    sequence = []
    last_end = None
    for b in bursts:
        validate(b, settings, setup["settings"].get(b["engine"]))
        start = min(x["start"] for x in b["requests"])
        require(last_end is None or last_end <= start, "overlap between engines")
        last_end = max(x["end"] for x in b["requests"])
        if b["engine"] in totals:
            totals[b["engine"]].update(b["delta"])
        if b["kind"] == "warmup":
            require(
                b["tokens_each"] == settings["warmup"] and not trial,
                "unexpected warmup",
            )
            warmups.append((b["concurrency"], b["engine"]))
            continue
        require(
            b["kind"] == "trial" and b["tokens_each"] == settings["tokens"],
            "unexpected burst",
        )
        k = (b["trial"], b["temperature"], b["concurrency"], b["engine"])
        require(
            k not in trial and b["seed"] == settings["seed"] + b["trial"],
            "duplicate or seed mismatch",
        )
        trial[k] = b
        sequence.append(k)
    require(
        warmups
        == (
            [(c, e) for c in settings["concurrency"] for e in engines]
            if settings["warmup"]
            else []
        ),
        "warmups",
    )
    expected = [
        (i, t, c, e)
        for i in range(settings["repeats"])
        for j, t in enumerate(settings["temperature"])
        for k, c in enumerate(settings["concurrency"])
        for e in (engines if (i + j + k) % 2 == 0 else engines[::-1])
    ]
    require(sequence == expected, "missing or misordered pairs")
    for name, counts in totals.items():
        file = "metrics.json" if name == engines[0] else "control-metrics.json"
        final = json.loads((folder / file).read_bytes())
        initial = setup["settings"][name]
        require(
            initial["native"]
            and final["native"]
            and final["active"] == final["queued"] == 0,
            "server status",
        )
        for key, count in counts.items():
            require(
                final[key] - initial[key] == count, f"unaccounted server counter {key}"
            )
    rows = []
    for t, c in itertools.product(settings["temperature"], settings["concurrency"]):
        groups = [
            [trial[i, t, c, e] for i in range(settings["repeats"])] for e in engines
        ]
        pairs = [(a["seconds"], b["seconds"]) for a, b in zip(*groups, strict=True)]
        stats = [summarize(g) for g in groups]
        exact = 0
        for a, b in zip(*groups, strict=True):
            for x, y in zip(a["requests"], b["requests"], strict=True):
                require(
                    x["request_sha256"] == y["request_sha256"]
                    and x["prompt_tokens"] == y["prompt_tokens"],
                    "unmatched requests",
                )
                exact += int(
                    x["answer_sha256"] == y["answer_sha256"]
                    and x["reasoning_sha256"] == y["reasoning_sha256"]
                )
        ratio = stats[0]["tps"] / stats[1]["tps"]
        rows.append(
            {
                "temperature": t,
                "concurrency": c,
                "prompt_tokens": groups[0][0]["prompt_tokens"],
                "paired_trials": len(pairs),
                "same_output": exact,
                "requests": stats[0]["requests"],
                "engines": dict(zip(engines, stats, strict=True)),
                "ratio": ratio,
                "paired_95": interval(pairs),
                "first_faster": sum(x < y for x, y in pairs),
            }
        )
    return {
        "trace_sha256": hashlib.sha256(data).hexdigest(),
        "start": setup["time"],
        "end": done["time"],
        "engines": engines,
        "settings": settings,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = report(args.folder)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            "T  C  "
            + "  ".join(result["engines"])
            + "   ratio    paired wins   output matches"
        )
        for r in result["rows"]:
            print(
                f"{r['temperature']:g}  {r['concurrency']}  "
                + "  ".join(f"{e['tps']:6.2f}" for e in r["engines"].values())
                + f"  {r['ratio']:5.3f}x   {r['first_faster']}/{r['paired_trials']}    {r['same_output']}/{r['requests']}"
            )
