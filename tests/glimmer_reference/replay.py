"""Infer admission ticks from a stock worker's event times, then replay only the schedule and prompt ids."""

import json
import subprocess
import sys
from pathlib import Path

model = sys.argv[1]
prompts = json.loads(Path("4-1.input").read_text())["prompts"]
cache = {}
summary = []
for line in Path("worker.jsonl").read_text().splitlines():
    record = json.loads(line)
    events = record["events"]
    order = []
    ticks = []
    group_start = -100
    step = -1
    # At least one full target and one draft forward separate two bursts on
    # this machine. Refuse to certify a replay if the inferred timing is wrong.
    for rank, t in events:
        if t - group_start > 12:
            step += 1
            group_start = t
        if rank not in order:
            order.append(rank)
            ticks.append(step)
    request = {
        "prompts": prompts[: len(order)],
        "arrivals": ticks,
        "limit": 256,
        "order": order,
    }
    key = json.dumps(request)
    out = Path("worker-" + str(record["case"]))
    out.with_suffix(".input").write_text(key)
    if key not in cache:
        result = subprocess.run(
            ["./sushi-rounds", model],
            input=key,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        cache[key] = result.stdout
    raw = cache[key]
    out.with_suffix(".sushi.jsonl").write_text(raw)
    ids = json.loads(raw.splitlines()[-1])["ids"]
    same = []
    for i, actual in enumerate(ids):
        want = record["outputs"][str(i)]["generated_token_ids"]
        if len(want) != 256 or len(actual) != len(want):
            raise ValueError("length mismatch")
        same.append(
            next(
                (
                    j
                    for j, (x, y) in enumerate(zip(want, actual, strict=True))
                    if x != y
                ),
                256,
            )
        )
    summary.append(
        {
            "case": record["case"],
            "order": order,
            "arrivals": ticks,
            "matching_prefixes": same,
        }
    )
    print(summary[-1], flush=True)
Path("worker-replay.json").write_text(json.dumps(summary, indent=2) + "\n")
if len(summary) != 6 or not all(
    all(n == 256 for n in r["matching_prefixes"]) for r in summary
):
    raise SystemExit("Incomplete exact worker replay")
