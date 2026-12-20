"""Collect raw completions from the unmodified reference service's MLX worker."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

package = Path(sys.argv[1])
model = sys.argv[2]
worker = [
    str(package / "_native/muse_glimmer_batching_worker"),
    f"--pte={model}",
    "--tokenizer=" + str(package / "tokenizers/glimmer_1_5"),
    "--backend=mlx",
    "--dflash=true",
    "--dflash_n_draft=7",
    "--max_sessions=4",
    "--max_session_tokens=131072",
    "--max_decode_sequences=4",
    "--max_inflight_requests=4",
    "--prefix_cache_entries=0",
    "--bos_id=200000",
    "--eos_id=200001",
]
env = dict(
    os.environ,
    ET_MLX_ENABLE_HELION_CACHE_KERNELS="1",
    ET_MLX_ENABLE_HELION_LINEAR_KERNELS="1",
)
prompts = json.loads(Path("4-1.input").read_text())["prompts"]
with subprocess.Popen(
    worker, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
) as p:
    assert json.loads(p.stdout.readline())["ready"]
    for i, (ranks, delays) in enumerate(
        [
            ([0], [0]),
            ([0, 1], [0, 60]),
            ([1, 0], [0, 60]),
            ([0, 1], [0, 0]),
            ([0, 1, 2, 3], [0, 60, 0, 0]),
            ([0, 1, 2, 3], [0, 0, 0, 0]),
        ]
    ):
        events = []
        outputs = {}
        start = time.monotonic()
        payload = ""
        for rank, delay in zip(ranks, delays):
            if delay:
                p.stdin.write(payload)
                p.stdin.flush()
                payload = ""
                time.sleep(delay / 1000)
            args = {
                "op": "generate",
                "request_id": 1 + i * 10 + rank,
                "prompt_segments": [{"ids": prompts[rank]}],
                "max_new_tokens": 256,
                "seed": 42,
                "temperature": 0.0,
                "top_p": 0.95,
                "top_k": 64,
                "stop": [],
            }
            payload += json.dumps(args) + "\n"
        p.stdin.write(payload)
        p.stdin.flush()
        for line in p.stdout:
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            rank = int(event["request_id"]) - 1 - i * 10
            events.append([rank, round(1000 * (time.monotonic() - start), 3)])
            if event.get("done"):
                assert (
                    event["prompt_tokens"] == 168
                    and event["reused_prompt_tokens"] == 0
                    and event["completion_tokens"] == 256
                )
                outputs[rank] = event
                if len(outputs) == len(ranks):
                    break
        else:
            raise RuntimeError("Unexpected EOF")
        print(
            json.dumps(
                {
                    "case": i,
                    "order": ranks,
                    "delays": delays,
                    "events": events,
                    "outputs": outputs,
                }
            ),
            flush=True,
        )
    p.stdin.close()
    p.wait(timeout=30)
