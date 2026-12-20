"""Give Meta's stock MLX worker and the native probe identical token IDs."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tokenizers import Tokenizer


def scenarios(root, extra=False):
    t = Tokenizer.from_file(str(root / "tokenizer.json"))

    def ids(s):
        return t.encode("<|begin_of_text|>" + s, add_special_tokens=False).ids

    g = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 42}
    for i, text in enumerate(
        (
            "The capital of France is",
            "In Python, the function that returns the length of a list is called",
            "The chemical symbol for gold is",
            "December comes after",
            "The first six prime numbers are",
            "The square root of 144 is",
            "A red, green, blue color triplet is often abbreviated as",
            'fn main() {\n    println!("Hello,',
            "In Rust, a Vec<T> is",
            "The result of 5 + 18 is",
            "A água ferve a",
            "La capitale de l'Italie est",
            "春天、夏天、秋天和",
            "Some of the most common password managers on Apple platforms include",
            "To compute the Fibonacci numbers recursively in Python, write:\n\n```python\ndef fib(n):\n    ",
            "The order of the planets, starting at the sun, is Mercury, Venus,",
        )
    ):
        yield f"cloze-{i}", ids(text), g, 12
    for i, prompt in enumerate(
        (
            "Write an idiomatic Rust function to merge sorted iterators.",
            "Count to twenty in English.",
            "What is the capital of Portugal? Answer briefly.",
        )
    ):
        turns = ids("<|start|>user<|message|>" + prompt + "<|eot|><|start|>assistant")
        for mode, params in (
            ("greedy", g),
            ("filtered", dict(g, temperature=1.0, top_k=64, top_p=0.95)),
            ("gumbel", dict(g, temperature=0.75)),
        ):
            yield f"{mode}-{i}", turns, params, 48
    for length in [511, 512, 513, 2560, 3029] + ([507, 508, 509, 1016, 1020, 1021] if extra else []):
        tail = ids("The colors of the French flag are blue, white, and")[1:]
        yield f"length-{length}", [200000] + [1735] * (length - 1 - len(tail)) + tail, g, 5


def oracle(args, output):
    worker = [
        str(args.package / "_native/muse_glimmer_batching_worker"),
        "--pte=" + str(args.pte),
        "--tokenizer=" + str(args.package / "tokenizers/glimmer_1_5"),
        "--backend=mlx",
        "--dflash=true",
        "--dflash_n_draft=7",
        f"--max_sessions={args.concurrency}",
        "--max_session_tokens=131072",
        f"--max_decode_sequences={args.concurrency}",
        f"--max_inflight_requests={args.concurrency}",
        "--prefix_cache_entries=0",
        "--bos_id=200000",
        "--eos_id=200001",
    ]
    if args.no_dflash:
        worker = [x for x in worker if not x.startswith("--dflash")] + ["--dflash=false"]
    if args.q4_1:
        worker.append("--kv_storage=q4_1")
    if args.q4:
        worker.append("--kv_storage=q4_gs32_zpf16")
    env = {
        **os.environ,
        "ET_MLX_ENABLE_HELION_CACHE_KERNELS": "1",
        "ET_MLX_ENABLE_HELION_LINEAR_KERNELS": "1",
    }
    with subprocess.Popen(
        worker, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        assert json.loads(process.stdout.readline())["ready"]
        try:
            for request, (name, ids, policy, n) in enumerate(
                scenarios(args.model, args.extra_boundaries), 1
            ):
                body = dict(
                    op="generate",
                    request_id=request,
                    prompt_segments=[{"ids": ids}],
                    max_new_tokens=n,
                    stop=[],
                    **policy,
                )
                print(json.dumps(body), file=process.stdin, flush=True)
                for line in process.stdout:
                    row = json.loads(line)
                    if "error" in row:
                        raise RuntimeError(row["error"])
                    if row.get("done"):
                        break
                else:
                    raise RuntimeError("worker stopped before done")
                assert row["prompt_tokens"] == len(ids) and not row["reused_prompt_tokens"], name
                expected = row["generated_token_ids"]
                assert len(expected) == row["completion_tokens"] > 0
                print(
                    json.dumps(
                        {
                            "case": name,
                            "ids": ids,
                            "expected": expected,
                            "policy": policy,
                            "limit": n,
                            "concurrency": args.concurrency,
                        }
                    ),
                    file=output,
                    flush=True,
                )
        finally:
            process.stdin.close()
            process.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--pte", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--no-dflash", action="store_true")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--q4", action="store_true")
    cache.add_argument("--q4-1", action="store_true")
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--concurrency", type=int, choices=range(1, 33), default=4)
    parser.add_argument("--extra-boundaries", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        fixtures = args.fixtures or Path(tmp) / "inputs.jsonl"
        with fixtures.open("w") as output:
            oracle(args, output)
        with fixtures.open() as data:
            result = subprocess.run(
                [args.probe, args.model]
                + (["--q4"] if args.q4 else [])
                + (["--q4-1"] if args.q4_1 else [])
                + (["--no-dflash"] if args.no_dflash else []),
                stdin=data,
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(rows) == len(list(scenarios(args.model, args.extra_boundaries)))
        print(result.stdout, end="")
        first = sum(r["same_prefix"] > 0 for r in rows)
        exact = sum(r["exact"] for r in rows)
        print(json.dumps({"cases": len(rows), "first_match": first, "exact": exact}))
        assert [r["case"] for r in rows] == [
            name for name, *_ in scenarios(args.model, args.extra_boundaries)
        ]
        assert first == len(rows)
        errors = [r for r in rows if not r["exact"]]
        assert not errors, errors


if __name__ == "__main__":
    main()
