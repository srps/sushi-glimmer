"""Check all FP32 bit patterns, shapes, finite values and token ranks."""

import json
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
out = []
problems = 0
for i, line in enumerate(Path("inputs.jsonl").read_text().splitlines()):
    widths = list(map(len, json.loads(line)))
    row = {"step": i, "widths": widths}
    for key, n, width in (("scores", 4, 202048), ("features", sum(widths), 5 * 6656)):
        a, b = (
            np.load(folder / f"{i}-{name}-{key}.npy", mmap_mode="r").reshape(n, width)
            for name in ("meta", "sushi")
        )
        assert a.dtype == b.dtype == np.float32
        assert np.isfinite(a).all() and np.isfinite(b).all()
        different = int(np.count_nonzero(a.view("u4") != b.view("u4")))
        row[key] = {
            "elements": a.size,
            "different_bits_at": different,
            "max_abs": float(np.abs(a - b).max()),
        }
        problems += different
        if key == "scores":
            row["equal_top"] = int((a.argmax(axis=-1) == b.argmax(axis=-1)).sum())
    out.append(row)
    print(
        folder,
        i,
        widths,
        row["scores"]["different_bits_at"],
        row["features"]["different_bits_at"],
        row["equal_top"],
    )
(folder / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
if problems:
    raise SystemExit(f"{problems} nonidentical float representations")
print(
    "PASS",
    folder,
    len(out),
    "batches",
    sum(r["scores"]["elements"] + r["features"]["elements"] for r in out),
    "values",
)
