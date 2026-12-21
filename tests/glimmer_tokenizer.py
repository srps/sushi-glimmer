"""Check Sushi's Glimmer pre-tokenizer against the release tokenizer."""

import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

root = Path(sys.argv[1])
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
result = subprocess.run(
    [sys.argv[2], "glimmer", "--model", root, "--check-tokenizer"],
    capture_output=True,
    check=True,
    text=True,
)
probes = [line.split("\t") for line in result.stderr.splitlines() if line.startswith("probe\t")]
assert len(probes) == 4, result.stderr
for _, text, ids in probes:
    content = json.loads(text)
    expected = tok.encode(content, add_special_tokens=False).ids
    assert ids == "{ " + ", ".join(map(str, expected)) + " }", (content, ids, expected)
    print("PASS", len(expected), "matching token IDs for", text)
