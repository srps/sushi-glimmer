"""Check Sushi against the release's own template and tokenizer."""

import re
import subprocess
import sys
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

root = Path(sys.argv[1])
template = (root / "chat_template.jinja").read_text()
# Generation blocks annotate spans only, so bare Jinja can omit those tags.
template = template.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
prompt = jinja2.Template(template).render(
    messages=[{"role": "user", "content": "Hello!"}],
    add_generation_prompt=True,
    bos_token="<|begin_of_text|>",
    current_date=None,
)
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
result = subprocess.run(
    [sys.argv[2], "glimmer", "--model", root, "--check-tokenizer"],
    capture_output=True,
    check=True,
    text=True,
)
sequences = re.findall(r"\{ ([0-9, ]+) \}", result.stderr)
assert len(sequences) == 2, result.stderr
for ids, content in zip(
    sequences, ["XMLHttpRequest john's Café 1234567 русский 東京 🐈!\n", prompt]
):
    expected = tok.encode(content, add_special_tokens=False).ids
    assert list(map(int, ids.split(", "))) == expected, (ids, expected)
    print("PASS", len(expected), "matching token IDs")
