"""Build the same 168-token Rust prompts used in the long SSE trial."""

import json
from pathlib import Path

import muse_inference
from transformers import AutoTokenizer

package = Path(muse_inference.__file__).parent
t = AutoTokenizer.from_pretrained(
    package / "tokenizers/glimmer_1_5", local_files_only=True
)
prompts = []
for sort in ("merge", "quick", "heap", "bubble"):
    msg = f"Write a detailed tutorial on implementing {sort} sort in Rust with tests and worked examples."
    text = t.apply_chat_template(
        [{"role": "user", "content": msg}],
        add_generation_prompt=True,
        tokenize=False,
        reasoning_effort="low",
    )
    ids = t.encode(text, add_special_tokens=False)
    assert len(ids) == 168
    prompts.append(ids)
for count, first in ((1, 1), (2, 2), (2, 1), (4, 3), (4, 1)):
    # With a single leader, 3 * 168 + 1 rows fit on the next tick.
    record = {
        "limit": 256,
        "prompts": prompts[:count],
        "order": list(range(count)),
        "arrivals": [0] * first + [1] * (count - first),
    }
    Path(f"{count}-{first}.input").write_text(json.dumps(record))
