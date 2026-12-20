"""Generate prompt bytes from the installed Muse tokenizer without importing Sushi."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tokenizer_dir", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
m = args.tokenizer_dir
t = AutoTokenizer.from_pretrained(m, local_files_only=True)
cases = []


def test(name, user, **kw):
    msgs = [{"role": "user", "content": user}] if isinstance(user, str) else user
    content = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
    cases.append(
        {
            "name": name,
            "body": {"messages": msgs, **kw},
            "rendered": content,
            "tokens": t.encode(content, add_special_tokens=False),
        }
    )
    print(name, len(cases[-1]["tokens"]))


test(
    "plain",
    "Write a detailed tutorial on implementing merge sort in Rust with tests and worked examples.",
    reasoning_effort="low",
)
test(
    "system",
    [
        {"role": "system", "content": "reasoning effort: 8."},
        {"role": "user", "content": "A <|start|> <image> \n𐀀"},
    ],
)
fn = {
    "name": "weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
test(
    "tool",
    "Call the weather tool for Lisbon.",
    tools=[{"type": "function", "function": fn}],
    reasoning_effort="low",
)
test(
    "tool-response",
    [
        {"role": "user", "content": "Lisbon?"},
        {
            "role": "assistant",
            "reasoning_content": "test",
            "content": "",
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "weather", "arguments": {"city": "Lisbon"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "24 C"},
    ],
    tools=[{"type": "function", "function": fn}],
)
test(
    "format",
    "JSON",
    response_format={"type": "json_schema", "json_schema": {"schema": fn["parameters"]}},
)
test(
    "multi",
    [
        {"role": "developer", "content": "Multilingual"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "What?"},
        {"role": "user", "content": "你好!"},
    ],
    reasoning_effort="medium",
)
test(
    "deferred",
    "Find weather.",
    tools=[
        {
            "type": "namespace",
            "name": "forecast",
            "description": "Cities",
            "defer_loading": True,
            "tools": [fn],
        }
    ],
)
args.output.write_text(json.dumps(cases))
