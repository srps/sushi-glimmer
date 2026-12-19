"""Use the installed Muse protocol layer with Sushi's own worker."""

import argparse
import os
from pathlib import Path

import uvicorn
from muse_inference import glimmer
from muse_inference._glimmer_chat import SelectedTemplate, SelectedTemplateChat
from muse_inference._vendor.glimmer import serve_batching
from muse_inference.config import load_settings
from muse_inference.runtime import QueuedRequests

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--context", type=int, default=131072)
parser.add_argument("--concurrency", type=int, default=4)
parser.add_argument("--default-max-tokens", type=int, default=16384)
parser.add_argument("--prefix-cache-entries", type=int, default=8)
parser.add_argument(
    "--prefix-checkpoint-prompt-end", choices=["initial", "every"], default="initial"
)
parser.add_argument("--dflash", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--dflash-n-draft", type=int, choices=range(16), default=7)
parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument(
    "--model",
    type=Path,
    default=Path.home() / ".sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4",
)
parser.add_argument(
    "--kv-storage", choices=["fp16", "fp32", "q4_gs32_zpf16", "q4_1"], default="fp16"
)
opts = vars(parser.parse_args())
root = opts.pop("model").resolve()
vision = opts.pop("vision")
if opts["context"] > 1048576:
    parser.error("context exceeds model limit")
storage = opts.pop("kv_storage")
cfg = load_settings(opts)
flags = glimmer.server_options(root / "config.json", cfg)
flags[flags.index("--worker-bin") + 1] = str(base / "worker")
args = serve_batching._parse_args(
    [*flags, "--api-dialect", "openai", "--evict-idle-sessions"]
)
app = serve_batching.build_app_from_args(
    args,
    template_factory=SelectedTemplate,
    chat_factory=SelectedTemplateChat,
    worker_env={
        **os.environ,
        "SUSHI_STORAGE": storage,
        "SUSHI_VISION": str(int(vision)),
    },
)
uvicorn.run(QueuedRequests(app, cfg.concurrency), host="127.0.0.1", port=cfg.port)
