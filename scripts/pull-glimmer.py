"""Fetch and verify the pinned Muse Glimmer 1.5 text release. No conversion."""

import argparse
import hashlib
from pathlib import Path

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
SHARDS = {
    "model-00001-of-00004.safetensors": "86f1da0b23f94cb766313474d805bf10638b0e6fe5506bc3a3562404023b84c5",
    "model-00002-of-00004.safetensors": "2c2ada974242d0d6b67197770fcbe385422a58d6cd1aaa1277f98f2827b3d926",
    "model-00003-of-00004.safetensors": "f2e095e0014e501e72918e99f9c3dbd87198326778285f4b4df0ee9c051a0b03",
}
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "model.safetensors.index.json",
    "packed_quant_config.json",
    "qat_quantization_spec.json",
    "LICENSE",
    "USAGE_POLICY.md",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", type=Path, default=Path.home() / ".sushi/models" / REPO
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[*FILES, *SHARDS],
            local_dir=args.dir,
            max_workers=3,
        )
    for name, expected in SHARDS.items():
        with (args.dir / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise SystemExit(f"SHA-256 mismatch for {name}")
        print(f"{name} OK")
    print(args.dir.resolve())


if __name__ == "__main__":
    main()
