"""Prepare the M5 Max Metal kernels from the pinned Glimmer export and ExecuTorch.

Build-time only. Read the MLXGraph FlatBuffers using fields from
backends/mlx/serialization/schema.fbs, after verifying the complete export.
The generated files are local build inputs and contain no model weights.
"""

import argparse
import ast
import hashlib
import json
import re
import struct
import urllib.request
from pathlib import Path

ET = "3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574"
PTE = "43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c"
VENDOR = {
    "LICENSE.MIT": ("LICENSE.MIT", "46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603"),
    "json.hpp": (
        "single_include/nlohmann/json.hpp",
        "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63",
    ),
}
FILES = {
    "examples/models/muse-glimmer/vision/preprocess.h": "59dcc915ca6726f778c7de4cdd45a803141479f878aeeb245e8b2da1fb8cd939",
    "examples/models/muse-glimmer/runtime/engine/muse_glimmer_video.mm": "b29c75b6d8d936ef5e1187a59eeea1a63f1e2f05bfac3f09c6689da61d64a5ab",
    "examples/models/muse-glimmer/runtime/engine/muse_glimmer_video.h": "fc7dcf6693fbe99cbbf35a485b0e1fba486031104c2c44550573fff4ef269400",
    "examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_sampling.h": "ccb0f7293923d56ea6f74cee4654eddd36e41d3500a01a7c28867b7d8acff531",
    "examples/models/muse-glimmer/runtime/row_sampling.h": "7ff0e13792777b125fb5a99061615eaa29edaa630667e4f7e483119c23cb38aa",
    "examples/models/muse-glimmer/runtime/engine/sampling.h": "d700499f9a5ff3a6ca4f513190dae221696912f659b245ba09e05e91724c6abe",
    "examples/models/muse-glimmer/runtime/engine/dflash2_sampling.h": "a1b235cbe254810c1484c60f6188e6258257dc9e451b5f39f0c48d3a8d13e981",
    "LICENSE": "c58707ea5d5c0ee17af7e16f1377e4d31ad1533492ab0bf9b87ebd9f718f9e7b",
    "backends/mlx/runtime/MLXCacheKernels.h": "f53560370c5c7e62389fc4da5f837a79d7a0579deff8519053d0570df0aa93c9",
    "backends/mlx/runtime/MLXKVCodec.h": "a6ac4192b77c2632f6e3c7269211bb8a4a4c704620c04a6f8d28b67557c92f4e",
    "examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_bf16_kernels.cpp": "3dddb46b4032d565928909a4fae8ecea08d395855e2db5747b69beee53dbb22d",
    "examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_bf16_kernels.cpp": "bb10b72ea8f52eeb602934746e3ab82924fb29db88d5294a99f4fc6a936da8cd",
    "examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4_kernels.cpp": "b31268497d4cdec9a61aa9fe4e7c6c50a134d608e7abd3a0f1fc78d106c935dd",
    "examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_q4_kernels.cpp": "7e24e568085ee4a77743b4ad88e0bb01d3c18089372204c70f71bff35e1f79ee",
}
OUT = Path(__file__).resolve().parents[1] / "lib/glimmer"


def get(p, fmt="I"):
    return struct.unpack_from("<" + fmt, buf, p)[0]


def field(p, i):
    v = p - get(p, "i")
    o = get(v + 4 + i * 2, "H") if 4 + i * 2 < get(v, "H") else 0
    return p + o if o else 0


def ref(p):
    return p + get(p) if p else 0


def string(p):
    a = ref(p)
    return buf[a + 4 : a + 4 + get(a)].decode() if a else ""


def vector(p, i, fmt=None):
    a = ref(field(p, i))
    if not a:
        return []
    if fmt:
        return list(struct.unpack_from("<" + str(get(a)) + fmt, buf, a + 4))
    return [a + 4 + 4 * j for j in range(get(a))]


def ints(p, i):
    return [
        None if field(a, 2) and get(field(a, 2), "B") else (get(field(a, 0), "q") if field(a, 0) else 0)
        for a in map(ref, vector(p, i))
    ]


def nodes():
    for m in re.finditer(b"MLX0", buf):
        base = m.start() + 20
        root = ref(base)
        for chain in map(ref, vector(root, 7)):
            for inst in map(ref, vector(chain, 0)):
                if get(field(inst, 0), "B") == 126:
                    node = ref(field(inst, 1))
                    yield node


def literal(s):
    return 'R"glimmer(' + s + ')glimmer"'


def cpp(x):
    if isinstance(x, list):
        return "{" + ",".join(map(cpp, x)) + "}"
    if x is None:
        return "0"
    return json.dumps(x)


def generate():
    programs = {}
    for p in nodes():
        name = string(field(p, 0))
        ins = [string(a) for a in vector(p, 7)]
        outputs = [string(a) for a in vector(p, 8)]
        match = re.fullmatch(r"packed_8da4w_helion_n(\d+)_k(\d+)_m(\d+)_l(\d+)", name)
        nax = True
        if match:
            n, k, m, i = map(int, match.groups())
            # The NAX and non-NAX registries reuse export names. Resolve
            # the launch from its operands and namespace the Metal function.
            if (i == 0 and ins[0] == "x") or (i == 1 and ins[0] in ("xq", "w16")):
                nax = False
                name += "_legacy"
            elif m == 16:
                if ins[0] != ["x4", "wpt", "part"][i]:
                    raise ValueError(f"Unknown 16-row kernel {name}")
            elif i or ins[0] not in ("xq", "w16") or not (2 <= m <= 8 or m == 1 and n == 202048):
                raise ValueError(f"Unknown linear {name}")
            key = (n, k, m, i)
        elif name.startswith("packed_int4_linear_"):
            key = (
                0,
                0,
                0,
                {
                    "activation_codes_fp16": 0,
                    "qmv": 1,
                    "quantize_per_token_int8": 2,
                    "prefill_matrix": 3,
                }[name.removeprefix("packed_int4_linear_")],
            )
        else:
            continue
        if (nax, key) in programs:
            continue
        dims = ints(p, 11)
        shapes = []
        for rank in vector(p, 12, "i"):
            shapes.append(dims[:rank])
            dims = dims[rank:]
        programs[nax, key] = ",".join(
            [
                "true" if nax else "false",
                cpp(list(key)),
                cpp(name),
                cpp(ins),
                cpp(outputs),
                literal(string(field(p, 1))),
                literal(string(field(p, 6))),
                cpp(ints(p, 4)),
                cpp(ints(p, 5)),
                cpp(shapes),
                cpp(vector(p, 13, "b")),
            ]
        )
    expected = {True: (53, 41), False: (98, 49)}
    for target, (launches, linears) in expected.items():
        keys = [k for flag, k in programs if flag == target]
        if len(keys) != launches or len({(n, k, m) for n, k, m, _ in keys if n}) != linears:
            raise ValueError(f"Unexpected pipeline registry for NAX={target}")
    if len(programs) != 151:
        raise ValueError(f"Unexpected kernel count: {len(programs)}")
    return "".join(f"add({v});\n" for v in programs.values())


def main():
    global buf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pte",
        type=Path,
        default=Path.home()
        / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-ExecuTorch/blobs"
        / PTE,
    )
    parser.add_argument("--executorch", type=Path)
    parser.add_argument("--vendor-dir", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / ".sushi/models/meta-models/Muse-Glimmer-1.5-30B-INT4",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (path, digest) in VENDOR.items():
        data = (
            (args.vendor_dir / name).read_bytes()
            if args.vendor_dir
            else urllib.request.urlopen(
                f"https://raw.githubusercontent.com/nlohmann/json/v3.12.0/{path}", timeout=90
            ).read()
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(path)
        (OUT / name).write_bytes(data)
    for path, digest in FILES.items():
        data = (
            (args.executorch / path).read_bytes()
            if args.executorch
            else urllib.request.urlopen(
                f"https://raw.githubusercontent.com/pytorch/executorch/{ET}/{path}", timeout=90
            ).read()
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(path)
        (OUT / Path(path).name).write_bytes(data)
    # Keep the grid, Lanczos, 2D RoPE and position helpers. Drop the
    # tensor adapter and unused stb_image_resize dependency.
    raw = (OUT / "preprocess.h").read_text()
    raw = raw[: raw.index("#include <executorch")] + raw[raw.index("#include <cmath>") :]
    raw = raw.replace("using ::executorch::extension::TensorPtr;", "")
    raw = raw[: raw.index("struct VisionInputs")] + raw[raw.index("// Reproduce vision_precompute") :]
    raw = (
        raw[: raw.index("inline std::vector<uint8_t> resize_rgb(")]
        + raw[raw.index("static constexpr int32_t kLanczosA") :]
    )
    raw = (
        raw[: raw.index("} // namespace detail", raw.index("pixel_shuffle_perm("))]
        + "} // namespace detail\n"
        + raw[raw.index("} // namespace muse_glimmer_vision") :]
    )
    (OUT / "preprocess.h").write_text(raw)
    for name in ("muse_glimmer_video.h", "muse_glimmer_video_sampling.h", "muse_glimmer_video.mm"):
        src = (
            (OUT / name)
            .read_text()
            .replace(
                "<executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_vision_runtime.h>",
                '"video_adapter.h"',
            )
        )
        src = re.sub(r"<executorch/examples/models/muse-glimmer/[^>]+/([^/>]+)>", r'"\1"', src)
        (OUT / name).write_text(src)
    # The renderer implements the control flow natively. Read long, invariant
    # training literals from the pinned model, including the exact whitespace.
    template = (args.model / "chat_template.jinja").read_bytes()
    if (
        hashlib.sha256(template).hexdigest()
        != "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
    ):
        raise ValueError("Unexpected Glimmer chat template")
    lines = template.decode().splitlines()
    with (OUT / "prompt.inc").open("w") as out:
        for name, first, last in [
            ("intro", "In this environment", "Here are the functions available"),
            ("examples", "Here are examples", "You can only invoke"),
            ("recipients", "Use the appropriate", '- "commentary"'),
            ("tool", '- "tool"', '- "tool"'),
            ("user", '- "user"', '- "user"'),
        ]:
            strings = []
            for line in lines:
                if not line.strip().startswith("{{- '") or not line.strip().endswith("' -}}"):
                    continue
                expr = line.strip()[4:-4]
                if not strings and not expr.startswith("'" + first):
                    continue
                strings.append(ast.literal_eval(expr))
                if strings[-1].startswith(last):
                    break
            if not strings or not strings[-1].startswith(last):
                raise ValueError(name)
            print("constexpr auto " + name + "=" + literal("".join(strings)) + ";", file=out)
    # Only the Tensor adapter requires the ExecuTorch C++ library. Keep
    # Meta's scalar sampling, radix filters, proposal selection and Gumbel math.
    src = (
        (OUT / "sampling.h").read_text().replace("#include <executorch/extension/tensor/tensor.h>", "")
    )
    src = (
        src[: src.index("inline uint64_t sample_token(")]
        + src[src.index("inline bool accept_with_probability(") :]
    )
    src = src.replace("ET_CHECK_MSG(", "GLIMMER_CHECK(").replace("ET_CHECK(", "GLIMMER_CHECK(")
    check = '#include <stdexcept>\n#define GLIMMER_CHECK(condition, ...) do { if(!(condition)) throw std::runtime_error("Glimmer sampling: " #condition); } while(false)\n'
    (OUT / "sampling.h").write_text(
        src.replace("#pragma once", "#pragma once\n" + check) + "\n#undef GLIMMER_CHECK\n"
    )
    dflash = OUT / "dflash2_sampling.h"
    dflash.write_text(
        dflash.read_text().replace(
            "<executorch/examples/models/muse-glimmer/runtime/engine/sampling.h>", '"sampling.h"'
        )
    )
    row = OUT / "row_sampling.h"
    row.write_text(
        row.read_text()
        .replace("<executorch/examples/models/muse-glimmer/runtime/engine/sampling.h>", '"sampling.h"')
        .replace("#include <executorch/extension/llm/batching/types.h>", '#include "engine.h"')
        .replace("namespace executorch::extension::llm::row_sampling", "namespace glimmer::sampling")
        .replace("batching::SamplingParams", "Sampling")
        .replace("batching::Token", "uint32_t")
        .replace("batching::Position", "int32_t")
    )
    codec = (OUT / "MLXKVCodec.h").read_text()
    with (OUT / "codec.inc").open("w") as out:
        for op in ("Write", "Read"):
            tag = f"kQ4Gs32Zpf16{op}Source"
            src = codec.split(tag + ' = R"(', 1)[1].split(')";', 1)[0]
            print("constexpr const char* " + tag + "=" + literal(src) + ";", file=out)
    with args.pte.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PTE:
            raise ValueError("Expected the pinned Metal INT4 text export")
        f.seek(0)
        buf = f.read(32 << 20)
    (OUT / "linears.inc").write_text(generate())
    print(
        "Verified 41 NAX and 49 non-NAX linear pipelines, 4 fallback programs and 40 cache chains in",
        OUT,
    )


if __name__ == "__main__":
    main()
