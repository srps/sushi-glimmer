"""Stage only the native MLX SDK. Never import MLX or install a Python runtime."""

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path("lib/glimmer/mlx")
# MLX 0.33 matches the release's attention numerics on the tested M5 Max.
# These archives are a transport for the C++ headers, dylibs and metallib.
WHEELS = {
    26: (
        "ee09bb5d64c33fac8fbd19dbe3ce5af2f97eedd9bf1402ad0fda36cf6dc887f5",
        "a9d7fdb8586e99280ab25e3d9b978a00951f8147e8f23e2cec54c85bbd299fb7",
    ),
    27: (
        "a5bfc218a80489e212fbb80759775671f40faf520176df9369ee72070ef03b6f",
        "badd3decd5bbd9ddd905a6f35e5ac6111a72a43294acd0679b5414ab9dafc6e0",
    ),
}


def read_wheel(name, digest, directory):
    if directory:
        for file in directory.glob(name.replace("-", "_") + "-0.33.0-*.whl"):
            data = file.read_bytes()
            if sha256(data).hexdigest() == digest:
                return data
        raise FileNotFoundError(f"Missing pinned {name} archive under {directory}")
    with urlopen(f"https://pypi.org/pypi/{name}/0.33.0/json", timeout=60) as f:
        urls = json.load(f)["urls"]
    url = next(r["url"] for r in urls if r["digests"]["sha256"] == digest)
    with urlopen(url, timeout=240) as f:
        data = f.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Wrong SDK archive for " + name)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel-dir", type=Path, help="Local MLX and MLX Metal wheels for an offline build"
    )
    args = parser.parse_args()
    if (
        platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or int(platform.mac_ver()[0].split(".")[0]) < 26
    ):
        raise SystemExit("This build requires macOS 26+ on Apple silicon")
    major = min(27, int(platform.mac_ver()[0].split(".")[0]))
    ROOT.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        dest = Path(tmp)
        for name, digest in zip(("mlx", "mlx-metal"), WHEELS[major]):
            with ZipFile(BytesIO(read_wheel(name, digest, args.wheel_dir))) as wheel:
                for path in wheel.namelist():
                    if path.endswith("/"):
                        continue
                    if path.startswith("mlx/include/") or path in (
                        "mlx/lib/libmlx.dylib",
                        "mlx/lib/libjaccl.dylib",
                        "mlx/lib/mlx.metallib",
                    ):
                        output = dest / path[4:]
                    elif path.endswith(".dist-info/licenses/LICENSE"):
                        output = dest / ("LICENSE" if name == "mlx" else "LICENSE.metal")
                    else:
                        continue
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with output.open("wb") as out, wheel.open(path) as source:
                        shutil.copyfileobj(source, out)
        lib = dest / "lib"
        # Stock Sushi also has its own libmlxc pin. Use distinct install names
        # so dyld resolves each C++ ABI to the correct library in the same process.
        for stem in ("libmlx", "libjaccl"):
            path = lib / (stem + "_glimmer.dylib")
            (lib / (stem + ".dylib")).rename(path)
            path.chmod(0o755)
            change = (
                ["-change", "@rpath/libjaccl.dylib", "@loader_path/libjaccl_glimmer.dylib"]
                if stem == "libmlx"
                else []
            )
            subprocess.run(
                ["xcrun", "install_name_tool", "-id", "@rpath/" + path.name, *change, path], check=True
            )
            subprocess.run(["codesign", "-fs", "-", path], check=True)
        for item in ("LICENSE", "LICENSE.metal", "include/mlx/version.h", "lib/mlx.metallib"):
            if not (dest / item).is_file():
                raise SystemExit(f"Missing MLX asset {item}")
        (dest / "release").write_text(f"0.33.0 macOS {major}\n")
        shutil.copytree(dest, ROOT, dirs_exist_ok=True)
    print("Verified and staged native MLX 0.33.0 in", ROOT)


if __name__ == "__main__":
    main()
