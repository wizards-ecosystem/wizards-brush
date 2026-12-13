"""Write the session host image's requirements from uv.lock, before each build.

The image installs exactly the versions the app is tested with, so there is no
second dependency closure to go stale: this exports `uv.lock` as it stands,
with hashes, for the extras `scripts/setup.sh` installs. Only torch's CUDA build
is left out (torch, torchvision, triton and the `nvidia-*` / `cuda-*` libraries):
the Dockerfile installs those from the cu128 index, because the desktop lock's
cu130 build needs an NVIDIA driver of 580 or newer and rented hosts often have
older ones.

Run by `make remote-gpu-requirements` with the project's pinned uv on PATH; the
output is gitignored and is always derived from the committed lock and this file.

Usage: python scripts/image_requirements.py OUT
"""
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = ("faces", "detailer", "rife", "control")
CUDA_SIDE = re.compile(r"^(torch|torchvision|triton|nvidia-.+|cuda-.+)$")


def cuda_side(lock: Path = ROOT / "uv.lock") -> list[str]:
    """The locked packages the torch install owns."""
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    return sorted(p["name"] for p in packages if CUDA_SIDE.match(p["name"]))


def command(out: Path) -> list[str]:
    args = ["uv", "export", "--frozen", "--no-header", "--format", "requirements-txt",
            "--no-emit-project",
            "--no-default-groups", "--project", str(ROOT), "--output-file", str(out)]
    for extra in EXTRAS:
        args += ["--extra", extra]
    for name in cuda_side():
        args += ["--no-emit-package", name]
    return args


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: image_requirements.py OUT")
    subprocess.run(command(Path(sys.argv[1])), check=True)


if __name__ == "__main__":
    main()
