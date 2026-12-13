"""Write the session host image's requirements from uv.lock, before each build.

The image installs exactly the versions the app is tested with, so there is no
second dependency closure to go stale: this exports `uv.lock` as it stands,
with hashes, for the extras `scripts/setup.sh` installs. Only torch's CUDA build
is left out (torch, torchvision, triton and the `nvidia-*` / `cuda-*` libraries):
the Dockerfile installs those from the cu128 index, because the desktop lock's
cu130 build needs an NVIDIA driver of 580 or newer and rented hosts often have
older ones.

A package in `OFF_INDEX` is written as the URL of its locked linux x86_64 wheel
with that wheel's hash. mediapipe 0.10.14 is the last release that accepts
numpy 2 and it has been removed from PyPI's index, so pip cannot find it by
name; the locked file still downloads, which is how `uv sync` installs it.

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
OFF_INDEX = ("mediapipe",)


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


def image_wheel(name: str, lock: Path = ROOT / "uv.lock") -> tuple[str, str]:
    """The URL and hash of the one locked wheel the image (linux/amd64) installs."""
    package = next(p for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
                   if p["name"] == name)
    wheels = [w for w in package.get("wheels", [])
              if "manylinux" in w["url"] and "x86_64" in w["url"]]
    if len(wheels) != 1:
        sys.exit(f"{name}: expected one locked linux x86_64 wheel, found {len(wheels)}")
    return wheels[0]["url"], wheels[0]["hash"]


def by_url(requirements: str, name: str, url: str, digest: str) -> str:
    """`requirements` with `name`'s pin and hashes replaced by one wheel URL."""
    block = re.compile(rf"^{re.escape(name)}==\S+(?P<marker> ;[^\\\n]*)? \\\n(?:    --hash=\S+(?: \\)?\n)+",
                       re.MULTILINE)
    if not block.search(requirements):
        sys.exit(f"{name} is not in the exported requirements")
    return block.sub(lambda m: f"{name} @ {url}{m.group('marker') or ''} \\\n    --hash={digest}\n",
                     requirements, count=1)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: image_requirements.py OUT")
    out = Path(sys.argv[1])
    subprocess.run(command(out), check=True)
    text = out.read_text(encoding="utf-8")
    for name in OFF_INDEX:
        text = by_url(text, name, *image_wheel(name))
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
