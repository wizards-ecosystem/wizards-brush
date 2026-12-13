"""Write the non-secret `.env` the Remote GPU image bakes in.

Run via `make remote-gpu-config`, then `make remote-gpu-image`. The image is
this app as a session host; the file holds this install's model slots
(`host_config.deploy_env`), so an image built here serves the same models a
client here resolves. HF_TOKEN and API_TOKEN arrive as deploy-time environment,
which also beats every value in this file.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import host_config


def write_config(path: pathlib.Path) -> None:
    lines = [f"{key}={value}" for key, value in sorted(host_config.deploy_env().items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path} (no secrets; set HF_TOKEN and API_TOKEN at deploy time)")


def main() -> None:
    out = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1
           else ROOT / "docker" / "remote-gpu" / "remote-gpu-config.env")
    write_config(out)


if __name__ == "__main__":
    main()
