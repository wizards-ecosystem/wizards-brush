"""Construct every optional detector the app uses and run each once on a blank image.

An import proves nothing about a native graph: mediapipe 0.10.14 imported cleanly
on protobuf 5.29.6 while its face detector could not parse its own graph. Weights
are the app's own pinned ones (WEIGHTS_DIR at their SHA-256, the Hugging Face cache
at the reviewed revision), fetched if absent; offline, a check whose files are not
cached fails saying so and naming them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.generators.control_pre import ANNOTATOR_FILES


def _versions() -> str:
    import torch

    protobuf_version = tuple(int(part) for part in version("protobuf").split(".")[:3])
    if protobuf_version < (5, 29, 6):
        raise RuntimeError(f"protobuf {version('protobuf')} is vulnerable; need >=5.29.6")
    if version("setuptools") != "84.2.1":
        raise RuntimeError(f"expected security-tested setuptools 84.2.1, got {version('setuptools')}")
    if not torch.__version__.startswith("2.11.0"):
        raise RuntimeError(f"expected the pinned torch 2.11.0 runtime, got {torch.__version__}")
    return (f"protobuf {version('protobuf')}, setuptools {version('setuptools')}, "
            f"torch {torch.__version__}")


def _blank():
    from PIL import Image

    return Image.new("RGB", (256, 256), (128, 128, 128))


def _weights[T](name: str, load: Callable[[], T]) -> T:
    try:
        return load()
    except OSError as e:
        raise RuntimeError(f"{name} is not in WEIGHTS_DIR and could not be downloaded "
                           f"({type(e).__name__}: {e})") from e


def _detailer(target: str) -> Callable[[], str]:
    def run() -> str:
        from backend.app.generators import detailer, identity

        def detect() -> list[tuple[int, int, int, int]]:
            return detailer.detect_regions(_blank(), (target,))

        found = _weights(identity.YUNET_FILE, detect) if target == "face" else detect()
        return f"{len(found)} region(s) on a blank image"
    return run


def _sface() -> str:
    import numpy as np

    from backend.app.generators import identity

    recognizer = _weights(identity.SFACE_FILE, identity._recognizer)
    feature = recognizer.feature(np.zeros((112, 112, 3), dtype=np.uint8))
    return f"{np.asarray(feature).size}-value embedding"


def _canny() -> str:
    from backend.app.generators import control_pre

    return f"{control_pre._canny(_blank()).size} map"


def _control(mode: str) -> Callable[[], str]:
    def run() -> str:
        from backend.app.generators import control_pre

        control_pre._aux(_blank(), mode)
        return (f"{control_pre.detector_class(mode).__name__} from "
                f"{control_pre.annotator_dir(mode).name[:12]}")
    return run


CHECKS: list[tuple[str, Callable[[], str]]] = [
    ("pinned versions", _versions),
    ("detailer face (YuNet)", _detailer("face")),
    ("detailer hand (mediapipe)", _detailer("hand")),
    ("identity embedding (SFace)", _sface),
    ("control canny (OpenCV)", _canny),
    *((f"control {mode} (controlnet_aux; needs {', '.join(files)})", _control(mode))
      for mode, files in ANNOTATOR_FILES.items()),
]


def main() -> int:
    failed = 0
    for name, check in CHECKS:
        try:
            print(f"ok    {name}: {check()}")
        except Exception as e:  # noqa: BLE001 - every failure is reported, then the run fails
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {' '.join(str(e).split())[:300]}")
    if failed:
        print(f"optional processors: {failed} of {len(CHECKS)} checks FAILED")
        return 1
    print("optional processors OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
