"""The project version, from one place.

It was declared three times — `pyproject.toml`, `frontend/package.json`, and a
string literal in the FastAPI constructor — and reported nowhere a user could
see it. Three copies of a number that must agree is three chances to ship a
build that misreports itself, and a version nobody can read is a bug report that
starts with "which version?" and stops there.

`pyproject.toml` is the source. Two ways to reach it, because both situations are
real:

* **Installed as a distribution** (a wheel, a `pip install .`): the packaging
  metadata is authoritative and `pyproject.toml` may not be beside us at all.
* **Run from a checkout**, which is how this project is normally used: there is
  no distribution metadata, but `pyproject.toml` is right there.

Falls back to "0.0.0+unknown" rather than raising. Refusing to start because the
version string could not be determined would be an absurd trade.
"""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

UNKNOWN = "0.0.0+unknown"

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@lru_cache(maxsize=1)
def get_version() -> str:
    """The running version. Cached: it cannot change while the process lives."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("wizards-brush")
        except PackageNotFoundError:
            pass
    except ImportError:  # pragma: no cover - importlib.metadata is stdlib
        pass
    try:
        data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
        return str(data["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return UNKNOWN


_ROOT = Path(__file__).resolve().parents[2]
_APP = Path(__file__).resolve().parent
BUILD_FILES = ("uv.lock", "scripts/image_requirements.py", "scripts/check_dependencies.py",
               "docker/remote-gpu/Dockerfile")


def build_inputs() -> list[tuple[str, Path]] | None:
    """What decides what a session host image runs, as (label, path), in digest order:
    the app's Python sources, then what decides its dependencies and the Dockerfile. None
    when one of the latter is missing, as in an installed bundle."""
    items = [(path.relative_to(_APP).as_posix(), path)
             for path in sorted(_APP.rglob("*.py")) if "__pycache__" not in path.parts]
    for name in BUILD_FILES:
        path = _ROOT / name
        if not path.is_file():
            return None
        items.append((name, path))
    return items


@lru_cache(maxsize=1)
def build_id() -> str:
    """Fingerprint of this build: the session host image tag, and what a host
    reports so a client can tell it runs other code. "" when it cannot be
    computed, which turns that comparison off.

    Hashing the sources alone once let a lock-only change keep its image tag,
    which the release workflow then declined to rebuild as already published.
    The Dockerfile copies the lock and itself into the image at these paths, so
    an image fingerprints itself from the same bytes as the checkout.
    """
    import hashlib

    inputs = build_inputs()
    if inputs is None:
        return ""
    digest = hashlib.sha256()
    try:
        for label, path in inputs:
            digest.update(label.encode())
            digest.update(path.read_bytes())
    except OSError:
        return ""
    return digest.hexdigest()[:12]
