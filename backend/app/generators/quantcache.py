"""Pre-quantised components on disk, so a quantised load reads instead of quantising.

Quantising Z-Image-Turbo's transformer and encoder to NF4 on load took 20.6 s
here; reading the same weights already quantised took 6.4 s. The first load of
a quantised component writes it once; later loads read it.

An artifact is named by everything that decides its bytes: the source snapshot
and component, the class it was loaded as, the quantisation settings and the
library versions that wrote it. Its manifest is written last and lists every
file with its size, and the directory appears under its final name only by
rename, so a missing manifest or a size that disagrees means an interrupted or
damaged write. Either is discarded and the component is quantised again.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from importlib import metadata
from pathlib import Path
from typing import Any

from .. import log
from ..config import settings

logger = log.get("quantcache")

MANIFEST = "artifact.json"
_LIBRARIES = ("diffusers", "transformers", "bitsandbytes")


def versions() -> dict[str, str]:
    out = {}
    for name in _LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = ""
    return out


def identity(*, repo: str, component: str, revision: str, class_name: str,
             quant: dict[str, Any]) -> dict[str, Any]:
    return {"repo": repo, "component": component, "revision": revision,
            "class": class_name, "quant": quant, "versions": versions()}


def slug(fields: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]
    name = f"{fields['repo']}-{fields['component']}".replace("/", "--")
    return f"{name}-{digest}"


def root() -> Path:
    return settings.quantized_path


def _manifest(path: Path, fields: dict[str, Any]) -> dict[str, Any] | None:
    try:
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        if manifest["identity"] == fields and manifest["files"] and all(
                (path / name).stat().st_size == size for name, size in manifest["files"].items()):
            return dict(manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def transit_bytes(fields: dict[str, Any]) -> int | None:
    manifest = _manifest(root() / slug(fields), fields)
    if manifest is None:
        return None
    return max((size for name, size in manifest["files"].items()
                if name.endswith(".safetensors")), default=None)


def lookup(fields: dict[str, Any]) -> tuple[Path, int] | None:
    """(directory, measured device bytes) of a complete artifact for `fields`, else None."""
    path = root() / slug(fields)
    if not path.is_dir():
        return None
    manifest = _manifest(path, fields)
    if manifest is None:
        logger.warning("discarding an incomplete or mismatched artifact %s", path.name)
        discard(path)
        return None
    return path, int(manifest.get("device_bytes") or 0)


def discard(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _free_disk(path: Path) -> int | None:
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def write(module: Any, fields: dict[str, Any], device_bytes: int) -> Path | None:
    """Save `module` as the artifact for `fields`. Never raises: a cache that
    cannot be written only means the next load quantises again."""
    from .vram import DISK_RESERVE_BYTES

    target = root() / slug(fields)
    free = _free_disk(root())
    needed = int(device_bytes * 1.1) + DISK_RESERVE_BYTES
    if free is not None and free < needed:
        logger.warning("not caching %s: %.1f GB free, %.1f GB needed", target.name,
                       free / 1024 ** 3, needed / 1024 ** 3)
        return None
    partial = target.with_name(f".{target.name}.partial-{os.getpid()}")
    try:
        discard(partial)
        partial.parent.mkdir(parents=True, exist_ok=True)
        module.save_pretrained(partial, safe_serialization=True)
        files = {p.relative_to(partial).as_posix(): p.stat().st_size
                 for p in partial.rglob("*") if p.is_file()}
        (partial / MANIFEST).write_text(json.dumps(
            {"identity": fields, "files": files, "device_bytes": int(device_bytes)},
            indent=2, sort_keys=True), encoding="utf-8")
        discard(target)
        os.replace(partial, target)
    except Exception as e:  # noqa: BLE001 - the cache is an optimisation
        logger.warning("could not cache %s: %s", target.name, e)
        discard(partial)
        return None
    _prune(target, _prefix(fields))
    return target


def _prefix(fields: dict[str, Any]) -> str:
    return slug(fields).rsplit("-", 1)[0] + "-"


def _prune(kept: Path, prefix: str) -> None:
    """Drop superseded artifacts of the same component and partial writes of dead processes."""
    for other in root().glob(f"{prefix}*"):
        if other != kept and other.is_dir() and other.name[len(prefix):].isalnum():
            discard(other)
    for stale in root().glob(".*.partial-*"):
        with contextlib.suppress(ValueError):
            if not _alive(int(stale.name.rsplit("-", 1)[1])):
                discard(stale)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
