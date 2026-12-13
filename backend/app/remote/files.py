"""Which job params name files, the one rule the client and the host share.

A top-level param whose name ends in `_path` or `_paths` holds input files
(`image_path`, `image_paths`, `mask_path`, `last_image_path`, `src_path`):
the builders name every file a handler opens that way, so a new input keeps
the rule instead of joining a list. LoRA adapters are named relative to
LORA_DIR in `loras` and, for the detail tool, in `src_meta.loras`.

Pure: the standard library only.
"""
from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

SHA256 = re.compile(r"[0-9a-f]{64}")
_FILE_KEY = re.compile(r"[a-z0-9_]*_paths?")
_DRIVE = re.compile(r"[A-Za-z]:[\\/]")


def is_file_key(key: str) -> bool:
    return bool(_FILE_KEY.fullmatch(key))


def file_values(params: Mapping[str, Any]) -> dict[str, list[str]]:
    """Each file key with the paths it names; empty and null values are left out."""
    out: dict[str, list[str]] = {}
    for key, value in params.items():
        if not is_file_key(key) or value in (None, "", []):
            continue
        items = value if isinstance(value, list) else [value]
        out[key] = [str(item) for item in items]
    return out


def lora_entries(params: Mapping[str, Any]) -> Iterator[tuple[str, list[Any], int]]:
    """(where, the list, index) of every adapter entry the params name."""
    src_meta = params.get("src_meta")
    places: list[tuple[str, Any]] = [("loras", params.get("loras"))]
    if isinstance(src_meta, Mapping):
        places.append(("src_meta.loras", src_meta.get("loras")))
    for where, value in places:
        if isinstance(value, list):
            for index in range(len(value)):
                yield where, value, index


def lora_name(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, Mapping):
        return str(entry.get("path") or entry.get("name") or "").strip()
    return ""


def looks_absolute(text: str) -> bool:
    """A string that names a file by absolute path, as opposed to prose that
    happens to start with a slash ("/imagine a cat" has one part after the root)."""
    if "\n" in text or len(text) > 4096:
        return False
    if _DRIVE.match(text) or text.startswith(("\\\\", "~/")):
        return True
    return text.startswith("/") and len(PurePosixPath(text).parts) > 2


def stray_path(value: Any, where: str = "") -> str | None:
    """The dotted key of the first absolute path in `value`, or None."""
    if isinstance(value, str):
        return where if looks_absolute(value) else None
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = stray_path(item, f"{where}.{key}" if where else str(key))
            if found is not None:
                return found
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            found = stray_path(item, f"{where}[{index}]")
            if found is not None:
                return found
    return None


def safe_lora_name(name: str) -> bool:
    """A relative adapter name with no traversal, no hidden part and a known suffix."""
    if not name or "\\" in name or _DRIVE.match(name) or name.startswith("/"):
        return False
    parts = PurePosixPath(name).parts
    if not parts or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return False
    return PureWindowsPath(name).suffix.lower() == ".safetensors"
