"""What a component's weights are, read from safetensors headers without loading them.

A safetensors file starts with an 8-byte little-endian length and a JSON table
of every tensor's dtype, shape and byte range. That is enough to size a
component at any precision, to tell two copies of an architecture apart, and
to do it without torch.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
}
_FLOATS = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}

# bitsandbytes stores one fp32 absmax per block of 64 weights beside the packed
# 4-bit values, and one fp32 scale per output row for 8-bit.
_NF4_BYTES_PER_PARAM = 0.5 + 4 / 64
_INT8_BYTES_PER_PARAM = 1.0


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offsets: tuple[int, int]

    @property
    def params(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    @property
    def quantizable(self) -> bool:
        """A linear layer's weight, which is what bitsandbytes quantises."""
        lowered = self.name.lower()
        return (len(self.shape) == 2 and lowered.endswith(".weight")
                and "embed" not in lowered and "norm" not in lowered)


def read_header(path: Path) -> list[Tensor]:
    with open(path, "rb") as fh:
        (length,) = struct.unpack("<Q", fh.read(8))
        table = json.loads(fh.read(length))
    return [
        Tensor(name, str(meta["dtype"]), tuple(int(d) for d in meta["shape"]),
               (int(meta["data_offsets"][0]), int(meta["data_offsets"][1])))
        for name, meta in table.items() if name != "__metadata__"
    ]


def files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.safetensors"))


def tensors(directory: Path) -> list[Tensor]:
    return [t for f in files(directory) for t in read_header(f)]


def device_bytes(tensors: Iterable[Tensor], quant: str) -> int:
    """Bytes the tensors occupy once loaded in bf16, with `quant` applied to linear weights."""
    per_param = {"4bit": _NF4_BYTES_PER_PARAM, "fp8": _INT8_BYTES_PER_PARAM}.get(quant)
    total = 0.0
    for t in tensors:
        if per_param is not None and t.quantizable:
            total += t.params * per_param
        elif t.dtype in _FLOATS:
            total += t.params * 2
        else:
            total += t.params * _DTYPE_BYTES.get(t.dtype, 4)
    return int(total)


def largest_file_bytes(directory: Path) -> int:
    """The biggest single shard, at bf16: what one loader step holds in host memory."""
    sizes = [device_bytes(read_header(f), "none") for f in files(directory)]
    return max(sizes, default=0)


_CHUNK = 16 << 20


def fingerprint(directory: Path, cache: Path | None = None, *,
                layers_read: int | None = None) -> str:
    """Identity of a set of weights: every tensor's name, dtype, shape and bytes.

    Tensors are hashed in name order, independent of how they are sharded, and a
    leading `model.` is dropped, so a base model saved alone and inside its LM
    head wrapper compare equal while any change to any weight does not. With
    `layers_read`, decoder layers from that index on are left out: they cannot
    reach the hidden states the caller reads. Reading every byte takes seconds
    for a multi-gigabyte encoder, so the answer is kept in `cache`, keyed by each
    file's resolved path, size and mtime.
    """
    known = cached_fingerprint(directory, cache, layers_read=layers_read)
    if known is not None:
        return known
    located = sorted(
        ((name, t, path) for path in files(directory) for t in read_header(path)
         if not _beyond((name := t.name.removeprefix("model.")), layers_read)),
        key=lambda item: item[0])
    digest = hashlib.sha256()
    handles: dict[Path, Any] = {}
    starts: dict[Path, int] = {}
    try:
        for name, t, path in located:
            digest.update(f"{name}|{t.dtype}|{t.shape}".encode())
            if path not in handles:
                handles[path] = fh = path.open("rb")
                starts[path] = 8 + struct.unpack("<Q", fh.read(8))[0]
            fh = handles[path]
            fh.seek(starts[path] + t.offsets[0])
            remaining = t.offsets[1] - t.offsets[0]
            while remaining > 0:
                block = fh.read(min(_CHUNK, remaining))
                if not block:
                    raise ValueError(f"{path.name} ends inside {t.name}")
                digest.update(block)
                remaining -= len(block)
    finally:
        for fh in handles.values():
            fh.close()
    result = digest.hexdigest()[:16]
    if cache is not None:
        _write_cache(cache, {**_read_cache(cache), _stamp(directory, layers_read): result})
    return result


def cached_fingerprint(directory: Path, cache: Path | None, *,
                       layers_read: int | None = None) -> str | None:
    """The fingerprint `fingerprint` would return, if it is cached; never reads weights."""
    return _read_cache(cache).get(_stamp(directory, layers_read))


def _stamp(directory: Path, layers_read: int | None) -> str:
    return json.dumps([layers_read] + [
        [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in files(directory)])


def _beyond(name: str, layers_read: int | None) -> bool:
    if layers_read is None or not name.startswith("layers."):
        return False
    index = name.split(".", 2)[1]
    return index.isdigit() and int(index) >= layers_read


def _read_cache(cache: Path | None) -> dict[str, str]:
    if cache is None:
        return {}
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _write_cache(cache: Path, known: dict[str, str]) -> None:
    partial: str | None = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cache.parent,
                                         prefix=f".{cache.name}.", delete=False) as fh:
            partial = fh.name
            json.dump(known, fh, indent=1, sort_keys=True)
        os.replace(partial, cache)
    except OSError:
        if partial is not None:
            with contextlib.suppress(OSError):
                os.unlink(partial)
