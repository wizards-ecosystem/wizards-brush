"""What a component's weights are, read from safetensors headers without loading them.

A safetensors file starts with an 8-byte little-endian length and a JSON table
of every tensor's dtype, shape and byte range. That is enough to size a
component at any precision, to tell two copies of an architecture apart, and
to do it without torch.
"""
from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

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


def fingerprint(directory: Path) -> str:
    """Identity of a set of weights: tensor layout plus the bytes of every 1-D tensor.

    The layout separates architectures and sizes; the 1-D tensors (norm scales
    and biases, a few megabytes in all) separate a stock checkpoint from a
    fine-tune of it without reading the gigabytes of matrices. A leading
    `model.` is dropped so a base model saved alone and inside its LM head
    wrapper compare equal.
    """
    located = sorted(
        ((t.name.removeprefix("model."), t, path) for path in files(directory)
         for t in read_header(path)),
        key=lambda item: item[0])
    digest = hashlib.sha256()
    for name, t, path in located:
        digest.update(f"{name}|{t.dtype}|{t.shape}".encode())
        if len(t.shape) == 1:
            with open(path, "rb") as fh:
                (length,) = struct.unpack("<Q", fh.read(8))
                fh.seek(8 + length + t.offsets[0])
                digest.update(fh.read(t.offsets[1] - t.offsets[0]))
    return digest.hexdigest()[:16]
