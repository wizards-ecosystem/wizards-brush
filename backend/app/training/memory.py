"""Host memory readings for a training run, from /proc. Torch-free."""
from __future__ import annotations

from pathlib import Path

_GIB = 1024 ** 3


def _status_kib(field: str) -> int | None:
    try:
        text = Path("/proc/self/status").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith(f"{field}:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def peak_rss_gb() -> float | None:
    """The process's high-water resident set (VmHWM), in GiB."""
    kib = _status_kib("VmHWM")
    return None if kib is None else round(kib * 1024 / _GIB, 2)


def rss_gb() -> float | None:
    kib = _status_kib("VmRSS")
    return None if kib is None else round(kib * 1024 / _GIB, 2)


def available_gb() -> float | None:
    """MemAvailable from /proc/meminfo, in GiB."""
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            try:
                return round(int(line.split()[1]) * 1024 / _GIB, 2)
            except (IndexError, ValueError):
                return None
    return None
