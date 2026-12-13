"""What a backend is, and what we are allowed to ask one.

A *backend* is a place a job can run: the local GPU, or an operator-controlled
Remote GPU service reached through an authenticated tunnel. Both run our code, so
we own the parameter names, the model ids and the feature list. Jobs themselves
run through the queue's lanes; this interface only describes each place.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class BackendKind(str, Enum):
    local = "local"
    remote = "remote"


@dataclass(frozen=True)
class Health:
    """Whether a backend can take work right now, and what it is holding.

    `connected=False` with an empty `features` means *unknown*, not
    *unsupported*. Callers must fall back to configured capability rather than
    hiding controls the user is about to need — which is the mistake that once
    made the UI offer speed mode against a session whose Lightning LoRA had
    never loaded.
    """
    connected: bool
    reason: str = ""                       # why not, when not connected
    device: str = ""                       # "NVIDIA RTX 4080, 16 GB", "A100 40 GB"
    build: str = ""                        # fingerprint of the code it is running
    build_stale: bool = False              # that build is older than ours
    queue_depth: int = 0
    disk_free_gb: float | None = None
    vram_gb: float | None = None               # the card's total
    vram_used_gb: float | None = None          # what it holds right now, when reported
    features: frozenset[str] = frozenset()
    models_loaded: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelInfo:
    """One model, as a backend reports it."""
    id: str                                # "Tongyi-MAI/Z-Image-Turbo"
    label: str = ""
    kind: str = "image"                    # image | video
    ready: bool = False                    # weights present and loadable now
    status: str = "absent"                 # ready | partial | absent | unknown
    size_gb: float | None = None
    family: str = "unknown"                # from modelprobe, for LoRA matching


class Backend(Protocol):
    """Somewhere a job can run, as it describes itself."""

    id: str
    label: str
    kind: BackendKind

    def health(self) -> Health: ...

    def catalog(self) -> list[ModelInfo]:
        """Models this backend can run."""
        ...

    def features(self) -> frozenset[str]:
        """Capability names the UI gates controls on. Empty means unknown."""
        ...
