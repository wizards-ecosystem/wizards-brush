"""Which components to keep, evict and load, and where to place them, before any load.

Plain arithmetic over bytes, so it is decided and tested without a device:
weights still to load, plus the working memory the request needs, plus a fixed
margin, must fit in the device's free memory once least-recently-used
components that this request does not need are evicted. A model that cannot
fit that way is offloaded (its components live in host memory and move to the
device one at a time), which needs room for its largest component instead.
An offloaded model owns the device alone: accelerate's hooks own the placement
of every module of the pipeline they were installed on, so nothing else may be
resident beside it or share its modules.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

GIB = 1024 ** 3

# Held back from every plan: the CUDA context's own growth, allocator
# fragmentation between requests, and estimates that are a little low until the
# first load measures them.
MARGIN_BYTES = 1 * GIB


class Placement(StrEnum):
    GPU = "gpu"
    OFFLOAD = "offload"


class OffloadMode(StrEnum):
    AUTO = "auto"
    ON = "on"
    OFF = "off"


@dataclass(frozen=True, order=True)
class ComponentKey:
    """What a loaded component is. Two models share a component when their keys are equal."""

    source: str
    component: str
    revision: str
    quant: str

    def __str__(self) -> str:
        return f"{self.source}/{self.component}@{self.revision[:8]} [{self.quant}]"


@dataclass(frozen=True)
class Resident:
    bytes: int
    placement: Placement
    last_used: int


@dataclass(frozen=True)
class Plan:
    placement: Placement
    reuse: tuple[ComponentKey, ...]
    load: tuple[ComponentKey, ...]
    evict: tuple[ComponentKey, ...]
    device_need: int
    device_free: int | None
    reason: str


class DoesNotFit(RuntimeError):
    refusal = True


def _gib(n: int) -> str:
    return f"{n / GIB:.1f} GB"


def plan(
    needed: Mapping[ComponentKey, int],
    resident: Mapping[ComponentKey, Resident],
    *,
    free: int | None,
    working: int,
    mode: OffloadMode = OffloadMode.AUTO,
    label: str = "this model",
) -> Plan:
    """The cheapest placement for `needed` (key -> device bytes) given what is resident.

    `free` is the device's free memory now (None when it cannot be read: then
    everything not needed is evicted and the model is placed as `mode` says,
    which is what a single-model loader would do). `working` is the request's
    activation estimate. Raises DoesNotFit with the numbers when no placement fits.
    """
    if mode is not OffloadMode.ON:
        gpu = _gpu_plan(needed, resident, free=free, working=working)
        if gpu is not None:
            return gpu
        required = sum(needed.values()) + working + MARGIN_BYTES
        if mode is OffloadMode.OFF:
            raise DoesNotFit(
                f"{label} needs about {_gib(required)} of GPU memory for this request "
                f"(weights, working memory and a {_gib(MARGIN_BYTES)} margin) and at most "
                f"{_gib(_ceiling(resident, free))} can be freed. LOCAL_OFFLOAD=off forbids CPU "
                "offload; set it to auto to allow it, or choose a smaller size.")
        reason = (f"it needs about {_gib(required)} of GPU memory and at most "
                  f"{_gib(_ceiling(resident, free))} can be freed")
    else:
        reason = "LOCAL_OFFLOAD=on"
    return _offload_plan(needed, resident, free=free, working=working, reason=reason, label=label)


def _ceiling(resident: Mapping[ComponentKey, Resident], free: int | None) -> int:
    on_device = sum(r.bytes for r in resident.values() if r.placement is Placement.GPU)
    return (free or 0) + on_device


def _gpu_plan(
    needed: Mapping[ComponentKey, int], resident: Mapping[ComponentKey, Resident], *,
    free: int | None, working: int,
) -> Plan | None:
    reuse = tuple(sorted(k for k in needed if k in resident
                         and resident[k].placement is Placement.GPU))
    load = tuple(sorted(k for k in needed if k not in reuse))
    offloaded = [k for k, r in resident.items() if r.placement is Placement.OFFLOAD]
    others = sorted(((k, r) for k, r in resident.items()
                     if k not in needed and r.placement is Placement.GPU),
                    key=lambda item: (item[1].last_used, item[0]))
    need = sum(needed[k] for k in load) + working + MARGIN_BYTES
    if free is None:
        return Plan(Placement.GPU, reuse, load, (*offloaded, *(k for k, _ in others)), need,
                    None, "free GPU memory is unknown, so nothing else stays resident")
    available = free
    evicted = list(offloaded)
    for key, row in others:
        if available >= need:
            break
        evicted.append(key)
        available += row.bytes
    if available < need:
        return None
    return Plan(Placement.GPU, reuse, load, tuple(evicted), need, free, "")


def _offload_plan(
    needed: Mapping[ComponentKey, int], resident: Mapping[ComponentKey, Resident], *,
    free: int | None, working: int, reason: str, label: str,
) -> Plan:
    already = bool(needed) and all(
        k in resident and resident[k].placement is Placement.OFFLOAD for k in needed)
    reuse = tuple(sorted(needed)) if already else ()
    evict = tuple(sorted(k for k in resident if k not in reuse))
    load = tuple(sorted(k for k in needed if k not in reuse))
    need = max(needed.values(), default=0) + working + MARGIN_BYTES
    if free is not None:
        available = free + sum(resident[k].bytes for k in evict
                               if resident[k].placement is Placement.GPU)
        if available < need:
            raise DoesNotFit(
                f"{label} cannot run on this GPU even with CPU offload: its largest "
                f"component plus this request's working memory needs about {_gib(need)} and "
                f"{_gib(available)} can be freed. Choose a smaller size or a smaller model.")
    return Plan(Placement.OFFLOAD, reuse, load, evict, need, free, reason)
