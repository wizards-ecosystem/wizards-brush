"""The local GPU's resident components, and the layout of a model in components.

A model is a set of components (transformer, text encoders, VAE) plus small
host-only parts (tokenizer, scheduler). Each weight-bearing component is keyed by
what it is, so two models that name the same component hold one copy of it. A
pipeline is assembled over the resident modules with `cls(**components)`;
nothing is copied or cast.

Torch-free: layouts come from `model_index.json` and safetensors headers, and the
store only holds whatever modules the loader hands it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..engine import weights
from ..engine.families import FamilySpec, by_class
from ..engine.residency import GIB, ComponentKey, Placement, Resident
from .vram import WEIGHT_SUFFIXES

_LOADABLE_LIBRARIES = ("diffusers", "transformers")


@dataclass(frozen=True)
class Part:
    """One weight-bearing component of a model, as the loader will load it."""

    role: str
    library: str
    class_name: str
    directory: Path
    key: ComponentKey
    quant: str
    estimate: int
    transit: int
    shared: bool = False


@dataclass(frozen=True)
class Layout:
    model: str
    snapshot: Path
    pipeline_class: str
    spec: FamilySpec | None
    parts: tuple[Part, ...]
    aux: dict[str, tuple[str, str] | None]
    init_config: dict[str, Any]


def layout(model: str, snapshot: Path, quantized: frozenset[str], quant: str,
           *, fingerprints: Path | None = None) -> Layout:
    """How `model` (cached at `snapshot`) splits into components under `quant`.

    `quantized` names the roles the quantisation applies to; every other
    component loads at bf16. A family's shared text encoder is keyed by its
    encoder model and weight fingerprint instead of the repository, so another
    family's copy of the same weights resolves to the same key. `fingerprints`
    is where those fingerprints are remembered between processes.
    """
    index = json.loads((snapshot / "model_index.json").read_text(encoding="utf-8"))
    pipeline_class = str(index.get("_class_name", ""))
    spec = by_class(pipeline_class)
    parts: list[Part] = []
    aux: dict[str, tuple[str, str] | None] = {}
    init_config: dict[str, Any] = {}
    for role, value in index.items():
        if role.startswith("_"):
            continue
        if not isinstance(value, list):
            if isinstance(value, (bool, int, float, str)):
                init_config[role] = value
            continue
        if len(value) != 2 or value[0] is None or value[1] is None:
            aux[role] = None
            continue
        library, class_name = str(value[0]), str(value[1])
        if library not in _LOADABLE_LIBRARIES:
            raise ValueError(
                f"{model}: model_index.json names {library!r} for its {role}; only "
                f"{' and '.join(_LOADABLE_LIBRARIES)} components are loaded")
        directory = snapshot / role
        if not _has_weights(directory):
            aux[role] = (library, class_name)
            continue
        if not weights.files(directory):
            raise ValueError(
                f"{model}: the {role} weights are not in safetensors format, which the "
                "local engine needs to size and place them; use a safetensors copy of "
                "this model")
        role_quant = quant if role in quantized else "none"
        tensors = weights.tensors(directory)
        encoder = spec.shared_encoder if spec and role == spec.large_text_encoder else None
        if encoder is not None:
            fingerprint = weights.fingerprint(directory, fingerprints,
                                              layers_read=encoder.layers_read)
            key = ComponentKey(encoder.id, role, fingerprint, role_quant)
            class_name = encoder.class_name
        else:
            key = ComponentKey(model, role, snapshot.name, role_quant)
        parts.append(Part(
            role=role, library=library, class_name=class_name, directory=directory, key=key,
            quant=role_quant, estimate=weights.device_bytes(tensors, role_quant),
            transit=weights.largest_file_bytes(directory), shared=encoder is not None))
    return Layout(model, snapshot, pipeline_class, spec, tuple(parts), aux, init_config)


def _has_weights(directory: Path) -> bool:
    return directory.is_dir() and any(
        p.suffix.lower() in WEIGHT_SUFFIXES for p in directory.iterdir() if p.is_file())


@dataclass
class Entry:
    module: Any
    bytes: int
    placement: Placement
    last_used: int


@dataclass
class Assembly:
    """A model whose every component is resident: what a pipeline is built from."""

    model: str
    keys: dict[str, ComponentKey]
    aux: dict[str, Any]
    classes: tuple
    init_config: dict[str, Any]
    placement: Placement
    shared: frozenset[str] = frozenset()
    offload_reason: str = ""
    lora: dict[str, Any] = field(default_factory=dict)
    last_used: int = 0


class Store:
    """Resident components by key, the models assembled over them, and what loads measured."""

    def __init__(self) -> None:
        self.entries: dict[ComponentKey, Entry] = {}
        self.assemblies: dict[str, Assembly] = {}
        self.measured: dict[ComponentKey, int] = {}
        self._clock = 0

    def tick(self) -> int:
        self._clock += 1
        return self._clock

    def residents(self) -> dict[ComponentKey, Resident]:
        return {k: Resident(e.bytes, e.placement, e.last_used) for k, e in self.entries.items()}

    def add(self, key: ComponentKey, module: Any, size: int, placement: Placement) -> None:
        self.entries[key] = Entry(module, int(size), placement, self.tick())
        self.measured[key] = int(size)

    def assemble(self, assembly: Assembly) -> None:
        missing = [k for k in assembly.keys.values() if k not in self.entries]
        if missing:
            raise RuntimeError(f"cannot assemble {assembly.model}: {missing[0]} is not resident")
        self.assemblies[assembly.model] = assembly
        self.touch(assembly.model)

    def touch(self, model: str) -> None:
        assembly = self.assemblies[model]
        now = self.tick()
        assembly.last_used = now
        for key in assembly.keys.values():
            self.entries[key].last_used = now

    def components(self, model: str) -> dict[str, Any]:
        assembly = self.assemblies[model]
        return {**assembly.aux,
                **{role: self.entries[key].module for role, key in assembly.keys.items()}}

    def evict(self, keys: set[ComponentKey] | list[ComponentKey] | tuple[ComponentKey, ...]) -> list[str]:
        """Drop `keys`, every model assembled over one of them, and the adapters those models carried.

        A dropped model's LoRA bookkeeping goes with it, so a component that
        still carries its adapters must go too: a later assembly over it would
        start with empty bookkeeping and inherit the weights.
        """
        doomed = set(keys)
        dropped: list[str] = []
        while True:
            hit = [m for m, a in self.assemblies.items() if doomed & set(a.keys.values())]
            if not hit:
                break
            for model in hit:
                assembly = self.assemblies.pop(model)
                dropped.append(model)
                for role in assembly.lora.get("roles", ()):
                    if role in assembly.keys and role not in assembly.shared:
                        doomed.add(assembly.keys[role])
        for key in doomed:
            self.entries.pop(key, None)
        return dropped

    def clear(self) -> None:
        self.entries.clear()
        self.assemblies.clear()

    def describe(self) -> dict[str, list[dict[str, Any]]]:
        """Resident models and components, most recently used first, for people and agents."""
        assemblies = sorted(self.assemblies.values(), key=lambda a: a.last_used, reverse=True)
        users: dict[ComponentKey, list[str]] = {}
        for assembly in assemblies:
            for key in assembly.keys.values():
                users.setdefault(key, []).append(assembly.model)
        models = [{"model": a.model, "placement": a.placement.value,
                   **({"offload_reason": a.offload_reason} if a.offload_reason else {})}
                  for a in assemblies]
        entries = sorted(self.entries.items(), key=lambda item: item[1].last_used, reverse=True)
        parts = [{"component": str(key), "gb": round(entry.bytes / GIB, 2),
                  "placement": entry.placement.value, "used_by": users.get(key, [])}
                 for key, entry in entries]
        return {"models": models, "components": parts}

    def resident_models(self) -> tuple[str, ...]:
        """Models that would run without a load, most recently used first."""
        ordered = sorted(self.assemblies.values(), key=lambda a: a.last_used, reverse=True)
        return tuple(a.model for a in ordered)
