"""Which family a model belongs to, and on what evidence.

The class name in a cached `model_index.json` decides. The repository name is
consulted when no index can be read, and the answer says so. A class no family
registers contradicts a name that points at a registered family, so that model
is unknown; a name pointing at a family with no specification here (a video
model) keeps its key. This never touches the network: a model that has not been
downloaded is identified by its name until it has been.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from ..config import settings
from ..model_sources import revision_for
from .families import FamilySpec, Operation, by_class, by_id, guess_from_name


class Evidence(StrEnum):
    CLASS_NAME = "class_name"
    NAME_GUESS = "name_guess"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Identification:
    model_id: str
    family: str
    evidence: Evidence
    spec: FamilySpec | None = None
    pipeline_class: str = ""

    def allows(self, operation: Operation) -> bool:
        """False only when a known family lacks the operation; an unknown one may try."""
        return self.spec is None or self.spec.can(operation)


_OPERATION_WORDS = {
    Operation.TEXT_TO_IMAGE: "text-to-image",
    Operation.IMAGE_TO_IMAGE: "image-to-image",
    Operation.INPAINT: "inpainting",
    Operation.REFERENCE_EDIT: "reference editing",
    Operation.CONTROL: "ControlNet",
}


def refusal(identification: Identification, operation: Operation) -> str:
    """The message for a model asked to do what its family cannot."""
    label = identification.spec.label if identification.spec else identification.family
    name = identification.model_id.rsplit("/", 1)[-1]
    return (f"{name} is a {label} model, and Diffusers has no {_OPERATION_WORDS[operation]} "
            f"pipeline for {label}. Choose another model for this job.")


_CLASS_CACHE: dict[tuple[str, str | None], str] = {}


def _declared_class(model_id: str) -> str:
    """The `_class_name` from a local `model_index.json`, or "" when none is readable."""
    revision = revision_for(model_id)
    key = (model_id, revision)
    if key in _CLASS_CACHE:
        return _CLASS_CACHE[key]
    path = _index_path(model_id, revision)
    if path is None:
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    name = data.get("_class_name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not name:
        return ""
    _CLASS_CACHE[key] = name
    return name


def _index_path(model_id: str, revision: str | None) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    try:
        found = try_to_load_from_cache(model_id, "model_index.json",
                                       cache_dir=settings.hf_hub_path, revision=revision)
    except (ValueError, OSError):
        return None
    return Path(found) if isinstance(found, str) else None


def for_model(model_id: str) -> Identification:
    model_id = (model_id or "").strip()
    if not model_id:
        return Identification(model_id, "unknown", Evidence.UNKNOWN)
    declared = _declared_class(model_id)
    if declared:
        spec = by_class(declared)
        if spec is not None:
            return Identification(model_id, spec.id, Evidence.CLASS_NAME, spec, declared)
        named = guess_from_name(model_id)
        if named == "unknown" or by_id(named) is not None:
            return Identification(model_id, "unknown", Evidence.UNKNOWN,
                                  pipeline_class=declared)
        return Identification(model_id, named, Evidence.NAME_GUESS, pipeline_class=declared)
    guess = guess_from_name(model_id)
    if guess == "unknown":
        return Identification(model_id, "unknown", Evidence.UNKNOWN)
    return Identification(model_id, guess, Evidence.NAME_GUESS, by_id(guess))


def family_key(model_id: str) -> str:
    """The family key for a model id, "unknown" when there is no evidence."""
    return for_model(model_id).family


def clear_cache() -> None:
    _CLASS_CACHE.clear()
