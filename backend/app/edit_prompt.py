"""The prompt an edit model receives: the instruction, which image is which, and the
descriptions of bound subjects.

Pure and deterministic. The user's instruction and each set's profile text
are included verbatim; nothing is paraphrased and no language model is
involved. How each family refers to its images is data:

* FLUX.2 refers to references by number, "image 1"; Black Forest Labs' own
  example is "Use the pose from image 1, the clothing from image 2, the face
  from image 3, and the background from image 4."
* Qwen-Image-Edit-Plus prefixes each image with "Picture N: " inside its text
  encoder (`QwenImageEditPlusPipeline._get_qwen_prompt_embeds`), so "Picture N"
  is the name the model already sees.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .edit_references import BASE

_NOUNS = MappingProxyType({
    "identity": "the person from {ref}",
    "outfit": "the clothing from {ref}",
    "pose": "the pose from {ref}",
    "scene": "the background from {ref}",
    "style": "the style of {ref}",
})
_SUBJECTS = MappingProxyType({
    "identity": "The person",
    "outfit": "The clothing",
    "pose": "The pose",
    "scene": "The setting",
    "style": "The style",
})


@dataclass(frozen=True)
class Phrasing:
    one: str
    many: str
    edit: str = "Edit {ref}: {instruction}"
    nouns: Mapping[str, str] = field(default=_NOUNS)
    other: str = "the {name} reference in {ref}"
    subjects: Mapping[str, str] = field(default=_SUBJECTS)


DEFAULT = Phrasing(one="image {n}", many="images {ns}")
PHRASINGS: Mapping[str, Phrasing] = MappingProxyType({
    "flux2": DEFAULT,
    "qwen": Phrasing(one="Picture {n}", many="Pictures {ns}"),
})


def phrasing(family: str) -> Phrasing:
    return PHRASINGS.get(family, DEFAULT)


def _series(items: Sequence[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?" else f"{text}."


def _refer(words: Phrasing, numbers: Sequence[int]) -> str:
    if len(numbers) == 1:
        return words.one.format(n=numbers[0])
    return words.many.format(ns=_series([str(n) for n in numbers]))


def compose(instruction: str, plan: Sequence[Mapping[str, Any]],
            descriptions: Mapping[str, str], family: str) -> str:
    """The model prompt for `instruction` over the images in `plan`.

    With no reference beyond the base image the instruction is returned
    unchanged, so a plain edit sends exactly what was typed.
    """
    words = phrasing(family)
    by_role: dict[str, list[int]] = {}
    for entry in plan:
        by_role.setdefault(str(entry["role"]), []).append(int(entry["index"]))
    base = by_role.pop(BASE, [])
    if not by_role:
        return instruction
    text = instruction.strip()
    if base:
        ref = _refer(words, base)
        head = (words.edit.format(ref=ref, instruction=text) if text
                else _sentence(words.edit.format(ref=ref, instruction="").rstrip(": ")))
    else:
        head = text
    uses = []
    for role, numbers in by_role.items():
        ref = _refer(words, numbers)
        noun = words.nouns.get(role)
        uses.append(noun.format(ref=ref) if noun is not None
                    else words.other.format(name=role.replace("_", " "), ref=ref))
    parts = [_sentence(head), f"Use {_series(uses)}."]
    for role in by_role:
        described = (descriptions.get(role) or "").strip()
        if described:
            subject = words.subjects.get(role, f"The {role.replace('_', ' ')}")
            parts.append(_sentence(f"{subject}: {described}"))
    return " ".join(part for part in parts if part)
