"""Training captions: describe what may change, leave out who the person is.

An adapter learns whatever its captions do not explain. So a caption names the
clothing, setting, lighting, pose and expression, which should stay promptable,
and drops the fixed traits (hair, eyes, skin, age, build) the adapter is meant
to absorb, then puts the trigger token where the person is first named.
`shape` is pure; `describe` runs the Florence-2 captioner the app already
ships, on the CPU.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CLASS_WORDS = ("woman", "man", "girl", "boy", "lady", "person")
_SUBJECT = re.compile(r"\b(?:an?|the)\s+((?:[\w-]+\s+){0,2}?)(woman|man|girl|boy|lady|person)\b",
                      re.IGNORECASE)
_TRAIT_NOUNS = (r"hair|haircut|bangs|fringe|ponytail|bun|braids?|curls|eyes|eyebrows|"
                r"eyelashes|skin|complexion|freckles|face|cheekbones|lips|nose|beard|"
                r"moustache|mustache|stubble|features")
_WITH_TRAIT = re.compile(
    rf",?\s*\bwith\s+(?:[\w-]+\s+){{0,4}}(?:{_TRAIT_NOUNS})\b(?:\s+and\s+(?:[\w-]+\s+){{0,4}}"
    rf"(?:{_TRAIT_NOUNS})\b)*", re.IGNORECASE)
_TRAIT_SENTENCE = re.compile(
    rf"^(?:(?:she|he|they)\s+(?:has|have)\s+(?:[\w-]+\s+){{0,4}}|(?:her|his|their)\s+"
    rf"(?:[\w-]+\s+){{0,3}})(?:{_TRAIT_NOUNS})\b", re.IGNORECASE)
_CLAUSE = re.compile(r",?\s+and\s+(?=(?:is|are|has|have|wears|holds)\b)", re.IGNORECASE)
_PRONOUN = re.compile(r"^(she|he|they)\b", re.IGNORECASE)
_TRAIT_WORDS = re.compile(
    r"\b(?:young|old|older|middle-aged|elderly|teenage|adult|beautiful|attractive|pretty|"
    r"handsome|blonde?|brunette|redhead(?:ed)?|"
    r"ginger|dark-haired|fair-haired|light-haired|long-haired|short-haired|curly-haired|"
    r"fair-skinned|dark-skinned|light-skinned|pale|tanned|freckled|slim|slender|thin|"
    r"petite|curvy|chubby|plump|muscular|asian|caucasian|african|hispanic|latina|latino|"
    r"european|white|black)\s+(?=(?:young\s+|middle-aged\s+)?(?:woman|man|girl|boy|lady|"
    r"person)\b)", re.IGNORECASE)
_LEAD_IN = re.compile(r"^(?:the|this)\s+image\s+(?:shows|depicts|is of|features)\s+",
                      re.IGNORECASE)


@dataclass
class Shaped:
    text: str
    class_word: str
    removed: list[str] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _without_trait_clauses(sentence: str, removed: list[str]) -> str:
    """`sentence` without its clauses about fixed traits ("She has brown hair and
    is wearing a coat." keeps "She is wearing a coat.")."""
    first, *rest = _CLAUSE.split(sentence.rstrip("."))
    pronoun = _PRONOUN.match(first)
    if not pronoun or not rest:
        if _TRAIT_SENTENCE.match(sentence):
            removed.append(sentence)
            return ""
        return sentence
    subject = pronoun.group(1)
    kept = []
    for index, clause in enumerate([first, *rest]):
        whole = clause if index == 0 else f"{subject} {clause}"
        if _TRAIT_SENTENCE.match(whole):
            removed.append(whole)
        else:
            kept.append(clause)
    if not kept:
        return ""
    if kept[0] is not first:
        kept[0] = f"{subject} {kept[0]}"
    return " and ".join(kept) + "."


def shape(raw: str, trigger: str, class_word: str = "") -> Shaped:
    """`raw` with identity traits removed and the trigger in front of the subject."""
    removed: list[str] = []
    kept: list[str] = []
    for sentence in _sentences(_LEAD_IN.sub("", " ".join(raw.split()))):
        sentence = _without_trait_clauses(sentence, removed)
        if not sentence:
            continue
        for pattern in (_WITH_TRAIT, _TRAIT_WORDS):
            while matches := list(pattern.finditer(sentence)):
                removed += [m.group(0).strip(" ,") for m in matches]
                sentence = pattern.sub("", sentence)
        sentence = re.sub(r"\s+,", ",", re.sub(r"\s{2,}", " ", sentence)).strip()
        if sentence:
            kept.append(sentence)
    text = " ".join(kept)
    found = _SUBJECT.search(text)
    noun = (found.group(2).lower() if found else "") or class_word or "person"
    if found:
        text = text[:found.start()] + f"{found.group(1)}{trigger} {noun}" + text[found.end():]
    else:
        text = f"a photo of {trigger} {noun}. {text}".strip()
    if not text.startswith(trigger):
        text = text[:1].upper() + text[1:]
    return Shaped(text, noun, removed)


def describe(image: object) -> str | None:
    """A detailed Florence-2 caption, or None when the captioner is unavailable."""
    from ..enrichment import generate_caption

    return generate_caption(image, task="<MORE_DETAILED_CAPTION>")
