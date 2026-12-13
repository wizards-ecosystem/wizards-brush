"""One image to a trainable reference set.

A single portrait is re-rendered through reference editing in varied framing,
angle, lighting, clothing and setting, and the renders that pass are varied
again in clothing, setting and light with their pose kept. A render joins the pack only when its
strongest face matches the source face at the face-identity bound; the rest are
reported with their scores and the reason. Rendering and scoring are passed in,
so the selection rule runs without a model and is the same rule either way.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image

from ..generators.identity import SAME_PERSON_MIN

Framing = Literal["close_up", "half_body", "full_body"]


@dataclass(frozen=True)
class Shot:
    label: str
    framing: Framing
    prompt: str


_KEEP = ("Keep the face, hair and features exactly as in the reference image. "
         "Photograph, natural skin texture.")

SHOTS: tuple[Shot, ...] = (
    Shot("front_studio", "close_up",
         "Close-up portrait of the same person looking straight at the camera, neutral "
         "expression, plain grey studio background, soft even light."),
    Shot("three_quarter_smile", "close_up",
         "Close-up of the same person turned three-quarters to the left, smiling, warm "
         "window light, blurred living room behind her."),
    Shot("profile_left", "close_up",
         "Head-and-shoulders side profile of the same person facing left, white wall "
         "behind her, hard afternoon sunlight."),
    Shot("laughing_outdoor", "close_up",
         "Close-up of the same person laughing outdoors in a park, wearing a red knit "
         "sweater, overcast daylight."),
    Shot("serious_night", "close_up",
         "Head-and-shoulders portrait of the same person with a serious expression at "
         "night on a city street, neon signs, cool blue light."),
    Shot("glasses_library", "close_up",
         "Close-up of the same person wearing round glasses in a library, reading lamp "
         "light, bookshelves behind her."),
    Shot("half_cafe", "half_body",
         "Waist-up photo of the same person sitting in a cafe wearing a denim jacket, "
         "holding a cup, morning light."),
    Shot("half_office", "half_body",
         "Waist-up photo of the same person in a navy blazer standing in a modern "
         "office, looking at the camera, fluorescent light."),
    Shot("half_beach", "half_body",
         "Waist-up photo of the same person on a beach at sunset wearing a white linen "
         "shirt, golden backlight, wind in their hair."),
    Shot("half_kitchen", "half_body",
         "Half-body photo of the same person cooking in a kitchen wearing a green apron "
         "over a grey t-shirt, looking down at a pan."),
    Shot("half_snow", "half_body",
         "Waist-up photo of the same person in a black winter coat and scarf on a snowy "
         "street, cold daylight, looking over their shoulder."),
    Shot("half_rain", "half_body",
         "Waist-up photo of the same person holding a transparent umbrella in the rain, "
         "yellow raincoat, evening street lights."),
    Shot("full_street", "full_body",
         "Full-body photo of the same person walking on a city sidewalk in jeans, white "
         "sneakers and a beige trench coat, daylight."),
    Shot("full_park", "full_body",
         "Full-body photo of the same person standing in a park in a blue linen shirt and shorts, "
         "trees behind her, bright sun."),
    Shot("full_studio", "full_body",
         "Full-body photo of the same person standing against a white studio backdrop "
         "in a black turtleneck and grey trousers, even studio light."),
    Shot("full_stairs", "full_body",
         "Full-body photo of the same person sitting on stone steps in a hoodie and "
         "cargo pants, shade, relaxed pose."),
    Shot("full_hiking", "full_body",
         "Full-body photo of the same person hiking on a mountain trail with a "
         "backpack, outdoor gear, cloudy sky."),
    Shot("full_gallery", "full_body",
         "Full-body photo of the same person in elegant burgundy evening wear in an "
         "art gallery, spotlights."),
)


EDITS: tuple[Shot, ...] = (
    Shot("sweater", "close_up",
         "Change only the clothing to a dark green wool sweater. Keep the pose, framing, "
         "expression and background."),
    Shot("street", "close_up",
         "Change only the background to a city street at dusk with soft bokeh lights. Keep "
         "the pose, framing and clothing."),
    Shot("golden", "close_up",
         "Change only the lighting to warm golden-hour sunlight from the side. Keep the "
         "pose, framing, clothing and background."),
    Shot("denim", "close_up",
         "Change only the clothing to a denim jacket over a white t-shirt. Keep the pose, "
         "framing, expression and background."),
    Shot("forest", "close_up",
         "Change only the background to a green forest in soft daylight. Keep the pose, "
         "framing and clothing."),
    Shot("studio", "close_up",
         "Change only the background to a plain grey studio backdrop with soft studio "
         "light. Keep the pose, framing and clothing."),
)


@dataclass
class Render:
    shot: Shot
    seed: int
    similarity: float | None
    image: Image.Image | None = field(default=None, repr=False)
    reason: str = ""

    @property
    def kept(self) -> bool:
        return not self.reason


@dataclass
class Pack:
    source_similarity_bound: float
    renders: list[Render]

    @property
    def kept(self) -> list[Render]:
        return [r for r in self.renders if r.kept]

    @property
    def rejected(self) -> list[Render]:
        return [r for r in self.renders if not r.kept]

    def summary(self) -> dict[str, object]:
        return {
            "bound": self.source_similarity_bound,
            "rendered": len(self.renders),
            "kept": len(self.kept),
            "by_framing": {f: sum(1 for r in self.kept if r.shot.framing == f)
                           for f in ("close_up", "half_body", "full_body")},
            "renders": [{"shot": r.shot.label, "framing": r.shot.framing, "seed": r.seed,
                         "similarity": r.similarity, "kept": r.kept,
                         "reason": r.reason} for r in self.renders],
        }


Renderer = Callable[[list[Image.Image], Shot, int], Image.Image]
Similarity = Callable[[Image.Image, Image.Image], float | None]


def judge(similarity: float | None, bound: float) -> str:
    """Why a render is not kept, or "" when it is."""
    if similarity is None:
        return "no face found to compare"
    if similarity + 1e-9 < bound:
        return f"face similarity {similarity:.3f} is below {bound:.3f}"
    return ""


def reference_pack(source: Image.Image, render: Renderer, similarity: Similarity, *,
                   shots: Sequence[Shot] = SHOTS, edits: Sequence[Shot] = EDITS,
                   seed: int = 1, bound: float = SAME_PERSON_MIN, limit: int = 15,
                   progress: Callable[[int, Render], None] | None = None) -> Pack:
    """Render every shot from the source, then vary the renders that passed.

    Each shot is rendered once from the source. Then each kept render, best
    first, is edited by every entry of `edits`, which change clothing, setting
    or light and keep the pose, until `limit` renders are kept. Every render is
    judged against the source face only, so the source stays the definition of
    the identity.
    """
    renders: list[Render] = []

    def run(shot: Shot, references: list[Image.Image]) -> None:
        image = render(references, shot, seed)
        score = similarity(source, image)
        item = Render(shot, seed, score, image, judge(score, bound))
        renders.append(item)
        if progress is not None:
            progress(len(renders), item)

    for shot in shots:
        run(shot, [source])
    bases = sorted((r for r in renders if r.kept), key=lambda r: -(r.similarity or 0.0))
    for edit in edits:
        for base in bases:
            if sum(1 for r in renders if r.kept) >= limit:
                return Pack(bound, renders)
            assert base.image is not None
            run(Shot(f"{base.shot.label}+{edit.label}", base.shot.framing, edit.prompt),
                [base.image])
    return Pack(bound, renders)


def edit_prompt(shot: Shot) -> str:
    return f"{shot.prompt} {_KEEP}"
