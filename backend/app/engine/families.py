"""Model families as data: what an architecture is and what Diffusers can do with it.

A family is identified by the `_class_name` a repository declares in its
`model_index.json`, never by the repository's name. Everything here is plain
data so the registry, routers and tests can ask about a model without importing
torch or diffusers; the loader turns the class names into classes.

`id` is the family key the rest of the app already uses and persists (resource
rows, sizing rows, adapter fingerprints), so it must not be renamed. "flux2"
names FLUX.2 klein here. Adapter fingerprints give every FLUX.2 adapter that
key, including ones for other FLUX.2 sizes that do not fit klein, because
tensor names alone do not tell them apart.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal


class Operation(StrEnum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"
    REFERENCE_EDIT = "reference_edit"
    CONTROL = "control"


_REQUIRED_FOR: dict[str, Operation] = {
    "text_to_image": Operation.TEXT_TO_IMAGE,
    "image_to_image": Operation.IMAGE_TO_IMAGE,
    "inpaint": Operation.INPAINT,
    "outpaint": Operation.INPAINT,
    "control": Operation.CONTROL,
}


def required_for(operation: str, backend: str = "local") -> Operation | None:
    """The family capability a job operation needs from its model, if it needs one.

    Outpainting runs on the inpaint pipeline, and a local edit on the family's
    reference-edit pipeline. An operation absent here (a tool, a video, the
    remote instruction edit) asks nothing of a local model family.
    """
    if operation == "edit":
        return Operation.REFERENCE_EDIT if backend == "local" else None
    return _REQUIRED_FOR.get(operation)


class SchedulerKind(StrEnum):
    """FLOW: flow matching. EPSILON: a discrete noise-prediction schedule (epsilon or v)."""

    FLOW = "flow"
    EPSILON = "epsilon"


class Guidance(StrEnum):
    """How a pipeline takes classifier-free guidance.

    CFG: `guidance_scale` is classifier-free guidance against `negative_prompt`.
    CFG_EMPTY_NEGATIVE: `guidance_scale` is classifier-free guidance against an
        empty prompt; the pipeline accepts no `negative_prompt`.
    EMBEDDED_WITH_TRUE_CFG: `guidance_scale` feeds a distilled guidance
        embedding; `true_cfg_scale` runs real CFG against `negative_prompt`.
    TRUE_CFG: `true_cfg_scale` is the CFG; `guidance_scale` only reaches
        guidance-distilled checkpoints.
    """

    CFG = "cfg"
    CFG_EMPTY_NEGATIVE = "cfg_empty_negative"
    EMBEDDED_WITH_TRUE_CFG = "embedded_with_true_cfg"
    TRUE_CFG = "true_cfg"


Denoiser = Literal["transformer", "unet"]


@dataclass(frozen=True)
class EncoderModel:
    """A text encoder that several families condition on, so one loaded copy serves them all.

    `class_name` is the transformers class it is loaded as: one every sharing
    pipeline can call for the hidden states it reads. `layers_read` is how many
    leading decoder layers can reach any hidden state a sharing pipeline reads.
    The loader shares a copy only between repositories whose weights in those
    layers, and everything outside the layer stack, are byte-identical, so a
    fine-tune or another size of the encoder gets its own.
    """

    id: str
    class_name: str
    layers_read: int


# Z-Image reads hidden_states[-2] (the output of layer 34) and FLUX.2 klein 4B
# reads 9, 18 and 27 from the same Qwen3-4B; the two repositories' copies differ
# only in layer 35's MLP, which neither reads. Both pipelines call the encoder for
# hidden states alone, so the bare Qwen3Model serves both without the LM head's
# vocabulary projection. A family added here that reads deeper must raise
# `layers_read`.
QWEN3 = EncoderModel("qwen3", "Qwen3Model", layers_read=35)


@dataclass(frozen=True, eq=False)
class FamilySpec:
    id: str
    label: str
    pipeline_classes: tuple[str, ...]
    operations: Mapping[Operation, str]
    denoiser: Denoiser
    text_encoders: tuple[str, ...]
    large_text_encoder: str
    scheduler_kind: SchedulerKind
    guidance: Guidance
    adapter_family: str
    max_reference_images: int | None = None
    # The guidance value CFG must exceed before the pipeline runs its
    # unconditional branch, and with it the negative prompt. Z-Image's
    # pipelines scale the difference by guidance itself, so any value above 0
    # counts; the others use the classic `> 1` rule.
    cfg_above: float = 1.0
    shared_encoder: EncoderModel | None = None
    # diffusers has no image-to-image pipeline for the family: image_to_image
    # runs its text-to-image class from the encoded init image at the
    # strength's sigma (generators/latent_start.py).
    latent_start: bool = False

    def __post_init__(self) -> None:
        if not self.pipeline_classes:
            raise ValueError(f"{self.id}: a family needs at least one pipeline class")
        if Operation.TEXT_TO_IMAGE not in self.operations:
            raise ValueError(f"{self.id}: every family generates from text")
        if self.large_text_encoder not in self.text_encoders:
            raise ValueError(f"{self.id}: {self.large_text_encoder} is not one of its encoders")
        if self.max_reference_images is not None and Operation.REFERENCE_EDIT not in self.operations:
            raise ValueError(f"{self.id}: a reference limit without reference_edit")
        if self.latent_start and (self.operations.get(Operation.IMAGE_TO_IMAGE)
                                  != self.operations[Operation.TEXT_TO_IMAGE]):
            raise ValueError(f"{self.id}: latent-start image_to_image runs the text-to-image class")
        object.__setattr__(self, "operations", MappingProxyType(
            {Operation(k): v for k, v in self.operations.items()}))

    @property
    def quantizable(self) -> tuple[str, ...]:
        """The components worth quantising: the denoiser and the large text encoder."""
        return (self.denoiser, self.large_text_encoder)

    def can(self, operation: Operation) -> bool:
        return operation in self.operations

    def class_for(self, operation: Operation) -> str | None:
        return self.operations.get(operation)


FAMILIES: tuple[FamilySpec, ...] = (
    FamilySpec(
        id="zimage", label="Z-Image",
        pipeline_classes=("ZImagePipeline",),
        operations={
            Operation.TEXT_TO_IMAGE: "ZImagePipeline",
            Operation.IMAGE_TO_IMAGE: "ZImageImg2ImgPipeline",
            Operation.INPAINT: "ZImageInpaintPipeline",
            Operation.CONTROL: "ZImageControlNetPipeline",
        },
        denoiser="transformer", text_encoders=("text_encoder",),
        large_text_encoder="text_encoder",
        scheduler_kind=SchedulerKind.FLOW, guidance=Guidance.CFG, adapter_family="zimage",
        cfg_above=0.0,
        shared_encoder=QWEN3,
    ),
    FamilySpec(
        id="flux2", label="FLUX.2 klein",
        pipeline_classes=("Flux2KleinPipeline",),
        operations={
            Operation.TEXT_TO_IMAGE: "Flux2KleinPipeline",
            Operation.IMAGE_TO_IMAGE: "Flux2KleinPipeline",
            Operation.INPAINT: "Flux2KleinInpaintPipeline",
            Operation.REFERENCE_EDIT: "Flux2KleinPipeline",
        },
        denoiser="transformer", text_encoders=("text_encoder",),
        large_text_encoder="text_encoder",
        scheduler_kind=SchedulerKind.FLOW, guidance=Guidance.CFG_EMPTY_NEGATIVE,
        adapter_family="flux2",
        # Flux2KleinPipeline sets no count; Black Forest Labs documents "up to 4"
        # for [klein] (docs.bfl.ai/flux_2/flux2_overview, model comparison table).
        max_reference_images=4,
        shared_encoder=QWEN3,
        latent_start=True,
    ),
    FamilySpec(
        id="flux", label="FLUX.1",
        pipeline_classes=("FluxPipeline",),
        operations={
            Operation.TEXT_TO_IMAGE: "FluxPipeline",
            Operation.IMAGE_TO_IMAGE: "FluxImg2ImgPipeline",
            Operation.INPAINT: "FluxInpaintPipeline",
            Operation.CONTROL: "FluxControlNetPipeline",
        },
        denoiser="transformer", text_encoders=("text_encoder", "text_encoder_2"),
        large_text_encoder="text_encoder_2",
        scheduler_kind=SchedulerKind.FLOW, guidance=Guidance.EMBEDDED_WITH_TRUE_CFG,
        adapter_family="flux",
    ),
    FamilySpec(
        id="chroma", label="Chroma",
        pipeline_classes=("ChromaPipeline",),
        operations={
            Operation.TEXT_TO_IMAGE: "ChromaPipeline",
            Operation.IMAGE_TO_IMAGE: "ChromaImg2ImgPipeline",
            Operation.INPAINT: "ChromaInpaintPipeline",
        },
        denoiser="transformer", text_encoders=("text_encoder",),
        large_text_encoder="text_encoder",
        scheduler_kind=SchedulerKind.FLOW, guidance=Guidance.CFG, adapter_family="chroma",
    ),
    FamilySpec(
        id="sdxl", label="Stable Diffusion XL",
        pipeline_classes=("StableDiffusionXLPipeline",),
        operations={
            Operation.TEXT_TO_IMAGE: "StableDiffusionXLPipeline",
            Operation.IMAGE_TO_IMAGE: "StableDiffusionXLImg2ImgPipeline",
            Operation.INPAINT: "StableDiffusionXLInpaintPipeline",
            Operation.CONTROL: "StableDiffusionXLControlNetPipeline",
        },
        denoiser="unet", text_encoders=("text_encoder", "text_encoder_2"),
        large_text_encoder="text_encoder_2",
        scheduler_kind=SchedulerKind.EPSILON, guidance=Guidance.CFG, adapter_family="sdxl",
    ),
    FamilySpec(
        id="qwen", label="Qwen-Image",
        pipeline_classes=("QwenImagePipeline", "QwenImageEditPipeline", "QwenImageEditPlusPipeline"),
        operations={
            Operation.TEXT_TO_IMAGE: "QwenImagePipeline",
            Operation.IMAGE_TO_IMAGE: "QwenImageImg2ImgPipeline",
            Operation.INPAINT: "QwenImageInpaintPipeline",
            Operation.CONTROL: "QwenImageControlNetPipeline",
        },
        denoiser="transformer", text_encoders=("text_encoder",),
        large_text_encoder="text_encoder",
        scheduler_kind=SchedulerKind.FLOW, guidance=Guidance.TRUE_CFG, adapter_family="qwen",
    ),
)

_BY_ID: dict[str, FamilySpec] = {f.id: f for f in FAMILIES}
_BY_CLASS: dict[str, FamilySpec] = {c: f for f in FAMILIES for c in f.pipeline_classes}
if len(_BY_ID) != len(FAMILIES):
    raise RuntimeError("two model families share an id")
if len(_BY_CLASS) != sum(len(f.pipeline_classes) for f in FAMILIES):
    raise RuntimeError("a pipeline class is claimed by two model families")


def by_class(class_name: str) -> FamilySpec | None:
    """The family a declared `_class_name` belongs to. Authoritative."""
    return _BY_CLASS.get(class_name)


def by_id(family_id: str) -> FamilySpec | None:
    return _BY_ID.get(family_id)


_NAME_HINTS: tuple[tuple[str, str], ...] = (
    ("z-image", "zimage"), ("zimage", "zimage"),
    ("qwen", "qwen"), ("flux.2", "flux2"), ("flux2", "flux2"),
    ("flux", "flux"), ("chroma", "chroma"),
    ("wan", "wan"), ("hunyuan", "hunyuan_video"), ("ltx", "ltx"),
    ("sdxl", "sdxl"), ("stable-diffusion-xl", "sdxl"), ("sd3", "sd3"),
)


def guess_from_name(text: str) -> str:
    """A family key read from free text, or "unknown".

    The contract for a declared adapter base-model string. For a model it is
    only the fallback when its `model_index.json` cannot be read.
    """
    name = text.lower()
    return next((family for needle, family in _NAME_HINTS if needle in name), "unknown")
