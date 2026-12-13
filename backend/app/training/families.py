"""Which model families can be trained here, as data, and the settings a run takes.

A family row names the undistilled base the adapter is trained on, the local
model variant it is applied to, the module that encodes images and prompts and
computes the loss for that architecture, the layers the adapter attaches to,
and what a run measurably costs on this class of card. A second flow-matching
family is a row here plus its conditioning module.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Measured:
    """One measured training configuration: peak device memory and step time."""
    resolution: int
    rank: int
    peak_vram_gb: float
    seconds_per_step: float


@dataclass(frozen=True)
class TrainFamily:
    id: str
    label: str
    base_repo: str
    base_revision: str
    base_files: tuple[str, ...]
    target_variant: str
    target_files: tuple[str, ...]
    module: str
    lora_targets: tuple[str, ...]
    bucket_multiple: int
    measured: tuple[Measured, ...]
    seconds_per_probe: float
    cache_seconds: float

    def estimate(self, resolution: int, rank: int) -> Measured | None:
        """Peak memory and step time at a setting, from the measured rows.

        An exact row is used as measured. Otherwise memory and time are taken
        as linear in the token count between the two nearest measured
        resolutions at the same rank (extrapolated past the ends), and the
        result says it is an estimate by not being one of `measured`.
        """
        rows = sorted((m for m in self.measured if m.rank == rank), key=lambda m: m.resolution)
        exact = next((m for m in rows if m.resolution == resolution), None)
        if exact is not None or not rows:
            return exact
        if len(rows) == 1:
            scale = (resolution / rows[0].resolution) ** 2
            return Measured(resolution, rank, rows[0].peak_vram_gb,
                            rows[0].seconds_per_step * scale)
        low, high = (rows[0], rows[1]) if resolution < rows[0].resolution else (
            (rows[-2], rows[-1]) if resolution > rows[-1].resolution else next(
                (a, b) for a, b in itertools.pairwise(rows)
                if a.resolution <= resolution <= b.resolution))
        span = high.resolution ** 2 - low.resolution ** 2
        t = (resolution ** 2 - low.resolution ** 2) / span
        return Measured(resolution, rank,
                        low.peak_vram_gb + t * (high.peak_vram_gb - low.peak_vram_gb),
                        low.seconds_per_step + t * (high.seconds_per_step - low.seconds_per_step))


_FLUX2_KLEIN_TARGETS = ("to_q", "to_k", "to_v", "to_out.0", "to_qkv_mlp_proj",
                        *(f"single_transformer_blocks.{i}.attn.to_out" for i in range(20)))

FAMILIES: tuple[TrainFamily, ...] = (
    TrainFamily(
        id="flux2", label="FLUX.2 klein 4B",
        base_repo="black-forest-labs/FLUX.2-klein-base-4B",
        base_revision="a3b4f4849157f664bdbc776fd7453c2783562f4d",
        base_files=("model_index.json", "scheduler/scheduler_config.json",
                    "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors"),
        target_variant="klein",
        target_files=("model_index.json", "vae/config.json",
                      "vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json",
                      "text_encoder/model.safetensors.index.json",
                      "text_encoder/model-00001-of-00002.safetensors",
                      "text_encoder/model-00002-of-00002.safetensors",
                      "text_encoder/generation_config.json",
                      "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json",
                      "tokenizer/chat_template.jinja", "tokenizer/added_tokens.json",
                      "tokenizer/special_tokens_map.json", "tokenizer/vocab.json",
                      "tokenizer/merges.txt"),
        module="training.flux2",
        lora_targets=_FLUX2_KLEIN_TARGETS,
        bucket_multiple=16,
        measured=(Measured(512, 32, 8.26, 0.68), Measured(768, 32, 8.8, 1.33),
                  Measured(1024, 32, 9.57, 2.41)),
        seconds_per_probe=5.5,
        cache_seconds=120.0,
    ),
)

_BY_ID = {f.id: f for f in FAMILIES}


def get(family_id: str) -> TrainFamily | None:
    return _BY_ID.get(family_id)


Resolution = Literal[512, 768, 1024]
Rank = Literal[8, 16, 32, 64]


class Settings(BaseModel):
    """A run's frozen hyperparameters. Every one is recorded on the run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family: str = Field(default="flux2", description="The model family to train for.")
    steps: int = Field(default=1000, ge=50, le=6000,
                       description="Optimizer steps (batch 1, no accumulation).")
    rank: Rank = Field(default=32, description="Adapter rank; alpha equals the rank.")
    learning_rate: float = Field(default=1e-4, gt=0, le=1e-3)
    resolution: Resolution = Field(
        default=768, description="Training area as the side of a square; crops keep "
                                 "their aspect in buckets of about this many pixels.")
    checkpoint_every: int = Field(default=250, ge=25, le=2000)
    seed: int = Field(default=0, ge=0, le=2 ** 32 - 1)
    trigger: str = Field(default="", pattern=r"^$|^[a-z][a-z0-9]{2,23}$",
                         description="The token that names the character in captions and "
                                     "prompts. Empty derives one from the set name.")
    holdout_share: float = Field(default=0.2, ge=0.1, le=0.4)

    def checkpoints(self) -> list[int]:
        steps = list(range(self.checkpoint_every, self.steps, self.checkpoint_every))
        return [*steps, self.steps]


PROBE_SCALES = (0.75, 1.0, 1.25)
PROBE_SEEDS = (11, 22)
CONFIRM_SEEDS = (33, 44, 55, 66)
PROBE_SIZE = (832, 1216)
PROBE_STEPS = 4


def probe_prompts(trigger: str, noun: str) -> list[tuple[str, str]]:
    """(framing, prompt) for the fixed probe set: unseen scenes at three framings."""
    subject = f"{trigger} {noun}"
    return [
        ("close_up", f"Close-up portrait photo of {subject} smiling in a sunlit garden, "
                     "shallow depth of field."),
        ("half_body", f"Half-body photo of {subject} wearing a leather jacket in a busy "
                      "train station, evening light."),
        ("full_body", f"Full-body photo of {subject} walking on a beach in a linen shirt "
                      "and trousers, bright daylight."),
    ]


CARD_MARGIN_GB = 0.75


def fit(family: TrainFamily, settings: Settings, card_gb: float | None) -> dict[str, Any]:
    """Whether the setting fits the card, and the nearest setting that does if not.

    `card_gb` is the device's total memory; None when no device is known.
    """
    estimate = family.estimate(settings.resolution, settings.rank)
    out: dict[str, Any] = {"fits": True, "measured": False, "peak_vram_gb": None}
    if estimate is None:
        out["note"] = "no measurement for this rank; fit not checked"
        return out
    out["measured"] = estimate in family.measured
    out["peak_vram_gb"] = round(estimate.peak_vram_gb, 2)
    if card_gb is None or estimate.peak_vram_gb + CARD_MARGIN_GB <= card_gb:
        return out
    out["fits"] = False
    smaller = [(r, k) for r in (1024, 768, 512) for k in (64, 32, 16, 8)
               if (e := family.estimate(r, k)) is not None
               and e.peak_vram_gb + CARD_MARGIN_GB <= card_gb]
    out["would_fit"] = [{"resolution": r, "rank": k} for r, k in smaller[:3]]
    return out


def minutes(family: TrainFamily, settings: Settings, train_images: int) -> float | None:
    """Estimated wall time of a whole run, from the measured rows."""
    estimate = family.estimate(settings.resolution, settings.rank)
    if estimate is None:
        return None
    probes = (len(PROBE_SEEDS) * 3 * (1 + len(settings.checkpoints()) + len(PROBE_SCALES) - 1)
              + 2 * 3 * len(CONFIRM_SEEDS))
    seconds = (family.cache_seconds + train_images * 2.0
               + settings.steps * estimate.seconds_per_step
               + probes * family.seconds_per_probe)
    return round(math.ceil(seconds / 30) / 2, 1)
