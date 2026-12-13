"""Image-to-image for a family whose diffusers build has only a text-to-image pipeline.

The init image is encoded by the family's own VAE path (`_encode_vae_image`:
VAE mode, 2x2 patchify, batch-norm normalisation), mixed with noise at the
first kept sigma, x_t = (1 - sigma) * x0 + sigma * noise, and handed to the
text-to-image pipeline as `latents` with the tail of its own sigma schedule as
`sigmas`. Reference images still go in as the pipeline's `image` conditioning,
so structure comes from the init latents and identity from adapters and
references.

Strength picks how many of the model's own `steps` run, rounded to the nearest
whole step and never fewer than one. A distilled few-step model is trained on
exactly its schedule, so the start point is always one of its sigmas rather
than an interpolated noise level; the cost is that strength is quantised to
1/steps, and `Start` records what ran.

The schedule arithmetic below is pure so it can be tested without torch. It
restates diffusers' FLUX.2 schedule (`compute_empirical_mu` in
pipeline_flux2_klein.py and the exponential time shift of
FlowMatchEulerDiscreteScheduler, Apache-2.0); at run time the scheduler
itself is asked for the start sigma, and a disagreement is logged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PIL import Image

from .. import log

logger = log.get("latent_start")


def kept_steps(steps: int, strength: float) -> int:
    """How many of `steps` a strength runs: nearest whole step, at least one."""
    if not 0.0 < float(strength) <= 1.0:
        raise ValueError(f"strength must be above 0 and at most 1, got {strength}")
    total = max(1, int(steps))
    return max(1, min(total, math.floor(total * float(strength) + 0.5)))


def base_sigmas(steps: int) -> list[float]:
    """The unshifted schedule the FLUX.2 pipelines start from: linspace(1, 1/n, n)."""
    n = max(1, int(steps))
    if n == 1:
        return [1.0]
    return [1.0 - i * (1.0 - 1.0 / n) / (n - 1) for i in range(n)]


def empirical_mu(image_seq_len: int, steps: int) -> float:
    """diffusers' `compute_empirical_mu` for FLUX.2: the resolution- and step-aware shift."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return a2 * image_seq_len + b2
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    return a * steps + (m_200 - 200.0 * a)


def shift(t: float, mu: float) -> float:
    """FlowMatchEulerDiscreteScheduler's exponential time shift with sigma 1."""
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))


def image_seq_len(width: int, height: int, multiple: int = 16) -> int:
    """Packed latent tokens for an output: one per `multiple`-pixel square."""
    return (int(height) // multiple) * (int(width) // multiple)


@dataclass(frozen=True)
class Start:
    """What a strength runs: `kept` of `steps`, starting at `sigmas[0]`."""

    steps: int
    kept: int
    strength: float
    unshifted: tuple[float, ...]
    sigmas: tuple[float, ...]

    @property
    def start_sigma(self) -> float:
        return self.sigmas[0]

    @property
    def effective_strength(self) -> float:
        return self.kept / self.steps

    def record(self) -> dict[str, Any]:
        return {"steps": self.steps, "steps_run": self.kept,
                "strength": round(self.strength, 4),
                "strength_effective": round(self.effective_strength, 4),
                "start_sigma": round(self.start_sigma, 4),
                "sigmas": [round(s, 4) for s in self.sigmas]}


def plan(steps: int, strength: float, width: int, height: int) -> Start:
    """The kept tail of the model's schedule at this output size, shifted as the scheduler will."""
    total = max(1, int(steps))
    kept = kept_steps(total, strength)
    tail = base_sigmas(total)[total - kept:]
    mu = empirical_mu(image_seq_len(width, height), total)
    return Start(total, kept, float(strength), tuple(tail), tuple(shift(t, mu) for t in tail))


def describe(start: Start) -> str:
    return (f"strength {start.strength:g} runs {start.kept} of {start.steps} steps "
            f"from sigma {start.start_sigma:.3f} "
            f"({', '.join(f'{s:.3f}' for s in start.sigmas)})")


def prepare(pipe: Any, image: Image.Image, *, width: int, height: int, steps: int,
            strength: float, generator: Any) -> tuple[dict[str, Any], Start]:
    """The pipeline kwargs that start denoising from `image` at `strength`.

    Returns `latents`, `sigmas`, `num_inference_steps`, `width` and `height`;
    the pipeline must take all five (Flux2KleinPipeline does). `image` must
    already be `width` x `height`.
    """
    import torch
    from diffusers.utils.torch_utils import get_module_execution_device, randn_tensor

    multiple = 2 * int(getattr(pipe, "vae_scale_factor", 8) or 8)
    width, height = width // multiple * multiple, height // multiple * multiple
    start = plan(steps, strength, width, height)
    sigma = _scheduler_start(pipe, start, width, height, multiple)
    if abs(sigma - start.start_sigma) > 1e-3:
        logger.warning("scheduler starts at sigma %.4f where the FLUX.2 schedule gives %.4f; "
                       "using the scheduler's", sigma, start.start_sigma)
        start = Start(start.steps, start.kept, start.strength, start.unshifted,
                      (sigma, *start.sigmas[1:]))
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    pixels = pipe.image_processor.preprocess(image.convert("RGB"), height=height, width=width)
    pixels = pixels.to(device=get_module_execution_device(pipe.vae), dtype=pipe.vae.dtype)
    with torch.no_grad():
        x0 = pipe._encode_vae_image(pixels, generator=generator)
    noise = randn_tensor(tuple(x0.shape), generator=generator, device=x0.device,
                         dtype=torch.float32)
    latents = ((1.0 - sigma) * x0.float() + sigma * noise).to(x0.dtype)
    logger.info("image-to-image from latents at %dx%d: %s", width, height, describe(start))
    return {"latents": latents, "sigmas": list(start.unshifted),
            "num_inference_steps": start.steps, "width": width, "height": height}, start


def _scheduler_start(pipe: Any, start: Start, width: int, height: int, multiple: int) -> float:
    """The first sigma the pipeline's own scheduler will denoise from for this tail."""
    import inspect

    scheduler = pipe.scheduler
    if getattr(scheduler.config, "use_flow_sigmas", False):
        raise RuntimeError(f"{type(scheduler).__name__} ignores custom sigmas "
                           "(use_flow_sigmas), so image-to-image cannot start mid-schedule")
    if "sigmas" not in inspect.signature(scheduler.set_timesteps).parameters:
        raise RuntimeError(f"{type(scheduler).__name__} takes no custom sigmas; image-to-image "
                           "on this model needs the default sampler")
    probe = type(scheduler).from_config(scheduler.config)
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    seq = (height // multiple) * (width // multiple)
    kwargs: dict[str, Any] = {"sigmas": list(start.unshifted)}
    if getattr(probe.config, "use_dynamic_shifting", False):
        kwargs["mu"] = compute_empirical_mu(image_seq_len=seq, num_steps=start.steps)
    probe.set_timesteps(**kwargs)
    return float(probe.sigmas[0])
