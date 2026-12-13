"""The in-process LoRA trainer: cache, then train, resumable at every checkpoint.

Host memory is the binding constraint on this class of machine, so the phases
never overlap: images are encoded with the VAE and captions with the text
encoder, each model is dropped as soon as its cache is written, and only then
is the denoiser loaded for training. Nothing holds two models at once.

A run resumes from `state.pt`: the adapter weights, the optimizer state, the
step reached and the loss history, written atomically at every checkpoint and
when a run is canceled. Each step's sample, noise and timestep come from a
generator seeded by (run seed, step), so a resumed run continues the sequence
it would have followed. Torch is imported inside the functions.
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .. import log
from . import memory, storage
from .families import Settings, TrainFamily

logger = log.get("training")

Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class Sample:
    key: str
    caption: str
    load: Callable[[], Image.Image] = field(compare=False, repr=False)


def conditioning(family: TrainFamily) -> Any:
    return importlib.import_module(f".{family.module}", __package__.rpartition(".")[0])


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cache_key(samples: Sequence[Sample]) -> str:
    joined = "\n".join(f"{s.key}\t{s.caption}" for s in samples)
    return hashlib.sha256(joined.encode()).hexdigest()


def encode(module: Any, repo: str, revision: str | None, samples: Sequence[Sample],
           progress: Progress, release: Callable[[], None]) -> tuple[list[Any], list[Any]]:
    """Latents, then prompt embeddings, one model at a time. `progress` is called
    after every item, so a cancel raised there stops the phase within one image
    or caption; `release` runs after each model either way."""
    total = len(samples)
    progress(0.0, f"encoding {total} images")
    images = [s.load() for s in samples]
    try:
        latents = module.encode_images(
            repo, revision, images,
            lambda done: progress(0.5 * done / total, f"encoded image {done}/{total}"))
    finally:
        del images
        release()
    try:
        embeds = module.encode_prompts(
            repo, revision, [s.caption for s in samples],
            lambda done: progress(0.5 + 0.5 * done / total, f"encoded caption {done}/{total}"))
    finally:
        release()
    return latents, embeds


def cache(family: TrainFamily, repo: str, revision: str | None, samples: Sequence[Sample],
          path: Path, progress: Progress) -> dict[str, Any]:
    """Latents and prompt embeddings for every sample, written to `path` once.

    A cache whose recorded key matches the samples is reused, so a resumed run
    does not load the VAE or the text encoder again.
    """
    import torch
    from safetensors.torch import load_file, save_file

    key = _cache_key(samples)
    if path.is_file() and (path.with_suffix(".json").is_file()
                           and json.loads(path.with_suffix(".json").read_text()).get("key") == key):
        return {"reused": True}
    module = conditioning(family)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    latents, embeds = encode(module, repo, revision, samples, progress, _free)
    tensors: dict[str, Any] = {}
    for index, (lat, emb) in enumerate(zip(latents, embeds, strict=True)):
        tensors[f"latents.{index}"] = lat.contiguous()
        tensors[f"embeds.{index}"] = emb.contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file(tensors, str(temporary))
    os.replace(temporary, path)
    path.with_suffix(".json").write_text(json.dumps({"key": key, "count": len(samples)}))
    load_file(str(path))
    progress(1.0, "cached")
    return {"reused": False, "seconds": round(time.monotonic() - started, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
            "peak_rss_gb": memory.peak_rss_gb()}


def _generator(seed: int, step: int) -> Any:
    import torch

    digest = hashlib.sha256(f"{seed}:{step}".encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))


def sample_index(seed: int, step: int, count: int) -> int:
    """Which sample step `step` (1-based) trains on: a seeded permutation per epoch."""
    import torch

    epoch, offset = divmod(step - 1, count)
    order = torch.randperm(count, generator=_generator(seed, -1 - epoch))
    return int(order[offset].item())


def _warmup(step: int, total: int) -> float:
    warm = max(1, min(100, total // 10))
    return min(1.0, step / warm)


def _save_state(path: Path, model: Any, optimizer: Any, step: int,
                losses: list[float], seconds: float) -> None:
    import torch
    from peft.utils import get_peft_model_state_dict

    temporary = path.with_suffix(".tmp")
    torch.save({"step": step, "lora": {k: v.detach().cpu()
                                       for k, v in get_peft_model_state_dict(model).items()},
                "optimizer": optimizer.state_dict(), "losses": losses,
                "seconds": seconds}, str(temporary))
    os.replace(temporary, path)


@dataclass
class Outcome:
    step: int
    losses: list[float]
    metrics: dict[str, Any]


def train(family: TrainFamily, settings: Settings, *, token: str, cache_path: Path,
          count: int, metadata: dict[str, str], progress: Progress,
          on_checkpoint: Callable[[int, float], object]) -> Outcome:
    """Train to `settings.steps`, saving an adapter at every checkpoint step.

    `progress` may raise to cancel; the state reached is saved first, so a
    rerun continues from it. `on_checkpoint(step, mean_recent_loss)` records a
    saved checkpoint.
    """
    import torch
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    module = conditioning(family)
    state_path = storage.state_file(token)
    resumed = torch.load(str(state_path), weights_only=True) if state_path.is_file() else None
    start = int(resumed["step"]) if resumed else 0
    losses: list[float] = list(resumed["losses"]) if resumed else []
    spent = float(resumed["seconds"]) if resumed else 0.0
    if start >= settings.steps:
        return Outcome(start, losses, {"resumed_from": start})

    tensors = load_file(str(cache_path))
    latents = [tensors[f"latents.{i}"] for i in range(count)]
    embeds = [tensors[f"embeds.{i}"] for i in range(count)]
    del tensors

    torch.cuda.reset_peak_memory_stats()
    progress(0.0, "loading the base model")
    loaded = time.monotonic()
    model = module.load_denoiser(family.base_repo, family.base_revision)
    model.add_adapter(LoraConfig(r=settings.rank, lora_alpha=settings.rank,
                                 init_lora_weights="gaussian",
                                 target_modules=list(family.lora_targets)))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for param in trainable:
        param.data = param.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=settings.learning_rate, betas=(0.9, 0.999),
                                  weight_decay=1e-4, eps=1e-8)
    if resumed:
        set_peft_model_state_dict(model, resumed["lora"])
        for param in trainable:
            param.data = param.data.float()
        optimizer.load_state_dict(resumed["optimizer"])
    del resumed
    load_seconds = time.monotonic() - loaded
    model.train()
    checkpoints = set(settings.checkpoints())
    storage.checkpoint_dir(token).mkdir(parents=True, exist_ok=True)
    step = start
    times: list[float] = []
    try:
        while step < settings.steps:
            began = time.monotonic()
            index = sample_index(settings.seed, step + 1, count)
            for group in optimizer.param_groups:
                group["lr"] = settings.learning_rate * _warmup(step + 1, settings.steps)
            value = module.loss(model, latents[index], embeds[index],
                                _generator(settings.seed, step + 1))
            value.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append(round(float(value.detach().item()), 5))
            elapsed = time.monotonic() - began
            times.append(elapsed)
            spent += elapsed
            if step in checkpoints:
                module.save_adapter(model, storage.checkpoint_file(token, step), metadata)
                _save_state(state_path, model, optimizer, step, losses, spent)
                recent = losses[-min(len(losses), settings.checkpoint_every):]
                on_checkpoint(step, round(sum(recent) / len(recent), 5))
            pace = sorted(times[-50:])[len(times[-50:]) // 2]
            window = losses[-20:]
            progress(step / settings.steps,
                     f"training step {step}/{settings.steps}, loss "
                     f"{sum(window) / len(window):.4f}, about "
                     f"{max(0, round((settings.steps - step) * pace / 60))} min left")
    except BaseException:
        if step > start and step not in checkpoints:
            _save_state(state_path, model, optimizer, step, losses, spent)
        raise
    finally:
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        del optimizer, trainable, model
        _free()
    settled = sorted(times[5:]) or sorted(times)
    return Outcome(step, losses, {
        "resumed_from": start, "load_seconds": round(load_seconds, 1),
        "train_seconds": round(spent, 1),
        "seconds_per_step": round(settled[len(settled) // 2], 3) if settled else None,
        "peak_vram_gb": round(peak, 2), "peak_rss_gb": memory.peak_rss_gb()})
