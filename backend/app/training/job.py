"""The `adapter_train` job: one training run from its frozen plan to an attached adapter.

Phases run in order and each skips what the run already finished, so a rerun
of a canceled, failed or interrupted run continues from its last saved state.
CPU work (checking the references, captions, crops, the base model download)
happens before the device is taken. On the device, resident inference models
are released first, then the caches are written, the adapter trained, and the
checkpoints probed through the ordinary local generation path.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from .. import db, log, profiles
from ..config import settings as app_settings
from ..utils import hashing
from . import adapters, captions, families, probes, retention, runs, storage, trainer
from .families import Settings, TrainFamily

logger = log.get("training")

Progress = Callable[..., None]


def _span(progress: Progress, low: float, high: float) -> Callable[..., None]:
    def report(frac: float, message: str = "", **extra: Any) -> None:
        progress(low + (high - low) * max(0.0, min(1.0, frac)), message, **extra)
    return report


def _check_assets(manifest: dict[str, Any]) -> dict[int, Path]:
    """Every planned image still exists with the bytes the plan recorded."""
    paths: dict[int, Path] = {}
    for item in manifest.get("items", []):
        if item.get("role") not in ("train", "holdout"):
            continue
        asset = db.get_asset(int(item["asset_id"]))
        path = Path(asset.path) if asset is not None and asset.path else None
        if path is None or not path.is_file():
            raise RuntimeError(f"asset {item['asset_id']} is gone or in the trash since this "
                               "run was planned; plan a new run")
        if item.get("content_hash") and hashing.hash_file(path) != item["content_hash"]:
            raise RuntimeError(f"asset {item['asset_id']} changed since this run was planned; "
                               "plan a new run")
        paths[int(item["asset_id"])] = path
    return paths


def _caption(row: Any, paths: dict[int, Path], progress: Progress) -> dict[str, Any]:
    manifest = row.manifest
    trigger = manifest.get("trigger", "")
    missing = [i for i in manifest.get("items", []) if i.get("role") == "train"
               and not i.get("caption")]
    for number, item in enumerate(missing, start=1):
        progress(number / max(1, len(missing)), f"captioning {number}/{len(missing)}")
        with Image.open(paths[int(item["asset_id"])]) as image:
            raw = captions.describe(image.convert("RGB"))
        if raw is None:
            raise RuntimeError("the captioner (Florence-2) is unavailable; captions can be "
                               "supplied when the run is created")
        shaped = captions.shape(raw, trigger, manifest.get("class_word", ""))
        item["caption"], item["removed"] = shaped.text, shaped.removed
        manifest["class_word"] = manifest.get("class_word") or shaped.class_word
    if missing:
        runs.update(int(row.id), manifest_json=manifest)
    return manifest


def _samples(token: str, manifest: dict[str, Any],
             paths: dict[int, Path]) -> list[trainer.Sample]:
    out_dir = storage.dataset_dir(token)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for item in manifest.get("items", []):
        if item.get("role") != "train":
            continue
        x, y, w, h = item["crop"]
        bucket = (int(item["bucket"][0]), int(item["bucket"][1]))
        target = out_dir / f"{item['asset_id']}.png"
        if not target.is_file():
            partial = target.with_suffix(".tmp")
            with Image.open(paths[int(item["asset_id"])]) as image:
                image.convert("RGB").crop((x, y, x + w, y + h)).resize(
                    bucket, Image.Resampling.LANCZOS).save(partial, format="PNG")
            os.replace(partial, target)

        def load(path: Path = target) -> Image.Image:
            with Image.open(path) as image:
                return image.convert("RGB")
        samples.append(trainer.Sample(f"{item['content_hash']}:{x},{y},{w},{h}:{bucket}",
                                      item["caption"], load))
    return samples


def _ensure_base(family: TrainFamily, progress: Progress) -> None:
    from huggingface_hub import hf_hub_download

    for number, name in enumerate(family.base_files, start=1):
        progress(number / len(family.base_files), f"checking {family.label} base weights")
        hf_hub_download(family.base_repo, name, revision=family.base_revision,
                        cache_dir=str(app_settings.hf_hub_path),
                        token=app_settings.hf_token or None)


def _vectors(manifest: dict[str, Any], role: str) -> list[Any]:
    ids = [int(i["asset_id"]) for i in manifest.get("items", []) if i.get("role") == role]
    scans = profiles.scans(ids)
    return [scans[i].embedding for i in ids if scans[i].scored]


def _phase(run_id: int, status: str) -> Any:
    row = runs.require(run_id)
    if row.status != status:
        row = runs.advance(run_id, status)
    return row


def run_training(job_id: int, params: dict[str, Any], progress_cb: Progress) -> dict[str, Any]:
    from ..generators import local_image
    from ..generators.base import GPU_LOCK
    from ..queue import CancelledJob

    run_id = int(params["run_id"])
    row = runs.require(run_id)
    if row.status == "done":
        return {"run_id": run_id, "resource": row.resource_id}
    if row.metrics.get("files_removed"):
        raise RuntimeError(f"this run's files were removed ({row.metrics['files_removed']}); "
                           "plan a new run")
    family = families.get(row.family)
    if family is None:
        raise RuntimeError(f"no trainable family {row.family!r} in this build")
    settings = Settings.model_validate(row.settings)
    started = time.monotonic()
    runs.update(run_id, job_id=job_id, error="")
    runs.advance(run_id, "preparing")
    try:
        progress_cb(0.0, "checking references")
        paths = _check_assets(row.manifest)
        manifest = _caption(row, paths, _span(progress_cb, 0.0, 0.02))
        samples = _samples(row.token, manifest, paths)
        _ensure_base(family, _span(progress_cb, 0.02, 0.03))
        holdout, train = _vectors(manifest, "holdout"), _vectors(manifest, "train")
        if not holdout:
            raise RuntimeError("no held-out reference has a usable face to score against")
        progress_cb(0.03, "waiting for the GPU; training holds it for the whole run, so "
                          "other local jobs wait until it finishes or is canceled")
        with GPU_LOCK:
            local_image.free_all(reason="training needs the whole GPU")
            row = _phase(run_id, "caching")
            cached = trainer.cache(family, row.target_model, row.target_revision or None,
                                   samples, storage.cache_dir(row.token) / "cache.safetensors",
                                   _span(progress_cb, 0.03, 0.08))
            if not cached.get("reused"):
                runs.merge_metrics(run_id, cache=cached)
            row = _phase(run_id, "training")
            outcome = trainer.train(
                family, settings, token=row.token,
                cache_path=storage.cache_dir(row.token) / "cache.safetensors",
                count=len(samples),
                metadata={"modelspec.architecture": f"{family.id}/lora",
                          "ss_base_model_version": family.base_repo,
                          "wizards_brush.base": f"{family.base_repo}@{family.base_revision}"},
                progress=_span(progress_cb, 0.08, 0.85),
                on_checkpoint=lambda step, loss: runs.record_checkpoint(run_id, step, loss))
            if outcome.metrics.get("seconds_per_step") is not None:
                runs.merge_metrics(run_id, train=outcome.metrics,
                                   loss_curve=outcome.losses[::max(1, len(outcome.losses) // 200)])
            row = _phase(run_id, "evaluating")
            probes.evaluate(run_id, probes.render_with(row.target_model), holdout, train,
                            _span(progress_cb, 0.85, 0.99))
        _phase(run_id, "attaching")
        progress_cb(0.99, "attaching the adapter")
        attached = adapters.attach(run_id)
        runs.merge_metrics(run_id, wall_seconds=round(
            float(runs.require(run_id).metrics.get("wall_seconds", 0.0))
            + time.monotonic() - started, 1))
        runs.advance(run_id, "done")
        retention.prune_finished(row.token)
        return {"run_id": run_id, **attached}
    except CancelledJob:
        _stop(run_id, "canceled", "", started)
        raise
    except BaseException as error:
        _stop(run_id, "failed", str(error), started)
        raise


def _stop(run_id: int, status: str, error: str, started: float) -> None:
    try:
        row = runs.require(run_id)
        runs.merge_metrics(run_id, wall_seconds=round(
            float(row.metrics.get("wall_seconds", 0.0)) + time.monotonic() - started, 1))
        runs.advance(run_id, status, error=error)
    except Exception:
        logger.warning("could not record run %s as %s", run_id, status, exc_info=True)

