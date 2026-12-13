"""The `adapter_train` job: one training run from its frozen plan to an attached adapter.

Phases run in order and each skips what the run already finished, so a rerun
of a canceled, failed or interrupted run continues from its last saved state.
CPU work (checking the references, captions, crops, the base model download)
happens before the device is taken. On the device, resident inference models
are released first, then the caches are written, the adapter trained, and the
checkpoints probed through the ordinary local generation path.

`execute` is those phases for whichever install runs them: here, from the
library and its cached face embeddings, or on a session host for a client's run
(`hosted`), from uploaded files. A run sent to a session host is driven from
here by `remote`. `metrics.state_on` names the device holding a run's state.
"""
from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

from .. import db, log, profiles
from ..config import settings as app_settings
from ..models import TrainingRun
from ..utils import hashing
from . import adapters, captions, families, probes, retention, runs, storage, trainer
from .families import Settings, TrainFamily

logger = log.get("training")

Progress = Callable[..., None]


def _span(progress: Progress, low: float, high: float) -> Callable[..., None]:
    def report(frac: float, message: str = "", **extra: Any) -> None:
        progress(low + (high - low) * max(0.0, min(1.0, frac)), message, **extra)
    return report


def _library_paths(manifest: dict[str, Any]) -> dict[int, Path | None]:
    """Each planned image's file in this install's library, None when it is gone."""
    out: dict[int, Path | None] = {}
    for item in manifest.get("items", []):
        if item.get("role") in ("train", "holdout"):
            asset = db.get_asset(int(item["asset_id"]))
            out[int(item["asset_id"])] = (Path(asset.path) if asset is not None and asset.path
                                          else None)
    return out


def check_files(manifest: dict[str, Any], found: dict[int, Path | None]) -> dict[int, Path]:
    """Every planned image exists with the bytes the plan recorded."""
    paths: dict[int, Path] = {}
    for item in manifest.get("items", []):
        if item.get("role") not in ("train", "holdout"):
            continue
        path = found.get(int(item["asset_id"]))
        if path is None or not path.is_file():
            raise RuntimeError(f"asset {item['asset_id']} is gone or in the trash since this "
                               "run was planned; plan a new run")
        if item.get("content_hash") and hashing.hash_file(path) != item["content_hash"]:
            raise RuntimeError(f"asset {item['asset_id']} changed since this run was planned; "
                               "plan a new run")
        paths[int(item["asset_id"])] = path
    return paths


def check_assets(manifest: dict[str, Any]) -> dict[int, Path]:
    return check_files(manifest, _library_paths(manifest))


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


def _ensure_weights(family: TrainFamily, target: str, target_revision: str | None,
                    progress: Progress) -> None:
    """Fetch what the run loads with `local_files_only`: the base transformer,
    and the VAE and text encoder the cache phase reads from the target model.
    The target's files are already here on the install that planned the run; a
    session host that never rendered with the model has none of them (a real
    remote run failed in the cache phase on exactly that, 2026-12-13)."""
    from huggingface_hub import hf_hub_download

    wanted = ([(family.base_repo, family.base_revision, name) for name in family.base_files]
              + [(target, target_revision, name) for name in family.target_files])
    for number, (repo, revision, name) in enumerate(wanted, start=1):
        progress(number / len(wanted), f"checking {family.label} weights")
        hf_hub_download(repo, name, revision=revision,
                        cache_dir=str(app_settings.hf_hub_path),
                        token=app_settings.hf_token or None)


def _vectors(manifest: dict[str, Any], role: str, paths: dict[int, Path]) -> list[Any]:
    """The cached face embeddings of the library's references in `role`."""
    ids = [int(i["asset_id"]) for i in manifest.get("items", []) if i.get("role") == role]
    scans = profiles.scans(ids)
    return [scans[i].embedding for i in ids if scans[i].scored]


def _phase(run_id: int, status: str) -> Any:
    row = runs.require(run_id)
    if row.status != status:
        row = runs.advance(run_id, status)
    return row


def evaluated(row: TrainingRun) -> bool:
    """The evaluation finished and, when it chose a checkpoint, that file is here."""
    if "chosen_step" not in row.evaluation:
        return False
    return (row.chosen_step is None
            or storage.checkpoint_file(row.token, row.chosen_step).is_file())


def move_state(run_id: int, device: str, *, lost: str = "") -> TrainingRun:
    """Record that `device` holds the run's training state from now on; `lost`
    says why state the same device held is gone.

    State on another device does not travel: the checkpoints, optimizer state
    and probe results it made are not here, so what this install kept of them
    is cleared, its own working files are removed, a session host is told to
    release what it holds, and the run says it started again. The plan and its
    captions are kept.
    """
    row = runs.require(run_id)
    was = str(row.metrics.get("state_on") or "local")
    if was == device and not lost:
        return row
    metrics: dict[str, Any] = {**row.metrics, "state_on": device}
    cleared: dict[str, Any] = {}
    if was == "remote" and device != "remote":
        from .remote import release_on_host

        release_on_host(row.token)
    if row.checkpoints or row.evaluation:
        storage.remove_run_files(row.token)
        where = "a session host" if was == "remote" else "this machine"
        metrics["restarts"] = [*row.metrics.get("restarts", []), {
            "at": datetime.now(UTC).isoformat(), "device": device,
            "reason": lost if was == device else (
                f"its training state was on {where}, so training started again from step 0; "
                "the plan and captions were kept")}]
        cleared = {"checkpoints_json": [], "evaluation_json": {}, "chosen_step": None,
                   "adapter_scale": None}
    return runs.update(run_id, metrics_json=metrics, **cleared)


def run_training(job_id: int, params: dict[str, Any], progress_cb: Progress) -> dict[str, Any]:
    if "training" in params:
        from . import hosted

        return hosted.run(job_id, params, progress_cb)
    run_id = int(params["run_id"])
    row = runs.require(run_id)
    if row.status == "done":
        return {"run_id": run_id, "resource": row.resource_id}
    if row.metrics.get("state_on") == "remote" and evaluated(row):
        return attach_only(job_id, run_id, progress_cb)
    move_state(run_id, "local")
    return execute(job_id, run_id, progress_cb, locate=_library_paths, scan=_vectors,
                   finish=attach_and_finish)


def execute(job_id: int, run_id: int, progress_cb: Progress, *,
            locate: Callable[[dict[str, Any]], dict[int, Path | None]],
            scan: Callable[[dict[str, Any], str, dict[int, Path]], list[Any]],
            finish: Callable[[int, float, Progress], dict[str, Any]]) -> dict[str, Any]:
    """The phases on this install's GPU, from the run row to `finish`.

    `locate` finds the planned images, `scan` gives the face embeddings of one
    role's images, and `finish` takes over once the evaluation is written.
    """
    from ..generators import local_image
    from ..generators.base import GPU_LOCK
    from ..queue import CancelledJob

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
        paths = check_files(row.manifest, locate(row.manifest))
        manifest = _caption(row, paths, _span(progress_cb, 0.0, 0.02))
        samples = _samples(row.token, manifest, paths)
        _ensure_weights(family, row.target_model, row.target_revision or None,
                        _span(progress_cb, 0.02, 0.03))
        holdout, train = scan(manifest, "holdout", paths), scan(manifest, "train", paths)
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
        return finish(run_id, started, progress_cb)
    except CancelledJob:
        stop(run_id, "canceled", "", started)
        raise
    except BaseException as error:
        stop(run_id, "failed", str(error), started)
        raise


def add_wall(run_id: int, started: float) -> None:
    runs.merge_metrics(run_id, wall_seconds=round(
        float(runs.require(run_id).metrics.get("wall_seconds", 0.0))
        + time.monotonic() - started, 1))


def attach_and_finish(run_id: int, started: float, progress_cb: Progress) -> dict[str, Any]:
    """Attach the chosen adapter to the character and finish the run."""
    row = _phase(run_id, "attaching")
    progress_cb(0.99, "attaching the adapter")
    attached = adapters.attach(run_id)
    add_wall(run_id, started)
    runs.advance(run_id, "done")
    retention.prune_finished(row.token)
    return {"run_id": run_id, **attached}


def attach_only(job_id: int, run_id: int, progress_cb: Progress) -> dict[str, Any]:
    """Finish a run whose evaluation and chosen adapter are already here."""
    from ..queue import CancelledJob

    started = time.monotonic()
    runs.update(run_id, job_id=job_id, error="")
    runs.advance(run_id, "preparing")
    try:
        return attach_and_finish(run_id, started, progress_cb)
    except CancelledJob:
        stop(run_id, "canceled", "", started)
        raise
    except BaseException as error:
        stop(run_id, "failed", str(error), started)
        raise


def stop(run_id: int, status: str, error: str, started: float) -> None:
    try:
        row = runs.require(run_id)
        runs.merge_metrics(run_id, wall_seconds=round(
            float(row.metrics.get("wall_seconds", 0.0)) + time.monotonic() - started, 1))
        runs.advance(run_id, status, error=error)
    except Exception:
        logger.warning("could not record run %s as %s", run_id, status, exc_info=True)
