"""Planning, creating and resuming character adapter training runs.

`plan` is the dry run: it reads the character's identity references and
reports what training would use, reject and hold out, whether the settings fit
the card and how long the run should take, without touching the GPU. `start`
freezes that plan into a run row (`create`) and queues its job; `resume` queues
a new job for an unfinished run, which continues from what the run already
saved; `remove` deletes a run. The HTTP routes and the MCP tool both call these.
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
from pathlib import Path
from typing import Any

from PIL import Image

from .. import db, profiles
from ..config import settings as app_settings
from ..models import TrainingRun
from ..problems import RequestError
from ..utils import hashing
from . import captions, dataset, families, retention, runs
from .families import Settings, TrainFamily

_CREATING = asyncio.Lock()


def _family(settings: Settings) -> TrainFamily:
    family = families.get(settings.family)
    if family is None:
        raise RequestError(400, f"no trainable family named {settings.family!r}",
                           code="invalid_request", field="family",
                           valid_options=[f.id for f in families.FAMILIES])
    return family


def target_model(family: TrainFamily) -> tuple[str, str]:
    """(repo, revision) of the local model the adapter is applied to; repo is
    empty when that model is not configured here."""
    from ..generators import variants
    from ..model_sources import revision_for

    try:
        repo = variants.repo_of(variants.get(family.target_variant))
    except (KeyError, ValueError):
        return "", ""
    if not repo:
        return "", ""
    return repo, revision_for(repo) or ""


def default_trigger(name: str) -> str:
    letters = re.sub(r"[^a-z]", "", name.lower())[:8]
    return f"zq{letters or 'subject'}"


def _references(found: dict[str, Any]) -> list[dataset.Reference]:
    roles = {r["role"]: r for r in found["definition"]["roles"]}
    ids = [int(e["asset_id"]) for e in roles["identity"]["entries"]]
    scans = profiles.scans(ids)
    out = []
    for asset_id in ids:
        asset = db.get_asset(asset_id)
        scan = scans[asset_id]
        ref = dataset.Reference(asset_id, int(asset.width or 0) if asset else 0,
                                int(asset.height or 0) if asset else 0,
                                face_status=scan.status, face_box=scan.box,
                                embedding=scan.embedding)
        path = Path(asset.path) if asset is not None and asset.path else None
        try:
            if path is None:
                raise OSError("no file")
            content = db.content_of(asset_id)
            ref.content_hash = content.hash if content is not None else (
                hashing.hash_file(path) or "")
            with Image.open(path) as image:
                ref.width, ref.height = image.size
                ref.dhash = dataset.dhash(image)
        except OSError:
            ref.readable = False
        out.append(ref)
    return out


def _card_gb() -> float | None:
    from ..backends.local import _device_info

    return _device_info()[1]


def _cached(repo: str, revision: str | None, names: tuple[str, ...]) -> bool:
    from huggingface_hub import try_to_load_from_cache

    return all(isinstance(try_to_load_from_cache(
        repo, name, cache_dir=str(app_settings.hf_hub_path), revision=revision or None), str)
        for name in names)


def _base_cached(family: TrainFamily) -> bool:
    return _cached(family.base_repo, family.base_revision, family.base_files)


def _target_cached(family: TrainFamily, repo: str, revision: str) -> bool:
    """Whether the files the cache phase loads from the target model are here."""
    return _cached(repo, revision, family.target_files)


def build(set_id: int, settings: Settings, revision: int | None = None,
          *, with_captions: bool = False,
          caption_overrides: dict[int, str] | None = None) -> dict[str, Any]:
    family = _family(settings)
    found = profiles.character(set_id, revision)
    trigger = settings.trigger or default_trigger(found["name"])
    planned = dataset.plan(_references(found), resolution=settings.resolution,
                           seed=settings.seed, holdout_share=settings.holdout_share,
                           multiple=family.bucket_multiple)
    problems = list(planned.problems)
    repo, target_revision = target_model(family)
    if not repo:
        problems.append(f"the {family.label} model is not configured here; set "
                        "LOCAL_IMAGE_MODEL_KLEIN to apply a trained adapter")
    elif not _target_cached(family, repo, target_revision):
        problems.append(f"the target model {repo} is not downloaded here; generate one "
                        f"image with {family.label} first so its text encoder and VAE are "
                        "available")
    fit = families.fit(family, settings, _card_gb())
    if not fit["fits"]:
        problems.append(f"{settings.resolution} px at rank {settings.rank} needs about "
                        f"{fit['peak_vram_gb']} GB of GPU memory, more than this card has")
    view = planned.view()
    class_word = ""
    overrides = caption_overrides or {}
    for item in view["items"]:
        if item["role"] != "train":
            continue
        if item["asset_id"] in overrides:
            shaped = captions.shape(overrides[item["asset_id"]], trigger)
            item["caption"] = shaped.text
        elif with_captions:
            asset = db.get_asset(item["asset_id"])
            with Image.open(Path(asset.path) if asset else Path("")) as image:
                raw = captions.describe(image.convert("RGB")) or ""
            shaped = captions.shape(raw, trigger)
            item["caption"], item["removed"] = shaped.text, shaped.removed
        else:
            continue
        class_word = class_word or shaped.class_word
    return {
        "reference_set": {"id": found["id"], "name": found["name"],
                          "revision": found["revision"], "digest": found["digest"]},
        "family": family.id, "label": family.label,
        "base_model": {"id": family.base_repo, "revision": family.base_revision,
                       "cached": _base_cached(family)},
        "target_model": {"id": repo, "revision": target_revision},
        "trigger": trigger, "class_word": class_word,
        "settings": settings.model_dump(), "dataset": view, "fit": fit,
        "estimate_minutes": families.minutes(family, settings, len(planned.train)),
        "estimate": "from runs measured on a 16 GB card; an estimate, not a promise",
        "captions": ("included" if with_captions or overrides else
                     "written by the run before training starts"),
        "problems": problems, "ready": not problems,
    }


def plan(set_id: int, settings: Settings, revision: int | None = None, *,
         with_captions: bool = False) -> dict[str, Any]:
    return build(set_id, settings, revision, with_captions=with_captions)


def create(set_id: int, settings: Settings, revision: int | None = None, *,
           request_id: str | None = None,
           caption_overrides: dict[int, str] | None = None) -> TrainingRun:
    """A new run frozen from the plan. Refuses a plan that cannot run."""
    if request_id and (existing := runs.by_request(request_id)) is not None:
        return existing
    busy = runs.busy_for_set(set_id)
    if busy is not None:
        raise RequestError(409, f"training run {busy.id} for this character is already queued "
                                "or running", code="busy", field="reference_set",
                           state={"run_id": busy.id})
    built = build(set_id, settings, revision, caption_overrides=caption_overrides)
    if built["problems"]:
        fit = built["fit"]
        raise RequestError(400, "; ".join(built["problems"]), code="not_trainable",
                           field="settings" if not fit["fits"] else "reference_set",
                           state={"dataset": built["dataset"]["counts"], "fit": fit},
                           suggestions=([f"Try resolution {o['resolution']} at rank {o['rank']}."
                                         for o in fit.get("would_fit", [])]
                                        or ["Add identity references with one clear face."]))
    manifest = {**built["dataset"], "trigger": built["trigger"],
                "class_word": built["class_word"]}
    family = _family(settings)
    return runs.create(
        token=secrets.token_hex(12), set_id=set_id,
        set_revision=built["reference_set"]["revision"],
        set_digest=built["reference_set"]["digest"], family=family.id,
        base_model=family.base_repo, base_revision=family.base_revision,
        target_model=built["target_model"]["id"],
        target_revision=built["target_model"]["revision"],
        settings_json=settings.model_dump_json(), manifest_json=json.dumps(manifest),
        request_id=request_id)


def resumable(run_id: int) -> TrainingRun:
    row = runs.require(run_id)
    if row.status == "done":
        raise RequestError(409, f"training run {run_id} is finished", code="finished",
                           field="run_id")
    if row.metrics.get("files_removed"):
        raise RequestError(409, f"training run {run_id} cannot resume: its files were removed "
                                f"({row.metrics['files_removed']})", code="files_removed",
                           field="run_id", suggestions=["Plan a new run."])
    if runs.busy_for_set(row.set_id) is not None:
        raise RequestError(409, f"a training run for reference set {row.set_id} is already "
                                "queued or running", code="busy", field="run_id")
    return row


async def _queue(run_id: int) -> None:
    from ..routers.common import submit
    from .job import run_training

    submitted = await submit("adapter_train", {"run_id": run_id}, run_training)
    if "job_id" in submitted:
        await asyncio.to_thread(runs.update, run_id, job_id=submitted["job_id"])


async def start(set_id: int, settings: Settings, revision: int | None = None, *,
                request_id: str | None = None,
                caption_overrides: dict[int, str] | None = None) -> dict[str, Any]:
    """Create a run and queue its `adapter_train` job; a repeated `request_id`
    answers with the run it made."""
    from ..routers.common import normalize_request_id

    request_id = normalize_request_id(request_id)
    if request_id and (existing := await asyncio.to_thread(runs.by_request, request_id)):
        return {**runs.view(existing), "duplicate": True}
    async with _CREATING:
        row = await asyncio.to_thread(create, set_id, settings, revision,
                                      request_id=request_id, caption_overrides=caption_overrides)
        assert row.id is not None
        await _queue(row.id)
    return {**runs.view(runs.require(row.id)), "duplicate": False}


async def resume(run_id: int) -> dict[str, Any]:
    async with _CREATING:
        await asyncio.to_thread(resumable, run_id)
        await _queue(run_id)
    return runs.view(runs.require(run_id))


async def remove(run_id: int, *, detach: bool = False) -> dict[str, Any]:
    async with _CREATING:
        return await asyncio.to_thread(retention.delete, run_id, detach=detach)
