"""A training run another install sent to this session host.

The client keeps the run the user sees; the host keeps a run row of its own,
keyed by the client's run token, so the ordinary phases run here unmodified:
captions, crops, the cache, training with its `state.pt`, probes through
`local_image.generate`, checkpoint and scale choice and the confirmation. Only
attaching stays with the client, whose character it is.

What arrives is decisions about files, never vectors: the train and held-out
items of the client's plan (asset id as a label, content hash, role, crop,
bucket, caption), the settings, the trigger and the models, and the images
themselves as uploads. The face embeddings scoring needs are made here from
those images by the same detector and recogniser (`profiles.scan_file`), and a
reference whose scan here is not one usable face is counted in
`metrics.scan_parity`.

A host run outlives its jobs so that a canceled or interrupted run resumes from
its state on the next job for the same key, which also takes over a job still
running for it. It is deleted with its files, uploads and the captions in its
jobs' params when the client releases it (after collecting the adapter, or
deleting the run), or `host.TTL_SECONDS` after it last changed with no live job.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
from collections.abc import Mapping
from datetime import UTC
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlmodel import col, select

from .. import db, log, profiles
from ..models import Job, JobStatus, TrainingRun
from ..problems import RequestError
from ..redaction import redact_text
from . import families, runs, storage

logger = log.get("training")

KEY = re.compile(r"[0-9a-f]{16,32}")
KIND = "adapter_train"
_LIVE = frozenset({JobStatus.queued.value, JobStatus.running.value})
_SHA: dict[tuple[str, int, int], str] = {}
_LOCK = threading.Lock()
_SHARED_METRICS = ("cache", "train", "loss_curve", "scan_parity")


class HostedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: int
    content_hash: str = Field(pattern=r"^[0-9a-f]{40}$")
    role: Literal["train", "holdout"]
    framing: str | None = None
    crop: tuple[int, int, int, int] | None = None
    bucket: tuple[int, int] | None = None
    upscale: float | None = None
    caption: Annotated[str, Field(max_length=2000)] = ""
    removed: list[str] = Field(default_factory=list)


class HostedPlan(BaseModel):
    """What a client sends about a run: no paths, no vectors."""
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[0-9a-f]{16,32}$")
    family: str
    base_model: str
    base_revision: str = ""
    target_model: str
    target_revision: str = ""
    settings: families.Settings
    trigger: str = ""
    class_word: str = ""
    items: list[HostedItem] = Field(min_length=1, max_length=500)

    def fingerprint(self) -> str:
        decided = [[i.asset_id, i.content_hash, i.role, i.crop, i.bucket] for i in self.items]
        frozen = [self.family, self.base_model, self.base_revision, self.target_model,
                  self.target_revision, self.settings.model_dump(), self.trigger, decided]
        return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()


def _key_of(params: Mapping[str, Any]) -> str | None:
    plan = params.get("training")
    key = plan.get("key") if isinstance(plan, Mapping) else None
    return key if isinstance(key, str) and KEY.fullmatch(key) else None


def _parse(params: Mapping[str, Any]) -> HostedPlan:
    try:
        return HostedPlan.model_validate(params.get("training"))
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(p) for p in first["loc"])
        raise RequestError(400, f"params.training.{where}: {first['msg']}",
                           code="invalid_request", field=f"params.training.{where}") from None


# ---- what this host offers ------------------------------------------------------------
def available() -> bool:
    """Whether a trainable family's target model is configured here."""
    from .service import target_model

    return any(target_model(f)[0] for f in families.FAMILIES)


def target_for(params: Mapping[str, Any]) -> str | None:
    """The repo this host applies a trained adapter to for the plan's family."""
    from .service import target_model

    plan = params.get("training")
    family = families.get(str(plan.get("family"))) if isinstance(plan, Mapping) else None
    return (target_model(family)[0] or None) if family is not None else None


# ---- admission ----------------------------------------------------------------------------
def row_for(key: str) -> TrainingRun | None:
    return runs.by_request(runs.HOSTED_PREFIX + key)


def admit(params: dict[str, Any]) -> dict[str, Any]:
    """The params a host training job stores: the validated plan, with the host
    run made or found and `training_state` saying which."""
    plan = _parse(params)
    family = families.get(plan.family)
    if family is None:
        raise RequestError(409, f"this host's build has no trainable family {plan.family!r}",
                           code="model_mismatch", field="params.training.family")
    if (family.base_repo, family.base_revision) != (plan.base_model, plan.base_revision):
        raise RequestError(
            409, f"the client trains on {plan.base_model}@{plan.base_revision}, this host on "
                 f"{family.base_repo}@{family.base_revision}; it will not train a different base",
            code="model_mismatch", field="params.training.base_model",
            suggestions=["Run the same Brush build on both machines."])
    paths = params.get("reference_paths")
    if not isinstance(paths, list) or len(paths) != len(plan.items):
        raise RequestError(400, "reference_paths must name one uploaded file per planned "
                                "image, in the order of training.items", code="missing_input",
                           field="params.reference_paths")
    if len({i.asset_id for i in plan.items}) != len(plan.items):
        raise RequestError(400, "training.items names an image twice", code="invalid_request",
                           field="params.training.items")
    row = row_for(plan.key)
    if row is None:
        runs.create(
            token=secrets.token_hex(12), set_id=0, set_revision=0, family=plan.family,
            base_model=plan.base_model, base_revision=plan.base_revision,
            target_model=plan.target_model, target_revision=plan.target_revision,
            settings_json=plan.settings.model_dump_json(),
            manifest_json=json.dumps({
                "items": [i.model_dump(exclude_none=True) for i in plan.items],
                "trigger": plan.trigger, "class_word": plan.class_word,
                "fingerprint": plan.fingerprint()}),
            request_id=runs.HOSTED_PREFIX + plan.key)
        state = "new"
    else:
        manifest = row.manifest
        if manifest.get("fingerprint") != plan.fingerprint():
            raise RequestError(409, "this host holds a different plan for this run",
                               code="plan_mismatch", field="params.training",
                               suggestions=["Plan a new run."])
        sent = {i.asset_id: i for i in plan.items if i.caption}
        for item in manifest.get("items", []):
            if not item.get("caption") and int(item["asset_id"]) in sent:
                item["caption"] = sent[int(item["asset_id"])].caption
                item["removed"] = sent[int(item["asset_id"])].removed
        manifest["class_word"] = manifest.get("class_word") or plan.class_word
        runs.update(int(row.id or 0), manifest_json=manifest)
        state = "resumed"
    return {**params, "training": plan.model_dump(mode="json"), "training_state": state}


def _jobs_for(key: str) -> list[Job]:
    from ..remote import host

    return [j for j in host.host_jobs() if j.kind == KIND and _key_of(j.params) == key]


def live_job(params: Mapping[str, Any]) -> int | None:
    """A host job for the same run still queued or running, and not being canceled:
    a client that lost its connection or resumed takes it over."""
    from .. import queue

    key = _key_of(params)
    if key is None:
        return None
    for job in _jobs_for(key):
        if job.id is not None and job.status in _LIVE and not queue.cancel_requested(job.id):
            return job.id
    return None


# ---- the job ----------------------------------------------------------------------------
def run(job_id: int, params: dict[str, Any], progress_cb: Any) -> dict[str, Any]:
    from . import job

    key = _key_of(params)
    row = row_for(key) if key else None
    if row is None or row.id is None:
        raise RuntimeError("this host holds no run for the job; submit it again")
    files = {int(item["asset_id"]): Path(path) for item, path in zip(
        params["training"]["items"], params["reference_paths"], strict=True)}
    run_id = int(row.id)

    def locate(manifest: dict[str, Any]) -> dict[int, Path | None]:
        return {int(i["asset_id"]): files.get(int(i["asset_id"]))
                for i in manifest.get("items", [])}

    def scan(manifest: dict[str, Any], role: str, paths: dict[int, Path]) -> list[Any]:
        ids = [int(i["asset_id"]) for i in manifest.get("items", []) if i.get("role") == role]
        found = {i: profiles.scan_file(paths[i], str(i)) for i in ids}
        parity = dict(runs.require(run_id).metrics.get("scan_parity") or {})
        parity[role] = {"checked": len(ids),
                        "not_one_face": [i for i in ids if found[i].status != "ok"]}
        runs.merge_metrics(run_id, scan_parity=parity)
        return [found[i].embedding for i in ids if found[i].scored]

    def finish(run_id: int, started: float, progress: Any) -> dict[str, Any]:
        job.add_wall(run_id, started)
        runs.advance(run_id, "done")
        return {"run_id": run_id}

    return job.execute(job_id, run_id, progress_cb, locate=locate, scan=scan, finish=finish)


# ---- what the client reads ------------------------------------------------------------------
def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        known = _SHA.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    with _LOCK:
        _SHA[key] = digest.hexdigest()
    return digest.hexdigest()


def adapter_file(key: str) -> Path | None:
    """The chosen checkpoint of a finished host run, if there is one."""
    row = row_for(key) if KEY.fullmatch(key) else None
    if row is None or row.status != "done" or row.chosen_step is None:
        return None
    path = storage.checkpoint_file(row.token, row.chosen_step)
    return path if path.is_file() else None


def state(job: Job) -> dict[str, Any] | None:
    """The host run behind a training job, as the client mirrors it."""
    key = _key_of(job.params)
    if key is None:
        return None
    row = row_for(key)
    out: dict[str, Any] = {"key": key, "state": job.params.get("training_state")}
    if row is None:
        return {**out, "released": True}
    manifest = row.manifest
    out.update({
        "phase": row.status, "checkpoints": row.checkpoints, "evaluation": row.evaluation,
        "chosen_step": row.chosen_step, "adapter_scale": row.adapter_scale,
        "metrics": {k: v for k, v in row.metrics.items() if k in _SHARED_METRICS},
        "class_word": manifest.get("class_word", ""),
        "captions": {str(i["asset_id"]): {"caption": i["caption"],
                                          "removed": i.get("removed", [])}
                     for i in manifest.get("items", []) if i.get("caption")},
        "error": redact_text(row.error) if row.error else "",
    })
    if (path := adapter_file(key)) is not None:
        out["adapter"] = {"sha256": _sha256(path), "size": path.stat().st_size}
    return out


# ---- cleanup ----------------------------------------------------------------------------
def release(key: str) -> dict[str, Any]:
    """The client is done with the run: delete it now, or as soon as no job of
    it is live (a live one is canceled)."""
    from .. import queue

    if not KEY.fullmatch(key):
        raise RequestError(400, "not a run key", code="invalid_request", field="key")
    row = row_for(key)
    if row is None:
        return {"released": True, "found": False}
    live = [j.id for j in _jobs_for(key) if j.id is not None and j.status in _LIVE]
    if live:
        for job_id in live:
            queue.cancel(job_id)
        runs.merge_metrics(int(row.id or 0), released=True)
        return {"released": False, "found": True, "canceling": live}
    _delete(row)
    return {"released": True, "found": True}


def _delete(row: TrainingRun) -> None:
    from ..remote import host

    key = str(row.request_id or "").removeprefix(runs.HOSTED_PREFIX)
    jobs = _jobs_for(key)
    names: set[str] = set()
    for job in jobs:
        names |= host.upload_names(job.params)
    storage.remove_run_files(row.token)
    with db.session() as s:
        for job in jobs:
            found = s.get(Job, job.id)
            if found is not None:
                found.params_json = json.dumps({"training": {"key": key}, "released": True})
                s.add(found)
        stored = s.get(TrainingRun, row.id)
        if stored is not None:
            s.delete(stored)
        s.commit()
    host.drop_uploads(names, keep=host.live_uploads())


def sweep(wall: float, ttl: float) -> list[str]:
    """Delete host runs released by their client or unchanged for `ttl` seconds,
    once no job of theirs is live. Returns the keys deleted."""
    with db.session() as s:
        rows = list(s.exec(select(TrainingRun).where(
            col(TrainingRun.request_id).like(f"{runs.HOSTED_PREFIX}%"))))
    deleted = []
    for row in rows:
        key = str(row.request_id or "").removeprefix(runs.HOSTED_PREFIX)
        if any(j.status in _LIVE for j in _jobs_for(key)):
            continue
        changed = row.updated_at if row.updated_at.tzinfo else row.updated_at.replace(tzinfo=UTC)
        if row.metrics.get("released") or wall - changed.timestamp() > ttl:
            _delete(row)
            deleted.append(key)
    if deleted:
        logger.info("deleted %d training run(s) clients sent here", len(deleted))
    return deleted
