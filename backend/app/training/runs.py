"""Training run rows: the phase order, persistence and the API view.

A run moves forward through its phases and ends done, failed or canceled. A
failed, canceled or interrupted run starts again from `preparing` when its job
is rerun, and every phase skips the work its row and files say is finished, so
a resumed run continues rather than starting over. Only a done run is final.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlmodel import col, select

from .. import db
from ..models import JobStatus, TrainingRun
from ..problems import RequestError
from ..redaction import redact_text

PHASES = ("queued", "preparing", "caching", "training", "evaluating", "attaching", "done")
ENDINGS = ("failed", "canceled")
STATUSES = (*PHASES, *ENDINGS)
ACTIVE = frozenset(PHASES[:-1])
# The request id of a run a session host keeps for a client's run (`hosted`):
# not this install's run, so never listed here.
HOSTED_PREFIX = "client-run:"


def get(run_id: int) -> TrainingRun | None:
    with db.session() as s:
        return s.get(TrainingRun, run_id)


def require(run_id: int) -> TrainingRun:
    row = get(run_id)
    if row is None:
        raise RequestError(404, f"training run {run_id} does not exist", code="not_found",
                           field="run_id",
                           suggestions=["List training runs and pass one of their ids."])
    return row


def by_request(request_id: str) -> TrainingRun | None:
    with db.session() as s:
        return s.exec(select(TrainingRun).where(TrainingRun.request_id == request_id)).first()


def listing(set_id: int | None = None) -> list[TrainingRun]:
    with db.session() as s:
        query = select(TrainingRun).where(
            col(TrainingRun.request_id).is_(None)
            | ~col(TrainingRun.request_id).startswith(HOSTED_PREFIX)
        ).order_by(col(TrainingRun.id).desc())
        if set_id is not None:
            query = query.where(TrainingRun.set_id == set_id)
        return list(s.exec(query))


def merge_metrics(run_id: int, **values: Any) -> None:
    with db.session() as s:
        row = s.get(TrainingRun, run_id)
        if row is not None:
            row.metrics_json = json.dumps({**row.metrics, **values})
            row.updated_at = datetime.now(UTC)
            s.add(row)
            s.commit()


def effective_status(row: TrainingRun) -> str:
    """The stored status, or `interrupted` when an unfinished run has no live job."""
    if row.status not in ACTIVE:
        return row.status
    job = db.get_job(row.job_id) if row.job_id is not None else None
    if job is None or job.status not in (JobStatus.queued.value, JobStatus.running.value):
        return "interrupted"
    return row.status


def _dataset_view(manifest: dict[str, Any]) -> dict[str, Any]:
    keep = ("asset_id", "content_hash", "role", "reason", "framing", "crop", "bucket",
            "upscale", "caption", "removed")
    return {
        "counts": manifest.get("counts", {}),
        "framings": manifest.get("framings", {}),
        "class_word": manifest.get("class_word", ""),
        "items": [{k: v for k, v in item.items() if k in keep}
                  for item in manifest.get("items", [])],
    }


def view(row: TrainingRun) -> dict[str, Any]:
    job = db.get_job(row.job_id) if row.job_id is not None else None
    evaluation = row.evaluation
    return {
        "id": row.id,
        "reference_set": {"id": row.set_id, "revision": row.set_revision,
                          "digest": row.set_digest},
        "family": row.family,
        "base_model": {"id": row.base_model, "revision": row.base_revision},
        "target_model": {"id": row.target_model, "revision": row.target_revision},
        "status": effective_status(row),
        "phase": row.status,
        "device": (str(job.params.get("device") or "local") if job is not None
                   else str(row.metrics.get("state_on") or "local")),
        "job": ({"id": job.id, "status": job.status, "progress": job.progress,
                 "message": redact_text(job.message)} if job is not None else None),
        "settings": row.settings,
        "trigger": row.manifest.get("trigger", ""),
        "dataset": _dataset_view(row.manifest),
        "checkpoints": row.checkpoints,
        "evaluation": ({**evaluation, "label": "automated estimate"} if evaluation else {}),
        "chosen_step": row.chosen_step,
        "adapter": ({"resource": row.resource_id, "family": row.family,
                     "scale": row.adapter_scale, "trigger": row.manifest.get("trigger", ""),
                     "attached_revision": row.attached_revision}
                    if row.resource_id else None),
        "metrics": row.metrics,
        "error": redact_text(row.error) if row.error else "",
        "created_at": row.created_at, "updated_at": row.updated_at,
        "started_at": row.started_at, "finished_at": row.finished_at,
    }
