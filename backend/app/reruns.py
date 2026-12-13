"""Run a finished job again with its stored params.

`reseed` picks a fresh seed ("generate more"); without it the job is
reproduced exactly ("retry"). The original upload (img2img, inpaint, i2v) is
reused from the saved params, so nothing is uploaded again.

A retry is a replacement attempt, so once its new job has been accepted the
failed row is moved out of the live queue ledger. Generate more keeps the
source row: it is a creative branch, not a correction of a failure. The row is
superseded only after the submit succeeds, so a transient enqueue error never
hides the useful failure diagnosis. A retry of a conversation turn's job joins
that turn's group, so its output appears in the conversation.
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from . import db, operations, sessions
from .models import JobStatus
from .queue import hub


def _announce_superseded(job_id: int, kind: str) -> None:
    hub.emit({"type": "job", "id": job_id, "kind": kind, "status": JobStatus.canceled.value})


async def rerun(job_id: int, *, reseed: bool = False) -> dict[str, Any]:
    from .routers.common import model_key_for, submit
    from .utils.seeds import resolve_seed

    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    handler = operations.handler(job.kind)
    if not handler:
        raise HTTPException(status_code=400, detail=f"kind '{job.kind}' cannot be re-run")
    if not reseed:
        from .variant_sets import service as variant_sets

        if variant_sets.is_variant_group(job.group_id):
            try:
                redirected = await variant_sets.retry_for_job(job_id)
            except variant_sets.VariantSetError as error:
                raise HTTPException(status_code=error.status, detail=error.detail) from None
            if redirected is not None:
                if db.supersede_failed_job(
                        job_id, f"{db.SUPERSEDED}{redirected['job_id']}"):
                    _announce_superseded(job_id, job.kind)
                return redirected
    params = dict(job.params)
    if reseed and "seed" in params:
        params["seed"] = resolve_seed(None)
    current_model = model_key_for(job.kind, params)
    model_warning = ""
    if job.model_key and current_model and job.model_key != current_model:
        model_warning = (
            f"Model slot changed: the original resolved to {job.model_key}, but it now resolves "
            f"to {current_model}. This rerun follows the saved slot name. Cancel and Edit the "
            "queued job if that is not what you want."
        )
    group_id = request_id = None
    if not reseed and job.group_id and job.group_id.startswith(sessions.GROUP_PREFIX):
        group_id, request_id = job.group_id, f"{job.group_id}-retry-{job_id}"
        earlier = db.job_for_request(request_id)
        if earlier is not None:
            return {"job_id": int(earlier.id or 0), "duplicate": True}
    result = await submit(job.kind, params, handler, group_id=group_id, request_id=request_id)
    if model_warning:
        result["model_warning"] = model_warning
    if not reseed and db.supersede_failed_job(job_id, f"{db.SUPERSEDED}{result['job_id']}"):
        _announce_superseded(job_id, job.kind)
        result["replaced_job_id"] = job_id
    return result
