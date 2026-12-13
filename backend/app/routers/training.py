"""Character adapter training over HTTP.

`plan` is a dry run that writes nothing. Creating a run freezes the plan and
queues one `adapter_train` job; the run's progress is that job's progress and
it is canceled through the ordinary job cancel. Resuming queues a new job for
the same run, which continues from what the run saved. Deleting a run removes
its files and its adapter.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from ..training import families, retention, runs, service
from .common import error_responses, normalize_request_id, submit

router = APIRouter(tags=["training"])
_CREATING = asyncio.Lock()


class TrainingPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings: families.Settings = Field(default_factory=families.Settings)
    revision: int | None = Field(default=None, ge=1,
                                 description="The reference-set revision; the latest if omitted.")
    captions: bool = Field(default=False, description="Write the captions now (Florence-2 on "
                                                      "the CPU, several seconds per image).")


class TrainingCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings: families.Settings = Field(default_factory=families.Settings)
    revision: int | None = Field(default=None, ge=1)
    captions: dict[int, Annotated[str, Field(min_length=1, max_length=600)]] = Field(
        default_factory=dict, description="Captions by asset id to use instead of generated "
                                          "ones; identity traits are still removed.")
    request_id: str | None = None


async def _queue(run_id: int) -> dict[str, Any]:
    from ..training.job import run_training

    submitted = await submit("adapter_train", {"run_id": run_id}, run_training)
    if "job_id" in submitted:
        await asyncio.to_thread(runs.update, run_id, job_id=submitted["job_id"])
    return submitted


@router.post("/reference-sets/{set_id}/training/plan", responses=error_responses(400, 404, 503))
async def plan_training(set_id: int, body: TrainingPlanRequest) -> dict[str, Any]:
    """What a run would use, reject and hold out, whether it fits this card and
    about how long it would take. Nothing is written and the GPU is not used."""
    return await asyncio.to_thread(service.plan, set_id, body.settings, body.revision,
                                   with_captions=body.captions)


@router.post("/reference-sets/{set_id}/training", responses=error_responses(400, 404, 409))
async def create_training(set_id: int, body: TrainingCreateRequest) -> dict[str, Any]:
    """Freeze the plan into a run and queue its `adapter_train` job."""
    request_id = normalize_request_id(body.request_id)
    if request_id and (existing := await asyncio.to_thread(runs.by_request, request_id)):
        return {**runs.view(existing), "duplicate": True}
    async with _CREATING:
        row = await asyncio.to_thread(service.create, set_id, body.settings, body.revision,
                                      request_id=request_id, caption_overrides=body.captions)
        assert row.id is not None
        await _queue(row.id)
    return {**runs.view(runs.require(row.id)), "duplicate": False}


@router.get("/training-runs")
async def list_training(
        reference_set: Annotated[int | None, Query(ge=1)] = None) -> list[dict[str, Any]]:
    rows = await asyncio.to_thread(runs.listing, reference_set)
    return [runs.view(row) for row in rows]


@router.get("/training-runs/{run_id}", responses=error_responses(404))
async def read_training(run_id: int) -> dict[str, Any]:
    return runs.view(await asyncio.to_thread(runs.require, run_id))


@router.post("/training-runs/{run_id}/resume", responses=error_responses(404, 409))
async def resume_training(run_id: int) -> dict[str, Any]:
    """Queue a new job for an unfinished run; it continues from its last checkpoint."""
    async with _CREATING:
        await asyncio.to_thread(service.resumable, run_id)
        await _queue(run_id)
    return runs.view(runs.require(run_id))


@router.delete("/training-runs/{run_id}", responses=error_responses(404, 409))
async def delete_training(run_id: int, detach: bool = False) -> dict[str, Any]:
    """Delete a run with its files and its adapter. An adapter attached to a
    character is refused (409 `attached`) unless `detach=true`, which first
    removes it from the character as a new revision."""
    async with _CREATING:
        return await asyncio.to_thread(retention.delete, run_id, detach=detach)
