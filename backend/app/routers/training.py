"""Character adapter training over HTTP.

`plan` is a dry run that writes nothing. Creating a run freezes the plan and
queues one `adapter_train` job; the run's progress is that job's progress and
it is canceled through the ordinary job cancel. Resuming queues a new job for
the same run, which continues from what the run saved. Deleting a run removes
its files and its adapter.

`device` sends the run to the connected session host (`remote`) instead of this
machine's GPU; the run row here stays the run, mirrored while the host works.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from ..training import families, runs, service
from .common import error_responses

router = APIRouter(tags=["training"])

_DEVICE = ("Where the run trains: this machine (local) or the connected session host "
           "(remote).")


class TrainingPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings: families.Settings = Field(default_factory=families.Settings)
    revision: int | None = Field(default=None, ge=1,
                                 description="The reference-set revision; the latest if omitted.")
    captions: bool = Field(default=False, description="Write the captions now (Florence-2 on "
                                                      "the CPU, several seconds per image).")
    device: Literal["local", "remote"] = Field(default="local", description=_DEVICE)


class TrainingCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    settings: families.Settings = Field(default_factory=families.Settings)
    revision: int | None = Field(default=None, ge=1)
    captions: dict[int, Annotated[str, Field(min_length=1, max_length=600)]] = Field(
        default_factory=dict, description="Captions by asset id to use instead of generated "
                                          "ones; identity traits are still removed.")
    request_id: str | None = None
    device: Literal["local", "remote"] | None = Field(default=None, description=_DEVICE)


class TrainingResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: Literal["local", "remote"] | None = Field(
        default=None, description=f"{_DEVICE} Absent: where the run's last job ran. State "
                                  "does not move between devices, so changing it starts "
                                  "training again from step 0.")


@router.post("/reference-sets/{set_id}/training/plan", responses=error_responses(400, 404, 503))
async def plan_training(set_id: int, body: TrainingPlanRequest) -> dict[str, Any]:
    """What a run would use, reject and hold out, whether it fits this card and
    about how long it would take. Nothing is written and the GPU is not used."""
    return await asyncio.to_thread(service.plan, set_id, body.settings, body.revision,
                                   with_captions=body.captions, device=body.device)


@router.post("/reference-sets/{set_id}/training",
             responses=error_responses(400, 404, 409, 503))
async def create_training(set_id: int, body: TrainingCreateRequest) -> dict[str, Any]:
    """Freeze the plan into a run and queue its `adapter_train` job."""
    return await service.start(set_id, body.settings, body.revision,
                               request_id=body.request_id,
                               caption_overrides=body.captions, device=body.device)


@router.get("/training-runs")
async def list_training(
        reference_set: Annotated[int | None, Query(ge=1)] = None) -> list[dict[str, Any]]:
    rows = await asyncio.to_thread(runs.listing, reference_set)
    return [runs.view(row) for row in rows]


@router.get("/training-runs/{run_id}", responses=error_responses(404))
async def read_training(run_id: int) -> dict[str, Any]:
    return runs.view(await asyncio.to_thread(runs.require, run_id))


@router.post("/training-runs/{run_id}/resume", responses=error_responses(404, 409, 503))
async def resume_training(run_id: int,
                          body: TrainingResumeRequest | None = None) -> dict[str, Any]:
    """Queue a new job for an unfinished run; it continues from its last checkpoint."""
    return await service.resume(run_id, body.device if body else None)


@router.delete("/training-runs/{run_id}", responses=error_responses(404, 409))
async def delete_training(run_id: int, detach: bool = False) -> dict[str, Any]:
    """Delete a run with its files and its adapter. An adapter attached to a
    character is refused (409 `attached`) unless `detach=true`, which first
    removes it from the character as a new revision."""
    return await service.remove(run_id, detach=detach)
