from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Query

from ..training import retention, retired, runs
from .common import error_responses

router = APIRouter(tags=["legacy training"])


@router.post("/reference-sets/{set_id}/training/plan", responses=error_responses(410))
@router.post("/reference-sets/{set_id}/training", responses=error_responses(410))
async def refuse_character_training(set_id: int) -> None:
    raise retired()


@router.post("/training-runs/{run_id}/resume", responses=error_responses(410))
async def refuse_resume(run_id: int) -> None:
    raise retired()


@router.get("/training-runs")
async def list_training(
        reference_set: Annotated[int | None, Query(ge=1)] = None) -> list[dict[str, Any]]:
    rows = await asyncio.to_thread(runs.listing, reference_set)
    return [runs.view(row) for row in rows]


@router.get("/training-runs/{run_id}", responses=error_responses(404))
async def read_training(run_id: int) -> dict[str, Any]:
    return runs.view(await asyncio.to_thread(runs.require, run_id))


@router.delete("/training-runs/{run_id}", responses=error_responses(404, 409))
async def delete_training(run_id: int, detach: bool = False) -> dict[str, Any]:
    """Delete a run with its files and its adapter. An adapter attached to a
    character is refused (409 `attached`) unless `detach=true`, which first
    removes it from the character as a new revision."""
    return await asyncio.to_thread(retention.delete, run_id, detach=detach)
