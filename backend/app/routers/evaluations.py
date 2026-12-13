"""Evaluations and bounded corrections of gallery assets.

Reads return what was measured, what was estimated and what is not assessed
at all. A correction runs only when asked, as an ordinary tool job on the
asset; the original is never replaced.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from .. import corrections, evaluations
from .common import error_responses

router = APIRouter(tags=["evaluations"])


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checks: list[str] | None = Field(
        default=None, max_length=16,
        description="Run only these checks. Omit for the default technical checks.")


class CorrectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: str = Field(min_length=1, max_length=200,
                         description="A `finding` from GET /api/assets/{id}/corrections.")


@router.get("/assets/{asset_id}/evaluations", responses=error_responses(404))
async def get_evaluations(asset_id: int) -> dict[str, Any]:
    """Stored results grouped by check, the latest per method, plus what is not assessed."""
    return await asyncio.to_thread(evaluations.read, asset_id)


@router.post("/assets/{asset_id}/evaluations", responses=error_responses(400, 404))
async def run_evaluations(asset_id: int, body: EvaluateRequest | None = None) -> dict[str, Any]:
    """Run the checks now, record them, and return the asset's evaluations."""
    checks = body.checks if body is not None else None
    return await asyncio.to_thread(evaluations.run, asset_id, checks)


@router.get("/assets/{asset_id}/corrections", responses=error_responses(400, 404))
async def get_corrections(asset_id: int) -> dict[str, Any]:
    """Fixes proposed for objective findings, findings with no fix and why, and
    the attempts already made from this asset's chain."""
    evaluations.require_image(asset_id)
    return await asyncio.to_thread(corrections.proposals, asset_id)


@router.post("/assets/{asset_id}/corrections", responses=error_responses(400, 404, 409, 503))
async def run_correction(asset_id: int, body: CorrectionRequest) -> dict[str, Any]:
    """Run one proposed fix as an ordinary job. 409 once the finding has had
    its two attempts."""
    return await corrections.run(asset_id, body.finding)
