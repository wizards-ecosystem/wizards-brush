"""Evaluations and bounded corrections of gallery assets.

Reads return what was measured, what was estimated and what is not assessed
at all. A correction runs only when asked, as an ordinary tool job on the
asset; the original is never replaced.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .. import corrections, db, evaluations, validators
from ..models import AssetKind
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


def _image(asset_id: int) -> None:
    asset = db.get_asset(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.kind != AssetKind.image.value:
        raise HTTPException(status_code=400, detail=f"asset {asset_id} is not an image")


@router.get("/assets/{asset_id}/evaluations", responses=error_responses(404))
async def get_evaluations(asset_id: int) -> dict[str, Any]:
    """Stored results grouped by check, the latest per method, plus what is not assessed."""
    if db.get_asset(asset_id) is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return await asyncio.to_thread(evaluations.grouped, asset_id)


@router.post("/assets/{asset_id}/evaluations", responses=error_responses(400, 404))
async def run_evaluations(asset_id: int, body: EvaluateRequest | None = None) -> dict[str, Any]:
    """Run the checks now, record them, and return the asset's evaluations."""
    _image(asset_id)
    checks = body.checks if body is not None else None
    if checks is not None:
        known = validators.default_checks()
        unknown = [name for name in checks if name not in known]
        if unknown:
            raise HTTPException(status_code=400,
                                detail=f"unknown check(s) {unknown}; known: {known}")
    await asyncio.to_thread(evaluations.evaluate_asset, asset_id, source="request",
                            checks=checks)
    return await asyncio.to_thread(evaluations.grouped, asset_id)


@router.get("/assets/{asset_id}/corrections", responses=error_responses(400, 404))
async def get_corrections(asset_id: int) -> dict[str, Any]:
    """Fixes proposed for objective findings, findings with no fix and why, and
    the attempts already made from this asset's chain."""
    _image(asset_id)
    return await asyncio.to_thread(corrections.proposals, asset_id)


@router.post("/assets/{asset_id}/corrections", responses=error_responses(400, 404, 409, 503))
async def run_correction(asset_id: int, body: CorrectionRequest) -> dict[str, Any]:
    """Run one proposed fix as an ordinary job. 409 once the finding has had
    its two attempts."""
    from .tools import submit_tool

    _image(asset_id)
    row, proposal = await asyncio.to_thread(corrections.reserve, asset_id, body.finding)
    assert row.id is not None
    try:
        submitted = await submit_tool(proposal["tool"], asset_id, dict(proposal["params"]))
    except Exception:
        await asyncio.to_thread(corrections.release, int(row.id))
        raise
    attempt = await asyncio.to_thread(corrections.attach_job, int(row.id),
                                      int(submitted["job_id"]))
    return {"job_id": submitted["job_id"], "correction": attempt,
            "attempts_left": max(0, corrections.MAX_ATTEMPTS - int(attempt["attempt"] or 0))}
