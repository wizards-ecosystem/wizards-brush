from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .. import db
from ..models import AssetRead
from ..problems import RequestError
from .common import error_responses

router = APIRouter(tags=["grid archive"])


@router.post("/generate/grid", responses=error_responses(410))
async def refuse_new_grid() -> None:
    raise RequestError(410, "new X/Y grids are no longer generated in Brush",
                       code="grid_authoring_removed",
                       suggestions=["Use Studio for one generation or ComfyUI for a parameter sweep."])


@router.get("/grids/{group_id}")
async def get_grid(group_id: str) -> dict:
    jobs = db.list_jobs_by_group(group_id)
    if not jobs:
        raise HTTPException(status_code=404, detail="grid not found")
    x_param = None
    y_param = None
    x_values: list[str] = []
    y_values: list[str] = []
    # Batch-load every cell's asset in one query instead of one SELECT per cell.
    first_ids = [(j.result.get("asset_ids") or [None])[0] for j in jobs]
    assets_by_id = {a.id: a for a in db.get_assets([i for i in first_ids if i])}
    cells = []
    for j, first_id in zip(jobs, first_ids, strict=False):
        g = j.params.get("grid", {})
        x_param = x_param or g.get("x_param")
        y_param = y_param or g.get("y_param")
        x, y = str(g.get("x", "")), str(g.get("y", ""))
        if x not in x_values:
            x_values.append(x)
        if y not in y_values:
            y_values.append(y)
        a = assets_by_id.get(first_id) if first_id else None
        asset = AssetRead.of(a) if a else None
        cells.append({"x": x, "y": y, "job_id": j.id, "status": j.status, "asset": asset})
    return {
        "group_id": group_id, "kind": jobs[0].kind,
        "x_param": x_param, "x_values": x_values,
        "y_param": y_param, "y_values": [v for v in y_values if v != ""] or None,
        "cells": cells,
    }
