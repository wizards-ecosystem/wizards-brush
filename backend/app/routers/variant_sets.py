from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import db, finishing, validators
from ..config import settings
from ..queue import lane_for, on_job_terminal
from ..redaction import redact
from ..spritesheet import ExportProfile as SpriteProfile
from ..variant_sets import expansion, operations, requests, service, store
from ..variant_sets.schemas import ItemView, RecipeView, SetDetail, SetView, SetWait
from .common import error_responses

router = APIRouter(tags=["variant-sets"])

# Children finishing is how a set advances to its next stage.
on_job_terminal(service.LISTENER, service.on_job_terminal)


class CancelResult(BaseModel):
    canceled: int = Field(description="Variants stopped: waiting ones canceled, running ones told to stop.")


# ---- capabilities --------------------------------------------------------------------------
@router.get("/variant-sets/capabilities")
async def capabilities() -> dict[str, Any]:
    """What a recipe may use here and now: operations the live registry offers
    (with their input requirements), finishing processors, validation checks,
    and the combination cap."""
    specs = operations.registry_specs()
    return {
        "authoring": False,
        "operations": [{
            "kind": op.kind, "title": specs[op.kind].get("title", op.kind),
            "min_sources": op.min_sources, "max_sources": op.max_sources, "mask": op.mask,
            "takes_source": op.takes_source, "note": op.note,
            "lane": lane_for(op.kind),
        } for op in operations.available(specs)],
        "set_controlled": sorted(operations.SET_CONTROLLED),
        "finishing": await asyncio.to_thread(finishing.describe),
        "validators": validators.registered(),
        "cap": expansion.configured_cap(),
        "limits": {"stages": expansion.MAX_STAGES, "axes_per_stage": expansion.MAX_AXES_PER_STAGE,
                   "values_per_axis": expansion.MAX_VALUES_PER_AXIS,
                   "value_chars": expansion.MAX_VALUE_CHARS},
    }


# ---- recipes ----------------------------------------------------------------------------------
def _recipe_view(row: Any) -> dict[str, Any]:
    return {"id": row.id, "name": row.name, "description": row.description,
            "recipe": row.config, "created_at": row.created_at, "updated_at": row.updated_at}


@router.get("/variant-recipes", response_model=list[RecipeView])
async def list_recipes() -> list[dict[str, Any]]:
    return [_recipe_view(r) for r in store.list_recipes()]


@router.get("/variant-recipes/{recipe_id}", response_model=RecipeView,
            responses=error_responses(404))
async def get_recipe(recipe_id: int) -> dict[str, Any]:
    row = store.get_recipe(recipe_id)
    if row is None:
        raise HTTPException(status_code=404, detail="recipe not found")
    return _recipe_view(row)


# ---- sets ---------------------------------------------------------------------------------------


@router.get("/variant-sets", response_model=list[SetView])
async def list_sets(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    return [service.set_view(r) for r in store.list_sets(limit=max(1, min(limit, 500)),
                                                         offset=max(0, offset))]


@router.get("/variant-sets/{set_id}", response_model=SetDetail,
            response_model_exclude_unset=True, responses=error_responses(404))
async def get_set(set_id: int, items: bool = True) -> dict[str, Any]:
    """The set, its frozen recipe snapshot and every item's live state.

    Reading also reconciles: anything a missed notification left behind is
    settled before it is shown.
    """
    return await requests.detail(set_id, items=items)


@router.get("/variant-sets/{set_id}/wait", response_model=SetWait,
            response_model_exclude_unset=True, responses=error_responses(404))
async def wait_set(
    set_id: int,
    timeout: float = Query(30.0, ge=0.0, le=60.0,
                           description="Seconds to wait for the set to settle."),
    items: bool = Query(False, description="Include every item in the answer."),
) -> dict[str, Any]:
    """Long-poll: return once the set is no longer active, or at `timeout`.

    A set settles as `complete`, `incomplete` or `canceled`.
    `settled: false` means existing work is still active.
    """
    return await requests.wait(set_id, timeout, items=items)


@router.get("/variant-sets/{set_id}/items", response_model=list[ItemView],
            response_model_exclude_unset=True, responses=error_responses(404))
async def list_items(
    set_id: int, stage: int | None = None, state: str | None = None,
    limit: int | None = Query(None, ge=1, le=10_000, description="Page size; all by default."),
    offset: int = Query(0, ge=0),
) -> list[dict[str, Any]]:
    """Items in stage-then-combination order, optionally filtered and paged."""
    if store.get_set(set_id) is None:
        raise HTTPException(status_code=404, detail="variant set not found")
    rows = store.items_for_set(set_id, stage=stage)
    if state:
        rows = [r for r in rows if r.state == state]
    rows = rows[offset:offset + limit] if limit is not None else rows[offset:]
    return service.item_views(rows)


@router.get("/variant-sets/{set_id}/items/{item_id}", response_model=ItemView,
            response_model_exclude_unset=True, responses=error_responses(404))
async def get_item(set_id: int, item_id: int) -> dict[str, Any]:
    item = store.get_item(item_id)
    if item is None or item.set_id != set_id:
        raise HTTPException(status_code=404, detail="variant not found in this set")
    view = service.item_views([item])[0]
    view["params"] = redact(item.params)   # input paths, relative to the app folder
    return view


@router.post("/variant-sets/{set_id}/cancel", response_model=CancelResult,
             responses=error_responses(404))
async def cancel(set_id: int) -> dict[str, Any]:
    try:
        return await service.cancel(set_id)
    except service.VariantSetError as error:
        raise requests.http_error(error) from None


# ---- export ---------------------------------------------------------------------------------------
class ExportBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_intermediate: bool = False


@router.post("/variant-sets/{set_id}/sprites/preview", responses=error_responses(400, 404, 409))
async def preview_sprites(set_id: int, profile: SpriteProfile) -> dict[str, Any]:
    """The pages, their sizes, the frame order and rectangles, and any missing
    frames a sheet or atlas export would have. Draws and writes nothing."""
    from ..variant_sets import sprites

    try:
        return await asyncio.to_thread(sprites.preview, set_id, profile)
    except service.VariantSetError as error:
        raise requests.http_error(error) from None


@router.post("/variant-sets/{set_id}/sprites", responses=error_responses(400, 404, 409))
async def export_sprites(set_id: int, profile: SpriteProfile) -> dict[str, Any]:
    """Build a sprite sheet or atlas (PNG pages plus a versioned manifest, in a
    ZIP), validate it, and publish it as an artifact. Download it from
    `file_url`; it stays available until `expires_at`."""
    from .. import client_tag
    from ..variant_sets import sprites

    try:
        return await asyncio.to_thread(
            sprites.export, set_id, profile,
            include_generation=settings.effective_bool("embed_metadata"),
            client=client_tag.current())
    except service.VariantSetError as error:
        raise requests.http_error(error) from None


@router.get("/variant-sets/{set_id}/manifest", responses=error_responses(404))
async def manifest(set_id: int, include_intermediate: bool = False) -> dict[str, Any]:
    """The manifest an export would contain, without building the archive."""
    from ..variant_sets import export

    try:
        return await asyncio.to_thread(
            export.manifest, set_id, include_intermediate=include_intermediate,
            include_generation=settings.effective_bool("embed_metadata"))
    except service.VariantSetError as error:
        raise requests.http_error(error) from None


@router.post("/variant-sets/{set_id}/export", responses=error_responses(404))
async def export_set(set_id: int, body: ExportBody | None = None) -> FileResponse:
    """Every successful output under its deterministic name, plus a manifest
    mapping each file to its variant. The same writer as the gallery export."""
    import os
    import tempfile
    from pathlib import Path

    from starlette.background import BackgroundTask

    from .. import exports
    from ..variant_sets import export
    from ..variant_sets.expansion import slug

    options = body or ExportBody()
    include_generation = settings.effective_bool("embed_metadata")
    try:
        plan = await asyncio.to_thread(export.plan, set_id,
                                       include_intermediate=options.include_intermediate,
                                       include_generation=include_generation)
    except service.VariantSetError as error:
        raise requests.http_error(error) from None
    settings.ensure_dirs()
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=settings.temp_path)
    os.close(fd)

    def _build() -> None:
        exports.write_zip(Path(tmp), plan.entries, include_generation=include_generation,
                          extra=plan.extra)
        for entry in plan.entries:          # an export is a use, as in the gallery
            if entry.asset.id is not None:
                db.mark_used(int(entry.asset.id))

    try:
        await asyncio.to_thread(_build)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
    filename = f"{slug(plan.row.name) or 'variant-set'}-{plan.row.id}.zip"
    return FileResponse(tmp, media_type="application/zip", filename=filename,
                        background=BackgroundTask(lambda: Path(tmp).unlink(missing_ok=True)))


@router.post("/variant-sets/preview", responses=error_responses(410))
@router.post("/variant-sets", responses=error_responses(410))
@router.post("/variant-sets/masks", responses=error_responses(410))
@router.post("/variant-sets/{set_id}/retry", responses=error_responses(410))
@router.post("/variant-sets/{set_id}/items/{item_id}/rerun", responses=error_responses(410))
@router.delete("/variant-sets/{set_id}", responses=error_responses(410))
@router.post("/variant-recipes", responses=error_responses(410))
@router.put("/variant-recipes/{recipe_id}", responses=error_responses(410))
@router.post("/variant-recipes/{recipe_id}/clone", responses=error_responses(410))
@router.delete("/variant-recipes/{recipe_id}", responses=error_responses(410))
async def retired() -> None:
    raise service.retired()
