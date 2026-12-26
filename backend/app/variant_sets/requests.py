"""Variant Set requests: preview, create, read and wait, as HTTP and MCP send them.

A recipe arrives inline or by saved id, may have its sources replaced, and is
checked against the same lane gates the generate routes apply before anything
is queued. Refusals are HTTP exceptions with the route's status and detail.
"""
from __future__ import annotations

import asyncio
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..problems import RequestError
from ..queue import lane_for
from . import expansion, operations, service, store
from .recipe import RecipeError, RecipeSpec


class CollectionChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "new", "existing"] = "none"
    id: int | None = None


class CreateSetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="", max_length=service.MAX_NAME_CHARS)
    recipe: RecipeSpec | None = None
    recipe_id: int | None = None
    sources: list[int] | None = Field(
        default=None, max_length=3,
        description="Replaces the recipe's sources, so one saved recipe can run on new "
                    "material.")
    request_id: str | None = None
    collection: CollectionChoice = Field(default_factory=CollectionChoice)


class PreviewBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipe: RecipeSpec | None = None
    recipe_id: int | None = None
    sources: list[int] | None = Field(default=None, max_length=3)
    limit: int = Field(default=100, ge=0, le=expansion.HARD_MAX_COMBINATIONS)


def http_error(error: service.VariantSetError) -> HTTPException:
    return HTTPException(status_code=error.status, detail=error.detail)


def recipe_from(body_recipe: RecipeSpec | None, recipe_id: int | None,
                sources: list[int] | None) -> tuple[RecipeSpec, int | None]:
    if (body_recipe is None) == (recipe_id is None):
        raise HTTPException(status_code=400, detail="give exactly one of `recipe` or `recipe_id`")
    if body_recipe is None:
        row = store.get_recipe(int(recipe_id or 0))
        if row is None:
            raise HTTPException(status_code=404, detail="recipe not found")
        try:
            spec = RecipeSpec.model_validate(row.config)
        except ValidationError as error:
            raise HTTPException(status_code=409,
                                detail=f"the saved recipe no longer validates: {error}") from None
    else:
        spec = body_recipe
    if sources is not None:
        spec = spec.model_copy(update={"sources": list(sources)})
    return spec, recipe_id


async def remote_blocker(spec: RecipeSpec) -> str | None:
    """Why this recipe's Remote GPU stages cannot run now, or None."""
    from ..routers.job_api import remote_blocker as blocker_for
    from ..routers.job_api import remote_state

    remote = [i + 1 for i, stage in enumerate(spec.stages)
              if lane_for(stage.operation, stage.params) == "remote"]
    if not remote:
        return None
    blocker = blocker_for(await remote_state())
    if blocker is None:
        return None
    which = f"stage {remote[0]}" if len(remote) == 1 else "stages " + ", ".join(map(str, remote))
    return f"{blocker} ({which} of this set run there.)"


def local_requirements(spec: RecipeSpec) -> None:
    """The same refusals the generate routes make, made before anything is queued."""
    from ..routers.images import require_local_gpu, require_model_access

    local = [stage for stage in spec.stages if lane_for(stage.operation, stage.params) == "local"]
    if not local:
        return
    require_local_gpu()
    variants = {stage.params.get("model_variant") for stage in local}
    variants |= {overrides.get("model_variant") for stage in local
                 for per_value in stage.value_params.values() for overrides in per_value.values()}
    for variant in variants:
        require_model_access({"model_variant": variant})


async def preset_context(spec: RecipeSpec) -> Any:
    """The resolver context for preset stages, with a fresh Remote GPU state."""
    if not any(stage.preset is not None for stage in spec.stages):
        return None
    from ..routers.job_api import plan_context

    return await plan_context()


def expanded(spec: RecipeSpec, context: Any) -> RecipeSpec:
    """Preset stages expanded and pinned, so lane checks see real operations."""
    from . import presets

    try:
        return presets.expand(spec, specs=operations.registry_specs(), context=context)[0]
    except RecipeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None


async def preview(body: PreviewBody) -> dict[str, Any]:
    """Every combination, its effective prompt and its output name, creating
    nothing. Naming collisions are reported, not raised."""
    spec, _ = recipe_from(body.recipe, body.recipe_id, body.sources)
    context = await preset_context(spec)
    try:
        result = await asyncio.to_thread(service.preview, spec, limit=body.limit, context=context)
    except service.VariantSetError as error:
        raise http_error(error) from None
    if blocker := await remote_blocker(RecipeSpec.model_validate(result["recipe"])):
        result["warnings"] = [*result.get("warnings", []), blocker]
    return result


async def create(body: CreateSetBody) -> dict[str, Any]:
    """Create a set and queue its first stage. A resubmitted `request_id`
    returns the original set with `created: false`."""
    from ..routers.common import normalize_request_id

    spec, recipe_id = recipe_from(body.recipe, body.recipe_id, body.sources)
    request_id = normalize_request_id(body.request_id)
    if body.collection.mode == "existing" and body.collection.id is None:
        raise HTTPException(status_code=400, detail="choose the collection to add results to")
    if not (request_id and store.set_for_request(request_id)):
        spec = await asyncio.to_thread(expanded, spec, await preset_context(spec))
    local_requirements(spec)
    resubmitted = bool(request_id and store.set_for_request(request_id))
    if not resubmitted and (blocker := await remote_blocker(spec)):
        raise RequestError(503, blocker, code="remote_offline", field="recipe",
                           suggestions=["Connect a remote session, or give the stage "
                                        "params.device = \"local\"."])
    try:
        made = await service.create_set(
            spec, name=body.name, recipe_id=recipe_id, request_id=request_id,
            collection_id=body.collection.id if body.collection.mode == "existing" else None,
            new_collection=body.collection.mode == "new",
        )
    except service.VariantSetError as error:
        raise http_error(error) from None
    assert made.set.id is not None
    return {**service.set_view(made.set), "created": made.created}


async def detail(set_id: int, *, items: bool) -> dict[str, Any]:
    """The set, its recipe snapshot and, when asked, every item, reconciled first."""
    if store.get_set(set_id) is None:
        raise HTTPException(status_code=404, detail="variant set not found")
    await service.reconcile_set(set_id)
    row = store.get_set(set_id)
    assert row is not None
    out = {**service.set_view(row), "recipe": row.recipe}
    if items:
        out["items"] = service.item_views(store.items_for_set(set_id))
    return out


async def wait(set_id: int, timeout: float, *, items: bool) -> dict[str, Any]:
    """Return once the set is no longer active, or at `timeout` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        row = store.get_set(set_id)
        if row is None:
            raise HTTPException(status_code=404, detail="variant set not found")
        if row.status != store.ACTIVE or loop.time() >= deadline:
            break
        await asyncio.sleep(min(0.5, max(0.0, deadline - loop.time())))
    view = await detail(set_id, items=items)
    return {"set": view, "settled": view["status"] != store.ACTIVE}
