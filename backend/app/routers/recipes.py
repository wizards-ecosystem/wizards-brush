"""Saved generation recipes: CRUD and run, on the same job path as the form.

`POST /api/recipes/{key}/run` validates the caller's inputs against the recipe's
schema, merges them onto the frozen params, and calls `create_job`. A recipe
run is an ordinary job: the queue, provenance, client tag, dry_run and
structured errors do not grow a second implementation.
"""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from .. import client_tag, db
from .. import recipes as saved
from ..recipes import RecipeInputs, RecipeRunBody, RecipeStyle, RecipeWrite
from .common import error_responses

router = APIRouter(tags=["recipes"])


class RecipeFieldModel(BaseModel):
    name: str
    type: str
    label: str
    description: str = ""
    default: Any = None
    constraints: dict[str, Any] = Field(default_factory=dict)


class RecipeSummary(BaseModel):
    id: int
    name: str
    slug: str
    description: str
    kind: str
    fields: list[RecipeFieldModel]
    input_schema: dict[str, Any]
    styles: list[RecipeStyle] = Field(default_factory=list)
    client: str
    created_at: Any
    updated_at: Any


class RecipeRead(RecipeSummary):
    params: dict[str, Any]
    inputs: RecipeInputs


class RecipeRun(BaseModel):
    recipe_id: int
    slug: str
    name: str
    kind: str
    dry_run: bool = False
    params: dict[str, Any] | None = None
    would_queue: int | None = None
    duplicate: bool = False
    job_id: int | None = None
    job_ids: list[int] = Field(default_factory=list)
    group_id: str | None = None


class OkResult(BaseModel):
    ok: bool = True


def _read(row: Any) -> RecipeRead:
    return RecipeRead.model_validate(saved.public_recipe(row))


def _summary(row: Any) -> RecipeSummary:
    return RecipeSummary.model_validate(saved.public_recipe(row, summary=True))


@router.get("/recipes")
async def list_recipes(
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
) -> list[RecipeSummary]:
    """Saved recipes, newest first. Each row includes the schema a run must match."""
    return [_summary(row) for row in db.list_recipes(limit)]


@router.post("/recipes", responses=error_responses(400, 404, 409))
async def create_recipe(body: RecipeWrite) -> RecipeRead:
    """Save a kind's settings. `expose` names the fields a later run may change."""
    return _read(saved.create(body, client=client_tag.current()))


@router.get("/recipes/{key}", responses=error_responses(404))
async def read_recipe(key: str) -> RecipeRead:
    """One recipe by id, slug, or name, including frozen params and `input_schema`."""
    return _read(saved.find(key))


@router.put("/recipes/{key}", responses=error_responses(400, 404, 409))
async def update_recipe(key: str, body: RecipeWrite) -> RecipeRead:
    """Replace a recipe. The slug stays unless `slug` is sent. Runs already queued are unchanged."""
    return _read(saved.update(key, body))


@router.delete("/recipes/{key}", responses=error_responses(404))
async def remove_recipe(key: str) -> OkResult:
    """Delete a recipe. Jobs already queued from it are left alone."""
    row = saved.find(key)
    if row.id is None or not db.delete_recipe(row.id):
        raise saved.missing(key)
    return OkResult()


@router.post("/recipes/{key}/run", responses=error_responses(400, 404, 409, 503))
async def run_recipe(key: str, body: RecipeRunBody) -> RecipeRun:
    """Run a recipe. Inputs are checked against its schema, then submitted as a normal job.

    `dry_run` returns the params that would be stored and does not queue a job.
    It uses the same checks as `POST /api/jobs`: a local GPU kind is still
    refused when this machine cannot run one, and a remote kind is not.
    """
    return RecipeRun.model_validate(await saved.run(key, body))


