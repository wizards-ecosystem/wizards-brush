"""Reference sets over HTTP: revisioned, ordered references by role.

Saving is a compare-and-set: an update names the `base_revision` it started
from, and a save from an older revision is a 409 rather than a silent
overwrite. Views carry asset ids, never file paths.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from .. import client_tag, profiles, reference_summaries, references
from .common import error_responses

router = APIRouter(tags=["references"])


class ReferenceSetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    kind: references.Kind = Field(
        default="generic", description="Fixed at creation. A profile kind takes the roles "
                                       "identity, outfit, pose, scene and style.")
    definition: dict[str, Any] = Field(
        description="{description, notes, roles: [{role, label, entries: [{asset_id, mask_id, "
                    "note}]}], representatives, profile: {prompt, adapters: [{resource, "
                    "family, scale, trigger}], identity_min, character}}")


class IdentityScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_ids: list[Annotated[int, Field(ge=1)]] = Field(
        min_length=1, max_length=profiles.MAX_SCORE_ASSETS)
    revision: int | None = Field(default=None, ge=1)


class ReferenceSetUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    definition: dict[str, Any]
    base_revision: int = Field(ge=1, description="The revision this edit started from.")
    name: str | None = Field(default=None, min_length=1, max_length=80)


@router.get("/reference-sets")
async def list_sets(include_archived: bool = False,
                    kind: references.Kind | None = None) -> list[dict[str, Any]]:
    """One summary per set. `portrait_asset_id`, `character` (an outfit's owner), `counts`
    and a character's `health` come from the list itself; health reads cached face scans
    only and never scans."""
    return await asyncio.to_thread(reference_summaries.listing,
                                   include_archived=include_archived, kind=kind)


@router.post("/reference-sets", responses=error_responses(400, 404, 409))
async def create_set(body: ReferenceSetCreate) -> dict[str, Any]:
    """Create a set from gallery assets, as revision 1."""
    return await asyncio.to_thread(references.create, body.name, body.definition,
                                   kind=body.kind, client=client_tag.current())


@router.get("/reference-sets/{set_id}/identity", responses=error_responses(400, 404, 503))
async def identity_summary(set_id: int,
                           revision: Annotated[int | None, Query(ge=1)] = None) -> dict[str, Any]:
    """How a character set's identity references agree with each other. The
    first read of an image detects and embeds its face on the CPU."""
    return await asyncio.to_thread(profiles.identity_summary, set_id, revision)


@router.post("/reference-sets/{set_id}/identity/score", responses=error_responses(400, 404, 503))
async def identity_score(set_id: int, body: IdentityScoreRequest) -> dict[str, Any]:
    """Each asset's strongest face against a character set's identity references."""
    return await asyncio.to_thread(profiles.score, set_id, body.asset_ids, body.revision)


@router.get("/reference-sets/{set_id}", responses=error_responses(404))
async def read_set(set_id: int,
                   revision: Annotated[int | None, Query(ge=1)] = None) -> dict[str, Any]:
    return await asyncio.to_thread(references.get, set_id, revision)


@router.put("/reference-sets/{set_id}", responses=error_responses(400, 404, 409))
async def update_set(set_id: int, body: ReferenceSetUpdate) -> dict[str, Any]:
    """Save a new revision. Plans that used an earlier revision keep it."""
    return await asyncio.to_thread(references.update, set_id, body.definition,
                                   base_revision=body.base_revision, name=body.name,
                                   client=client_tag.current())


@router.post("/reference-sets/{set_id}/archive", responses=error_responses(404))
async def archive_set(set_id: int) -> dict[str, Any]:
    return await asyncio.to_thread(references.archive, set_id, True)


@router.post("/reference-sets/{set_id}/unarchive", responses=error_responses(404, 409))
async def unarchive_set(set_id: int) -> dict[str, Any]:
    return await asyncio.to_thread(references.archive, set_id, False)
