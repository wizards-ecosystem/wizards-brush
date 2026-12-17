"""Sessions over HTTP: a conversation over images as a tree of turns.

A turn's jobs are sent in the kind form `POST /api/jobs` accepts and judged by
the same code, all before any is created. Views carry job and asset read
models, never rows or file paths. Deleting a session archives it; assets and
jobs are never deleted.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from .. import client_tag, sessions
from .common import error_responses

router = APIRouter(tags=["sessions"])


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=120)


class SessionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=120)
    archived: bool | None = None
    head_turn_id: int | None = Field(default=None, ge=1,
                                     description="Move to another turn of this session.")


class TurnCreate(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "parent_id": 3, "text": "Same character and outfit, six more",
            "intent": {"operation": "variations", "target": 41, "count": 6,
                       "keep": ["identity", "outfit"]},
            "jobs": [{"kind": "image_edit", "params": {"prompt": "same person, new pose"},
                      "inputs": {"images": [41]}}],
            "request_id": "my-client-turn-000000000001",
        }]},
    )

    parent_id: int | None = Field(default=None, ge=1,
                                  description="An earlier turn of this session; null for a root.")
    text: str = Field(default="", max_length=8000, description="The person's words, verbatim.")
    intent: sessions.Intent
    state: sessions.StateChange | None = Field(
        default=None, description="Changes to the parent's state; null clears a role or key.")
    jobs: list[sessions.TurnJob] = Field(default_factory=list, max_length=sessions.MAX_JOBS)
    compile: bool = Field(
        default=False, description="Derive the jobs from intent and the resulting state "
                                   "instead of sending them; the answer carries `compiled`.")
    dry_run: bool = Field(
        default=False, description="With compile: store and queue nothing, and return the "
                                   "state and `compiled` that a real turn would have.")
    expected_plan_hash: str | None = Field(
        default=None, pattern=r"^sha256:[0-9a-f]{64}$",
        description="The dry run's compiled.execution_plan_hash. A different plan is refused "
                    "before any turn or job is recorded.")
    request_id: str | None = Field(
        default=None, description="Idempotency key (16-128 of A-Z a-z 0-9 _ -). Resending it "
                                  "returns the turn it made.")


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_ids: list[int] = Field(max_length=sessions.MAX_SELECTED,
                                 description="Outputs of this turn, in order.")


@router.post("/sessions", responses=error_responses(400))
async def create_session(body: SessionCreate) -> dict[str, Any]:
    return await asyncio.to_thread(sessions.create_session, body.title,
                                   client=client_tag.current())


@router.get("/sessions")
async def list_sessions(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    include_archived: bool = False,
) -> dict[str, Any]:
    """Newest activity first. `next_offset` is null on the last page."""
    return await asyncio.to_thread(sessions.list_sessions, limit=limit, offset=offset,
                                   include_archived=include_archived)


@router.get("/sessions/intent-schema")
async def intent_schema() -> dict[str, Any]:
    """What a compiled turn reads: the intent's JSON Schema, the reference roles,
    the operations and the settings keys the compiler understands."""
    from .. import intents

    return intents.schema()


@router.get("/sessions/{session_id}", responses=error_responses(404))
async def read_session(session_id: int) -> dict[str, Any]:
    """The session and a summary of every turn, oldest first."""
    return await asyncio.to_thread(sessions.get_session, session_id)


@router.patch("/sessions/{session_id}", responses=error_responses(400, 404))
async def update_session(session_id: int, body: SessionPatch) -> dict[str, Any]:
    return await asyncio.to_thread(sessions.update_session, session_id, title=body.title,
                                   archived=body.archived, head_turn_id=body.head_turn_id)


@router.delete("/sessions/{session_id}", responses=error_responses(404))
async def archive_session(session_id: int) -> dict[str, Any]:
    """Archive the session. Its turns, jobs and assets are kept."""
    return await asyncio.to_thread(sessions.update_session, session_id, archived=True)


@router.post("/sessions/{session_id}/turns", responses=error_responses(400, 404, 409, 503))
async def create_turn(session_id: int, body: TurnCreate) -> dict[str, Any]:
    """Record a turn, make it the head, and queue its jobs under the turn's group id.

    Every job is validated strictly before any is created; a refusal names
    `jobs[i]`. An empty `jobs` list records a note or a decision point. With
    `compile` the server derives the jobs from the intent and the turn's
    state, and a refusal names the intent or state field to change.
    """
    return await sessions.create_turn(
        session_id, parent_id=body.parent_id, text=body.text, intent=body.intent,
        state=body.state, jobs=body.jobs, request_id=body.request_id,
        client=client_tag.current(), compile=body.compile, dry_run=body.dry_run,
        expected_plan_hash=body.expected_plan_hash)


@router.get("/sessions/{session_id}/turns/{turn_id}", responses=error_responses(404))
async def read_turn(session_id: int, turn_id: int) -> dict[str, Any]:
    """The whole turn. Trashed outputs and references are listed in `missing`."""
    return await asyncio.to_thread(sessions.get_turn, session_id, turn_id)


@router.put("/sessions/{session_id}/turns/{turn_id}/selection",
            responses=error_responses(400, 404))
async def put_selection(session_id: int, turn_id: int, body: Selection) -> dict[str, Any]:
    return await asyncio.to_thread(sessions.set_selection, session_id, turn_id, body.asset_ids)
