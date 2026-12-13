"""Sessions: a conversation over images, kept as a tree of turns.

A turn records the person's words, a structured intent, the state carried
after it, and the jobs it ran. The caller supplies those jobs in the job API's
kind form; they are judged by that API's own code, all before any is created,
and created through the one fan-out path under the turn's random
``turn-<hex>`` group id. A turn's jobs and outputs are found through that
group id. Going back is a new turn whose parent is an earlier one, so nothing
in a turn changes after its jobs are submitted except the selection.

State is carried, not re-derived. A turn's state is its parent's state with
the turn's own changes laid over it, per reference role and per setting key:

* a role or key the turn does not mention is inherited unchanged;
* a value replaces it (from ``intent.references`` or ``state.references`` /
  ``state.settings``, which must agree when both name a role);
* ``null`` in ``state.references`` or ``state.settings`` clears it.

A role listed in ``intent.keep`` may not also be replaced or cleared, and a
reference list may not be empty, so no request means two things. A reference
set bound without a revision is pinned to its current head in the state.

Nothing here interprets ``intent``: it is recorded and returned as sent.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from . import db, log
from .models import Asset, AssetRead, Job, JobRead, JobStatus, Turn, WorkSession
from .problems import RequestError, as_request_error

logger = log.get("sessions")

GROUP_PREFIX = "turn-"
MAX_JOBS = 16
MAX_SELECTED = 64
MAX_SETTINGS = 64
MAX_SETTINGS_BYTES = 16_384
MAX_REFERENCE_IDS = 16

KeepRole = Literal["identity", "outfit", "pose", "scene", "style", "lighting", "composition"]
ReferenceRole = Literal["identity", "outfit", "pose", "scene", "style", "lighting",
                        "composition", "base"]
Operation = Literal["generate", "edit", "variations", "inpaint", "outpaint", "upscale",
                    "remove_background", "other"]
TurnStatus = Literal["empty", "queued", "running", "done", "failed", "partial", "canceled"]


class SetBinding(BaseModel):
    """A role bound to a reference set; the state records the revision used."""
    model_config = ConfigDict(extra="forbid")

    reference_set: int = Field(ge=1)
    revision: int | None = Field(default=None, ge=1,
                                 description="Omit for the set's current head.")


AssetIds = Annotated[list[Annotated[int, Field(ge=1)]],
                     Field(min_length=1, max_length=MAX_REFERENCE_IDS)]
Binding = AssetIds | SetBinding


class Intent(BaseModel):
    """What was asked, described independently of any model. Recorded, not interpreted."""
    model_config = ConfigDict(extra="forbid")

    operation: Operation
    target: int | None = Field(default=None, ge=1, description="The asset the turn acts on.")
    count: int = Field(default=1, ge=1, le=8)
    keep: list[KeepRole] = Field(default_factory=list,
                                 description="Roles carried unchanged from the parent turn.")
    references: dict[ReferenceRole, Binding] = Field(
        default_factory=dict, description="Asset ids or a reference set, per role.")
    prompt: str = Field(default="", max_length=8000,
                        description="Text meant for the image model, when it differs from text.")
    notes: str = Field(default="", max_length=4000)

    @field_validator("keep")
    @classmethod
    def _distinct(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("keep lists a role twice")
        return value


def _check_settings(value: dict[str, Any]) -> dict[str, Any]:
    if len(value) > MAX_SETTINGS:
        raise ValueError(f"settings may hold at most {MAX_SETTINGS} keys")
    if any(not key or len(key) > 64 for key in value):
        raise ValueError("a settings key must be 1-64 characters")
    if len(json.dumps(value)) > MAX_SETTINGS_BYTES:
        raise ValueError(f"settings may be at most {MAX_SETTINGS_BYTES} bytes of JSON")
    return value


class State(BaseModel):
    """The context carried after a turn."""
    model_config = ConfigDict(extra="forbid")

    references: dict[ReferenceRole, Binding] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)


class StateChange(BaseModel):
    """A turn's changes to its parent's state. `null` clears a role or key."""
    model_config = ConfigDict(extra="forbid")

    references: dict[ReferenceRole, Binding | None] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("settings")
    @classmethod
    def _bounded(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _check_settings(value)


# ---- refusals ------------------------------------------------------------------------------
def _bad(message: str, field: str, code: str = "invalid_request") -> RequestError:
    return RequestError(400, message, code=code, field=field)


def _no_session(session_id: int) -> RequestError:
    return RequestError(404, f"session {session_id} does not exist", code="not_found",
                        field="session_id", suggestions=["List sessions with GET /api/sessions."])


def _no_turn(session_id: int, turn_id: int, field: str = "turn_id") -> RequestError:
    return RequestError(404, f"session {session_id} has no turn {turn_id}", code="not_found",
                        field=field)


def _now() -> datetime:
    return datetime.now(UTC)


def _clean_title(title: str) -> str:
    cleaned = " ".join((title or "").split())
    if len(cleaned) > 120:
        raise _bad("title may be at most 120 characters", "title")
    return cleaned


# ---- references and state ------------------------------------------------------------------
def _pin(binding: Binding, field: str) -> Binding:
    """A new binding checked against live assets and existing sets, with a
    reference set's revision made explicit."""
    from . import references

    if isinstance(binding, SetBinding):
        found = references.get(binding.reference_set, binding.revision)
        return SetBinding(reference_set=binding.reference_set, revision=int(found["revision"]))
    for index, asset_id in enumerate(binding):
        asset = db.get_asset(asset_id)
        if asset is None:
            raise RequestError(404, f"{field}[{index}]: asset {asset_id} does not exist or is "
                                    "in the trash", code="not_found", field=f"{field}[{index}]")
        if asset.kind != "image":
            raise _bad(f"{field}[{index}]: asset {asset_id} is a {asset.kind}, not an image",
                       f"{field}[{index}]")
    if len(set(binding)) != len(binding):
        raise _bad(f"{field} lists an asset twice", field)
    return list(binding)


def _plain(value: Binding | None) -> Any:
    return value.model_dump() if isinstance(value, SetBinding) else value


def derive_state(parent: State, intent: Intent, change: StateChange) -> State:
    """The state after a turn: the parent's, with the turn's changes laid over it."""
    overlay: dict[str, Binding | None] = {
        role: _pin(value, f"intent.references.{role}")
        for role, value in intent.references.items()}
    for role, value in change.references.items():
        field = f"state.references.{role}"
        pinned = None if value is None else _pin(value, field)
        if role in overlay and _plain(overlay[role]) != _plain(pinned):
            raise _bad(f"intent.references and state.references disagree about {role}", field,
                       code="ambiguous_request")
        overlay[role] = pinned
    for role in intent.keep:
        if role in overlay:
            raise _bad(f"intent.keep keeps {role}, which this turn also "
                       f"{'clears' if overlay[role] is None else 'replaces'}", "intent.keep",
                       code="ambiguous_request")
    bound: dict[str, Binding] = {str(role): value for role, value in parent.references.items()}
    for name, bound_value in overlay.items():
        if bound_value is None:
            bound.pop(name, None)
        else:
            bound[name] = bound_value
    settings = dict(parent.settings)
    for key, value in change.settings.items():
        if value is None:
            settings.pop(key, None)
        else:
            settings[key] = value
    try:
        _check_settings(settings)
    except ValueError as error:
        raise _bad(str(error), "state.settings") from None
    return State.model_validate({"references": bound, "settings": settings})


def _parent_state(turn: Turn | None) -> State:
    if turn is None:
        return State()
    try:
        return State.model_validate(turn.state)
    except ValueError:
        logger.warning("turn %s has an unreadable state; starting from empty", turn.id)
        return State()


# ---- jobs ----------------------------------------------------------------------------------
class TurnJob(BaseModel):
    """One job, in the kind form `POST /api/jobs` accepts."""
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(description="A kind from GET /api/jobs/kinds.")
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict,
                                   description="{images, mask, last_frame}, as for POST /api/jobs.")
    composition: dict[str, Any] | None = None


def _at(index: int, error: HTTPException) -> RequestError:
    found = as_request_error(error)
    return RequestError(
        found.status_code, f"jobs[{index}]: {found.detail}", code=found.code,
        field=f"jobs[{index}].{found.field}" if found.field else f"jobs[{index}]",
        valid_options=found.valid_options, suggestions=found.suggestions,
        retryable=found.retryable, state=found.state)


def _job_body(entry: TurnJob, *, dry_run: bool) -> Any:
    from pydantic import ValidationError

    from .routers import job_api

    try:
        return job_api.JobCreate.model_validate({
            "kind": entry.kind, "params": entry.params, "inputs": entry.inputs,
            "composition": entry.composition, "dry_run": dry_run})
    except ValidationError as error:
        first = error.errors()[0]
        path = ".".join(str(p) for p in first.get("loc", ()))
        raise RequestError(400, f"{path}: {first.get('msg')}", code="invalid_request",
                           field=path or None) from None


async def prepare_jobs(entries: Sequence[TurnJob]) -> tuple[list[dict[str, Any]],
                                                             dict[str, Callable]]:
    """Judge every job, then build them; nothing is queued and, if any is
    refused, nothing is built. Returns the planned jobs and their handlers."""
    from .routers import job_api

    for index, entry in enumerate(entries):
        try:
            job_api.prepare_job(_job_body(entry, dry_run=True))
        except HTTPException as error:
            raise _at(index, error) from None
    for index, entry in enumerate(entries):
        try:
            await job_api.require_runnable(entry.kind)
        except HTTPException as error:
            raise _at(index, error) from None
    planned: list[dict[str, Any]] = []
    handlers: dict[str, Callable] = {}
    for index, entry in enumerate(entries):
        try:
            prepared = job_api.prepare_job(_job_body(entry, dry_run=False))
        except HTTPException as error:
            raise _at(index, error) from None
        assert isinstance(prepared, job_api.PreparedJob)
        children = [{k: v for k, v in child.items() if k != "request_id"}
                    for child in job_api.fanout_children(prepared)]
        planned.append({"kind": prepared.kind, "children": children})
        handlers[prepared.kind] = prepared.handler
    return planned, handlers


def _child_request_id(group_id: str, job: int, child: int) -> str:
    return f"{group_id}-job-{job}-{child}"


async def _submit(turn: Turn, handlers: dict[str, Callable] | None = None) -> None:
    """Create the turn's planned jobs, recovering any an earlier attempt made.

    Every child's request id is scoped by the turn's random group id, so a
    retry finds exactly its own jobs and nothing another turn made.
    """
    from . import operations
    from .routers.common import submit_group

    if turn.submitted_at is not None or turn.id is None:
        return
    for index, planned in enumerate(turn.planned_jobs):
        kind = str(planned["kind"])
        handler = (handlers or {}).get(kind) or operations.handler(kind)
        if handler is None:
            logger.error("turn %s: no handler for %s; its job was not created", turn.id, kind)
            continue
        children = list(planned["children"])
        await submit_group(
            kind, handler, children, group_id=turn.group_id,
            request_ids=[_child_request_id(turn.group_id, index, n)
                         for n in range(len(children))])
    with db.session() as s:
        row = s.get(Turn, turn.id)
        if row is not None and row.submitted_at is None:
            row.submitted_at = _now()
            s.add(row)
            s.commit()


# ---- reading -------------------------------------------------------------------------------
def turn_status(statuses: Sequence[str], planned: int = 0) -> TurnStatus:
    """One word for a turn, from its jobs' statuses."""
    if not statuses:
        return "queued" if planned else "empty"
    found = set(statuses)
    if found & {JobStatus.queued.value, JobStatus.running.value}:
        return "queued" if found == {JobStatus.queued.value} else "running"
    if found == {JobStatus.done.value}:
        return "done"
    if found == {JobStatus.canceled.value}:
        return "canceled"
    if JobStatus.done.value in found:
        return "partial"
    return "failed"


def _jobs_by_group(groups: Sequence[str]) -> dict[str, list[Job]]:
    if not groups:
        return {}
    out: dict[str, list[Job]] = {g: [] for g in groups}
    with db.session() as s:
        for job in s.exec(select(Job).where(col(Job.group_id).in_(list(groups)))
                          .order_by(col(Job.id))):
            out[str(job.group_id)].append(job)
    return out


def _planned_count(turn: Turn) -> int:
    return sum(len(p.get("children") or []) for p in turn.planned_jobs)


def _outputs(job_ids: Sequence[int]) -> list[Asset]:
    """Every asset the jobs made, trashed ones included, oldest first."""
    if not job_ids:
        return []
    with db.session() as s:
        return list(s.exec(select(Asset).where(col(Asset.job_id).in_(list(job_ids)))
                           .order_by(col(Asset.id))))


def _turns(s: Any, session_id: int) -> list[Turn]:
    return list(s.exec(select(Turn).where(Turn.session_id == session_id).order_by(col(Turn.id))))


def _reference_ids(state: dict[str, Any]) -> list[int]:
    out: list[int] = []
    for value in (state.get("references") or {}).values():
        if isinstance(value, list):
            out.extend(int(v) for v in value)
    return out


def turn_view(turn: Turn, *, duplicate: bool | None = None) -> dict[str, Any]:
    """A whole turn: jobs and outputs through their read models, never raw rows."""
    assert turn.id is not None
    jobs = _jobs_by_group([turn.group_id])[turn.group_id]
    outputs = _outputs([int(j.id) for j in jobs if j.id is not None])
    live = [a for a in outputs if a.deleted_at is None]
    with db.session() as s:
        children = [int(t) for t in s.exec(select(Turn.id).where(Turn.parent_id == turn.id)
                                           .order_by(col(Turn.id))) if t is not None]
    intent = turn.intent
    mentioned = [*([intent["target"]] if intent.get("target") else []), *turn.selected,
                 *_reference_ids(intent), *_reference_ids(turn.state),
                 *[int(a.id) for a in outputs if a.id is not None]]
    missing: list[int] = []
    for asset_id in mentioned:
        if asset_id not in missing and db.get_asset(int(asset_id)) is None:
            missing.append(int(asset_id))
    view: dict[str, Any] = {
        "id": turn.id, "session_id": turn.session_id, "parent_id": turn.parent_id,
        "text": turn.text, "intent": intent, "state": turn.state, "group_id": turn.group_id,
        "status": turn_status([j.status for j in jobs], _planned_count(turn)),
        "jobs": [JobRead.of(j).model_dump(mode="json") for j in jobs],
        "outputs": [AssetRead.of(a).model_dump(mode="json") for a in live],
        "selected": turn.selected, "missing": missing, "children": children,
        "client": turn.client, "created_at": turn.created_at,
    }
    if duplicate is not None:
        view["duplicate"] = duplicate
    return view


def _summary(turn: Turn, jobs: list[Job], children: list[int]) -> dict[str, Any]:
    return {"id": turn.id, "parent_id": turn.parent_id, "text": turn.text,
            "operation": turn.intent.get("operation"),
            "status": turn_status([j.status for j in jobs], _planned_count(turn)),
            "jobs": len(jobs), "selected": turn.selected, "children": children,
            "created_at": turn.created_at}


def _cover(turns: list[Turn], jobs: dict[str, list[Job]]) -> AssetRead | None:
    """The newest turn's first live selection, else the newest live output."""
    for turn in reversed(turns):
        for asset_id in turn.selected:
            asset = db.get_asset(asset_id)
            if asset is not None:
                return AssetRead.of(asset)
    job_ids = [int(j.id) for group in jobs.values() for j in group if j.id is not None]
    if not job_ids:
        return None
    with db.session() as s:
        asset = s.exec(select(Asset).where(col(Asset.job_id).in_(job_ids),
                                           col(Asset.deleted_at).is_(None))
                       .order_by(col(Asset.id).desc())).first()
    return AssetRead.of(asset) if asset is not None else None


def _head(row: WorkSession) -> dict[str, Any]:
    return {"id": row.id, "title": row.title, "head_turn_id": row.head_turn_id,
            "archived": row.archived_at is not None, "client": row.client,
            "created_at": row.created_at, "updated_at": row.updated_at}


def _session(s: Any, session_id: int) -> WorkSession:
    row = s.get(WorkSession, session_id)
    if row is None:
        raise _no_session(session_id)
    return row


def get_session(session_id: int) -> dict[str, Any]:
    """The session and every turn as a summary, oldest first."""
    with db.session() as s:
        row = _session(s, session_id)
        turns = _turns(s, session_id)
    jobs = _jobs_by_group([t.group_id for t in turns])
    children: dict[int, list[int]] = {}
    for turn in turns:
        if turn.parent_id is not None and turn.id is not None:
            children.setdefault(turn.parent_id, []).append(turn.id)
    return {**_head(row),
            "turns": [_summary(t, jobs[t.group_id], children.get(int(t.id or 0), []))
                      for t in turns]}


def list_sessions(*, limit: int = 50, offset: int = 0,
                  include_archived: bool = False) -> dict[str, Any]:
    """Sessions with the newest activity first, each with a cover and turn count."""
    with db.session() as s:
        query = select(WorkSession)
        if not include_archived:
            query = query.where(col(WorkSession.archived_at).is_(None))
        rows = list(s.exec(query.order_by(col(WorkSession.updated_at).desc(),
                                          col(WorkSession.id).desc())
                           .offset(offset).limit(limit + 1)))
        more = len(rows) > limit
        out: list[dict[str, Any]] = []
        for row in rows[:limit]:
            turns = _turns(s, int(row.id or 0))
            jobs = _jobs_by_group([t.group_id for t in turns])
            cover = _cover(turns, jobs)
            out.append({**_head(row), "turn_count": len(turns),
                        "cover": cover.model_dump(mode="json") if cover else None})
    return {"sessions": out, "next_offset": offset + limit if more else None}


# ---- writing -------------------------------------------------------------------------------
def create_session(title: str = "", *, client: str = "") -> dict[str, Any]:
    now = _now()
    with db.session() as s:
        row = WorkSession(title=_clean_title(title), client=client, created_at=now,
                          updated_at=now)
        s.add(row)
        s.commit()
        s.refresh(row)
        logger.info("created session %s", row.id)
        return {**_head(row), "turns": []}


def update_session(session_id: int, *, title: str | None = None, archived: bool | None = None,
                   head_turn_id: int | None = None) -> dict[str, Any]:
    with db.session() as s:
        row = _session(s, session_id)
        if title is not None:
            row.title = _clean_title(title)
        if archived is not None:
            row.archived_at = (row.archived_at or _now()) if archived else None
        if head_turn_id is not None:
            turn = s.get(Turn, head_turn_id)
            if turn is None or turn.session_id != session_id:
                raise _no_turn(session_id, head_turn_id, "head_turn_id")
            row.head_turn_id = head_turn_id
        row.updated_at = _now()
        s.add(row)
        s.commit()
    return get_session(session_id)


def _turn_in(s: Any, session_id: int, turn_id: int, field: str = "turn_id") -> Turn:
    turn = s.get(Turn, turn_id)
    if turn is None or turn.session_id != session_id:
        raise _no_turn(session_id, turn_id, field)
    return turn


def get_turn(session_id: int, turn_id: int) -> dict[str, Any]:
    with db.session() as s:
        _session(s, session_id)
        turn = _turn_in(s, session_id, turn_id)
    return turn_view(turn)


def _by_request(request_id: str) -> Turn | None:
    with db.session() as s:
        return s.exec(select(Turn).where(Turn.request_id == request_id)).first()


async def _replayed(session_id: int, turn: Turn) -> dict[str, Any]:
    if turn.session_id != session_id:
        raise RequestError(409, f"request_id already made turn {turn.id} in session "
                                f"{turn.session_id}", code="conflict", field="request_id",
                           retryable=False)
    await _submit(turn)
    return turn_view(turn, duplicate=True)


async def create_turn(session_id: int, *, parent_id: int | None, text: str, intent: Intent,
                      state: StateChange | None, jobs: Sequence[TurnJob],
                      request_id: str | None, client: str = "") -> dict[str, Any]:
    """Record a turn, make it the session's head, and queue its jobs.

    Everything is judged before anything is written: the parent, the intent's
    assets and sets, the state, and every job. The same `request_id` returns
    the turn it made and creates nothing new.
    """
    from .routers.common import normalize_request_id

    try:
        rid = normalize_request_id(request_id)
    except HTTPException as error:
        raise as_request_error(error) from None
    if rid and (prior := _by_request(rid)) is not None:
        return await _replayed(session_id, prior)
    if len(jobs) > MAX_JOBS:
        raise _bad(f"a turn may run at most {MAX_JOBS} jobs", "jobs")
    with db.session() as s:
        row = _session(s, session_id)
        if row.archived_at is not None:
            raise RequestError(409, f"session {session_id} is archived", code="conflict",
                               field="session_id",
                               suggestions=["Unarchive it with PATCH {\"archived\": false}."])
        parent = _turn_in(s, session_id, parent_id, "parent_id") if parent_id else None
    if intent.target is not None and db.get_asset(intent.target) is None:
        raise RequestError(404, f"intent.target: asset {intent.target} does not exist or is in "
                                "the trash", code="not_found", field="intent.target")
    carried = derive_state(_parent_state(parent), intent, state or StateChange())
    planned, handlers = await prepare_jobs(jobs)
    group_id = f"{GROUP_PREFIX}{uuid.uuid4().hex}"
    now = _now()
    with db.session() as s:
        turn = Turn(session_id=session_id, parent_id=parent_id, text=text,
                    intent_json=json.dumps(intent.model_dump(mode="json")),
                    state_json=json.dumps(carried.model_dump(mode="json")),
                    group_id=group_id, jobs_json=json.dumps(planned), request_id=rid,
                    client=client, created_at=now)
        s.add(turn)
        try:
            s.flush()
        except IntegrityError:
            s.rollback()
            prior = _by_request(rid) if rid else None
            if prior is None:
                raise
            return await _replayed(session_id, prior)
        head = _session(s, session_id)
        head.head_turn_id = turn.id
        head.updated_at = now
        s.add(head)
        s.commit()
        s.refresh(turn)
    logger.info("session %s: turn %s with %d job(s)", session_id, turn.id, len(planned))
    await _submit(turn, handlers)
    return turn_view(turn, duplicate=False)


def set_selection(session_id: int, turn_id: int, asset_ids: Sequence[int]) -> dict[str, Any]:
    """Replace the keepers. Each must be an output of this turn and live, unless
    it was already selected (a keeper trashed later stays as a placeholder)."""
    if len(asset_ids) > MAX_SELECTED:
        raise _bad(f"at most {MAX_SELECTED} assets may be selected", "asset_ids")
    if len(set(asset_ids)) != len(asset_ids):
        raise _bad("asset_ids lists an asset twice", "asset_ids")
    with db.session() as s:
        _session(s, session_id)
        turn = _turn_in(s, session_id, turn_id)
    jobs = _jobs_by_group([turn.group_id])[turn.group_id]
    made = {int(a.id) for a in _outputs([int(j.id) for j in jobs if j.id is not None])
            if a.id is not None}
    before = set(turn.selected)
    for index, asset_id in enumerate(asset_ids):
        field = f"asset_ids[{index}]"
        if asset_id not in made:
            raise _bad(f"{field}: asset {asset_id} is not an output of turn {turn_id}", field,
                       code="invalid_option")
        if asset_id not in before and db.get_asset(asset_id) is None:
            raise RequestError(404, f"{field}: asset {asset_id} is in the trash",
                               code="not_found", field=field)
    with db.session() as s:
        row = s.get(Turn, turn_id)
        head = s.get(WorkSession, session_id)
        assert row is not None and head is not None
        row.selected_json = json.dumps([int(a) for a in asset_ids])
        head.updated_at = _now()
        s.add(row)
        s.add(head)
        s.commit()
        s.refresh(row)
    return turn_view(row)

