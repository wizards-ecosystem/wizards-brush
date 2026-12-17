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

A turn sent with ``compile`` has no client jobs: ``intents.compile`` derives
them from the intent and the resulting state, and its account is stored on
the turn as ``compiled`` so the turn reads the same forever. Otherwise
``intent`` is recorded and returned as sent.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from . import db, log, mask_shapes
from .edit_references import SetRef
from .mask_shapes import MaskShape, Resolved
from .models import Asset, AssetRead, Job, JobRead, JobStatus, Turn, WorkSession
from .problems import RequestError, as_request_error

if TYPE_CHECKING:
    from .intents import Compiled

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


class SetBinding(SetRef):
    """A role bound to a reference set; the state records the revision used."""


AssetIds = Annotated[list[Annotated[int, Field(ge=1)]],
                     Field(min_length=1, max_length=MAX_REFERENCE_IDS)]
Binding = AssetIds | SetBinding


class Intent(BaseModel):
    """What was asked, described independently of any model. A compiled turn's
    jobs are derived from it (`intents`); otherwise it is recorded as sent."""
    model_config = ConfigDict(extra="forbid")

    operation: Operation
    target: int | None = Field(default=None, ge=1, description="The asset the turn acts on.")
    mask: Annotated[int, Field(ge=1)] | MaskShape | None = Field(
        default=None,
        description="inpaint: a mask asset the size of the target, white where it should "
                    "change, or a shape in fractions of the target ({box | ellipse | polygon, "
                    "feather, invert}) that is stored as one.")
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
                        field="session_id", suggestions=["List sessions and pass one of their ids."])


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
def _pin(binding: Binding, role: str, field: str) -> Binding:
    """A new binding checked against live assets and existing sets, with a
    reference set's revision made explicit."""
    from . import references

    if isinstance(binding, SetBinding):
        found = (references.get(binding.reference_set, binding.revision)
                 if binding.asset_ids is None else
                 binding.resolve(references.role_entries, role, field=field))
        return binding.model_copy(update={"revision": int(found["revision"])})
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
        role: _pin(value, role, f"intent.references.{role}")
        for role, value in intent.references.items()}
    for role, value in change.references.items():
        field = f"state.references.{role}"
        pinned = None if value is None else _pin(value, role, field)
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
            await job_api.refresh_image_profile(entry.kind, entry.params)
            job_api.prepare_job(_job_body(entry, dry_run=True))
        except HTTPException as error:
            raise _at(index, error) from None
    for index, entry in enumerate(entries):
        try:
            await job_api.require_runnable(entry.kind, entry.params.get("device"))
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


async def complete_unsubmitted() -> int:
    """Submit every turn that was recorded but never submitted. Returns how many.

    A turn is committed before its jobs are created, so a failure in between
    leaves it with none until its request id is sent again, which a client may
    never do. Runs at startup; `_submit` recovers jobs an earlier attempt made,
    so running it twice creates nothing twice.
    """
    with db.session() as s:
        pending = list(s.exec(select(Turn).where(col(Turn.submitted_at).is_(None))
                              .order_by(col(Turn.id))))
    completed = 0
    for turn in pending:
        try:
            await _submit(turn)
        except Exception as error:  # noqa: BLE001 — one bad turn must not block the rest
            logger.warning("turn %s could not be submitted: %s", turn.id, error)
            continue
        completed += 1
    return completed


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


def _status(jobs: Sequence[Job], turn: Turn) -> TurnStatus:
    """A turn's status, leaving out failed jobs whose retry replaced them."""
    return turn_status([j.status for j in jobs if not db.is_superseded(j)], _planned_count(turn))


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
        ids = value.get("asset_ids") if isinstance(value, dict) else value
        if isinstance(ids, list):
            out.extend(int(v) for v in ids)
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
    mentioned = [*[intent[k] for k in ("target", "mask") if intent.get(k)], *turn.selected,
                 *_reference_ids(intent), *_reference_ids(turn.state),
                 *[int(a.id) for a in outputs if a.id is not None]]
    missing: list[int] = []
    for asset_id in mentioned:
        if asset_id not in missing and db.get_asset(int(asset_id)) is None:
            missing.append(int(asset_id))
    view: dict[str, Any] = {
        "id": turn.id, "session_id": turn.session_id, "parent_id": turn.parent_id,
        "text": turn.text, "intent": intent, "state": turn.state, "group_id": turn.group_id,
        "status": _status(jobs, turn),
        "jobs": [JobRead.of(j).model_dump(mode="json") for j in jobs],
        "outputs": [AssetRead.of(a).model_dump(mode="json") for a in live],
        "selected": turn.selected, "missing": missing, "children": children,
        "client": turn.client, "created_at": turn.created_at,
    }
    if (compiled := turn.compiled) is not None:
        view["compiled"] = compiled
    if duplicate is not None:
        view["duplicate"] = duplicate
    return view


def _summary(turn: Turn, jobs: list[Job], children: list[int]) -> dict[str, Any]:
    return {"id": turn.id, "parent_id": turn.parent_id, "text": turn.text,
            "operation": turn.intent.get("operation"),
            "status": _status(jobs, turn),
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


def discard_if_empty(session_id: int) -> bool:
    """Delete a session that has no turns. A session started for a first turn
    that was refused or only previewed would otherwise stay in the list."""
    with db.session() as s:
        row = s.get(WorkSession, session_id)
        if row is None or _turns(s, session_id):
            return False
        s.delete(row)
        s.commit()
        return True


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


def session_of_turn(turn_id: int) -> int | None:
    with db.session() as s:
        turn = s.get(Turn, turn_id)
        return int(turn.session_id) if turn is not None else None


def _by_request(request_id: str) -> Turn | None:
    with db.session() as s:
        return s.exec(select(Turn).where(Turn.request_id == request_id)).first()


def session_of_request(request_id: str | None) -> int | None:
    """The session a request id already made a turn in, if any: how a first turn
    sent without a session id finds its session when it is sent again."""
    from .routers.common import normalize_request_id

    try:
        rid = normalize_request_id(request_id)
    except HTTPException as error:
        raise as_request_error(error) from None
    prior = _by_request(rid) if rid else None
    return int(prior.session_id) if prior is not None else None


async def _replayed(session_id: int, turn: Turn) -> dict[str, Any]:
    if turn.session_id != session_id:
        raise RequestError(409, f"request_id already made turn {turn.id} in session "
                                f"{turn.session_id}", code="conflict", field="request_id",
                           retryable=False)
    await _submit(turn)
    return turn_view(turn, duplicate=True)


def _prompt_of(turn: Turn) -> str | None:
    """The prompt a turn sent: its compiled one, else its first job's, else its intent's."""
    compiled = turn.compiled or {}
    found = str((compiled.get("prompt") or {}).get("text") or "").strip()
    if found:
        return found
    for planned in turn.planned_jobs:
        for child in planned.get("children") or []:
            found = str(child.get("prompt") or "").strip()
            if found:
                return found
    return str(turn.intent.get("prompt") or "").strip() or None


def _nearest_prompt(turn: Turn | None) -> str | None:
    """The prompt of `turn` or of its nearest ancestor that had one."""
    seen: set[int] = set()
    with db.session() as s:
        while turn is not None and turn.id is not None and turn.id not in seen:
            seen.add(turn.id)
            if (found := _prompt_of(turn)) is not None:
                return found
            turn = s.get(Turn, turn.parent_id) if turn.parent_id else None
    return None


def _asset_prompt(asset_id: int) -> str | None:
    """The prompt that made an asset: its job's, else that of the turn the job ran under."""
    asset = db.get_asset(asset_id)
    job = db.get_job(int(asset.job_id)) if asset is not None and asset.job_id else None
    if job is None:
        return None
    found = str(job.params.get("prompt") or "").strip()
    if found:
        return found
    if not str(job.group_id or "").startswith(GROUP_PREFIX):
        return None
    with db.session() as s:
        turn = s.exec(select(Turn).where(Turn.group_id == job.group_id)).first()
    return _nearest_prompt(turn)


def _character_adapters(set_id: int, revision: int | None) -> dict[str, Any] | None:
    """A character set's name and attached adapters, for the compiler."""
    from . import references
    from .training import adapters

    found = references.get(set_id, revision)
    if found.get("kind") != "character":
        return None
    return {"name": found["name"], "adapters": adapters.attached(set_id, revision)}


def _local_model(kind: str, params: Mapping[str, Any]) -> dict[str, Any] | None:
    from .routers.images import local_model_for

    return local_model_for(kind, dict(params))


async def _compile(intent: Intent, change: StateChange, carried: State, parent: Turn | None,
                   text: str) -> tuple[Compiled, list[TurnJob]]:
    from . import intents
    from .routers import job_api

    catalogue = await job_api.live_catalogue()

    def unavailable(kind: str) -> str | None:
        info = catalogue.get(kind)
        if info is None:
            return f"{kind} is not offered here; its model is not configured"
        return None if info.available else (info.unavailable_reason or "unavailable")

    def controls(kind: str) -> list[str]:
        return list(job_api.kind_contract(kind)[0])

    from .remote import client

    host = await client.status()
    context = intents.Context(unavailable=unavailable, controls=controls,
                              target_prompt=_asset_prompt,
                              ancestor_prompt=_nearest_prompt(parent),
                              character=_character_adapters, model=_local_model,
                              host_runs=lambda kind: client.blocker(kind, host) is None)
    compiled = intents.compile(intent, carried, context, text=text, change=change)
    return compiled, [TurnJob.model_validate(job) for job in compiled.jobs]


def _blamed(error: RequestError, compiled: Any) -> RequestError:
    """A refusal of a compiled job, renamed to the intent or state field behind it."""
    inner = str(error.field or "")
    path = inner.split(".", 1)[1] if inner.startswith("jobs[") and "." in inner else ""
    named = (compiled.field_for(path) or compiled.field_for(f"params.{path}")) if path else None
    if named is None:
        return error
    detail = str(error.detail)
    if detail.startswith("jobs[") and ": " in detail:
        detail = detail.split(": ", 1)[1]
    return RequestError(error.status_code, f"{named}: {detail}", code=error.code, field=named,
                        valid_options=error.valid_options, suggestions=error.suggestions,
                        retryable=error.retryable, state=error.state)


def _compiled_view(compiled: Compiled, planned: list[dict[str, Any]], *, parent_id: int | None,
                   carried: State, shape: dict[str, Any] | None) -> dict[str, Any]:
    from . import operations
    from .redaction import redact
    from .remote.host import resolved_model
    from .studio.contracts import digest

    view = compiled.view()
    first = (planned[0].get("children") or [{}])[0] if planned else {}
    if "reference_plan" in first:
        view["reference_plan"] = first["reference_plan"]
        view["model_prompt"] = first.get("model_prompt", "")
    if "reference_skipped" in first:
        view["reference_skipped"] = first["reference_skipped"]

    execution = []
    material = []
    for request, job in zip(compiled.jobs, planned, strict=True):
        seed = request["params"].get("seed")
        fixed_seed = isinstance(seed, int | float) and seed >= 0
        kind = job["kind"]
        for child in job["children"]:
            entry = {"kind": kind, "device": operations.device(kind, child),
                     "model": resolved_model(kind, child), "params": child}
            execution.append(redact(entry))
            stable = dict(child)
            if not fixed_seed:
                stable.pop("seed", None)
            if shape is not None:
                stable.pop("mask_path", None)
            material.append({**entry, "params": stable})
    view["execution"] = execution
    view["job_count"] = len(execution)
    view["images"] = sum(max(1, int(job["params"].get("batch") or 1)) for job in execution)
    view["execution_plan_hash"] = digest({
        "parent_id": parent_id,
        "references": carried.model_dump(mode="json")["references"],
        "shape": {k: v for k, v in shape.items() if k != "asset_id"} if shape else None,
        "execution": material,
    }, domain="wizards-brush/turn-execution/v1")
    return view


def _shaped_mask(intent: Intent, *, persist: bool) -> Resolved:
    """intent.mask as an asset id, a shape drawn at the target's size first. A
    dry run draws the shape to check it and stores nothing."""
    shaped = mask_shapes.resolve(intent.mask, intent.target, field="intent.mask",
                                 target_field="intent.target", persist=persist)
    if shaped.account is None and shaped.asset_id is not None \
            and db.get_asset(shaped.asset_id) is None:
        raise RequestError(404, f"intent.mask: asset {shaped.asset_id} does not exist or is in "
                                "the trash", code="not_found", field="intent.mask")
    return shaped


def _show_shape(view: dict[str, Any], shape: dict[str, Any]) -> None:
    """A dry run stores no mask, so its jobs show the shape that would become one."""
    for job in view.get("jobs") or []:
        inputs = job.get("inputs") or {}
        if "mask" in inputs:
            job["inputs"] = {**inputs, "mask": shape}
    for job in view.get("execution") or []:
        if "mask_path" in job["params"]:
            job["params"].pop("mask_path")
            job["mask_shape"] = shape


async def create_turn(session_id: int, *, parent_id: int | None, text: str, intent: Intent,
                      state: StateChange | None, jobs: Sequence[TurnJob],
                      request_id: str | None, client: str = "", compile: bool = False,
                      dry_run: bool = False,
                      expected_plan_hash: str | None = None) -> dict[str, Any]:
    """Record a turn, make it the session's head, and queue its jobs.

    Everything is judged before anything is written: the parent, the intent's
    assets and sets, the state, and every job. The same `request_id` returns
    the turn it made and creates nothing new. With `compile` the jobs are
    derived from the intent and the resulting state; with `dry_run` as well,
    nothing is stored or queued and the answer is what would happen.
    """
    from .routers.common import normalize_request_id

    if compile and jobs:
        raise _bad("send compile or jobs, not both: a compiled turn derives its own jobs",
                   "compile", code="ambiguous_request")
    if dry_run and not compile:
        raise _bad("dry_run previews a compiled turn; send compile: true with it", "dry_run")
    if expected_plan_hash is not None and (not compile or dry_run):
        raise _bad("expected_plan_hash is only for submitting a compiled turn", "expected_plan_hash")
    try:
        rid = normalize_request_id(request_id)
    except HTTPException as error:
        raise as_request_error(error) from None
    if rid and not dry_run and (prior := _by_request(rid)) is not None:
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
    change = state or StateChange()
    carried = derive_state(_parent_state(parent), intent, change)
    shaped = _shaped_mask(intent, persist=not dry_run)
    if shaped.account is not None:
        intent = intent.model_copy(update={"mask": shaped.asset_id or intent.target})
    compiled_view: dict[str, Any] | None = None
    if compile:
        try:
            compiled, jobs = await _compile(intent, change, carried, parent, text)
            try:
                planned, handlers = await prepare_jobs(jobs)
            except RequestError as error:
                raise _blamed(error, compiled) from None
            compiled_view = _compiled_view(compiled, planned, parent_id=parent_id,
                                           carried=carried, shape=shaped.account)
            stale = (expected_plan_hash is not None
                     and expected_plan_hash != compiled_view["execution_plan_hash"])
            if shaped.account is not None:
                mask_view = dict(shaped.account)
                if dry_run or stale:
                    mask_view["asset_id"] = None
                    _show_shape(compiled_view, mask_view["shape"])
                compiled_view["mask_shape"] = mask_view
            if stale:
                raise RequestError(
                    409, "The rendering plan changed. Nothing was queued. Review the updated plan.",
                    code="plan_stale", field="expected_plan_hash", retryable=False,
                    state={"compiled": compiled_view},
                    suggestions=["Review state.compiled and pass its execution_plan_hash to submit."])
        except BaseException:
            if shaped.account is not None and shaped.asset_id is not None:
                mask_shapes.discard(shaped.asset_id)
            raise
        if dry_run:
            return {"dry_run": True, "state": carried.model_dump(mode="json"),
                    "compiled": compiled_view}
    else:
        try:
            planned, handlers = await prepare_jobs(jobs)
        except BaseException:
            if shaped.account is not None and shaped.asset_id is not None:
                mask_shapes.discard(shaped.asset_id)
            raise
    group_id = f"{GROUP_PREFIX}{uuid.uuid4().hex}"
    now = _now()
    with db.session() as s:
        turn = Turn(session_id=session_id, parent_id=parent_id, text=text,
                    intent_json=json.dumps(intent.model_dump(mode="json")),
                    state_json=json.dumps(carried.model_dump(mode="json")),
                    group_id=group_id, jobs_json=json.dumps(planned), request_id=rid,
                    client=client, created_at=now,
                    compiled_json=json.dumps(compiled_view) if compiled_view else None)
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

