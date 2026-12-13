"""Reference sets: named, revisioned, ordered references for presets and runs.

A set groups gallery asset ids by role, in order. Each entry may carry a mask
painted on that asset and a short note. The set is reference material only:
it is not training data, and nothing here claims a model will preserve an
identity.

A set has a kind, fixed at creation. A ``generic`` set takes any role names.
A profile kind (``character``, ``outfit``, ``style``, ``scene``) takes only
the roles in :data:`ROLES`, must hold its own role, and may carry a
:class:`Profile`. Who a character is and what they wear are separate profiles,
so a character set holds no ``outfit`` role and only a character set holds an
``identity`` role. Within a role the first entries are the canonical ones: a
consumer that can take N images takes the first N.

Every save writes a new immutable revision and moves the head with a
compare-and-set on ``base_revision``, so two editors cannot silently overwrite
each other, and a plan that pinned revision 2 can always read revision 2. The
resolver reads a set through :func:`role_entries`; it pins the revision it
used in the plan, so editing the set never changes work already queued.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from . import db, log
from .models import ReferenceSet, ReferenceSetRevision
from .problems import RequestError
from .studio.contracts import ContractError, check_resource_id, digest

logger = log.get("references")

MAX_ROLES = 8
MAX_ENTRIES = 16
MAX_REPRESENTATIVES = 4
MAX_PROFILE_PROMPT = 600
MAX_PROFILE_ADAPTERS = 8

Kind = Literal["generic", "character", "outfit", "style", "scene"]
KINDS: tuple[str, ...] = get_args(Kind)
ROLES: tuple[str, ...] = ("identity", "outfit", "pose", "scene", "style")
REQUIRED_ROLE: dict[str, str] = {"character": "identity", "outfit": "outfit",
                                 "style": "style", "scene": "scene"}


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: int = Field(ge=1)
    mask_id: int | None = Field(default=None, ge=1,
                                description="A mask painted on this asset: white marks the subject.")
    note: str = Field(default="", max_length=400)


class Role(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    label: str = Field(default="", max_length=80)
    entries: list[Entry] = Field(min_length=1, max_length=MAX_ENTRIES)


class AdapterRef(BaseModel):
    """A trained adapter for a profile, by resource id: never a file path."""

    model_config = ConfigDict(extra="forbid")

    resource: str = Field(description="Resource id of the adapter, for example "
                                      "local:sha256:<hash>.")
    family: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]{0,31}$",
                        description="The model family this adapter was trained for.")
    scale: float = Field(default=1.0, ge=-2.0, le=2.0)
    trigger: str = Field(default="", max_length=200)

    @field_validator("resource")
    @classmethod
    def _resource(cls, value: str) -> str:
        text = check_resource_id(value, "resource")
        if text.partition(":")[2].startswith("/"):
            raise ContractError("resource must be a resource id, not a path",
                                field="resource", code="invalid_identifier")
        return text


class Profile(BaseModel):
    """What a profile kind adds to its references. Stored, not interpreted here."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(default="", max_length=MAX_PROFILE_PROMPT,
                        description="How to describe this subject to an image model.")
    adapters: list[AdapterRef] = Field(default_factory=list, max_length=MAX_PROFILE_ADAPTERS)
    identity_min: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Character only: the face similarity a match must reach. Absent means "
                    "the general bound.")
    character: int | None = Field(
        default=None, ge=1, description="Outfit only: the character set this outfit belongs to.")

    @model_validator(mode="after")
    def _unique(self) -> Profile:
        keys = [a.resource for a in self.adapters]
        if len(set(keys)) != len(keys):
            raise ValueError("adapters names the same resource twice")
        return self


class Definition(BaseModel):
    """What one revision holds. Order is meaning and is kept exactly."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(default="", max_length=1000)
    notes: str = Field(default="", max_length=2000,
                       description="Text a preset role with notes_in_prompt may place in "
                                   "{{notes}}.")
    roles: list[Role] = Field(min_length=1, max_length=MAX_ROLES)
    representatives: list[int] = Field(
        default_factory=list, max_length=MAX_REPRESENTATIVES,
        description="Approved representative asset ids; each must be an entry of this set.")
    profile: Profile | None = None

    @model_validator(mode="after")
    def _shape(self) -> Definition:
        names = [r.role for r in self.roles]
        if len(set(names)) != len(names):
            raise ValueError("roles has a duplicate role")
        members = {e.asset_id for r in self.roles for e in r.entries}
        stray = [a for a in self.representatives if a not in members]
        if stray:
            raise ValueError(f"representatives {stray} are not entries of this set")
        return self


def _bad(message: str, field: str, code: str = "invalid_request") -> RequestError:
    return RequestError(400, message, code=code, field=field)


def parse(raw: Any) -> Definition:
    try:
        return Definition.model_validate(raw)
    except ValidationError as error:
        first = error.errors()[0]
        path = ".".join(str(p) for p in first.get("loc", ())) or "definition"
        cause = (first.get("ctx") or {}).get("error")
        code = cause.code if isinstance(cause, ContractError) else "invalid_request"
        raise _bad(f"{path}: {first.get('msg')}", f"definition.{path}".rstrip("."),
                   code=code) from None


def _check_kind(kind: str, definition: Definition) -> None:
    """The roles and profile fields a kind allows."""
    names = [r.role for r in definition.roles]
    profile = definition.profile
    if kind == "generic":
        if profile is not None:
            raise _bad("a generic reference set cannot carry a profile; create the set with a "
                       "profile kind", "definition.profile")
        return
    for index, name in enumerate(names):
        if name not in ROLES:
            raise _bad(f"a {kind} set takes the roles {', '.join(ROLES)}; {name!r} is not one",
                       f"definition.roles.{index}.role", code="invalid_role")
    if REQUIRED_ROLE[kind] not in names:
        raise _bad(f"a {kind} set needs a {REQUIRED_ROLE[kind]!r} role", "definition.roles",
                   code="missing_role")
    if kind == "character" and "outfit" in names:
        raise _bad("a character set cannot hold an 'outfit' role; save the outfit as its own "
                   "outfit set", f"definition.roles.{names.index('outfit')}.role",
                   code="invalid_role")
    if kind != "character" and "identity" in names:
        raise _bad(f"only a character set holds an 'identity' role, and this is a {kind} set",
                   f"definition.roles.{names.index('identity')}.role", code="invalid_role")
    if profile is None:
        return
    if profile.identity_min is not None and kind != "character":
        raise _bad("identity_min applies to character sets only",
                   "definition.profile.identity_min")
    if profile.character is not None:
        if kind != "outfit":
            raise _bad("profile.character applies to outfit sets only",
                       "definition.profile.character")
        with db.session() as s:
            owner = s.get(ReferenceSet, profile.character)
            if owner is None or owner.kind != "character" or owner.archived_at is not None:
                raise _bad(f"reference set {profile.character} is not a live character set",
                           "definition.profile.character")


def _body(definition: Definition) -> dict[str, Any]:
    """The stored definition. A set without a profile stores exactly what it
    stored before profiles existed, so its digest is unchanged."""
    body = definition.model_dump()
    if body["profile"] is None:
        del body["profile"]
    return body


def _digest(kind: str, body: dict[str, Any]) -> str:
    return digest(body if kind == "generic" else {"kind": kind, **body},
                  domain="reference-set")


def _adapter_status(definition: dict[str, Any]) -> list[dict[str, Any]]:
    """Whether each profile adapter resolves here. A missing one is reported,
    never an error: the profile stays readable."""
    adapters = (definition.get("profile") or {}).get("adapters") or []
    if not adapters:
        return []
    from .resources import catalogue, store

    out = []
    for adapter in adapters:
        rid = str(adapter.get("resource") or "")
        row = store.get(rid)
        if row is not None and row.kind != "adapter":
            status = "not_adapter"
        elif row is None or catalogue.library_path(rid) is None:
            status = "missing"
        else:
            status = "ok"
        out.append({"resource": rid, "status": status})
    return out


def _check_assets(definition: Definition) -> None:
    """Every entry names a live image; a mask is the size of its image."""
    for r_index, role in enumerate(definition.roles):
        for e_index, entry in enumerate(role.entries):
            where = f"definition.roles.{r_index}.entries.{e_index}"
            asset = db.get_asset(entry.asset_id)
            if asset is None:
                raise RequestError(404, f"{where}: asset {entry.asset_id} does not exist or is "
                                        "in the trash", code="not_found", field=f"{where}.asset_id")
            if asset.kind != "image":
                raise _bad(f"{where}: asset {entry.asset_id} is a {asset.kind}, not an image",
                           f"{where}.asset_id")
            if entry.mask_id is None:
                continue
            mask = db.get_asset(entry.mask_id)
            if mask is None or mask.kind != "image":
                raise _bad(f"{where}: mask {entry.mask_id} is not a live image asset",
                           f"{where}.mask_id")
            if (mask.width, mask.height) != (asset.width, asset.height):
                raise _bad(f"{where}: the mask is {mask.width}x{mask.height} but the image is "
                           f"{asset.width}x{asset.height}; a mask must match its image",
                           f"{where}.mask_id", code="invalid_mask")


def _clean_name(name: str) -> str:
    cleaned = " ".join((name or "").split())
    if not cleaned or len(cleaned) > 80:
        raise _bad("name must be 1-80 characters", "name")
    return cleaned


def _view(head: ReferenceSet, row: ReferenceSetRevision) -> dict[str, Any]:
    definition = row.definition
    return {
        "id": head.id, "name": head.name, "kind": head.kind, "revision": row.revision,
        "head_revision": head.revision, "digest": row.digest,
        "archived": head.archived_at is not None, "definition": definition,
        "adapters": _adapter_status(definition),
        "roles": [{"role": r["role"], "label": r.get("label", ""), "count": len(r["entries"])}
                  for r in definition.get("roles", [])],
        "client": row.client, "created_at": head.created_at, "updated_at": head.updated_at,
    }


def _summary(head: ReferenceSet, row: ReferenceSetRevision | None) -> dict[str, Any]:
    definition = row.definition if row is not None else {}
    return {
        "id": head.id, "name": head.name, "kind": head.kind, "head_revision": head.revision,
        "archived": head.archived_at is not None,
        "description": definition.get("description", ""),
        "roles": [{"role": r["role"], "label": r.get("label", ""), "count": len(r["entries"])}
                  for r in definition.get("roles", [])],
        "representatives": definition.get("representatives", []),
        "updated_at": head.updated_at,
    }


def _revision(s: Any, set_id: int, revision: int) -> ReferenceSetRevision | None:
    return s.exec(select(ReferenceSetRevision).where(
        ReferenceSetRevision.set_id == set_id, ReferenceSetRevision.revision == revision)).first()


def _name_taken(name: str) -> RequestError:
    return RequestError(409, f"a reference set named '{name}' already exists",
                        code="name_taken", field="name",
                        suggestions=["Choose another name, or update the existing set."])


def create(name: str, raw: Any, *, kind: str = "generic", client: str = "") -> dict[str, Any]:
    if kind not in KINDS:
        raise _bad(f"kind must be one of {', '.join(KINDS)}", "kind",
                   code="invalid_request")
    definition = parse(raw)
    _check_kind(kind, definition)
    _check_assets(definition)
    clean = _clean_name(name)
    body = _body(definition)
    hashed = _digest(kind, body)
    now = datetime.now(UTC)
    with db.session() as s:
        head = ReferenceSet(name=clean, kind=kind, revision=1, digest=hashed, client=client,
                            created_at=now, updated_at=now)
        s.add(head)
        try:
            s.flush()
            row = ReferenceSetRevision(set_id=int(head.id or 0), revision=1,
                                       definition_json=json.dumps(body), digest=hashed,
                                       client=client, created_at=now)
            s.add(row)
            s.commit()
        except IntegrityError:
            s.rollback()
            raise _name_taken(clean) from None
        s.refresh(head)
        s.refresh(row)
        logger.info("created reference set %s (%s)", head.id, clean)
        return _view(head, row)


def update(set_id: int, raw: Any, *, base_revision: int, name: str | None = None,
           client: str = "") -> dict[str, Any]:
    """Write a new revision if the head is still `base_revision`. The kind
    never changes."""
    definition = parse(raw)
    with db.session() as s:
        current = s.get(ReferenceSet, set_id)
        if current is None:
            raise _missing(set_id)
        kind = current.kind
    _check_kind(kind, definition)
    _check_assets(definition)
    body = _body(definition)
    hashed = _digest(kind, body)
    now = datetime.now(UTC)
    with db.session() as s:
        head = s.get(ReferenceSet, set_id)
        if head is None:
            raise _missing(set_id)
        if head.revision != base_revision:
            raise RequestError(
                409, f"reference set {set_id} is at revision {head.revision}; this save started "
                     f"from revision {base_revision} and was not applied",
                code="revision_conflict", field="base_revision", retryable=False,
                state={"current_revision": head.revision, "current_digest": head.digest,
                       "attempted_digest": hashed},
                suggestions=["Read the current revision and reapply your change."])
        if name is not None:
            head.name = _clean_name(name)
        head.revision = base_revision + 1
        head.digest = hashed
        head.updated_at = now
        s.add(head)
        try:
            s.flush()
            row = ReferenceSetRevision(set_id=set_id, revision=head.revision,
                                       definition_json=json.dumps(body), digest=hashed,
                                       based_on=base_revision, client=client, created_at=now)
            s.add(row)
            s.commit()
        except IntegrityError:
            s.rollback()
            current = s.get(ReferenceSet, set_id)
            if current is not None and current.revision != base_revision:
                raise RequestError(409, f"reference set {set_id} changed while saving",
                                   code="revision_conflict", field="base_revision",
                                   state={"current_revision": current.revision}) from None
            raise _name_taken(head.name) from None
        s.refresh(head)
        s.refresh(row)
        return _view(head, row)


def _missing(set_id: int) -> RequestError:
    return RequestError(404, f"reference set {set_id} does not exist", code="not_found",
                        field="reference_set",
                        suggestions=["List reference sets with GET /api/reference-sets."])


def get(set_id: int, revision: int | None = None) -> dict[str, Any]:
    """One revision (the head by default). Archived sets stay readable."""
    with db.session() as s:
        head = s.get(ReferenceSet, set_id)
        if head is None:
            raise _missing(set_id)
        row = _revision(s, set_id, revision or head.revision)
        if row is None:
            raise RequestError(404, f"reference set {set_id} has no revision {revision}",
                               code="not_found", field="revision",
                               valid_options=list(range(1, head.revision + 1)))
        return _view(head, row)


def listing(*, include_archived: bool = False, kind: str | None = None) -> list[dict[str, Any]]:
    with db.session() as s:
        query = select(ReferenceSet).order_by(func.lower(col(ReferenceSet.name)))
        if kind is not None:
            query = query.where(ReferenceSet.kind == kind)
        if not include_archived:
            query = query.where(col(ReferenceSet.archived_at).is_(None))
        heads = list(s.exec(query))
        return [_summary(h, _revision(s, int(h.id or 0), h.revision)) for h in heads]


def archive(set_id: int, archived: bool = True) -> dict[str, Any]:
    """Hide a set from pickers. Its revisions stay readable for old plans."""
    with db.session() as s:
        head = s.get(ReferenceSet, set_id)
        if head is None:
            raise _missing(set_id)
        head.archived_at = datetime.now(UTC) if archived else None
        head.updated_at = datetime.now(UTC)
        s.add(head)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            raise _name_taken(head.name) from None
        s.refresh(head)
        row = _revision(s, set_id, head.revision)
        assert row is not None
        return _view(head, row)


def role_entries(set_id: int, revision: int | None, role: str) -> dict[str, Any]:
    """What the resolver binds for one role: the pinned revision and its entries.

    Archived sets still resolve when named by a preset: archiving hides a set
    from pickers, it does not break a setup that already uses it. A profile
    kind fills only its own role: a character set is bound to ``identity``, an
    outfit set to ``outfit``, and so on. A generic set fills any role it holds.
    """
    found = get(set_id, revision)
    kind = found["kind"]
    if kind != "generic" and REQUIRED_ROLE[kind] != role:
        raise RequestError(400, f"reference set {set_id} ('{found['name']}') is a {kind} set and "
                                f"fills the {REQUIRED_ROLE[kind]!r} role, not {role!r}",
                           code="role_mismatch", field=f"inputs.reference_sets.{role}")
    roles = {r["role"]: r for r in found["definition"]["roles"]}
    if role not in roles:
        raise RequestError(400, f"reference set {set_id} ('{found['name']}') has no "
                                f"{role!r} role", code="invalid_request",
                           field=f"inputs.reference_sets.{role}", valid_options=list(roles))
    return {"id": found["id"], "name": found["name"], "revision": found["revision"],
            "digest": found["digest"], "notes": found["definition"].get("notes", ""),
            "kind": kind, "prompt": (found["definition"].get("profile") or {}).get("prompt", ""),
            "entries": roles[role]["entries"]}
