"""References by role for the edit operation: which images reach the model, in what order.

Neither edit model has a role input. A role reaches the model through the
position of its image and through the words of the prompt (`edit_prompt`),
so the order chosen here is conditioning information and is recorded on the
job as ``reference_plan``.

The rule, for a model that takes ``capacity`` images in total:

* the base image, when there is one, is image 1;
* every role present gets one image, in the order of ``references.ROLES``;
* the slots left go to ``identity`` in the selected order, defaulting to set order;
* when the roles present cannot each get one image the request is refused,
  naming the capacity. Nothing is dropped silently.

A role outside ``ROLES`` can only come from a preset that declared its own
role name; every entry it holds is sent, after the semantic roles, as presets
did before roles had meaning.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from . import operations
from .problems import RequestError
from .references import MAX_ENTRIES, ROLES

BASE = "base"


class SetRef(BaseModel):
    """A role filled from a reference set, at a pinned revision."""

    model_config = ConfigDict(extra="forbid")

    reference_set: int = Field(ge=1)
    revision: int | None = Field(default=None, ge=1,
                                 description="Omit for the set's current head; the job "
                                             "records the revision used.")
    asset_ids: list[Annotated[int, Field(ge=1)]] | None = Field(
        default=None, min_length=1, max_length=MAX_ENTRIES, exclude_if=lambda value: value is None,
        description="Optional ordered candidates from this role of the pinned set. "
                    "Omit for all role entries; profile and canonical character scoring remain.")

    def resolve(self, read_set: SetReader, role: str, *, field: str) -> dict[str, Any]:
        try:
            found = read_set(self.reference_set, self.revision, role)
        except RequestError as error:
            raise RequestError(error.status_code, str(error.detail), code=error.code,
                               field=field, valid_options=error.valid_options,
                               suggestions=error.suggestions) from None
        if self.asset_ids is None:
            return found
        if len(set(self.asset_ids)) != len(self.asset_ids):
            raise _bad("asset_ids lists an asset twice", f"{field}.asset_ids")
        selected = []
        for index, asset_id in enumerate(self.asset_ids):
            matches = [entry for entry in found["entries"] if int(entry["asset_id"]) == asset_id]
            if len(matches) != 1:
                reason = "occurs more than once in" if matches else "is not in"
                raise _bad(f"asset {asset_id} {reason} this role of reference set "
                           f"{found['id']} revision {found['revision']}",
                           f"{field}.asset_ids[{index}]")
            selected.append(matches[0])
        return {**found, "entries": selected}


AssetIds = Annotated[list[Annotated[int, Field(ge=1)]], Field(max_length=MAX_ENTRIES)]
Binding = AssetIds | SetRef


@dataclass(frozen=True)
class RoleGroup:
    """One role's candidate images, in their meaningful order."""

    role: str
    asset_ids: tuple[int, ...]
    reference_set: int | None = None
    revision: int | None = None
    kind: str = ""
    prompt: str = ""

    @property
    def sends_all(self) -> bool:
        return self.role not in ROLES


@dataclass(frozen=True)
class EditRequest:
    """What an edit was asked to use: an optional base image and its role groups."""

    base: int | None
    groups: tuple[RoleGroup, ...]
    skipped: tuple[dict[str, Any], ...] = ()


SetReader = Callable[[int, int | None, str], dict[str, Any]]


def _bad(message: str, field: str, code: str = "invalid_request") -> RequestError:
    return RequestError(400, message, code=code, field=field)


def bind(references: Mapping[str, Any], read_set: SetReader, *,
         field: str = "inputs.references") -> list[RoleGroup]:
    """Each requested role as a group, reading any reference set at its revision.

    Only the semantic roles are accepted here. `read_set` is
    `references.role_entries` in the app, which refuses a profile set bound to
    a role other than its own.
    """
    unknown = [role for role in references if role not in ROLES]
    if unknown:
        raise RequestError(400, f"edit references take the roles {', '.join(ROLES)}; "
                                f"{unknown[0]!r} is not one", code="invalid_role",
                           field=f"{field}.{unknown[0]}", valid_options=list(ROLES))
    groups = []
    for role in ROLES:
        if role not in references:
            continue
        value = references[role]
        where = f"{field}.{role}"
        if isinstance(value, Mapping):
            value = SetRef.model_validate(value)
        if isinstance(value, SetRef):
            found = value.resolve(read_set, role, field=where)
            groups.append(RoleGroup(
                role, tuple(int(e["asset_id"]) for e in found["entries"]),
                reference_set=int(found["id"]), revision=int(found["revision"]),
                kind=str(found.get("kind") or "generic"), prompt=str(found.get("prompt") or "")))
            continue
        ids = [int(i) for i in value]
        if not ids:
            raise _bad(f"{where} is empty; omit the role instead", where, "missing_input")
        if len(set(ids)) != len(ids):
            raise _bad(f"{where} lists an asset twice", where)
        groups.append(RoleGroup(role, tuple(ids)))
    return groups


def _ordered(groups: Sequence[RoleGroup]) -> list[RoleGroup]:
    rank = {role: n for n, role in enumerate(ROLES)}
    semantic = sorted((g for g in groups if not g.sends_all), key=lambda g: rank[g.role])
    return [*semantic, *(g for g in groups if g.sends_all)]


def allocate(groups: Sequence[RoleGroup], capacity: int, *, base: int | None = None,
             model: str = "this model", field: str = "inputs.references") -> list[dict[str, Any]]:
    """The images to send, in order, as plan entries.

    Each entry is ``{index, role, asset_id}`` plus ``reference_set`` and
    ``revision`` when it came from a set. ``index`` is the image's number as
    the prompt names it: 1 is the first image the model receives.
    """
    roles = [g.role for g in groups]
    if len(set(roles)) != len(roles):
        raise _bad("a role is named twice", field)
    ordered = _ordered(groups)
    fixed = sum(len(g.asset_ids) if g.sends_all else 1 for g in ordered)
    needed = (1 if base is not None else 0) + fixed
    if needed == 0:
        raise _bad("an edit needs a base image in inputs.images or at least one reference",
                   "inputs.images", "missing_input")
    if needed > capacity:
        parts = (["the base image"] if base is not None else []) + [
            f"{len(g.asset_ids)} for {g.role!r}" if g.sends_all else f"one for {g.role!r}"
            for g in ordered]
        raise RequestError(
            400, f"{model} takes at most {capacity} images and this request needs {needed} "
                 f"({', '.join(parts)}). Remove a role or the base image; none is dropped "
                 "automatically.", code="over_capacity", field=field,
            state={"capacity": capacity, "needed": needed})
    spare = capacity - needed
    plan: list[dict[str, Any]] = []

    def add(role: str, asset_id: int, group: RoleGroup | None = None) -> None:
        entry: dict[str, Any] = {"index": len(plan) + 1, "role": role, "asset_id": int(asset_id)}
        if group is not None and group.reference_set is not None:
            entry.update(reference_set=group.reference_set, revision=group.revision)
        plan.append(entry)

    if base is not None:
        add(BASE, base)
    for group in ordered:
        if group.sends_all:
            count = len(group.asset_ids)
        elif group.role == "identity":
            count = 1 + min(spare, len(group.asset_ids) - 1)
        else:
            count = 1
        for asset_id in group.asset_ids[:count]:
            add(group.role, asset_id, group)
    return plan


def capacity(kind: str, model: str) -> tuple[int, str]:
    """(images the executor's model takes in total, a name for it in refusals).

    The local executor's limit is its model family's documented reference
    count; the remote executor's is its own input limit.
    """
    row = operations.executor(kind)
    if row.backend == "local":
        from .engine.identify import for_model

        spec = for_model(model).spec
        if spec is not None and spec.max_reference_images is not None:
            return spec.max_reference_images, spec.label
        return row.inputs.max_images, model
    return row.inputs.max_images, "The Remote GPU edit model"


def identity_ref(plan: Sequence[Mapping[str, Any]],
                 groups: Sequence[RoleGroup]) -> dict[str, Any] | None:
    """What every output is compared with: a character set, or the identity assets sent."""
    group = next((g for g in groups if g.role == "identity"), None)
    if group is None:
        return None
    if group.kind == "character" and group.reference_set is not None:
        return {"reference_set": group.reference_set, "revision": group.revision}
    return {"asset_ids": [int(e["asset_id"]) for e in plan if e["role"] == "identity"]}


def profile_prompts(groups: Sequence[RoleGroup]) -> dict[str, str]:
    """Each bound set's profile description, by role."""
    return {g.role: g.prompt for g in groups if g.prompt.strip()}
