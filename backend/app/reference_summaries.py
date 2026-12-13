"""The list view of reference sets: one summary per set, in a fixed number of queries.

A summary says enough for an overview to draw a card without reading each
set: the picture that stands for it, which character an outfit belongs to,
how many references and outfits it has, and (for a character) a health read
from the face cache alone. Nothing here scans an image.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from sqlalchemy import and_, func
from sqlmodel import col, select

from . import db, profiles, references
from .models import ReferenceSet, ReferenceSetRevision

Head = tuple[ReferenceSet, ReferenceSetRevision | None]


def _heads(*clauses: Any) -> list[Head]:
    query = (select(ReferenceSet, ReferenceSetRevision)
             .join(ReferenceSetRevision,
                   and_(col(ReferenceSetRevision.set_id) == col(ReferenceSet.id),
                        col(ReferenceSetRevision.revision) == col(ReferenceSet.revision)),
                   isouter=True)
             .where(*clauses)
             .order_by(func.lower(col(ReferenceSet.name))))
    with db.session() as s:
        return [(head, row) for head, row in s.exec(query)]


def _role_entries(kind: str, definition: dict[str, Any]) -> list[dict[str, Any]]:
    roles = definition.get("roles", [])
    if not roles:
        return []
    wanted = roles[0]["role"] if kind == "generic" else references.REQUIRED_ROLE[kind]
    return next((r["entries"] for r in roles if r["role"] == wanted), [])


def _owner(definition: dict[str, Any]) -> int | None:
    return (definition.get("profile") or {}).get("character")


def listing(*, include_archived: bool = False, kind: str | None = None) -> list[dict[str, Any]]:
    clauses: list[Any] = []
    if kind is not None:
        clauses.append(ReferenceSet.kind == kind)
    if not include_archived:
        clauses.append(col(ReferenceSet.archived_at).is_(None))
    heads = _heads(*clauses)
    definitions = {int(h.id or 0): (r.definition if r is not None else {}) for h, r in heads}
    entries = {int(h.id or 0): _role_entries(h.kind, definitions[int(h.id or 0)])
               for h, _ in heads}

    owner_ids = {o for h, _ in heads if h.kind == "outfit"
                 if (o := _owner(definitions[int(h.id or 0)])) is not None}
    known = {int(h.id or 0): h for h, _ in heads}
    absent = sorted(owner_ids - known.keys())
    if absent:
        with db.session() as s:
            known |= {int(h.id or 0): h
                      for h in s.exec(select(ReferenceSet).where(col(ReferenceSet.id).in_(absent)))}

    characters = [int(h.id or 0) for h, _ in heads if h.kind == "character"]
    outfits: Counter[int] = Counter()
    health: dict[int, dict[str, Any]] = {}
    if characters:
        outfits.update(o for h, r in _heads(ReferenceSet.kind == "outfit",
                                            col(ReferenceSet.archived_at).is_(None))
                       if r is not None and (o := _owner(r.definition)) is not None)
        health = profiles.cached_health(
            {i: [int(e["asset_id"]) for e in entries[i]] for i in characters})

    firsts = {i: int(found[0]["asset_id"]) for i, found in entries.items() if found}
    live = profiles.live_asset_ids(list(firsts.values()))

    out = []
    for head, _ in heads:
        set_id = int(head.id or 0)
        definition = definitions[set_id]
        summary = {
            "id": head.id, "name": head.name, "kind": head.kind,
            "head_revision": head.revision,
            "archived": head.archived_at is not None,
            "description": definition.get("description", ""),
            "roles": [{"role": r["role"], "label": r.get("label", ""),
                       "count": len(r["entries"])} for r in definition.get("roles", [])],
            "representatives": definition.get("representatives", []),
            "updated_at": head.updated_at,
            "portrait_asset_id": firsts[set_id] if firsts.get(set_id) in live else None,
            "character": _character(head, definition, known),
            "counts": _counts(head, len(entries[set_id]), outfits),
        }
        if head.kind == "character":
            summary["health"] = health[set_id]
            if adapters := (definition.get("profile") or {}).get("adapters"):
                summary["adapters"] = adapters
        out.append(summary)
    return out


def _character(head: ReferenceSet, definition: dict[str, Any],
               known: dict[int, ReferenceSet]) -> dict[str, Any] | None:
    owner = known.get(_owner(definition) or 0) if head.kind == "outfit" else None
    if owner is None:
        return None
    return {"id": owner.id, "name": owner.name, "archived": owner.archived_at is not None}


def _counts(head: ReferenceSet, references_: int, outfits: Counter[int]) -> dict[str, int]:
    counts = {"references": references_}
    if head.kind == "character":
        counts["outfits"] = outfits[int(head.id or 0)]
    return counts

