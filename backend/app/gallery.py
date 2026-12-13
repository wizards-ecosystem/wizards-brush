"""The gallery query: keyword pages with a cursor, or a page ranked by meaning.

Every page carries `next_cursor`, null on the last one. `total` is counted
only for a first page (no `cursor`): a count reads every matching row, which a
client scrolling page after page has no use for.

`semantic` ranks by meaning rather than by whether the caption happened to
contain the search word. It falls back to the ordinary text search when
embeddings are unavailable: keyword matches are far better than an error. A
ranked page has no cursor, so a request carrying one continues the keyword
order it came from. It honours every filter the keyword page does except `q`,
which is what it ranks by. Only asset ids leave this module; vectors never do.
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from . import db, evaluations
from .asset_paging import InvalidCursor
from .models import Asset, AssetRead


def views(rows: list[Asset]) -> list[AssetRead]:
    """A page of assets with their copy counts and evaluation summaries: one
    query each for the whole page, never one per tile."""
    ids = [a.id for a in rows if a.id]
    counts = db.duplicate_counts(ids)
    summaries = evaluations.summaries(ids)
    return [AssetRead.of(a, counts.get(a.id or -1, 1), summaries.get(a.id or -1)) for a in rows]


def _semantic_ids(q: str, kind: str | None) -> list[int] | None:
    """Asset ids ranked by similarity to `q`, or None if that is not possible.

    None rather than an empty list: "we cannot do this" and "nothing matched"
    call for different behaviour, and only the first should fall back to the
    keyword search.
    """
    from . import enrichment

    vector = enrichment.embed_text(q)
    if vector is None:
        return None
    hits = db.search_by_vector(vector, limit=500, kind=kind)
    return [aid for aid, _score in hits] if hits else None


def search(*, limit: int = 120, offset: int = 0, kind: str | None = None,
           generator: str | None = None, favorite: bool | None = None, min_rating: int = 0,
           q: str | None = None, since_days: int | None = None, sort: str = "newest",
           collection_id: int | None = None, semantic: bool = False,
           cursor: str | None = None, exclude_generator: str | None = None,
           has_findings: bool = False) -> dict[str, Any]:
    if cursor and offset:
        raise HTTPException(status_code=400, detail="pass either cursor or offset, not both")
    if semantic and q and not cursor:
        ranked = _semantic_ids(q, kind)
        if ranked is not None:
            ranked = db.matching_ids(ranked, db.AssetFilter(
                kind=kind, generator=generator, exclude_generator=exclude_generator,
                favorite=favorite, min_rating=min_rating, since_days=since_days,
                collection_id=collection_id, has_findings=has_findings))
            page = ranked[offset:offset + limit]
            rows = db.get_assets(page)
            by_id = {a.id: a for a in rows}
            ordered = [by_id[i] for i in page if i in by_id]
            return {"items": views(ordered),
                    "total": len(ranked), "limit": limit, "offset": offset,
                    "next_cursor": None, "ranked_by": "meaning"}
    try:
        found = db.page_assets(
            kind=kind, generator=generator, exclude_generator=exclude_generator,
            favorite=favorite, min_rating=min_rating, q=q, since_days=since_days, sort=sort,
            limit=limit, offset=offset, cursor=cursor, collection_id=collection_id,
            with_total=not cursor, has_findings=has_findings,
        )
    except InvalidCursor as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return {"items": views(found.rows),
            "total": found.total, "limit": limit, "offset": offset,
            "next_cursor": found.next_cursor}
