"""Gallery sort orders and the keyset cursor that pages through them.

Every order ends in `id DESC`, so a row's position is the pair (sort value, id)
and the next page is "everything after that pair". Unlike OFFSET, that position
does not move when rows are inserted ahead of it or trashed behind it.

The cursor carries the sort value as SQLite stores it, not as Python reads it
back: `created_at` is text, and a value written without microseconds would not
equal its own re-serialisation, so comparing the parsed form could return the
boundary row twice.
"""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Integer, String, and_, literal_column, or_, type_coerce
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import col

from .models import Asset


class InvalidCursor(ValueError):
    """A cursor that is not one this server issued for this sort."""


@dataclass(frozen=True)
class SortKey:
    column: Any
    descending: bool
    raw_type: type[Integer] | type[String]
    nullable: bool = False

    def raw(self) -> Any:
        return type_coerce(self.column, self.raw_type)


SORTS: dict[str, SortKey] = {
    "newest": SortKey(Asset.created_at, True, String),
    "oldest": SortKey(Asset.created_at, False, String),
    "rating": SortKey(Asset.rating, True, Integer),
    "favorite": SortKey(Asset.favorite, True, Integer),
    "used": SortKey(Asset.used_count, True, Integer),
    # NULL sorts lowest in SQLite, so under DESC assets never used come last.
    "recently_used": SortKey(Asset.last_used_at, True, String, nullable=True),
}
DEFAULT_SORT = "newest"

# "Not trashed" written so SQLite cannot use ix_asset_deleted_at for it. Without
# statistics the planner prefers that index for `deleted_at IS NULL`, which
# matches nearly every row, and then sorts the whole library for each page;
# with the unary plus it walks the sort column's index and stops after one page
# (20,000 assets, newest first page: 52 ms -> 0.2 ms).
LIVE = literal_column(f"+{Asset.__tablename__}.deleted_at").is_(None)


def canonical_sort(sort: str) -> str:
    return sort if sort in SORTS else DEFAULT_SORT


def order_by(sort: str) -> tuple[Any, ...]:
    key = SORTS[canonical_sort(sort)]
    primary = key.column.desc() if key.descending else key.column.asc()
    return primary, Asset.id.desc()  # type: ignore[union-attr]


def encode(sort: str, value: Any, asset_id: int) -> str:
    payload = json.dumps([canonical_sort(sort), value, asset_id], separators=(",", ":"))
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")


def decode(cursor: str, sort: str) -> tuple[Any, int]:
    """The (sort value, id) a cursor points after, or InvalidCursor."""
    sort = canonical_sort(sort)
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        issued_sort, value, asset_id = json.loads(raw)
    except (binascii.Error, UnicodeDecodeError, ValueError, TypeError):
        raise InvalidCursor("cursor is malformed; pass next_cursor back unchanged") from None
    if issued_sort != sort:
        raise InvalidCursor(f"cursor was issued for sort={issued_sort!r}, not sort={sort!r}")
    key = SORTS[sort]
    expected = str if key.raw_type is String else int
    value_ok = (value is None and key.nullable) or (
        type(value) is expected  # bool is an int subclass and is not a stored value
    )
    if not value_ok or type(asset_id) is not int or asset_id < 1:
        raise InvalidCursor("cursor is malformed; pass next_cursor back unchanged")
    return value, asset_id


def after(sort: str, value: Any, asset_id: int) -> ColumnElement[bool]:
    """Rows that come strictly after (value, asset_id) in `sort` order."""
    key = SORTS[canonical_sort(sort)]
    column = key.raw()
    later_id = col(Asset.id) < asset_id
    if value is None:
        tied = and_(key.column.is_(None), later_id)
        return tied if key.descending else or_(tied, key.column.is_not(None))
    beyond = column < value if key.descending else column > value
    clauses = [beyond, and_(column == value, later_id)]
    if key.nullable and key.descending:
        clauses.append(key.column.is_(None))
    return or_(*clauses)
