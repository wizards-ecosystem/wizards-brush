"""Asset, job and collection ids are never handed out twice.

These tables were created without AUTOINCREMENT, so SQLite reused the largest
id once its row was deleted: purging the newest asset, pruning or clearing jobs,
or deleting the newest collection. Their ids are stored by value elsewhere
(session state, intents, corrections, Variant Set output collections), and a
reused id silently pointed those at an unrelated row. SQLite cannot add
AUTOINCREMENT in place, so each table is rebuilt with every id unchanged.

Idempotent: a table that already has AUTOINCREMENT is left alone.
"""
from __future__ import annotations

import sqlite3

from .ops import make_autoincrement

TABLES = ("asset", "job", "collection")


def run(cur: sqlite3.Cursor) -> None:
    for table in TABLES:
        make_autoincrement(cur, table)
