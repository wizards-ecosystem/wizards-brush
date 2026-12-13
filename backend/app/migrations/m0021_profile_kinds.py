"""Profile kinds on reference sets, and a private face embedding cache.

`referenceset.kind` says what a set is: `generic` (every set made before this
migration, with free-form roles), `character`, `outfit`, `style` or `scene`.

`faceembedding` caches one aligned face embedding per asset and embedding
model. It is local-only data: never served, exported or embedded in files.

Additive and idempotent, and self-contained so it can be renumbered. The DDL
is written out rather than derived from the live model, so this migration
means the same thing forever.
"""
from __future__ import annotations

import sqlite3

from .ops import add_column, add_index

_FACES = """CREATE TABLE IF NOT EXISTS faceembedding (
    asset_id   INTEGER NOT NULL,
    model      VARCHAR NOT NULL,
    status     VARCHAR NOT NULL DEFAULT '',
    face_count INTEGER NOT NULL DEFAULT 0,
    face_px    FLOAT,
    confidence FLOAT,
    box_json   VARCHAR NOT NULL DEFAULT '',
    vector     BLOB,
    created_at DATETIME,
    PRIMARY KEY (asset_id, model)
)"""


def run(cur: sqlite3.Cursor) -> None:
    add_column(cur, "referenceset", "kind", "VARCHAR NOT NULL DEFAULT 'generic'")
    add_index(cur, "ix_referenceset_kind", "referenceset", "kind")
    cur.execute(_FACES)
