"""Sessions: a conversation over images, kept as a tree of turns.

A `worksession` row is the conversation and the turn the user is on. A `turn`
row records what was said, a structured intent, the carried state, and the
group id its jobs were created under; the jobs and their outputs are found
through that group id, so `job` and `asset` are not altered. Only a turn's
selection changes after its jobs are submitted.

Additive, idempotent and self-contained: it touches no other table, so it can
be renumbered if another migration claims its id first. The DDL is written out
rather than derived from the live model, so this migration means the same
thing forever.
"""
from __future__ import annotations

import sqlite3

from .ops import add_index, add_unique_index

_SESSIONS = """CREATE TABLE IF NOT EXISTS worksession (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        VARCHAR NOT NULL DEFAULT '',
    head_turn_id INTEGER,
    client       VARCHAR NOT NULL DEFAULT '',
    archived_at  DATETIME,
    created_at   DATETIME,
    updated_at   DATETIME
)"""

_TURNS = """CREATE TABLE IF NOT EXISTS turn (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES worksession (id),
    parent_id     INTEGER,
    text          VARCHAR NOT NULL DEFAULT '',
    intent_json   VARCHAR NOT NULL DEFAULT '{}',
    state_json    VARCHAR NOT NULL DEFAULT '{}',
    group_id      VARCHAR NOT NULL,
    jobs_json     VARCHAR NOT NULL DEFAULT '[]',
    selected_json VARCHAR NOT NULL DEFAULT '[]',
    request_id    VARCHAR,
    submitted_at  DATETIME,
    client        VARCHAR NOT NULL DEFAULT '',
    created_at    DATETIME
)"""


def run(cur: sqlite3.Cursor) -> None:
    cur.execute(_SESSIONS)
    cur.execute(_TURNS)
    add_index(cur, "ix_worksession_updated_at", "worksession", "updated_at")
    add_index(cur, "ix_turn_session_id", "turn", "session_id")
    add_index(cur, "ix_turn_parent_id", "turn", "parent_id")
    add_unique_index(cur, "ux_turn_group_id", "turn", "group_id")
    add_unique_index(cur, "ux_turn_request_id", "turn", "request_id")
