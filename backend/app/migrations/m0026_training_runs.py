"""Character adapter training runs.

A `trainingrun` row is one run: the character set and revision it reads, the
model family, base and target models, frozen settings and dataset manifest,
its status, checkpoints with their measured scores, the checkpoint chosen and
the resource id of the adapter it attached. Image bytes and file paths are
never stored here; a run's files are named by its `token`.

Additive, idempotent and self-contained, so it can be renumbered. The DDL is
written out rather than derived from the live model, so this migration means
the same thing forever.
"""
from __future__ import annotations

import sqlite3

from .ops import add_index, add_unique_index

_RUNS = """CREATE TABLE IF NOT EXISTS trainingrun (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    token             VARCHAR NOT NULL,
    set_id            INTEGER NOT NULL,
    set_revision      INTEGER NOT NULL,
    set_digest        VARCHAR NOT NULL DEFAULT '',
    family            VARCHAR NOT NULL,
    base_model        VARCHAR NOT NULL,
    base_revision     VARCHAR NOT NULL DEFAULT '',
    target_model      VARCHAR NOT NULL,
    target_revision   VARCHAR NOT NULL DEFAULT '',
    status            VARCHAR NOT NULL DEFAULT 'queued',
    job_id            INTEGER,
    settings_json     VARCHAR NOT NULL DEFAULT '{}',
    manifest_json     VARCHAR NOT NULL DEFAULT '{}',
    checkpoints_json  VARCHAR NOT NULL DEFAULT '[]',
    evaluation_json   VARCHAR NOT NULL DEFAULT '{}',
    chosen_step       INTEGER,
    adapter_scale     FLOAT,
    resource_id       VARCHAR,
    attached_revision INTEGER,
    metrics_json      VARCHAR NOT NULL DEFAULT '{}',
    error             VARCHAR NOT NULL DEFAULT '',
    request_id        VARCHAR,
    created_at        DATETIME,
    updated_at        DATETIME,
    started_at        DATETIME,
    finished_at       DATETIME
)"""


def run(cur: sqlite3.Cursor) -> None:
    cur.execute(_RUNS)
    add_unique_index(cur, "ux_trainingrun_token", "trainingrun", "token")
    add_unique_index(cur, "ux_trainingrun_request_id", "trainingrun", "request_id")
    add_index(cur, "ix_trainingrun_set_id", "trainingrun", "set_id")
    add_index(cur, "ix_trainingrun_status", "trainingrun", "status")
    add_index(cur, "ix_trainingrun_job_id", "trainingrun", "job_id")
