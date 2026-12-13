"""Evaluations of assets, and the bounded corrections proposed from them.

`evaluation` holds one row per run of one check on one asset: its tier
(`objective` or `estimate`), status, optional score, threshold and region, and
`measured_by`, the method and version that produced the numbers. Rows are
appended, never updated, so a changed method never overwrites or mixes with
old numbers; readers take the latest row per method.

`correction` records each fix attempt run from a finding: the asset the
finding was first made on (`root_asset_id`, which the attempt limit counts
against), the asset the fix ran on, the job, its output and whether the same
check confirmed the finding gone.

Additive and idempotent, and self-contained so it can be renumbered. The DDL
is written out rather than derived from the live model, so this migration
means the same thing forever.
"""
from __future__ import annotations

import sqlite3

from .ops import add_index

_EVALUATIONS = """CREATE TABLE IF NOT EXISTS evaluation (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id     INTEGER NOT NULL,
    job_id       INTEGER,
    "check"      VARCHAR NOT NULL,
    tier         VARCHAR NOT NULL DEFAULT 'objective',
    status       VARCHAR NOT NULL,
    score        FLOAT,
    threshold    FLOAT,
    region_json  VARCHAR,
    details_json VARCHAR NOT NULL DEFAULT '{}',
    measured_by  VARCHAR NOT NULL DEFAULT '',
    created_at   DATETIME
)"""

_CORRECTIONS = """CREATE TABLE IF NOT EXISTS correction (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    root_asset_id   INTEGER NOT NULL,
    asset_id        INTEGER NOT NULL,
    finding         VARCHAR NOT NULL,
    "check"         VARCHAR NOT NULL,
    issue           VARCHAR NOT NULL,
    region_json     VARCHAR,
    tool            VARCHAR NOT NULL,
    job_id          INTEGER,
    output_asset_id INTEGER,
    outcome         VARCHAR NOT NULL DEFAULT 'pending',
    created_at      DATETIME,
    updated_at      DATETIME
)"""


def run(cur: sqlite3.Cursor) -> None:
    cur.execute(_EVALUATIONS)
    add_index(cur, "ix_evaluation_asset_id", "evaluation", "asset_id")
    cur.execute(_CORRECTIONS)
    add_index(cur, "ix_correction_root_asset_id", "correction", "root_asset_id")
    add_index(cur, "ix_correction_job_id", "correction", "job_id")
