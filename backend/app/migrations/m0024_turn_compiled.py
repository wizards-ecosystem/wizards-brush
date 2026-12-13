"""The compiled result of a turn whose jobs the server derived from its intent.

`turn.compiled_json` holds what the intent compiler decided: the job bodies,
the backend and why, the prompt and where it came from, every decision and
everything it could not use. It is written once, with the turn, so reading the
turn later or retrying its request id returns the same answer without
compiling again. NULL for a turn whose jobs the client sent.

Additive and idempotent, and self-contained so it can be renumbered.
"""
from __future__ import annotations

import sqlite3

from .ops import add_column


def run(cur: sqlite3.Cursor) -> None:
    add_column(cur, "turn", "compiled_json", "VARCHAR")
