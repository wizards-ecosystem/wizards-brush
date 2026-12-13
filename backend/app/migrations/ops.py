"""Idempotent schema operations shared by migration modules.

Separate from the package __init__ so migrations can import them without a
circular import: __init__ imports every migration module to build the ordered
list, and each migration imports these.

Every operation here is safe to run twice. That is what lets a migration adopt a
database whose schema partly predates the migration ledger.
"""
from __future__ import annotations

import re
import sqlite3


def columns(cur: sqlite3.Cursor, table: str) -> set[str]:
    """Column names of `table`, or an empty set if it does not exist."""
    cur.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cur.fetchall()}


def table_exists(cur: sqlite3.Cursor, table: str) -> bool:
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,))
    return cur.fetchone() is not None


def add_column(cur: sqlite3.Cursor, table: str, name: str, ddl: str) -> bool:
    """Add a column if the table exists and the column does not. True if added.

    A missing table is not an error: SQLModel.create_all() runs first and builds
    it with the column already present, so there is nothing to alter.
    """
    existing = columns(cur, table)
    if not existing or name in existing:
        return False
    cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
    return True


def add_index(cur: sqlite3.Cursor, name: str, table: str, cols: str) -> None:
    if not table_exists(cur, table):
        return
    cur.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {table} ({cols})")


def add_unique_index(cur: sqlite3.Cursor, name: str, table: str, cols: str) -> None:
    if not table_exists(cur, table):
        return
    cur.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {name} ON {table} ({cols})")


_NOT_CARRIED = ("CHECK", "COLLATE", "GENERATED", "WITHOUT ROWID", "STRICT")


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _rebuilt_table_sql(cur: sqlite3.Cursor, table: str, new_name: str) -> str:
    cur.execute(f"PRAGMA table_info({_quoted(table)})")
    cols = cur.fetchall()
    keys = [c for c in cols if c[5]]
    if len(keys) != 1 or str(keys[0][2]).upper() != "INTEGER":
        raise RuntimeError(f"{table}: AUTOINCREMENT needs a single INTEGER primary key")
    parts = []
    for _cid, name, ctype, notnull, default, pk in cols:
        if pk:
            parts.append(f"{_quoted(name)} INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT")
            continue
        part = f"{_quoted(name)} {ctype}".rstrip()
        if notnull:
            part += " NOT NULL"
        if default is not None:
            part += f" DEFAULT {default}"
        parts.append(part)
    cur.execute(f"PRAGMA index_list({_quoted(table)})")
    for _seq, index, _unique, origin, _partial in cur.fetchall():
        if origin == "u":
            cur.execute(f"PRAGMA index_info({_quoted(index)})")
            parts.append("UNIQUE (" + ", ".join(_quoted(r[2]) for r in cur.fetchall()) + ")")
    cur.execute(f"PRAGMA foreign_key_list({_quoted(table)})")
    keys_by_id: dict[int, list[tuple]] = {}
    for row in cur.fetchall():
        keys_by_id.setdefault(row[0], []).append(row)
    for rows in keys_by_id.values():
        rows.sort(key=lambda r: r[1])
        local = ", ".join(_quoted(r[3]) for r in rows)
        remote = ", ".join(_quoted(r[4]) for r in rows if r[4] is not None)
        clause = f"FOREIGN KEY ({local}) REFERENCES {_quoted(rows[0][2])}"
        if remote:
            clause += f" ({remote})"
        if rows[0][5] != "NO ACTION":
            clause += f" ON UPDATE {rows[0][5]}"
        if rows[0][6] != "NO ACTION":
            clause += f" ON DELETE {rows[0][6]}"
        parts.append(clause)
    return f"CREATE TABLE {_quoted(new_name)} (\n    " + ",\n    ".join(parts) + "\n)"


def _facts(cur: sqlite3.Cursor, table: str) -> tuple[int, int | None, list[tuple]]:
    cur.execute(f"SELECT count(*), max(rowid) FROM {_quoted(table)}")
    count, top = cur.fetchone()
    cur.execute("PRAGMA foreign_key_check")
    return int(count), top, sorted(tuple(r) for r in cur.fetchall())


def make_autoincrement(cur: sqlite3.Cursor, table: str) -> bool:
    """Rebuild `table` with AUTOINCREMENT so a deleted id is never handed out again.

    SQLite cannot alter a primary key in place, so this follows its documented
    table-rebuild procedure inside the caller's transaction: create the new
    table, copy every row with its id, drop the old one, rename, then re-create
    the old table's indexes and triggers and any view naming it from their
    stored SQL. `sqlite_sequence` is seeded from the largest id. Raises, so the
    migration rolls back, if the row count, the largest id, the foreign key
    report or the integrity check differ afterwards. True if rebuilt, False
    when there is nothing to do.
    """
    cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,))
    found = cur.fetchone()
    if found is None or "AUTOINCREMENT" in (found[0] or "").upper():
        return False
    lost = [word for word in _NOT_CARRIED if re.search(rf"\b{word}\b", found[0].upper())]
    if lost:
        raise RuntimeError(f"{table}: the rebuild does not carry {', '.join(lost)}")
    cur.execute("PRAGMA foreign_keys")
    if cur.fetchone()[0]:
        raise RuntimeError("table rebuild needs foreign key enforcement off")
    cur.execute("SELECT type, name, sql FROM sqlite_master WHERE tbl_name=? "
                "AND type IN ('index', 'trigger') AND sql IS NOT NULL", (table,))
    dependents = cur.fetchall()
    cur.execute("SELECT name, sql FROM sqlite_master WHERE type='view'")
    views = [(name, sql) for name, sql in cur.fetchall()
             if table.lower() in (sql or "").lower()]
    before = _facts(cur, table)

    staging = f"{table}__rebuild"
    cur.execute(_rebuilt_table_sql(cur, table, staging))
    cur.execute(f"PRAGMA table_info({_quoted(table)})")
    names = ", ".join(_quoted(c[1]) for c in cur.fetchall())
    cur.execute(f"INSERT INTO {_quoted(staging)} ({names}) SELECT {names} FROM {_quoted(table)}")
    for name, _sql in views:
        cur.execute(f"DROP VIEW {_quoted(name)}")
    cur.execute(f"DROP TABLE {_quoted(table)}")
    cur.execute("PRAGMA legacy_alter_table")
    legacy = cur.fetchone()[0]
    cur.execute("PRAGMA legacy_alter_table = ON")
    try:
        cur.execute(f"ALTER TABLE {_quoted(staging)} RENAME TO {_quoted(table)}")
    finally:
        cur.execute(f"PRAGMA legacy_alter_table = {int(legacy)}")
    for _type, _name, sql in dependents:
        cur.execute(sql)
    for _name, sql in views:
        cur.execute(sql)
    cur.execute("DELETE FROM sqlite_sequence WHERE name=?", (table,))
    if before[1] is not None:
        cur.execute("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (table, before[1]))

    after = _facts(cur, table)
    if after != before:
        raise RuntimeError(f"{table} rebuild changed its rows or foreign keys: "
                           f"{before[:2]} before, {after[:2]} after")
    cur.execute("PRAGMA integrity_check")
    report = [r[0] for r in cur.fetchall()]
    if report != ["ok"]:
        raise RuntimeError(f"{table} rebuild failed the integrity check: {report[:5]}")
    return True
