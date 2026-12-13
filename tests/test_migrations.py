"""The migration runner: ordering, the applied ledger, transactions, backups,
and the guards that stop a newer database being opened by older code."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from backend.app import db
from backend.app import migrations as mig


def _legacy_engine(tmp_path: Path):
    """A database shaped like one created before migrations existed."""
    eng = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE asset (id INTEGER PRIMARY KEY, kind TEXT, path TEXT, "
            "filename TEXT, meta_json TEXT DEFAULT '{}', caption TEXT DEFAULT '')"
        ))
        conn.execute(text(
            "CREATE TABLE job (id INTEGER PRIMARY KEY, kind TEXT, status TEXT, "
            "params_json TEXT DEFAULT '{}')"
        ))
    return eng


def _cols(eng, table: str) -> set[str]:
    with eng.begin() as conn:
        return {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})"))}


def _applied(eng) -> set[str]:
    with eng.begin() as conn:
        return {r[0] for r in conn.execute(text("SELECT id FROM applied_migrations"))}


def test_every_migration_runs_and_is_recorded(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    assert _applied(eng) == {mid for mid, _ in mig.MIGRATIONS}


def test_second_run_is_a_no_op(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    before = _cols(eng, "asset"), _applied(eng)
    db._migrate(engine=eng)
    assert (_cols(eng, "asset"), _applied(eng)) == before


def test_migration_ids_are_unique_and_sorted():
    ids = [mid for mid, _ in mig.MIGRATIONS]
    assert len(ids) == len(set(ids)), "duplicate migration id"
    # The numeric prefix must agree with list position, or "ordered" is a lie.
    assert ids == sorted(ids), "MIGRATIONS is not in id order"


def test_unknown_applied_id_is_refused(tmp_path):
    """A database written by a newer build must not be silently operated on."""
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    with eng.begin() as conn:
        conn.execute(text("INSERT INTO applied_migrations (id) VALUES ('9999_from_the_future')"))
    with pytest.raises(mig.MigrationError, match="does not know"):
        db._migrate(engine=eng)


def test_a_failing_migration_rolls_back_and_is_not_recorded(tmp_path):
    eng = _legacy_engine(tmp_path)
    calls = []

    def good(cur):
        calls.append("good")
        cur.execute("ALTER TABLE asset ADD COLUMN probe_ok INTEGER DEFAULT 0")

    def bad(cur):
        calls.append("bad")
        cur.execute("ALTER TABLE asset ADD COLUMN probe_bad INTEGER DEFAULT 0")
        raise RuntimeError("boom")

    original = mig.MIGRATIONS[:]
    mig.MIGRATIONS[:] = [("0001_good", good), ("0002_bad", bad)]
    try:
        with pytest.raises(mig.MigrationError, match="0002_bad"):
            db._migrate(engine=eng)
        cols = _cols(eng, "asset")
        assert "probe_ok" in cols, "the migration before the failure should have committed"
        assert "probe_bad" not in cols, "the failing migration must roll back entirely"
        assert _applied(eng) == {"0001_good"}
    finally:
        mig.MIGRATIONS[:] = original


def test_backup_written_before_migrating_an_existing_file(tmp_path):
    eng = _legacy_engine(tmp_path)
    assert not list(tmp_path.glob("legacy_backup_*.db"))
    db._migrate(engine=eng)
    backups = list(tmp_path.glob("legacy_backup_*.db"))
    assert len(backups) == 1, "exactly one backup for a run with pending migrations"
    # The backup must be a real, readable database — not a truncated file.
    with sqlite3.connect(backups[0]) as c:
        assert c.execute("SELECT count(*) FROM asset").fetchone()[0] == 0


def test_no_backup_when_there_is_nothing_to_do(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    for b in tmp_path.glob("legacy_backup_*.db"):
        b.unlink()
    db._migrate(engine=eng)
    assert not list(tmp_path.glob("legacy_backup_*.db"))


def test_empty_database_does_not_raise(tmp_path):
    """Fresh install: create_all has not run, so no table exists yet."""
    eng = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    db._migrate(engine=eng)
    assert _applied(eng) == {mid for mid, _ in mig.MIGRATIONS}


def test_legacy_columns_and_indexes_arrive(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    assert {"favorite", "rating", "tags_json", "deleted_at"} <= _cols(eng, "asset")
    with eng.begin() as conn:
        idx = {r[1] for r in conn.execute(text("PRAGMA index_list(asset)"))}
    assert {"ix_asset_favorite", "ix_asset_rating"} <= idx
    assert {"remote_client_id", "remote_token"} <= _cols(eng, "job")


def test_model_key_backfilled_from_params(tmp_path):
    eng = _legacy_engine(tmp_path)
    with eng.begin() as conn:
        conn.execute(text(
            "INSERT INTO job (id, kind, status, params_json) VALUES "
            "(1, 'image_local', 'done', '{\"model_variant\": \"quality\"}'),"
            "(2, 'image_local', 'done', '{\"model_variant\": \"turbo\"}'),"
            "(3, 'image_colab',  'done', '{\"model_variant\": \"quality\"}'),"
            "(4, 'image_local', 'done', 'not valid json at all')"
        ))
    db._migrate(engine=eng)
    with eng.begin() as conn:
        got = dict(conn.execute(text("SELECT id, model_key FROM job")).all())
    assert got[1] == "quality"
    assert got[2] == "turbo"
    assert got[3] is None, "remote jobs never get a local model key"
    assert got[4] is None, "a malformed params blob costs that row its key, not the migration"


def test_captioned_rows_promoted_on_the_enrichment_ladder(tmp_path):
    eng = _legacy_engine(tmp_path)
    with eng.begin() as conn:
        conn.execute(text(
            "INSERT INTO asset (id, kind, path, filename, caption) VALUES "
            "(1, 'image', '/a.png', 'a.png', 'a cat on a mat'),"
            "(2, 'image', '/b.png', 'b.png', '')"
        ))
    db._migrate(engine=eng)
    with eng.begin() as conn:
        got = dict(conn.execute(text("SELECT id, enrich_level FROM asset")).all())
    assert got[1] == 2, "an existing caption means captioning and tagging already ran"
    assert got[2] == 0


def test_content_table_hash_is_unique(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    with eng.begin() as conn:
        conn.execute(text("INSERT INTO assetcontent (hash, size_bytes) VALUES ('abc', 1)"))
    with pytest.raises(Exception, match="UNIQUE"), eng.begin() as conn:
        conn.execute(text("INSERT INTO assetcontent (hash, size_bytes) VALUES ('abc', 2)"))


def test_variant_set_tables_arrive_on_a_legacy_database(tmp_path):
    """0008 adds three tables and touches no existing one."""
    eng = _legacy_engine(tmp_path)
    job_cols_before = _cols(eng, "job")
    db._migrate(engine=eng)
    assert {"id", "name", "config_json", "updated_at"} <= _cols(eng, "variantrecipe")
    assert {"group_id", "request_id", "recipe_json", "expected", "counts_json",
            "collection_id", "status"} <= _cols(eng, "variantset")
    assert {"set_id", "stage", "key", "values_json", "parent_item_id", "params_json",
            "job_id", "state", "validation_state", "validation_json", "output_name",
            "history_json"} <= _cols(eng, "variantitem")
    # Additive only: the job table gains nothing from this migration.
    assert job_cols_before <= _cols(eng, "job")
    assert "variant" not in " ".join(_cols(eng, "job"))
    with eng.begin() as conn:
        idx = {r[1] for r in conn.execute(text("PRAGMA index_list(variantitem)"))}
    assert {"ux_variantitem_set_stage_key", "ix_variantitem_job_id"} <= idx


def test_variant_item_identity_is_unique_per_stage(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    insert = text("INSERT INTO variantitem (set_id, stage, \"key\") VALUES (1, 0, 'a=x')")
    with eng.begin() as conn:
        conn.execute(insert)
        conn.execute(text("INSERT INTO variantitem (set_id, stage, \"key\") VALUES (1, 1, 'a=x')"))
    with pytest.raises(Exception, match="UNIQUE"), eng.begin() as conn:
        conn.execute(insert)


def test_the_orm_reads_and_writes_a_migration_built_variant_table(tmp_path):
    """The frozen DDL and the live model must agree well enough to round-trip."""
    from sqlmodel import Session, select

    from backend.app.models import VariantItem, VariantSet

    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    with Session(eng) as s:
        vs = VariantSet(name="probe", group_id="vset-probe", expected=2)
        s.add(vs)
        s.commit()
        s.refresh(vs)
        s.add(VariantItem(set_id=vs.id, key="a=x", values_json='{"a": "x"}'))
        s.commit()
    with Session(eng) as s:
        item = s.exec(select(VariantItem)).one()
        assert item.values == {"a": "x"} and item.state == "pending"
        assert s.exec(select(VariantSet)).one().group_id == "vset-probe"


def test_variant_ids_are_never_recycled(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    with eng.begin() as conn:
        conn.execute(text("INSERT INTO variantset (group_id) VALUES ('vset-a'), ('vset-b')"))
        conn.execute(text("DELETE FROM variantset WHERE group_id = 'vset-b'"))
        conn.execute(text("INSERT INTO variantset (group_id) VALUES ('vset-c')"))
        ids = dict(conn.execute(text("SELECT group_id, id FROM variantset")).all())
    assert ids["vset-c"] == 3, "AUTOINCREMENT: the deleted id 2 is not handed out again"


_REBUILT = ("asset", "job", "collection")
_FIXTURE = Path(__file__).parent / "fixtures" / "legacy" / "wizards-brush-0.1.8.sql"


def _schema(conn, tables) -> dict[str, list[tuple]]:
    marks = ",".join("?" * len(tables))
    return {kind: sorted(tuple(r) for r in conn.exec_driver_sql(
        f"SELECT name, tbl_name, sql FROM sqlite_master WHERE type=? AND tbl_name IN ({marks})",
        (kind, *tables)).all()) for kind in ("index", "trigger")}


def _long_lived_library(tmp_path: Path, monkeypatch):
    """A 0.1.8 install upgraded through every migration before 0025, then used:
    tags, captions, embeddings, the trash, collections, findings, corrections,
    a pruned job, and a view and trigger of the owner's own."""
    from sqlmodel import Session

    from backend.app.models import Asset, Collection, CollectionItem, Correction, Evaluation

    path = tmp_path / "gen.db"
    raw = sqlite3.connect(path)
    raw.executescript(_FIXTURE.read_text())
    raw.close()
    eng = create_engine(f"sqlite:///{path}")
    with monkeypatch.context() as patch:
        patch.setattr(mig, "MIGRATIONS",
                      [m for m in mig.MIGRATIONS if m[0] != "0025_autoincrement_ids"])
        db._migrate(engine=eng)
    with Session(eng) as s:
        made = [Asset(kind="image", path=f"/legacy/output/images/n{n}.png", filename=f"n{n}.png",
                      generator="local_image:txt2img" if n % 2 else "import",
                      caption=f"lighthouse number {n}", tags_json=f'["coast", "t{n}"]',
                      rating=n % 5, favorite=n % 3 == 0,
                      embedding=bytes([n]) * 16) for n in range(6, 16)]
        s.add_all(made)
        s.commit()
        ids = [int(a.id or 0) for a in made]
        collection = Collection(name="keep")
        s.add(collection)
        s.commit()
        collection_id = int(collection.id or 0)
        s.add_all([CollectionItem(collection_id=collection_id, asset_id=i) for i in ids[:4]])
        s.add(Evaluation(asset_id=ids[1], check="sharpness", status="warn"))
        s.add(Correction(root_asset_id=ids[1], asset_id=ids[1], finding="f", check="sharpness",
                         issue="soft", tool="detail", output_asset_id=ids[2]))
        s.commit()
    with eng.begin() as conn:
        conn.exec_driver_sql("UPDATE asset SET deleted_at='2026-11-01 00:00:00' "
                             "WHERE id IN (?, ?)", (ids[3], ids[-1]))
        conn.exec_driver_sql("DELETE FROM job WHERE id = 4")
        conn.exec_driver_sql("CREATE VIEW live_asset AS SELECT id, caption FROM asset "
                             "WHERE deleted_at IS NULL")
        conn.exec_driver_sql("CREATE TRIGGER asset_touch AFTER UPDATE OF rating ON asset "
                             "BEGIN UPDATE asset SET used_count = used_count + 1 "
                             "WHERE id = NEW.id; END")
    return eng, ids, collection_id


def _behaviour(collection_id: int) -> dict[str, object]:
    def ids(page) -> list[int]:
        return [int(a.id or 0) for a in page.rows]

    walked: list[int] = []
    cursor = None
    while True:
        page = db.page_assets(sort="rating", limit=3, cursor=cursor, with_total=False)
        walked += ids(page)
        cursor = page.next_cursor
        if not cursor:
            break
    return {
        "keyword": ids(db.page_assets(q="lighthouse")),
        "tag": ids(db.page_assets(q="t9")),
        "walked": walked,
        "offset": ids(db.page_assets(sort="oldest", limit=4, offset=2)),
        "trash": ids(db.page_assets(deleted=True)),
        "collection": ids(db.page_assets(collection_id=collection_id)),
        "findings": ids(db.page_assets(has_findings=True)),
        "favorite": ids(db.page_assets(favorite=True, min_rating=1)),
        "generator": ids(db.page_assets(generator="local_image")),
        "jobs": [j.id for j in db.list_jobs(limit=50)],
    }


def test_a_long_lived_database_gets_ids_that_are_never_reused(tmp_path, monkeypatch):
    from sqlmodel import Session, select

    from backend.app.models import Asset, Correction

    eng, ids, collection_id = _long_lived_library(tmp_path, monkeypatch)
    monkeypatch.setattr(db, "_engine", eng)
    with eng.begin() as conn:
        rows_before = {t: conn.exec_driver_sql(f"SELECT * FROM {t} ORDER BY id").all()
                       for t in _REBUILT}
        schema_before = _schema(conn, _REBUILT)
        assert not any("AUTOINCREMENT" in conn.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE name=?", (t,)).scalar_one() for t in _REBUILT)
    seen_before = _behaviour(collection_id)

    db._migrate(engine=eng)

    with eng.begin() as conn:
        for table in _REBUILT:
            assert "AUTOINCREMENT" in conn.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE name=?", (table,)).scalar_one()
            assert conn.exec_driver_sql(f"SELECT * FROM {table} ORDER BY id").all() \
                == rows_before[table]
            assert conn.exec_driver_sql("SELECT seq FROM sqlite_sequence WHERE name=?",
                                        (table,)).scalar_one() == rows_before[table][-1][0]
        assert _schema(conn, _REBUILT) == schema_before
        assert conn.exec_driver_sql("PRAGMA foreign_key_check").all() == []
        assert conn.exec_driver_sql("PRAGMA integrity_check").scalar_one() == "ok"
        assert [r[0] for r in conn.exec_driver_sql("SELECT id FROM live_asset").all()] \
            == [r[0] for r in rows_before["asset"] if r[0] not in (ids[3], ids[-1])]
        conn.exec_driver_sql("UPDATE asset SET rating = 4 WHERE id = ?", (ids[0],))
        assert conn.exec_driver_sql("SELECT used_count FROM asset WHERE id = ?",
                                    (ids[0],)).scalar_one() == 1
        conn.exec_driver_sql("DROP TRIGGER asset_touch")
        conn.exec_driver_sql("UPDATE asset SET rating = 1, used_count = 0 WHERE id = ?",
                             (ids[0],))
    assert _behaviour(collection_id) == seen_before
    assert db.get_asset(ids[2]).embedding == bytes([8]) * 16

    newest = ids[-1]
    assert db.purge_deleted([newest]) == 1 and db.count_deleted() == 1
    with Session(eng) as s:
        fresh = Asset(kind="image", path="/legacy/output/images/fresh.png", filename="fresh.png")
        s.add(fresh)
        s.commit()
        assert int(fresh.id or 0) == newest + 1
    with eng.begin() as conn:
        conn.exec_driver_sql("DELETE FROM job WHERE id = 7")
    assert db.create_job("image_local", {}).id == 8
    db.delete_assets([ids[2]])
    db.purge_deleted([ids[2]])
    with Session(eng) as s:
        assert list(s.exec(select(Correction))) == []
    db._migrate(engine=eng)
    assert _applied(eng) == {m for m, _ in mig.MIGRATIONS}


def test_the_rebuild_keeps_every_object_on_the_table(tmp_path):
    """make_autoincrement on its own: defaults, NOT NULL, a unique constraint, a
    foreign key, indexes, a trigger and a view survive; an empty table works; a
    second call does nothing."""
    from backend.app.migrations.ops import make_autoincrement

    conn = sqlite3.connect(tmp_path / "ops.db", isolation_level=None)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE parent (id INTEGER PRIMARY KEY);
        INSERT INTO parent VALUES (1);
        CREATE TABLE thing (id INTEGER NOT NULL, name VARCHAR NOT NULL DEFAULT 'x',
                            code TEXT, parent_id INTEGER, PRIMARY KEY (id), UNIQUE (code),
                            FOREIGN KEY(parent_id) REFERENCES parent (id) ON DELETE CASCADE);
        CREATE INDEX ix_thing_name ON thing (name);
        CREATE TABLE log (thing_id INTEGER);
        CREATE TRIGGER thing_log AFTER INSERT ON thing BEGIN INSERT INTO log VALUES (NEW.id); END;
        CREATE VIEW named AS SELECT id, name FROM thing;
        CREATE TABLE empty (id INTEGER PRIMARY KEY, v TEXT);
        INSERT INTO thing (id, code, parent_id) VALUES (1, 'a', 1), (5, 'b', 1);
        DELETE FROM log;
    """)
    cur.execute("BEGIN")
    assert make_autoincrement(cur, "thing") and make_autoincrement(cur, "empty")
    assert not make_autoincrement(cur, "thing") and not make_autoincrement(cur, "missing")
    cur.execute("COMMIT")

    cur.execute("SELECT sql FROM sqlite_master WHERE name='thing'")
    assert "AUTOINCREMENT" in cur.fetchone()[0]
    cur.execute("SELECT name FROM sqlite_master WHERE tbl_name='thing' ORDER BY name")
    assert [r[0] for r in cur.fetchall()] == ["ix_thing_name", "sqlite_autoindex_thing_1",
                                              "thing", "thing_log"]
    cur.execute("DELETE FROM thing WHERE id = 5")
    cur.execute("INSERT INTO thing (code, parent_id) VALUES ('c', 1)")
    cur.execute("SELECT id, name FROM named ORDER BY id")
    assert cur.fetchall() == [(1, "x"), (6, "x")]
    cur.execute("SELECT thing_id FROM log")
    assert cur.fetchall() == [(6,)]
    with pytest.raises(sqlite3.IntegrityError):
        cur.execute("INSERT INTO thing (code) VALUES ('a')")
    with pytest.raises(sqlite3.IntegrityError):
        cur.execute("INSERT INTO thing (name, code) VALUES (NULL, 'd')")
    cur.execute("PRAGMA foreign_key_list(thing)")
    assert [(r[2], r[3], r[4], r[6]) for r in cur.fetchall()] \
        == [("parent", "parent_id", "id", "CASCADE")]
    cur.execute("INSERT INTO empty (v) VALUES ('first')")
    cur.execute("SELECT id FROM empty")
    assert cur.fetchall() == [(1,)]
    conn.close()


def test_the_rebuild_refuses_a_table_it_cannot_reproduce(tmp_path, monkeypatch):
    """A constraint the rebuild would drop stops it before anything changes, and
    a rebuild that fails its own final check leaves the table as it was once the
    transaction rolls back."""
    from backend.app.migrations import ops

    conn = sqlite3.connect(tmp_path / "ops.db", isolation_level=None)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE ranked (id INTEGER PRIMARY KEY, score INTEGER CHECK (score >= 0));
        CREATE TABLE plain (id INTEGER PRIMARY KEY, v TEXT);
        CREATE INDEX ix_plain_v ON plain (v);
        INSERT INTO plain VALUES (1, 'a'), (2, 'b');
    """)
    cur.execute("SELECT sql FROM sqlite_master ORDER BY name")
    schema = cur.fetchall()
    with pytest.raises(RuntimeError, match="CHECK"):
        ops.make_autoincrement(cur, "ranked")

    real = ops._facts
    calls = []

    def miscounting(cursor, table):
        calls.append(table)
        count, top, report = real(cursor, table)
        return (count + (len(calls) > 1), top, report)

    monkeypatch.setattr(ops, "_facts", miscounting)
    cur.execute("BEGIN")
    with pytest.raises(RuntimeError, match="rebuild changed"):
        ops.make_autoincrement(cur, "plain")
    cur.execute("ROLLBACK")
    assert len(calls) == 2
    cur.execute("SELECT sql FROM sqlite_master ORDER BY name")
    assert cur.fetchall() == schema
    cur.execute("SELECT id, v FROM plain ORDER BY id")
    assert cur.fetchall() == [(1, "a"), (2, "b")]
    conn.close()


def test_the_oldest_schema_ends_with_ids_that_are_never_reused(tmp_path):
    eng = _legacy_engine(tmp_path)
    db._migrate(engine=eng)
    with eng.begin() as conn:
        for table in ("asset", "job"):
            assert "AUTOINCREMENT" in conn.exec_driver_sql(
                "SELECT sql FROM sqlite_master WHERE name=?", (table,)).scalar_one()
