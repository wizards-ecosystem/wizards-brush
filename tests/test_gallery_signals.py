"""Usage tracking, duplicate counts and semantic search fallback."""
from __future__ import annotations

import pytest

from backend.app import db
from backend.app.config import settings


@pytest.fixture
def two_identical(client):
    for f in settings.images_dir.glob("sig_*"):
        f.unlink(missing_ok=True)
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    a_path = settings.images_dir / "sig_a.png"
    b_path = settings.images_dir / "sig_b.png"
    a_path.write_bytes(b"same bytes")
    b_path.write_bytes(b"same bytes")
    from backend.app.utils.hashing import hash_file

    a = db.add_asset("image", a_path, generator="local",
                     content_hash=hash_file(a_path), size_bytes=10)
    b = db.add_asset("image", b_path, generator="local",
                     content_hash=hash_file(b_path), size_bytes=10)
    yield a, b
    ids = [a.id, b.id]
    db.delete_assets(ids)
    db.purge_deleted(ids)


def test_using_an_asset_is_recorded_separately_from_favouriting(client, two_identical):
    a, _ = two_identical
    assert a.used_count == 0
    db.mark_used(a.id)
    db.mark_used(a.id)
    got = db.get_asset(a.id)
    assert got.used_count == 2
    assert got.last_used_at is not None
    assert got.favorite is False, "using is not the same as starring"


def test_the_used_route_reports_the_new_count(client, two_identical):
    a, _ = two_identical
    r = client.post(f"/api/assets/{a.id}/used")
    assert r.status_code == 200
    assert r.json()["used_count"] == 1


def test_marking_an_unknown_asset_is_a_404(client):
    assert client.post("/api/assets/999999/used").status_code == 404


def test_gallery_reports_how_many_copies_share_the_bytes(client, two_identical):
    r = client.get("/api/assets?limit=200")
    items = {i["id"]: i for i in r.json()["items"]}
    a, b = two_identical
    assert items[a.id]["copies"] == 2
    assert items[b.id]["copies"] == 2


def test_a_unique_asset_reports_one_copy(client):
    p = settings.images_dir / "sig_unique.png"
    p.write_bytes(b"nothing else looks like this")
    from backend.app.utils.hashing import hash_file

    a = db.add_asset("image", p, generator="local", content_hash=hash_file(p))
    try:
        r = client.get("/api/assets?limit=200")
        item = next(i for i in r.json()["items"] if i["id"] == a.id)
        assert item["copies"] == 1
    finally:
        db.delete_assets([a.id])
        db.purge_deleted([a.id])


def test_sorting_by_usage_is_available(client, two_identical):
    a, b = two_identical
    db.mark_used(b.id)
    rows, _ = db.search_assets(sort="used", limit=200)
    ordered = [r.id for r in rows if r.id in (a.id, b.id)]
    assert ordered[0] == b.id


def test_semantic_search_falls_back_when_embeddings_are_unavailable(client, monkeypatch):
    """A search that returns keyword matches beats one that returns an error."""
    from backend.app import enrichment

    monkeypatch.setattr(enrichment, "embed_text", lambda q: None)
    r = client.get("/api/assets?q=castle&semantic=true")
    assert r.status_code == 200
    assert "ranked_by" not in r.json(), "fell back to the ordinary text search"


def test_a_ranked_page_honours_every_filter_the_keyword_page_does(client, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from backend.app import gallery
    from backend.app.models import Evaluation

    settings.images_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for n, generator in enumerate(("ranked-a", "ranked-b", "ranked-a", "ranked-a", "import")):
        path = settings.images_dir / f"ranked_{n}.png"
        path.write_bytes(f"ranked {n}".encode())
        made.append(db.add_asset("image", path, generator=generator).id)
    db.update_asset(made[0], favorite=True, rating=4)
    db.update_asset(made[2], rating=2)
    db.update_asset(made[3], created_at=datetime.now(UTC) - timedelta(days=30))
    collection = db.create_collection("ranked")
    db.add_to_collection(collection.id, [made[1], made[2]])
    with db.session() as s:
        s.add(Evaluation(asset_id=made[2], check="sharpness", status="warn"))
        s.commit()
    ranked = list(reversed(made))
    monkeypatch.setattr(gallery, "_semantic_ids", lambda q, kind: list(ranked))
    try:
        def ids(**query) -> list[int]:
            r = client.get("/api/assets", params={"q": "x", "semantic": "true", **query})
            assert r.status_code == 200 and r.json()["ranked_by"] == "meaning", r.text
            body = r.json()
            assert body["total"] == len(body["items"])
            return [a["id"] for a in body["items"]]

        assert ids() == ranked
        assert ids(exclude_generator="import") == ranked[1:]
        assert ids(has_findings="true") == [made[2]]
        assert ids(generator="ranked-a") == [made[3], made[2], made[0]]
        assert ids(favorite="true") == [made[0]]
        assert ids(min_rating=2) == [made[2], made[0]]
        assert ids(since_days=7) == [i for i in ranked if i != made[3]]
        assert ids(collection_id=collection.id) == [made[2], made[1]]
    finally:
        db.delete_collection(collection.id)
        db.delete_assets(made)
        db.purge_deleted(made)


def test_semantic_search_is_opt_in(client):
    """Without the flag the gallery does the ordinary text search, so the heavy
    embedding stack is never touched by an ordinary browse."""
    r = client.get("/api/assets?q=castle")
    assert r.status_code == 200
    assert "ranked_by" not in r.json()


# NOTE: the vector ranking itself (db.search_by_vector) needs numpy, which this
# suite forbids so that CI can run without the diffusion stack. That is the
# right trade — semantic search is gated behind transformers and torch anyway,
# so a test here could only ever exercise a stub. What IS covered above is
# everything a user without embeddings hits: the opt-in flag, and the fallback
# to keyword search when embedding is unavailable.


# ---- paging stability ------------------------------------------------------
def test_tied_sorts_page_without_repeating_or_dropping_rows(client):
    """`rating`, `favorite` and `used` have enormous tie groups — most of a
    library shares rating 0 and used_count 0. SQLite may return tied rows in any
    order, including a different one for the same query, so without a unique
    tiebreak an asset can appear on two consecutive pages while another never
    appears at all."""
    from backend.app import db
    from backend.app.config import settings

    generator = "paging-stability-fixture"
    made: list[int] = []
    try:
        for i in range(12):
            f = settings.images_dir / f"page_{i}.png"
            f.write_bytes(f"img{i}".encode())
            created = db.add_asset("image", f, generator=generator)
            assert created.id is not None
            made.append(created.id)

        for sort in ("rating", "favorite", "used", "recently_used", "newest"):
            seen: list[int] = []
            for offset in range(0, 12, 4):
                rows, _total = db.search_assets(
                    generator=generator, sort=sort, limit=4, offset=offset,
                )
                seen += [a.id for a in rows if a.id is not None]
            assert len(seen) == len(set(seen)), f"{sort}: a row appeared on two pages"
            assert set(seen) == set(made), f"{sort}: rows repeated or fell through the pages"
    finally:
        db.delete_assets(made)
        db.purge_deleted(made)


SORTS = ("newest", "oldest", "rating", "favorite", "used", "recently_used")


def _paging_fixture(generator: str, count: int) -> list[int]:
    """Assets with deliberate ties in every sort key, including `created_at`
    values stored without microseconds, as an older row may have been."""
    from datetime import UTC, datetime

    from sqlalchemy import text

    made: list[int] = []
    for i in range(count):
        f = settings.images_dir / f"{generator}_{i}.png"
        f.write_bytes(f"{generator}{i}".encode())
        created = db.add_asset("image", f, generator=generator)
        assert created.id is not None
        made.append(created.id)
        db.update_asset(created.id, rating=(0, 0, 0, 3, 5)[i % 5], favorite=i % 4 == 0,
                        used_count=(0, 0, 2)[i % 3],
                        last_used_at=datetime(2026, 1, 1 + i % 3, tzinfo=UTC) if i % 3 else None)
    with db.session() as s:
        s.execute(text("UPDATE asset SET created_at = '2026-02-01 10:00:00' WHERE id IN "
                       f"({made[1]}, {made[2]}, {made[3]})"))
        s.commit()
    return made


def _walk(client, generator: str, sort: str, limit: int, between=lambda seen: None):
    seen: list[int] = []
    cursor = None
    for _page in range(200):
        params = {"generator": generator, "sort": sort, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        r = client.get("/api/assets", params=params)
        assert r.status_code == 200, r.text
        body = r.json()
        assert (body["total"] is None) == bool(cursor), "only a first page is counted"
        seen += [item["id"] for item in body["items"]]
        cursor = body["next_cursor"]
        if not cursor:
            return seen
        between(seen)
    raise AssertionError(f"{sort}: paging did not end")


def test_cursor_pages_match_the_full_order_for_every_sort(client):
    generator = "cursor-order-fixture"
    made = _paging_fixture(generator, 23)
    try:
        for sort in SORTS:
            expected = [a.id for a in db.search_assets(generator=generator, sort=sort,
                                                       limit=100)[0] if a.id is not None]
            assert sorted(expected) == sorted(made)
            for limit in (1, 4, 23, 50):
                assert _walk(client, generator, sort, limit) == expected, (sort, limit)
    finally:
        db.delete_assets(made)
        db.purge_deleted(made)


def test_cursor_paging_neither_repeats_nor_skips_while_the_library_changes(client):
    """OFFSET counts rows, so an asset added ahead of the reader shifts every
    later page by one (a repeat) and one trashed behind it shifts them back (a
    skip). A cursor is a position in the order, which neither moves."""
    generator = "cursor-churn-fixture"
    made = _paging_fixture(generator, 30)
    added: list[int] = []
    try:
        for sort in SORTS:
            trashed: set[int] = set()

            def churn(seen: list[int], sort: str = sort, trashed: set[int] = trashed) -> None:
                for _ in range(2):
                    f = settings.images_dir / f"{generator}_new_{len(added)}.png"
                    f.write_bytes(f"new{len(added)}".encode())
                    fresh = db.add_asset("image", f, generator=generator)
                    assert fresh.id is not None
                    added.append(fresh.id)
                unseen = [i for i in made if i not in seen and i not in trashed]
                victims = [seen[-1], *unseen[-1:]]  # the boundary row and one ahead
                db.delete_assets(victims)
                trashed.update(victims)

            seen = _walk(client, generator, sort, 4, churn)
            assert len(seen) == len(set(seen)), f"{sort}: an asset appeared twice"
            survivors = set(made) - trashed
            assert survivors <= set(seen), f"{sort}: skipped {sorted(survivors - set(seen))}"
            db.restore_assets(sorted(trashed))
    finally:
        everything = made + added
        db.delete_assets(everything)
        db.purge_deleted(everything)


def test_a_bad_cursor_is_refused_with_a_reason(client):
    generator = "cursor-refusal-fixture"
    made = _paging_fixture(generator, 5)
    try:
        first = client.get("/api/assets", params={"generator": generator, "limit": 2}).json()
        cursor = first["next_cursor"]
        assert cursor

        r = client.get("/api/assets", params={"cursor": "not a cursor!"})
        assert r.status_code == 400 and "malformed" in r.json()["detail"]

        r = client.get("/api/assets", params={"cursor": cursor, "sort": "rating"})
        assert r.status_code == 400
        assert "sort='newest'" in r.json()["detail"] and "sort='rating'" in r.json()["detail"]

        r = client.get("/api/assets", params={"cursor": cursor, "offset": 2})
        assert r.status_code == 400 and "offset" in r.json()["detail"]

        import base64
        forged = base64.urlsafe_b64encode(b'["newest",3,1]').decode().rstrip("=")
        assert client.get("/api/assets", params={"cursor": forged}).status_code == 400

        openapi = client.get("/openapi.json").json()
        assert "400" in openapi["paths"]["/api/assets"]["get"]["responses"]
    finally:
        db.delete_assets(made)
        db.purge_deleted(made)


def test_offset_paging_still_works_and_now_offers_a_cursor(client):
    generator = "cursor-compat-fixture"
    made = _paging_fixture(generator, 5)
    try:
        body = client.get("/api/assets", params={"generator": generator, "limit": 2,
                                                  "offset": 4}).json()
        assert body["total"] == 5 and body["offset"] == 4 and len(body["items"]) == 1
        assert body["next_cursor"] is None, "the last page has nothing after it"
    finally:
        db.delete_assets(made)
        db.purge_deleted(made)


def test_the_trash_pages_by_cursor_too(client):
    generator = "cursor-trash-fixture"
    made = _paging_fixture(generator, 5)
    try:
        db.delete_assets(made)
        seen: list[int] = []
        cursor = None
        while True:
            params: dict = {"limit": 2, **({"cursor": cursor} if cursor else {})}
            body = client.get("/api/assets/trash", params=params).json()
            seen += [i["id"] for i in body["items"]]
            cursor = body["next_cursor"]
            if not cursor:
                break
        assert set(made) <= set(seen) and len(seen) == len(set(seen))
    finally:
        db.purge_deleted(made)


def test_pickers_can_leave_masks_out_on_the_server(client):
    files = []
    for name in ("pick_mask.png", "pick_src.png"):
        f = settings.images_dir / name
        f.write_bytes(name.encode())
        files.append(f)
    mask = db.add_asset("image", files[0], generator="mask")
    source = db.add_asset("image", files[1], generator="import")
    try:
        ids = {i["id"] for i in client.get(
            "/api/assets", params={"exclude_generator": "mask", "limit": 500}).json()["items"]}
        assert source.id in ids and mask.id not in ids
    finally:
        db.delete_assets([mask.id, source.id])
        db.purge_deleted([mask.id, source.id])


def test_using_an_asset_is_recorded_and_ranks_it(client):
    """`favorite` is intent; `used_count` is behaviour. Nothing wrote the column
    until the gallery actions started reporting it, which left both 'used' sorts
    ranking an entire library of zeroes."""
    from backend.app import db
    from backend.app.config import settings

    f = settings.images_dir / "used_signal.png"
    f.write_bytes(b"used")
    a = db.add_asset("image", f, generator="local")
    assert db.get_asset(a.id).used_count == 0

    r = client.post(f"/api/assets/{a.id}/used")
    assert r.status_code == 200 and r.json()["used_count"] == 1

    client.post(f"/api/assets/{a.id}/used")
    fresh = db.get_asset(a.id)
    assert fresh.used_count == 2
    assert fresh.last_used_at is not None

    top = db.search_assets(sort="used", limit=1)[0]
    assert top[0].id == a.id, "the most-used asset should lead the 'used' sort"
