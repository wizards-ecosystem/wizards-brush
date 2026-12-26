"""Sessions: a conversation over images kept as a tree of turns.

The contracts under test: a turn's jobs are judged by the job API's own code
and created all or nothing under the turn's group id; state is carried from
the parent by an unambiguous inherit / replace / clear rule; a trashed asset
never breaks a session; and request ids make a turn idempotent.
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing

import pytest
from PIL import Image

from backend.app import db, migrations, references, sessions
from backend.app.config import settings
from backend.app.models import JobStatus
from backend.app.routers import common


@pytest.fixture()
def enqueued(monkeypatch):
    calls: list[int] = []

    async def record(kind, job_id, handler):
        calls.append(job_id)

    monkeypatch.setattr(common, "enqueue", record)
    yield calls
    # Left queued, they would really run when the next module's app resumes its queue.
    for job_id in calls:
        db.set_job_status(job_id, JobStatus.canceled, message="canceled: test teardown")


def _image(color=(120, 130, 140), size=(64, 48)) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"session-{uuid.uuid4().hex}.png"
    Image.new("RGB", size, color).save(path)
    asset = db.add_asset("image", path, width=size[0], height=size[1], generator="import")
    return int(asset.id or 0)


def _output(job_id: int) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"session-out-{uuid.uuid4().hex}.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(path)
    asset = db.add_asset("image", path, width=8, height=8, job_id=job_id,
                         generator="remote_edit")
    return int(asset.id or 0)


def _finish(job_id: int, status: JobStatus) -> None:
    assert db.mark_running(job_id)
    assert db.set_job_status(job_id, status)


def _session(client, title="Character sheet") -> int:
    r = client.post("/api/sessions", json={"title": title})
    assert r.status_code == 200, r.text
    return int(r.json()["id"])


def _edit(asset_id: int, prompt: str = "same person, new pose") -> dict:
    return {"kind": "image_edit", "params": {"prompt": prompt}, "inputs": {"images": [asset_id]}}


def _turn(client, session_id: int, **body):
    body.setdefault("intent", {"operation": "generate"})
    return client.post(f"/api/sessions/{session_id}/turns", json=body)


def _ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def _rid() -> str:
    return f"test-turn-{uuid.uuid4().hex}"


# ---- the tree ---------------------------------------------------------------------------------
def test_a_turn_runs_its_jobs_under_its_own_group(client, enqueued):
    sid = _session(client)
    source = _image()
    turn = _ok(_turn(client, sid, text="make her jacket red",
                     intent={"operation": "edit", "target": source},
                     jobs=[_edit(source), {"kind": "upscale", "params": {"scale": 2},
                                           "inputs": {"images": [source]}}]))
    assert turn["group_id"].startswith("turn-") and turn["duplicate"] is False
    assert [j["kind"] for j in turn["jobs"]] == ["image_edit", "upscale"]
    assert len(enqueued) == 2 and turn["status"] == "queued"
    for job in turn["jobs"]:
        row = db.get_job(job["id"])
        assert row.group_id == turn["group_id"]
        assert row.request_id.startswith(turn["group_id"])
        assert str(settings.images_dir) not in str(job["params"]), "views never show paths"
    assert turn["intent"]["target"] == source and turn["text"] == "make her jacket red"
    assert _ok(client.get(f"/api/sessions/{sid}"))["head_turn_id"] == turn["id"]


def test_branching_and_going_back(client, enqueued):
    sid = _session(client)
    root = _ok(_turn(client, sid, text="a knight"))
    first = _ok(_turn(client, sid, parent_id=root["id"], text="in armour"))
    second = _ok(_turn(client, sid, parent_id=root["id"], text="in a robe instead"))
    tree = _ok(client.get(f"/api/sessions/{sid}"))
    assert tree["head_turn_id"] == second["id"]
    by_id = {t["id"]: t for t in tree["turns"]}
    assert by_id[root["id"]]["children"] == [first["id"], second["id"]]
    assert by_id[root["id"]]["status"] == "empty" and by_id[root["id"]]["jobs"] == 0
    assert _ok(client.get(f"/api/sessions/{sid}/turns/{root['id']}"))["children"] == [
        first["id"], second["id"]]

    back = _ok(client.patch(f"/api/sessions/{sid}", json={"head_turn_id": first["id"]}))
    assert back["head_turn_id"] == first["id"]

    other = _session(client, "other")
    foreign = _ok(_turn(client, other, text="elsewhere"))
    assert client.patch(f"/api/sessions/{sid}",
                        json={"head_turn_id": foreign["id"]}).status_code == 404
    r = _turn(client, sid, parent_id=foreign["id"])
    assert r.status_code == 404 and r.json()["field"] == "parent_id"
    assert client.get(f"/api/sessions/{sid}/turns/{foreign['id']}").status_code == 404


def test_one_invalid_job_creates_nothing(client, enqueued):
    sid = _session(client)
    source = _image()
    before = len(db.list_jobs(limit=10_000))
    r = _turn(client, sid, jobs=[_edit(source),
                                 {"kind": "image_edit", "params": {"promt": "typo"},
                                  "inputs": {"images": [source]}}])
    assert r.status_code == 400
    assert r.json()["field"].startswith("jobs[1]") and "jobs[1]" in r.json()["detail"]
    missing = _turn(client, sid, jobs=[{"kind": "upscale", "inputs": {"images": [987654]}}])
    assert missing.status_code == 404 and missing.json()["field"] == "jobs[0].inputs.images[0]"
    shape = _turn(client, sid, jobs=[{"kind": "upscale", "inputs": {"imgs": [source]}}])
    assert shape.status_code == 400 and shape.json()["field"].startswith("jobs[0].inputs")
    assert len(db.list_jobs(limit=10_000)) == before and not enqueued
    assert _ok(client.get(f"/api/sessions/{sid}"))["turns"] == []


def test_the_remote_lane_must_be_reachable(client, enqueued, remote_gpu_offline):
    sid = _session(client)
    r = _turn(client, sid, jobs=[_edit(_image())])
    assert r.status_code == 503 and r.json()["field"] == "jobs[0].kind"
    assert _ok(client.get(f"/api/sessions/{sid}"))["turns"] == []


def test_a_combinatorial_prompt_fans_out_inside_the_turn(client, enqueued):
    sid = _session(client)
    turn = _ok(_turn(client, sid, jobs=[{
        "kind": "image_colab", "params": {"prompt": "a {red|blue} cup", "combinatorial": True}}]))
    assert sorted(j["params"]["prompt"] for j in turn["jobs"]) == ["a blue cup", "a red cup"]
    assert {db.get_job(j["id"]).group_id for j in turn["jobs"]} == {turn["group_id"]}


def test_request_id_makes_a_turn_idempotent(client, enqueued):
    sid = _session(client)
    source = _image()
    rid = _rid()
    first = _ok(_turn(client, sid, jobs=[_edit(source)], request_id=rid))
    again = _ok(_turn(client, sid, jobs=[_edit(source)], request_id=rid))
    assert again["id"] == first["id"] and again["duplicate"] is True
    assert [j["id"] for j in again["jobs"]] == [j["id"] for j in first["jobs"]]
    assert len(enqueued) == 1
    assert len(_ok(client.get(f"/api/sessions/{sid}"))["turns"]) == 1
    other = _session(client, "other")
    assert _turn(client, other, request_id=rid).status_code == 409


def test_an_interrupted_submission_completes_without_duplicates(client, enqueued):
    sid = _session(client)
    source = _image()
    rid = _rid()
    first = _ok(_turn(client, sid, jobs=[_edit(source), _edit(source, "again")],
                      request_id=rid))
    kept = first["jobs"][0]["id"]
    with db.session() as s:
        row = s.get(sessions.Turn, first["id"])
        row.submitted_at = None
        s.add(row)
        s.commit()
    with db.session() as s:
        s.delete(s.get(sessions.Job, first["jobs"][1]["id"]))
        s.commit()
    again = _ok(_turn(client, sid, request_id=rid))
    assert len(again["jobs"]) == 2 and again["jobs"][0]["id"] == kept
    assert len(enqueued) == 3, "only the missing job was created again"


def test_a_turn_never_replayed_is_completed_at_startup(client, enqueued, monkeypatch):
    """The client may never send the request id again: a 500 after the turn was
    recorded, then the person gives up. Startup finishes the submission."""
    from fastapi.testclient import TestClient

    from backend.app import main

    sid = _session(client)
    source = _image()

    async def fail(turn, handlers=None):
        raise RuntimeError("the lane refused")

    with monkeypatch.context() as patch:
        patch.setattr(sessions, "_submit", fail)
        with pytest.raises(RuntimeError):
            _turn(client, sid, jobs=[_edit(source), _edit(source, "again")])
    [orphan] = _ok(client.get(f"/api/sessions/{sid}"))["turns"]
    assert orphan["jobs"] == 0 and not enqueued

    async def nothing_queued() -> int:
        return 0

    monkeypatch.setattr(main, "resume_queued", nothing_queued)
    for _restart in range(2):
        with TestClient(main.app, base_url="http://localhost"):
            pass
    view = _ok(client.get(f"/api/sessions/{sid}/turns/{orphan['id']}"))
    assert len(view["jobs"]) == 2 and len(enqueued) == 2, "completed once, never duplicated"
    assert {db.get_job(j["id"]).group_id for j in view["jobs"]} == {view["group_id"]}


def test_a_retry_stays_in_its_turn_and_the_turn_follows_it(client, enqueued):
    sid = _session(client)
    source = _image()
    turn = _ok(_turn(client, sid, jobs=[_edit(source)]))
    [failed] = turn["jobs"]
    _finish(failed["id"], JobStatus.error)
    assert _ok(client.get(f"/api/sessions/{sid}/turns/{turn['id']}"))["status"] == "failed"

    retry = _ok(client.post(f"/api/jobs/{failed['id']}/rerun"))
    row = db.get_job(retry["job_id"])
    assert row.group_id == turn["group_id"]
    assert row.request_id.startswith(turn["group_id"])
    assert db.get_job(failed["id"]).status == JobStatus.canceled
    view = _ok(client.get(f"/api/sessions/{sid}/turns/{turn['id']}"))
    assert view["status"] == "queued"
    assert {j["id"] for j in view["jobs"]} == {failed["id"], row.id}
    assert _ok(client.post(f"/api/jobs/{failed['id']}/rerun"))["job_id"] == row.id

    _finish(row.id, JobStatus.done)
    _output(row.id)
    view = _ok(client.get(f"/api/sessions/{sid}/turns/{turn['id']}"))
    assert view["status"] == "done"
    summary = next(t for t in _ok(client.get(f"/api/sessions/{sid}"))["turns"]
                   if t["id"] == turn["id"])
    assert summary["status"] == "done"


# ---- state ------------------------------------------------------------------------------------
def test_state_inherits_replaces_and_clears(client, enqueued):
    sid = _session(client)
    face, outfit, style, other = _image(), _image(), _image(), _image()
    root = _ok(_turn(client, sid, intent={
        "operation": "generate", "references": {"identity": [face], "outfit": [outfit]}},
        state={"settings": {"model": "quality", "aspect": "3:4"}}))
    assert root["state"] == {"references": {"identity": [face], "outfit": [outfit]},
                             "settings": {"model": "quality", "aspect": "3:4"}}

    keep = _ok(_turn(client, sid, parent_id=root["id"], text="same character and outfit",
                     intent={"operation": "variations", "count": 6,
                             "keep": ["identity", "outfit"],
                             "references": {"style": [style]}},
                     state={"settings": {"aspect": None, "quality": "High"}}))
    assert keep["state"] == {
        "references": {"identity": [face], "outfit": [outfit], "style": [style]},
        "settings": {"model": "quality", "quality": "High"}}
    assert keep["intent"]["count"] == 6 and keep["intent"]["keep"] == ["identity", "outfit"]

    change = _ok(_turn(client, sid, parent_id=keep["id"],
                       intent={"operation": "edit", "references": {"identity": [other]}},
                       state={"references": {"outfit": None}}))
    assert change["state"]["references"] == {"identity": [other], "style": [style]}

    both = _turn(client, sid, parent_id=root["id"],
                 intent={"operation": "edit", "keep": ["outfit"],
                         "references": {"outfit": [style]}})
    assert both.status_code == 400 and both.json()["code"] == "ambiguous_request"
    cleared = _turn(client, sid, parent_id=root["id"], intent={"operation": "edit",
                                                                "keep": ["identity"]},
                    state={"references": {"identity": None}})
    assert cleared.status_code == 400 and cleared.json()["field"] == "intent.keep"
    disagree = _turn(client, sid, intent={"operation": "edit", "references": {"pose": [face]}},
                     state={"references": {"pose": [style]}})
    assert disagree.status_code == 400
    empty = _turn(client, sid, intent={"operation": "edit", "references": {"pose": []}})
    assert empty.status_code == 422, "an empty list is neither a replacement nor a clear"
    extra = _turn(client, sid, intent={"operation": "edit", "mood": "happy"})
    assert extra.status_code == 422


def test_references_must_be_live_and_sets_are_pinned(client, enqueued):
    sid = _session(client)
    face = _image()
    created = references.create(f"Hero {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": "character", "entries": [{"asset_id": face}]}]})
    turn = _ok(_turn(client, sid, intent={
        "operation": "generate", "references": {"identity": {"reference_set": created["id"]}}}))
    assert turn["intent"]["references"]["identity"] == {"reference_set": created["id"],
                                                        "revision": None}
    assert turn["state"]["references"]["identity"] == {"reference_set": created["id"],
                                                       "revision": created["revision"]}
    assert _turn(client, sid, intent={"operation": "generate", "references": {
        "identity": {"reference_set": 987654}}}).status_code == 404

    trashed = _image()
    db.delete_asset(trashed)
    r = _turn(client, sid, intent={"operation": "edit", "references": {"base": [trashed]}})
    assert r.status_code == 404 and r.json()["field"] == "intent.references.base[0]"
    r = _turn(client, sid, intent={"operation": "edit", "target": trashed})
    assert r.status_code == 404 and r.json()["field"] == "intent.target"


# ---- outputs, selection and the trash ---------------------------------------------------------
def test_reopen_reports_only_explicit_reference_candidates_in_trash(client):
    sid = _session(client)
    first, second, unused, pose = (_image() for _ in range(4))
    saved = references.create(f"Hero {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": "identity", "entries": [
            {"asset_id": first}, {"asset_id": second}, {"asset_id": unused}]}]}, kind="character")
    selected = {"reference_set": saved["id"], "revision": saved["revision"],
                "asset_ids": [second, first]}
    turn = _ok(_turn(client, sid, intent={"operation": "generate",
                                          "references": {"identity": selected, "pose": [pose]}}))
    child = _ok(_turn(client, sid, parent_id=turn["id"]))
    whole = _ok(_turn(client, sid, parent_id=turn["id"],
                      intent={"operation": "generate", "references": {
                          "identity": {"reference_set": saved["id"], "revision": saved["revision"]}}}))

    def missing(row):
        return _ok(client.get(f"/api/sessions/{sid}/turns/{row['id']}"))["missing"]

    assert db.delete_asset(unused)
    assert missing(turn) == []
    assert db.delete_asset(first)
    assert missing(turn) == missing(child) == [first]
    assert missing(whole) == []
    assert db.delete_asset(second)
    assert db.delete_asset(pose)
    assert missing(turn) == [second, first, pose]
    assert db.restore_assets([first]) == 1
    assert missing(turn) == [second, pose]
    assert db.restore_assets([second, pose]) == 2
    assert missing(turn) == []


def test_selection_outputs_and_trashed_placeholders(client, enqueued):
    sid = _session(client)
    source = _image()
    turn = _ok(_turn(client, sid, intent={"operation": "variations", "target": source,
                                          "references": {"identity": [source]}},
                     jobs=[_edit(source)]))
    job_id = turn["jobs"][0]["id"]
    made = [_output(job_id), _output(job_id)]
    _finish(job_id, JobStatus.done)
    stranger = _image()
    path = f"/api/sessions/{sid}/turns/{turn['id']}/selection"

    r = client.put(path, json={"asset_ids": [stranger]})
    assert r.status_code == 400 and r.json()["field"] == "asset_ids[0]"
    picked = _ok(client.put(path, json={"asset_ids": [made[1], made[0]]}))
    assert picked["selected"] == [made[1], made[0]] and picked["status"] == "done"
    assert [a["id"] for a in picked["outputs"]] == made

    listed = _ok(client.get("/api/sessions"))["sessions"]
    mine = next(s for s in listed if s["id"] == sid)
    assert mine["cover"]["id"] == made[1] and mine["turn_count"] == 1
    assert listed[0]["id"] == sid, "newest activity first"

    db.delete_asset(made[1])
    db.delete_asset(source)
    view = _ok(client.get(f"/api/sessions/{sid}/turns/{turn['id']}"))
    assert [a["id"] for a in view["outputs"]] == [made[0]]
    assert view["selected"] == [made[1], made[0]]
    assert set(view["missing"]) == {source, made[1]}
    assert _ok(client.put(path, json={"asset_ids": [made[1]]}))["selected"] == [made[1]], \
        "a keeper trashed later may stay selected"
    assert client.put(path, json={"asset_ids": [made[1], made[0]]}).status_code == 200
    mine = next(s for s in _ok(client.get("/api/sessions"))["sessions"] if s["id"] == sid)
    assert mine["cover"]["id"] == made[0]
    assert db.get_job(job_id) is not None


def test_deleting_a_session_archives_it_and_keeps_its_work(client, enqueued):
    sid = _session(client)
    source = _image()
    turn = _ok(_turn(client, sid, jobs=[_edit(source)]))
    out = _output(turn["jobs"][0]["id"])
    assert _ok(client.delete(f"/api/sessions/{sid}"))["archived"] is True
    assert db.get_asset(out) is not None and db.get_job(turn["jobs"][0]["id"]) is not None
    ids = [s["id"] for s in _ok(client.get("/api/sessions?limit=200"))["sessions"]]
    assert sid not in ids
    archived = _ok(client.get("/api/sessions?include_archived=true&limit=200"))["sessions"]
    assert sid in [s["id"] for s in archived]
    assert _turn(client, sid).status_code == 409
    _ok(client.patch(f"/api/sessions/{sid}", json={"archived": False}))
    _ok(_turn(client, sid))


def test_paging(client):
    made = [_session(client, f"page {n}") for n in range(3)]
    page = _ok(client.get("/api/sessions?limit=2"))
    assert [s["id"] for s in page["sessions"]] == made[::-1][:2]
    assert page["next_offset"] == 2
    assert _ok(client.get("/api/sessions?limit=2&offset=2"))["sessions"][0]["id"] == made[0]


def test_turn_jobs_are_not_pruned(client, enqueued):
    sid = _session(client)
    turn = _ok(_turn(client, sid, jobs=[_edit(_image())]))
    job_id = turn["jobs"][0]["id"]
    _finish(job_id, JobStatus.error)
    loose = db.create_job("image_edit", {"prompt": "x"})
    _finish(int(loose.id or 0), JobStatus.error)
    db.prune_job_history(keep=0)
    assert db.get_job(job_id) is not None
    assert db.get_job(int(loose.id or 0)) is None


def test_status_words():
    q, r, d, e, c = (s.value for s in (JobStatus.queued, JobStatus.running, JobStatus.done,
                                       JobStatus.error, JobStatus.canceled))
    assert sessions.turn_status([]) == "empty"
    assert sessions.turn_status([], planned=1) == "queued"
    assert sessions.turn_status([q, q]) == "queued"
    assert sessions.turn_status([q, r]) == "running"
    assert sessions.turn_status([q, d]) == "running"
    assert sessions.turn_status([d, d]) == "done"
    assert sessions.turn_status([d, e]) == "partial"
    assert sessions.turn_status([d, c]) == "partial"
    assert sessions.turn_status([e, c]) == "failed"
    assert sessions.turn_status([c]) == "canceled"


def test_the_migration_builds_both_tables(tmp_path):
    with closing(sqlite3.connect(tmp_path / "s.db")) as conn:
        migrations.run_all(conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"worksession", "turn"} <= tables
        conn.execute("INSERT INTO worksession (title) VALUES ('a')")
        conn.execute("INSERT INTO turn (session_id, group_id, request_id) "
                     "VALUES (1, 'turn-a', 'rid-aaaaaaaaaaaaaaaa')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO turn (session_id, group_id, request_id) "
                         "VALUES (1, 'turn-b', 'rid-aaaaaaaaaaaaaaaa')")


def test_session_roles_cover_the_reference_vocabulary():
    from typing import get_args

    from backend.app import references, sessions

    assert set(references.ROLES) <= set(get_args(sessions.KeepRole))
    assert set(get_args(sessions.ReferenceRole)) == set(get_args(sessions.KeepRole)) | {"base"}
