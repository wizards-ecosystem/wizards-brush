"""Character adapter training on a connected session host: client -> host -> client.

As in `test_session_host.py`, the host is this same app with SESSION_HOST on,
reached through the TestClient, sharing one database and one process: the
client's run and the host's run are two rows, the host job runs on the local
lane and the client's job on the remote lane. The GPU phases are the fakes of
`test_adapter_training.py`, so everything around them is the real code:
uploads, admission, the host run, the mirror into the client's row, the
adapter download, release, attach, cancel and resume.
"""
# The training fixtures are imported by name, so parameters redefine them.
# ruff: noqa: F811
from __future__ import annotations

import contextlib
import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

import pytest
from test_adapter_training import (  # type: ignore[import-not-found]  # noqa: F401
    _captions,
    _character,
    _mcp_ok,
    faces,
    fakes,
    offline,
)
from test_session_host import TOKEN, _wait  # type: ignore[import-not-found]

from backend.app import db, operations, references
from backend.app.config import settings
from backend.app.models import JobStatus
from backend.app.remote import client as host_client
from backend.app.remote import host
from backend.app.training import hosted, runs, storage, trainer

SENT: list[dict] = []
ANSWERS: list[dict] = []


class _Via:
    """The TestClient as the client's transport, recording every JSON body sent."""

    def __init__(self, test_client):
        self.test_client = test_client

    def stream(self, method, url, headers=None, **kwargs):
        kwargs.pop("timeout", None)
        if "json" in kwargs:
            SENT.append({"method": method, "url": url, "json": kwargs["json"]})
        return self.test_client.stream(method, url, headers={**(headers or {}),
                                                             "X-API-Token": TOKEN}, **kwargs)


class Gate:
    """Holds the fake trainer after its first checkpoint until released or canceled."""

    def __init__(self, made) -> None:
        self.fakes = made
        self.open = threading.Event()
        self.held = threading.Event()
        self.real = made.train

    def train(self, family, run_settings, *, token, cache_path, count, metadata, progress,
              on_checkpoint):
        time.sleep(0.15)
        if not self.open.is_set():
            from test_adapter_training import FLUX2_KEYS, _safetensors

            first = run_settings.checkpoints()[0]
            if not storage.checkpoint_file(token, first).is_file():
                self.fakes.trained_from.append(0)
                _safetensors(storage.checkpoint_file(token, first), FLUX2_KEYS)
                on_checkpoint(first, 0.1)
            self.held.set()
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                progress(first / run_settings.steps, f"step {first}")
                time.sleep(0.02)
            raise AssertionError("the held run was never canceled")
        return self.real(family, run_settings, token=token, cache_path=cache_path, count=count,
                         metadata=metadata, progress=progress, on_checkpoint=on_checkpoint)


@pytest.fixture()
def remote(client, faces, fakes, monkeypatch):
    """This app as a session host that trains, connected as its own remote.
    Uploads other modules left on the host are removed first: these tests
    assert that a released run leaves none."""
    for left in host.files_dir().iterdir():
        left.unlink()
    monkeypatch.setattr(settings, "session_host", True)
    monkeypatch.setattr(settings, "api_token", TOKEN)
    previous = settings.load_overrides()
    settings.save_overrides({"remote_gpu_base_url": "http://localhost",
                             "remote_gpu_shared_secret": TOKEN})
    client.headers["X-API-Token"] = TOKEN

    @contextlib.contextmanager
    def session():
        yield _Via(client)

    real_json = host_client._json

    def answer(data):
        parsed = real_json(data)
        ANSWERS.append(parsed)
        return parsed

    monkeypatch.setattr(host_client, "_session", session)
    monkeypatch.setattr(host_client, "_json", answer)
    monkeypatch.setattr(host_client, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(host, "runnable_kinds", lambda: ["adapter_train"])
    slow_cache = trainer.cache

    def cache(*args, **kwargs):
        time.sleep(0.15)
        return slow_cache(*args, **kwargs)

    monkeypatch.setattr(trainer, "cache", cache)
    gate = Gate(fakes)
    gate.open.set()
    monkeypatch.setattr(trainer, "train", gate.train)
    host_client.remember(host.health())
    SENT.clear()
    ANSWERS.clear()
    yield gate
    host_client.forget()
    client.headers.pop("X-API-Token", None)
    settings.save_overrides(previous)


def _start(c, set_id: int, ids: list[int], **extra) -> dict:
    body = {"settings": {"steps": 100, "checkpoint_every": 50},
            "captions": {str(i): t for i, t in _captions(ids).items()}, **extra}
    response = c.post(f"/api/reference-sets/{set_id}/training", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _params(job_id: int) -> dict:
    return {k: v for k, v in db.get_job(job_id).params.items() if k != "_v"}


def _host_row(client_token: str):
    return hosted.row_for(client_token)


def _numeric_lists(value, found: list, key: str = "") -> list:
    """Lists of more than four numbers, other than a loss curve: what an
    embedding would look like in a payload."""
    if isinstance(value, list):
        if len(value) > 4 and all(isinstance(v, float | int) for v in value) \
                and key != "loss_curve":
            found.append((key, value))
        for v in value:
            _numeric_lists(v, found, key)
    elif isinstance(value, dict):
        for k, v in value.items():
            _numeric_lists(v, found, str(k))
    return found


def _no_vectors(payloads: list) -> None:
    assert payloads
    for payload in payloads:
        assert _numeric_lists(payload, []) == [], payload
        text = json.dumps(payload)
        assert '"embedding"' not in text and '"vector"' not in text


def _wait_until(check, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


# ---- the whole round trip -------------------------------------------------------------------
def test_a_run_trains_on_the_host_and_its_adapter_is_attached_here(remote, client, faces,
                                                                   monkeypatch):
    set_id, ids = _character(faces)
    before = references.get(set_id)["revision"]
    phases: list[str] = []
    admitted: list[dict] = []
    real_advance, real_admit = runs.advance, hosted.admit

    def advance(run_id, to, **fields):
        row = runs.get(run_id)
        if row is not None and not (row.request_id or "").startswith(runs.HOSTED_PREFIX):
            phases.append(to)
        return real_advance(run_id, to, **fields)

    def admit(params):
        out = real_admit(params)
        admitted.append(out)
        return out

    monkeypatch.setattr(runs, "advance", advance)
    monkeypatch.setattr(hosted, "admit", admit)

    started = _start(client, set_id, ids, device="remote")
    assert started["device"] == "remote"
    job_id = started["job"]["id"]
    assert _params(job_id) == {"run_id": started["id"], "device": "remote"}
    done = _wait(client, job_id)
    assert done["status"] == JobStatus.done.value, done

    row = runs.require(started["id"])
    assert row.status == "done" and row.chosen_step == 100 and row.adapter_scale == 1.25
    assert phases == ["preparing", "caching", "training", "evaluating", "attaching", "done"]
    assert row.metrics["state_on"] == "remote" and "restarts" not in row.metrics
    assert row.metrics["scan_parity"] == {"train": {"checked": 10, "not_one_face": []},
                                          "holdout": {"checked": 2, "not_one_face": []}}
    assert [c["step"] for c in row.checkpoints] == [50, 100]
    assert row.evaluation["confirmation"]["passes"] and row.evaluation["chosen_scale"] == 1.25
    assert row.metrics["cache"]["peak_vram_gb"] == 3.0 and row.metrics["train"]

    head = references.get(set_id)
    assert head["revision"] == before + 1
    adapter = head["definition"]["profile"]["adapters"][0]
    assert adapter["resource"] == row.resource_id and adapter["scale"] == 1.25
    trained = list(storage.trained_dir().glob("*.safetensors"))
    assert len(trained) == 1 and trained[0].with_suffix(".json").is_file()
    assert not storage.checkpoint_dir(row.token).exists(), "a done run keeps no working files"

    plan = admitted[0]["training"]
    assert admitted[0]["training_state"] == "new"
    sent = {i["asset_id"]: i for i in plan["items"]}
    kept = {i["asset_id"]: i for i in row.manifest["items"] if i["role"] != "rejected"}
    assert sent.keys() == kept.keys(), "only the train and held-out images travel"
    for asset_id, item in kept.items():
        for field in ("content_hash", "role", "crop", "bucket", "caption"):
            assert (sent[asset_id].get(field) or None) == (item.get(field) or None), \
                (asset_id, field)
    shas = {hashlib.sha256(Path(db.get_asset(i).path).read_bytes()).hexdigest() for i in kept}
    submits = [s["json"] for s in SENT if s["url"] == "/api/host/jobs"]
    assert set(submits[0]["files"].values()) == shas
    assert submits[0]["model"] == row.target_model

    _no_vectors([s["json"] for s in SENT])
    _no_vectors(ANSWERS)
    assert any(a.get("training", {}).get("phase") == "training" for a in ANSWERS)

    host_job = db.job_for_request(host.REQUEST_PREFIX + db.get_job(job_id).remote_client_id)
    assert host_job.status == JobStatus.done.value
    assert _params(host_job.id) == {"training": {"key": row.token}, "released": True}, \
        "release scrubs the plan and its captions from the host job"
    assert _host_row(row.token) is None
    assert not list(host.files_dir().iterdir()), "references are deleted from the host"
    assert not list(settings.training_path.glob("*")), "no run files are left on the host"
    assert not list((settings.loras_dir / storage.CHECKPOINTS).glob("*"))

    view = client.get(f"/api/training-runs/{row.id}").json()
    assert view["device"] == "remote" and view["status"] == "done"
    text = json.dumps(view)
    assert str(settings.output_path) not in text and str(Path.home()) not in text


# ---- cancel and resume ----------------------------------------------------------------------
def _held(client, remote, set_id, ids) -> tuple[dict, str]:
    remote.open.clear()
    started = _start(client, set_id, ids, device="remote")
    assert remote.held.wait(15), "the host never reached training"
    _wait_until(lambda: [c["step"] for c in runs.require(started["id"]).checkpoints] == [50])
    assert runs.require(started["id"]).status == "training", "the phase is mirrored"
    job = db.get_job(started["job"]["id"])
    assert job.status == JobStatus.running.value
    assert "session host" in (job.message or "")
    return started, runs.require(started["id"]).token


def _cancel(client, started: dict) -> None:
    job_id = started["job"]["id"]
    host_job = db.job_for_request(host.REQUEST_PREFIX + db.get_job(job_id).remote_client_id)
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    assert _wait(client, job_id)["status"] == JobStatus.canceled.value
    _wait_until(lambda: db.get_job(host_job.id).status == JobStatus.canceled.value)
    remote_held = runs.require(started["id"])
    assert remote_held.status == "canceled"


def test_cancel_reaches_the_host_and_resume_continues_from_its_state(remote, client, faces,
                                                                     fakes):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    _cancel(client, started)
    kept = _host_row(token)
    assert kept is not None and kept.status == "canceled", "the host keeps what resume needs"
    assert storage.checkpoint_file(kept.token, 50).is_file()

    remote.open.set()
    resumed = client.post(f"/api/training-runs/{started['id']}/resume")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["device"] == "remote", "resume runs where the last job ran"
    assert _wait(client, resumed.json()["job"]["id"])["status"] == JobStatus.done.value
    assert fakes.trained_from == [0, 50], "the host resumed from its own checkpoint"
    row = runs.require(started["id"])
    assert row.status == "done" and row.resource_id and "restarts" not in row.metrics
    assert _host_row(token) is None


def test_a_client_restart_cancels_the_host_job_and_its_state_waits_for_resume(
        remote, client, faces, fakes):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    client_id = db.get_job(started["job"]["id"]).remote_client_id
    host_job = db.job_for_request(host.REQUEST_PREFIX + client_id)
    assert host_client.abandon(client_id), "what startup does for a job it stopped tracking"
    _wait_until(lambda: db.get_job(host_job.id).status == JobStatus.canceled.value)
    _wait(client, started["job"]["id"])
    kept = _host_row(token)
    assert kept is not None and storage.checkpoint_file(kept.token, 50).is_file()

    remote.open.set()
    resumed = client.post(f"/api/training-runs/{started['id']}/resume")
    assert _wait(client, resumed.json()["job"]["id"])["status"] == JobStatus.done.value
    assert fakes.trained_from == [0, 50]


def test_a_host_without_the_runs_state_starts_again_and_the_run_says_so(remote, client, faces,
                                                                        fakes):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    _cancel(client, started)
    assert hosted.release(token) == {"released": True, "found": True}, "the host is gone"

    remote.open.set()
    resumed = client.post(f"/api/training-runs/{started['id']}/resume",
                          json={"device": "remote"})
    assert _wait(client, resumed.json()["job"]["id"])["status"] == JobStatus.done.value
    assert fakes.trained_from == [0, 0]
    row = runs.require(started["id"])
    assert row.status == "done" and [c["step"] for c in row.checkpoints] == [50, 100]
    assert len(row.metrics["restarts"]) == 1
    assert "the session host had no state" in row.metrics["restarts"][0]["reason"]
    assert all(i.get("caption") for i in row.manifest["items"] if i["role"] == "train")


def test_a_remote_run_resumed_here_starts_again_here(remote, client, faces, fakes):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    _cancel(client, started)

    remote.open.set()
    resumed = client.post(f"/api/training-runs/{started['id']}/resume",
                          json={"device": "local"})
    assert resumed.json()["device"] == "local"
    assert _wait(client, resumed.json()["job"]["id"])["status"] == JobStatus.done.value
    assert fakes.trained_from == [0, 0]
    row = runs.require(started["id"])
    assert row.status == "done" and row.metrics["state_on"] == "local"
    assert "was on a session host" in row.metrics["restarts"][0]["reason"]
    _wait_until(lambda: _host_row(token) is None)


def test_a_run_whose_evaluation_and_adapter_are_here_attaches_without_the_host(
        remote, client, faces, fakes, monkeypatch):
    from backend.app.training import adapters

    set_id, ids = _character(faces)
    real = adapters.attach
    failures = [adapters.NotAttached("the profile already has 8 adapters")]

    def attach(run_id):
        if failures:
            raise failures.pop()
        return real(run_id)

    monkeypatch.setattr(adapters, "attach", attach)
    started = _start(client, set_id, ids, device="remote")
    assert _wait(client, started["job"]["id"])["status"] == JobStatus.error.value
    row = runs.require(started["id"])
    assert row.status == "failed" and _host_row(row.token) is None
    assert storage.checkpoint_file(row.token, 100).is_file(), "the adapter came back first"
    resumed = client.post(f"/api/training-runs/{started['id']}/resume",
                          json={"device": "local"})
    assert _wait(client, resumed.json()["job"]["id"])["status"] == JobStatus.done.value
    assert runs.require(started["id"]).resource_id


# ---- the host's side ------------------------------------------------------------------------
def test_a_polled_run_outlives_the_host_lease(remote, client, faces,
                                                                      monkeypatch):
    monkeypatch.setattr(host, "LEASE_SECONDS", 0.3)
    stop = threading.Event()

    def sweeping():
        while not stop.wait(0.05):
            host.sweep(force=True)

    sweeper = threading.Thread(target=sweeping, daemon=True)
    sweeper.start()
    try:
        slow = trainer.train

        def train(*args, **kwargs):
            progress = kwargs["progress"]
            for _ in range(60):
                progress(0.1, "step")
                time.sleep(0.02)
            return slow(*args, **kwargs)

        monkeypatch.setattr(trainer, "train", train)
        set_id, ids = _character(faces)
        started = _start(client, set_id, ids, device="remote")
        assert _wait(client, started["job"]["id"])["status"] == JobStatus.done.value, \
            "a client polling every second keeps a long run alive"
    finally:
        stop.set()
        sweeper.join()


def test_unreleased_host_state_is_deleted_after_the_ttl(remote, client, faces):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    _cancel(client, started)
    kept = _host_row(token)
    host_token = kept.token
    host.sweep(force=True)
    assert _host_row(token) is not None, "a fresh canceled run is kept for resume"
    host.sweep(now=time.time() + host.TTL_SECONDS + 60, force=True)
    assert _host_row(token) is None
    assert not storage.run_dir(host_token).exists()
    assert not storage.checkpoint_dir(host_token).exists()
    assert not list(host.files_dir().iterdir())


def test_deleting_a_remote_run_releases_it_on_the_host(remote, client, faces):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    _cancel(client, started)
    assert _host_row(token) is not None
    assert client.delete(f"/api/training-runs/{started['id']}").status_code == 200
    _wait_until(lambda: _host_row(token) is None)


def test_a_new_job_for_a_run_takes_over_its_live_host_job(remote, client, faces):
    set_id, ids = _character(faces)
    started, token = _held(client, remote, set_id, ids)
    live = hosted.live_job({"training": {"key": token}})
    assert live is not None
    sent = next(s["json"] for s in SENT if s["url"] == "/api/host/jobs")
    again = client.post("/api/host/jobs", json={**sent, "request_id": uuid.uuid4().hex})
    assert again.json() == {"job_id": live, "duplicate": True}
    _cancel(client, started)
    assert hosted.live_job({"training": {"key": token}}) is None


def test_the_host_refuses_a_plan_it_would_not_train(remote, client, faces):
    set_id, ids = _character(faces)
    started, _token = _held(client, remote, set_id, ids)
    _cancel(client, started)
    sent = next(s["json"] for s in SENT if s["url"] == "/api/host/jobs")

    def submit(change):
        body = json.loads(json.dumps(sent))
        change(body)
        return client.post("/api/host/jobs", json={**body, "request_id": uuid.uuid4().hex})

    base = submit(lambda b: b["params"]["training"].update(base_revision="0" * 40))
    assert base.status_code == 409 and base.json()["code"] == "model_mismatch"
    target = submit(lambda b: b.update(model="someone/else"))
    assert target.status_code == 409 and target.json()["code"] == "model_mismatch"
    vector = submit(lambda b: b["params"]["training"]["items"][0].update(embedding=[0.1] * 32))
    assert vector.status_code == 400
    assert vector.json()["field"].startswith("params.training.items.0")
    moved = submit(lambda b: b["params"]["training"]["items"][0].update(crop=[0, 0, 1, 1]))
    assert moved.status_code == 409 and moved.json()["code"] == "plan_mismatch"
    short = submit(lambda b: b["params"].update(
        reference_paths=b["params"]["reference_paths"][1:]))
    assert short.status_code == 400 and short.json()["code"] == "missing_input"


# ---- devices ----------------------------------------------------------------------------------
def test_device_absent_runs_here_and_remote_without_a_host_is_a_503(
        client, faces, offline, no_queue, remote_gpu_offline):
    set_id, ids = _character(faces)
    here = _start(client, set_id, ids)
    assert here["device"] == "local"
    assert _params(here["job"]["id"]) == {"run_id": here["id"]}
    assert operations.device("adapter_train", {"run_id": here["id"]}) == "local"
    other, other_ids = _character(faces)
    refused = client.post(f"/api/reference-sets/{other}/training",
                          json={"settings": {"steps": 100}, "device": "remote",
                                "captions": {str(i): t for i, t in _captions(other_ids).items()}})
    assert refused.status_code == 503, refused.text
    assert refused.json()["code"] == "remote_offline" and refused.json()["field"] == "device"
    planned = client.post(f"/api/reference-sets/{other}/training/plan",
                          json={"device": "remote"}).json()
    assert planned["device"] == "remote" and not planned["ready"]
    assert any("No remote session" in p for p in planned["problems"])


def test_the_mcp_tool_sends_a_run_to_the_device_it_names(client, faces, offline, no_queue,
                                                         monkeypatch):
    monkeypatch.setattr(host_client, "last_host",
                        lambda: {"role": "session_host", "kinds": ["adapter_train"],
                                 "device": {"vram_total_gb": 80.0}})
    set_id, ids = _character(faces)
    planned = _mcp_ok({"action": "plan", "character": set_id,
                       "body": {"settings": {"resolution": 1024, "rank": 64},
                                "device": "remote"}})
    assert planned["device"] == "remote" and planned["fits"]
    started = _mcp_ok({"action": "start", "character": set_id,
                       "body": {"settings": {"steps": 100, "checkpoint_every": 50},
                                "captions": {str(i): t for i, t in _captions(ids).items()},
                                "device": "remote"}})
    assert started["device"] == "remote"
    assert db.get_job(started["job_id"]).params["device"] == "remote"
    _mcp_ok({"action": "cancel", "run_id": started["id"]})
    resumed = _mcp_ok({"action": "resume", "run_id": started["id"],
                       "body": {"device": "local"}})
    assert resumed["device"] == "local"
    assert "device" not in db.get_job(resumed["job_id"]).params
