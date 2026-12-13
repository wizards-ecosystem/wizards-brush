"""Any local kind on a connected session host: client -> host -> queue -> client.

The suite has one database per process, so the "host" here is this same app
with SESSION_HOST on, reached through the module's TestClient. A host job is
still an ordinary job on the local lane and the client's job runs on the
remote lane, so both sides run their real code: uploads, path rewriting, the
host's queue and persist_image, polling, download and adoption. Sharing a
process leaves unproven: two databases with colliding ids, real network
failures between the machines, and LORA_DIR placement on a different disk.
"""
from __future__ import annotations

import contextlib
import hashlib
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from backend.app import db
from backend.app import operations as op_registry
from backend.app.config import settings
from backend.app.generators import registry
from backend.app.models import JobStatus
from backend.app.remote import client as host_client
from backend.app.remote import files, host
from backend.app.routers.common import persist_image

TOKEN = "host-token-0123456789"
SEEN: list[dict] = []
RELEASE = threading.Event()


class _Via:
    """The module's TestClient as the client's transport, token attached."""

    def __init__(self, test_client):
        self.test_client = test_client

    def stream(self, method, url, headers=None, **kwargs):
        kwargs.pop("timeout", None)
        return self.test_client.stream(method, url, headers={**(headers or {}),
                                                             "X-API-Token": TOKEN}, **kwargs)


def _upscale_stub(job_id, p, cb):
    src = Path(p["src_path"])
    SEEN.append({**p, "_exists": src.is_file()})
    ids = []
    for index in range(2):
        cb(0.2 + 0.4 * index, f"item {index + 1}/2", preview=b"\xff\xd8\xffjpeg")
        with Image.open(src) as opened:
            img = opened.convert("RGB").resize((opened.width * 2, opened.height * 2))
        ids.append(persist_image(img, job_id=job_id, generator="upscale",
                                 meta={"operations": ["upscale"], "scale": p.get("scale")},
                                 tag="upscaled", params=p))
    return {"asset_ids": ids}


def _waiting_stub(job_id, p, cb):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        cb(0.5, "working")
        RELEASE.wait(0.05)
    raise RuntimeError("never canceled")


@pytest.fixture()
def hosted(client, monkeypatch):
    """This app as a session host, connected as this app's remote."""
    monkeypatch.setattr(settings, "session_host", True)
    monkeypatch.setattr(settings, "api_token", TOKEN)
    previous = settings.load_overrides()
    settings.save_overrides({"remote_gpu_base_url": "http://localhost",
                             "remote_gpu_shared_secret": TOKEN})
    client.headers["X-API-Token"] = TOKEN

    @contextlib.contextmanager
    def session():
        yield _Via(client)

    monkeypatch.setattr(host_client, "_session", session)
    monkeypatch.setattr(host_client, "POLL_SECONDS", 0.05)
    stubs = {"upscale": _upscale_stub, "face_restore": _waiting_stub}
    real = op_registry.handler
    monkeypatch.setattr(op_registry, "handler", lambda kind: stubs.get(kind) or real(kind))
    monkeypatch.setattr(host, "runnable_kinds",
                        lambda: ["upscale", "face_restore", "img2img"])
    host_client.remember(host.health())
    SEEN.clear()
    RELEASE.clear()
    yield client
    host_client.forget()
    client.headers.pop("X-API-Token", None)
    settings.save_overrides(previous)


def _image(name: str, color=(120, 130, 140)):
    settings.ensure_dirs()
    path = settings.images_dir / name
    Image.new("RGB", (32, 24), color).save(path)
    return db.add_asset("image", path, width=32, height=24, generator="local_image:txt2img",
                        meta={"prompt": "src", "seed": 7})


def _wait(c, job_id: int, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = c.get(f"/api/jobs/{job_id}/wait", params={"timeout": 2}).json()
        if body["settled"]:
            return body["job"]
    raise AssertionError(f"job {job_id} did not settle")


def _host_job_for(local_job_id: int):
    client_id = db.get_job(local_job_id).remote_client_id
    return db.job_for_request(host.REQUEST_PREFIX + client_id)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- the rules ---------------------------------------------------------------------------
def test_device_absent_replays_every_kind_on_its_executor_backend():
    for row in op_registry.EXECUTORS:
        assert op_registry.device(row.kind, {}) == row.backend
        assert op_registry.on_host(row.kind, {}) == (row.backend == "remote")
        assert op_registry.device(row.kind, {"device": "local"}) == "local"
        assert not op_registry.on_host(row.kind, {"device": "local"})
    assert op_registry.device("img2img", {"device": "remote"}) == "remote"
    assert op_registry.device("image_colab", {"device": "local"}) == "local"
    assert op_registry.device("adapter_train", {"run_id": 1}) == "local"
    assert op_registry.device("adapter_train", {"run_id": 1, "device": "remote"}) == "remote"
    assert op_registry.host_handler("upscale") is None
    assert op_registry.host_handler("adapter_train") is not None


def test_one_rule_names_the_params_that_carry_files():
    params = {"image_path": "/a/b.png", "image_paths": ["/a/c.png", "/a/d.png"],
              "mask_path": None, "last_image_path": "", "src_path": "/v/clip.mp4",
              "prompt": "/imagine a cat", "src_meta": {"loras": [{"path": "x.safetensors"}]}}
    assert files.file_values(params) == {"image_path": ["/a/b.png"],
                                         "image_paths": ["/a/c.png", "/a/d.png"],
                                         "src_path": ["/v/clip.mp4"]}
    assert files.stray_path({"prompt": "/imagine a cat"}) is None
    assert files.stray_path({"src_meta": {"x": ["ok", "/etc/hosts/x"]}}) == "src_meta.x[1]"
    assert files.stray_path({"p": "C:\\Users\\me\\a.png"}) == "p"
    assert [files.lora_name(e[i]) for _w, e, i in files.lora_entries(params)] == [
        "x.safetensors"]
    for bad in ("../x.safetensors", "/abs.safetensors", ".training/x.safetensors",
                "a/../../x.safetensors", "x.bin", "a\\b.safetensors"):
        assert not files.safe_lora_name(bad), bad
    assert files.safe_lora_name("trained/char.safetensors")


def test_host_mode_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.setattr(settings, "session_host", True)
    monkeypatch.setattr(settings, "api_token", "")
    assert "API_TOKEN" in (host.startup_problem() or "")
    monkeypatch.setattr(settings, "api_token", TOKEN)
    assert host.startup_problem() is None


def test_host_routes_answer_only_in_host_mode(client):
    assert client.get("/api/host/health").status_code == 404


# ---- the round trip ----------------------------------------------------------------------
def test_a_tool_runs_on_the_host_and_its_outputs_are_adopted(hosted):
    source = _image("host-src.png")
    response = hosted.post("/api/jobs", json={"kind": "upscale",
                                              "params": {"scale": 2, "device": "remote"},
                                              "inputs": {"images": [source.id]}})
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    assert db.get_job(job_id).params["device"] == "remote"
    done = _wait(hosted, job_id)
    assert done["status"] == JobStatus.done.value, done

    seen = SEEN[0]
    root = host.files_dir()
    assert Path(seen["src_path"]).parent == root and seen["src_path"].endswith(".png")
    assert seen["_exists"] and seen["device"] == "local"
    assert seen["source_asset_id"] == source.id

    local = [db.get_asset(i) for i in db.get_job(job_id).result["asset_ids"]]
    assert len(local) == 2
    for asset in local:
        assert asset.job_id == job_id and asset.generator == "upscale"
        assert asset.meta["ran_on"]["device"] == "remote"
        assert asset.meta["scale"] == 2 and asset.meta["operations"] == ["upscale"]
        assert asset.width == 64 and Path(asset.path).is_file()

    remote_job = _host_job_for(job_id)
    assert remote_job is not None and remote_job.status == JobStatus.done.value
    assert db.asset_ids_for_job(remote_job.id) == [], "ack deletes the host's copies"
    assert not list(root.glob(f"{_sha(Path(source.path).read_bytes())}*")), \
        "ack deletes uploads no unfinished job reads"


def test_remote_device_without_a_session_host_is_a_503(client, remote_gpu_offline):
    host_client.forget()
    source = _image("no-host.png")
    response = client.post("/api/jobs", json={"kind": "upscale",
                                              "params": {"device": "remote"},
                                              "inputs": {"images": [source.id]}})
    assert response.status_code == 503, response.text
    assert response.json()["code"] == "remote_offline"
    assert response.json()["field"] == "params.device"
    bad = client.post("/api/jobs", json={"kind": "upscale", "params": {"device": "moon"},
                                         "inputs": {"images": [source.id]}})
    assert bad.status_code == 400 and bad.json()["field"] == "params.device"


def test_device_control_is_offered_only_while_the_host_runs_the_kind(client):
    host_client.forget()
    assert registry.device_controls("img2img") == []
    host_client.remember({"role": "session_host", "kinds": ["img2img"]})
    try:
        assert registry.device_controls("img2img") == [registry.DEVICE_CONTROL]
        assert registry.device_controls("upscale") == []
        assert registry.device_controls("adapter_train") == []
        assert registry.device_controls("image_colab") == [
            {**registry.DEVICE_CONTROL, "options": ["local"]}]
        host_client.remember({"role": "session_host", "kinds": ["image_colab"]})
        assert registry.device_controls("image_colab") == [
            {**registry.DEVICE_CONTROL, "default": "remote"}]
        kinds = {k["kind"]: k for k in client.get("/api/jobs/kinds").json()}
        assert "device" not in kinds["upscale"]["params"].get("properties", {})
    finally:
        host_client.forget()


def test_cancel_reaches_the_host_job(hosted):
    source = _image("cancel-src.png")
    job_id = hosted.post("/api/jobs", json={"kind": "face_restore",
                                            "params": {"device": "remote"},
                                            "inputs": {"images": [source.id]}}).json()["job_id"]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        remote_job = _host_job_for(job_id) if db.get_job(job_id).remote_client_id else None
        if remote_job is not None and remote_job.status == JobStatus.running.value:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the host job never started")
    assert hosted.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    assert _wait(hosted, job_id)["status"] == JobStatus.canceled.value
    deadline = time.monotonic() + 10
    while db.get_job(remote_job.id).status != JobStatus.canceled.value:
        assert time.monotonic() < deadline, "the host job kept running"
        time.sleep(0.05)


# ---- the host's boundary -----------------------------------------------------------------
def _put(c, data: bytes):
    return c.put(f"/api/host/files/{_sha(data)}", content=data)


def test_uploads_are_checked_against_their_hash(hosted):
    data = b"some bytes"
    assert hosted.head(f"/api/host/files/{_sha(data)}").status_code == 404
    wrong = hosted.put(f"/api/host/files/{_sha(b'other')}", content=data)
    assert wrong.status_code == 400 and wrong.json()["code"] == "hash_mismatch"
    assert _put(hosted, data).status_code == 200
    assert hosted.head(f"/api/host/files/{_sha(data)}").status_code == 200
    assert hosted.put("/api/host/files/..%2Fgen.db", content=data).status_code in (400, 404, 405)


def _submit(c, **body):
    payload = {"kind": "upscale", "params": {}, "request_id": "r" * 20, **body}
    return c.post("/api/host/jobs", json=payload)


def test_the_host_reads_only_files_it_was_sent(hosted):
    png = Path(_image("boundary.png").path).read_bytes()
    sha = _sha(png)
    assert _put(hosted, png).status_code == 200

    unmapped = _submit(hosted, params={"src_path": "/client/a.png"})
    assert unmapped.status_code == 400 and unmapped.json()["field"] == "params.src_path"

    stray = _submit(hosted, params={"src_path": "/client/a.png",
                                    "src_meta": {"note": "/etc/hosts/x"}},
                    files={"/client/a.png": sha})
    assert stray.status_code == 400 and stray.json()["field"] == "params.src_meta.note"

    missing = _submit(hosted, params={"src_path": "/client/b.png"},
                      files={"/client/b.png": "0" * 64})
    assert missing.status_code == 409 and missing.json()["code"] == "missing_upload"

    traversal = _submit(hosted, params={"src_path": "/client/a.png",
                                        "loras": [{"path": "../../escape.safetensors"}]},
                        files={"/client/a.png": sha},
                        loras={"../../escape.safetensors": sha})
    assert traversal.status_code == 400 and traversal.json()["field"] == "params.loras[0]"

    training = _submit(hosted, kind="adapter_train", params={"run_id": 1})
    assert training.status_code == 409 and training.json()["code"] == "unavailable", \
        "a host that cannot train now says so"


def test_adapters_land_at_their_name_and_never_replace_another(hosted):
    png = Path(_image("lora-src.png").path).read_bytes()
    adapter = b"adapter weights"
    for data in (png, adapter):
        assert _put(hosted, data).status_code == 200
    name = "from-client/style.safetensors"
    placed = settings.loras_dir / name
    placed.unlink(missing_ok=True)
    common = {"files": {"/client/a.png": _sha(png)}, "loras": {name: _sha(adapter)}}
    first = _submit(hosted, params={"src_path": "/client/a.png", "loras": [{"path": name}]},
                    request_id="lora-request-00000001", **common)
    assert first.status_code == 200, first.text
    assert placed.read_bytes() == adapter

    placed.write_bytes(b"the host's own adapter")
    clash = _submit(hosted, params={"src_path": "/client/a.png", "loras": [{"path": name}]},
                    request_id="lora-request-00000002", **common)
    assert clash.status_code == 409 and clash.json()["field"] == "params.loras[0]"
    assert placed.read_bytes() == b"the host's own adapter"
    placed.unlink()


def test_a_different_model_is_refused_and_a_retry_returns_the_same_job(hosted):
    png = Path(_image("model-src.png").path).read_bytes()
    assert _put(hosted, png).status_code == 200
    mismatch = _submit(hosted, kind="img2img",
                       params={"image_path": "/client/a.png", "prompt": "p"},
                       files={"/client/a.png": _sha(png)}, model="someone/else")
    assert mismatch.status_code == 409 and mismatch.json()["code"] == "model_mismatch"

    body = {"params": {"src_path": "/client/a.png", "scale": 2},
            "files": {"/client/a.png": _sha(png)}, "request_id": "retry-request-0000001"}
    first, again = _submit(hosted, **body), _submit(hosted, **body)
    assert first.status_code == 200 and again.status_code == 200
    assert again.json() == {"job_id": first.json()["job_id"], "duplicate": True}
    job = first.json()["job_id"]
    _wait(hosted, job)
    view = hosted.get(f"/api/host/jobs/{job}").json()
    assert len(view["outputs"]) == 2 and all(len(o["sha256"]) == 64 for o in view["outputs"])
    data = hosted.get(f"/api/host/assets/{view['outputs'][0]['asset_id']}/file").content
    assert _sha(data) == view["outputs"][0]["sha256"]
    assert hosted.post(f"/api/host/jobs/{job}/ack").status_code == 200
    assert hosted.get(f"/api/host/jobs/{job}").json()["outputs"] == []


def test_only_jobs_made_for_clients_are_visible(hosted):
    other = db.create_job_once("upscale", {"scale": 2})[0]
    assert hosted.get(f"/api/host/jobs/{other.id}").status_code == 404
    assert hosted.post(f"/api/host/jobs/{other.id}/ack").status_code == 404
    db.set_job_status(other.id, JobStatus.canceled, message="test")


# ---- the probe ---------------------------------------------------------------------------
def test_the_configured_url_is_probed_for_a_session_host(remote_gpu_env, monkeypatch):
    import asyncio

    import httpx

    from backend.app import remote_gpu_client

    answer = {"role": "session_host", "kinds": ["img2img"], "version": "x"}

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/host/health":
            assert request.headers["X-API-Token"] == remote_gpu_env["secret"]
            return httpx.Response(200, json=answer)
        return httpx.Response(404)

    real = httpx.AsyncClient
    monkeypatch.setattr(remote_gpu_client.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(respond), **kw))
    try:
        state = asyncio.run(remote_gpu_client.remote_gpu_health())
        assert state["connected"] is True and state["kinds"] == ["img2img"]
        assert host_client.can_run("img2img") and not host_client.can_run("upscale")
    finally:
        host_client.forget()


def test_what_is_sent_leaves_out_routing_local_judging_and_missing_adapters(tmp_path):
    present = settings.loras_dir / "sent-style.safetensors"
    present.parent.mkdir(parents=True, exist_ok=True)
    present.write_bytes(b"weights")
    source = tmp_path / "in.png"
    source.write_bytes(b"png")
    try:
        sent, inputs, adapters, model = host_client.outgoing("img2img", {
            "device": "remote", "identity_ref": {"reference_set": 3, "revision": 1},
            "face_identity_min": 0.4, "image_path": str(source),
            "loras": [{"path": "sent-style.safetensors"}, {"path": "gone.safetensors"}],
        })
    finally:
        present.unlink()
    assert not {"device", "identity_ref", "face_identity_min"} & set(sent)
    assert sent["loras"] == [{"path": "sent-style.safetensors"}]
    assert inputs == {str(source): source}
    assert adapters == {"sent-style.safetensors": present}
    assert isinstance(model, str) and model


def test_the_remote_lane_groups_by_what_the_host_holds():
    from backend.app import queue

    host_client.remember({"role": "session_host", "resident_models": ["org/model"]})
    try:
        assert "org/model" in queue._resident_for_lane("remote")
    finally:
        host_client.forget()


# ---- across real machines ----------------------------------------------------------------
def test_concurrent_placement_of_one_adapter_is_atomic_and_hashes_nothing(monkeypatch,
                                                                            tmp_path):
    """Measured on a Colab T4 host: a 133 MB adapter took a minute to copy into
    LORA_DIR, and four submits in that minute were refused as a different file
    because they hashed the half-written copy."""
    import os
    import shutil

    data = os.urandom(1 << 16)
    source = tmp_path / "blob"
    source.write_bytes(data)
    target = tmp_path / "loras" / "trained" / "char.safetensors"
    copying = threading.Event()
    hashed: list[Path] = []
    seen_partial: list[bool] = []

    def slow_copy(src, dst):
        copying.set()
        Path(dst).write_bytes(Path(src).read_bytes()[:100])
        time.sleep(0.2)
        Path(dst).write_bytes(Path(src).read_bytes())

    def no_link(src, dst):
        raise OSError("another filesystem")

    def counting_hash(path):
        hashed.append(path)
        return _sha(Path(path).read_bytes())

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(shutil, "copyfile", slow_copy)
    monkeypatch.setattr(host, "_file_sha256", counting_hash)
    errors: list[BaseException] = []

    def place():
        try:
            host._place("trained/char.safetensors", "params.loras[0]", source, target,
                        _sha(data))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    first = threading.Thread(target=place)
    first.start()
    copying.wait(5)
    seen_partial.append(target.exists())
    others = [threading.Thread(target=place) for _ in range(4)]
    for thread in others:
        thread.start()
    for thread in (first, *others):
        thread.join(10)
    assert errors == [] and seen_partial == [False], "a reader never sees a partial file"
    assert target.read_bytes() == data
    assert hashed == [], "a file this host placed is known by its upload's hash"
    assert not list(target.parent.glob(".*.part"))


def test_a_lost_submit_response_is_retried_under_the_same_request_id(monkeypatch):
    bodies: list[dict] = []

    def call(http, method, path, *, limit, timeout=0, **kwargs):
        if method == "HEAD":
            return 200, b""
        bodies.append(kwargs["json"])
        if len(bodies) == 1:
            raise RuntimeError("Session host unreachable: timed out")
        return 200, b'{"job_id": 7}'

    monkeypatch.setattr(host_client, "_call", call)
    monkeypatch.setattr(host_client.time, "sleep", lambda s: None)
    job = host_client._submit(object(), "upscale", {}, {}, {}, None, "c" * 20)
    assert job == 7 and len(bodies) == 2
    assert bodies[0]["request_id"] == bodies[1]["request_id"] == "c" * 20


def test_a_submit_that_never_lands_cancels_the_host_job_it_may_have_made(monkeypatch):
    abandoned: list[str] = []
    monkeypatch.setattr(host_client, "last_host", lambda: {"kinds": ["upscale"]})
    monkeypatch.setattr(host_client, "outgoing", lambda kind, params: ({}, {}, {}, None))
    monkeypatch.setattr(host_client, "_client_id", lambda job_id: "d" * 20)

    @contextlib.contextmanager
    def session():
        yield object()

    def lost(*args, **kwargs):
        raise RuntimeError("Session host unreachable: timed out")

    monkeypatch.setattr(host_client, "_session", session)
    monkeypatch.setattr(host_client, "_submit", lost)
    monkeypatch.setattr(host_client, "abandon", abandoned.append)
    with pytest.raises(RuntimeError, match="timed out"):
        host_client.run(1, "upscale", {}, lambda *a, **k: None)
    assert abandoned == ["d" * 20]


def test_a_host_job_no_client_asks_about_is_canceled(monkeypatch):
    from types import SimpleNamespace

    from backend.app import queue

    canceled: list[int] = []
    monkeypatch.setattr(queue, "cancel", canceled.append)
    monkeypatch.setattr(host, "_SEEN", {})
    jobs = [SimpleNamespace(id=1, status="running"), SimpleNamespace(id=2, status="queued"),
            SimpleNamespace(id=3, status="done")]
    host._expire_leases(jobs, 1000.0)
    assert canceled == [], "a job first seen now starts its lease"
    host._SEEN[2] = 1000.0 + host.LEASE_SECONDS
    host._expire_leases(jobs, 1001.0 + host.LEASE_SECONDS)
    assert canceled == [1]
    assert 3 not in host._SEEN


def test_host_health_reports_its_memory_and_relays_the_load_stage(hosted):
    from backend.app import queue

    health = host.health()
    for key in ("host_ram_total_gb", "host_ram_available_gb", "disk_free_gb", "device",
                "lora_variants"):
        assert key in health
    asset = _image("stage.png")
    png = Path(asset.path).read_bytes()
    assert _put(hosted, png).status_code == 200
    made = _submit(hosted, kind="face_restore", params={"src_path": "/client/s.png"},
                   files={"/client/s.png": _sha(png)}, request_id="stage-request-0000001")
    job_id = made.json()["job_id"]
    queue._LOAD_STAGES[job_id] = ("waiting", "for system memory (0.2 of 3.0 GB free)")
    try:
        view = hosted.get(f"/api/host/jobs/{job_id}").json()
        assert view["load"] == {"stage": "waiting",
                                "detail": "for system memory (0.2 of 3.0 GB free)"}
    finally:
        queue._LOAD_STAGES.pop(job_id, None)
        hosted.post(f"/api/host/jobs/{job_id}/ack")
        RELEASE.set()
