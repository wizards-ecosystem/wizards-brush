"""Provisioning contract: the only feature here that can spend money.

The tests are weighted accordingly. Most of them are about *not* spending: that
the default cannot, that a misconfiguration falls back to the one that cannot,
that a second start is refused rather than doubling the bill, and that a
credential never reaches a log line or a pod's environment.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

from backend.app import provisioners
from backend.app.config import settings
from backend.app.provisioners import ProvisionerError, Session, SessionStore
from backend.app.provisioners import runpod as runpod_mod


@pytest.fixture(autouse=True)
def _clean_session():
    SessionStore().clear()
    yield
    SessionStore().clear()


@pytest.fixture()
def runpod_env(monkeypatch):
    monkeypatch.setattr(settings, "remote_gpu_provisioner", "runpod")
    monkeypatch.setattr(settings, "runpod_api_key", "rpa_SECRETKEYVALUE")
    monkeypatch.setattr(settings, "runpod_image", "example.invalid/wb-worker:abc123")
    monkeypatch.setattr(settings, "remote_gpu_shared_secret", "a-real-shared-secret")
    monkeypatch.setattr(settings, "hf_token", "hf_TOKENVALUE")


# Captured before any patching. `runpod_mod.httpx` is the global httpx module,
# so monkeypatching `.Client` on it patches httpx everywhere — including inside
# this factory, which then calls itself forever.
_REAL_CLIENT = httpx.Client


def _transport(handler):
    """Install a mock HTTP transport, keeping the provisioner's real request code."""
    def factory(*_args, **_kwargs):
        return _REAL_CLIENT(transport=httpx.MockTransport(handler))
    return factory


# ---- the default cannot spend ---------------------------------------------
def test_default_provisioner_is_manual_and_cannot_provision():
    assert settings.remote_gpu_provisioner == "manual"
    provisioner = provisioners.get_provisioner()
    assert provisioner.id == "manual"
    with pytest.raises(ProvisionerError) as excinfo:
        provisioner.start()
    # The refusal has to tell you what to do, or it is just a wall.
    assert "REMOTE_GPU_PROVISIONER=runpod" in str(excinfo.value)


def test_unknown_provisioner_falls_back_rather_than_failing(monkeypatch):
    """A local-first app must start with a broken optional setting."""
    monkeypatch.setattr(settings, "remote_gpu_provisioner", "not-a-provider")
    assert provisioners.get_provisioner().id == "manual"


def test_manual_owns_nothing():
    manual = provisioners.get_provisioner()
    assert manual.status() is None and manual.adopt() is None
    manual.stop()       # must be safe with nothing running


# ---- session bookkeeping ---------------------------------------------------
def test_session_round_trips_through_runtime_settings():
    store = SessionStore()
    store.save(Session(id="pod1", provisioner="runpod", base_url="https://x", gpu="A100"))
    loaded = store.load()
    assert loaded is not None and loaded.id == "pod1" and loaded.gpu == "A100"
    store.clear()
    assert store.load() is None


def test_corrupt_session_record_does_not_block_startup():
    data = settings.load_overrides()
    data["remote_gpu_session"] = {"id": "pod1", "started_at": "not-a-number"}
    settings.save_overrides(data)
    assert SessionStore().load() is None


def test_cost_estimate_is_absent_rather_than_guessed():
    started = time.time() - 1800                    # half an hour
    assert Session(id="p", provisioner="runpod", started_at=started).cost_estimate_usd() is None
    priced = Session(id="p", provisioner="runpod", started_at=started, hourly_usd=1.39)
    assert priced.cost_estimate_usd() == pytest.approx(0.695, abs=0.01)


# ---- runpod: what actually goes over the wire ------------------------------
def test_start_sends_the_host_image_and_never_the_api_key(runpod_env, monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": "pod-abc", "cost": 1.39,
                                         "gpu": {"id": "NVIDIA A100-SXM4-80GB"}})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    session = provisioners.get_provisioner().start()

    assert seen["url"] == "https://api.runpod.io/v2/pods"
    assert seen["auth"] == "Bearer rpa_SECRETKEYVALUE"
    body = seen["body"]
    assert body["image"] == "example.invalid/wb-worker:abc123"
    # The CUDA floor travels with the request: the image's torch is a cu128
    # build, and a pod placed on an older host bills while every job fails.
    assert body["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 1, "minCudaVersion": "12.8"}
    assert body["ports"] == ["8000/http"]
    # The session host authenticates callers with the shared secret as its
    # API_TOKEN. It has no use for the provisioning key, and a rented container
    # is the last place to put a credential that can create more of them.
    assert body["env"]["API_TOKEN"] == "a-real-shared-secret"
    assert "rpa_SECRETKEYVALUE" not in json.dumps(body)
    # This install's model slots ride along under their settings' names. The
    # published image bakes only the shipped defaults, and a host refuses a job
    # whose model it resolves differently.
    assert body["env"]["A100_IMAGE_MODEL"] == settings.a100_image_model
    assert body["env"]["QWEN_EDIT_MODEL"] == settings.qwen_edit_model
    assert body["env"]["A100_IMAGE_MODEL_ALT"] == settings.a100_image_model_alt
    assert body["env"]["PREVIEW_EVERY"] == str(settings.preview_every)
    assert body["env"]["LOCAL_IMAGE_MODEL"] == settings.local_image_model
    assert all(isinstance(v, str) for v in body["env"].values())
    assert session.id == "pod-abc" and session.hourly_usd == 1.39
    assert session.base_url == "https://pod-abc-8000.proxy.runpod.net"
    # Recorded before returning, so a crash here still leaves it stoppable.
    assert SessionStore().load().id == "pod-abc"


@pytest.mark.parametrize("floor,expected", [
    ("", None),                 # an image built for another CUDA line: no constraint
    (" 13.0 ", "13.0"),
])
def test_cuda_floor_is_optional_and_trimmed(runpod_env, monkeypatch, floor, expected):
    seen: dict = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": "pod-abc"})

    monkeypatch.setattr(settings, "runpod_min_cuda", floor)
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    provisioners.get_provisioner().start()
    assert seen["body"]["gpu"].get("minCudaVersion") == expected


def test_a_malformed_cuda_floor_refuses_before_creating_anything(runpod_env, monkeypatch):
    """Runpod wants major.minor and answers 422 otherwise - after the request is
    shaped and a retry is one click away. Refuse here, naming the setting."""
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(201, json={"id": "pod-abc"})

    monkeypatch.setattr(settings, "runpod_min_cuda", "12")
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    with pytest.raises(ProvisionerError, match="RUNPOD_MIN_CUDA"):
        provisioners.get_provisioner().start()
    assert calls["n"] == 0
    assert SessionStore().load() is None


def test_a_second_start_is_refused_instead_of_doubling_the_bill(runpod_env, monkeypatch):
    def handler(request):
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-abc"})
        return httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING",
                                         "runtime": {"ports": []}})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    provisioner = provisioners.get_provisioner()
    provisioner.start()
    with pytest.raises(ProvisionerError, match="already running"):
        provisioner.start()


def test_network_volume_relocates_the_model_cache(runpod_env, monkeypatch):
    seen: dict = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": "pod-abc"})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    monkeypatch.setattr(settings, "runpod_network_volume_id", "vol-xyz")
    provisioners.get_provisioner().start()
    body = seen["body"]
    assert body["mounts"]["network"][0]["volumeId"] == "vol-xyz"
    # Without this the weights land on a disk that is discarded on stop, and
    # every session re-downloads tens of GB. The image keeps every mutable path
    # under /app/data.
    assert body["mounts"]["network"][0]["path"] == "/app/data"
    dockerfile = (Path(__file__).resolve().parents[1] / "docker" / "remote-gpu"
                  / "Dockerfile").read_text()
    for name in ("OUTPUT_DIR", "MODELS_DIR", "LORA_DIR", "WEIGHTS_DIR", "HF_HOME"):
        assert f"{name}=/app/data/" in dockerfile, name


# ---- failures the user has to be able to act on ----------------------------
def test_no_secret_refuses_before_renting_a_host_that_would_not_start(runpod_env,
                                                                     monkeypatch):
    from backend.app import remote_gpu_client

    monkeypatch.setattr(remote_gpu_client, "connection", lambda: ("", ""))
    created: list = []

    def answer(request):
        created.append(request)
        return httpx.Response(201, json={"id": "pod-x"})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(answer))
    with pytest.raises(ProvisionerError, match="API token"):
        provisioners.get_provisioner().start()
    assert not [r for r in created if r.method == "POST"]


def test_errors_never_leak_the_api_key(runpod_env, monkeypatch):
    def handler(request):
        return httpx.Response(500, text="upstream exploded for key rpa_SECRETKEYVALUE")

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    with pytest.raises(ProvisionerError) as excinfo:
        provisioners.get_provisioner().start()
    assert "rpa_SECRETKEYVALUE" not in str(excinfo.value)
    assert "***" in str(excinfo.value)


@pytest.mark.parametrize("code,needle", [(401, "RUNPOD_API_KEY"), (403, "permission")])
def test_auth_failures_say_which_one_it_is(runpod_env, monkeypatch, code, needle):
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(lambda request: httpx.Response(code, json={})))
    with pytest.raises(ProvisionerError, match=needle):
        provisioners.get_provisioner().start()


def _published_handler(manifest_status: int, seen: dict, token_status: int = 200):
    """GHCR answers the manifest check; Runpod answers the create."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ghcr.io":
            seen.setdefault("ghcr", []).append(str(request.url))
            if request.url.path == "/token":
                if token_status != 200:
                    return httpx.Response(token_status, json={"errors": []})
                return httpx.Response(200, json={"token": "anon"})
            return httpx.Response(manifest_status)
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": "pod-abc"})
    return handler


def test_no_image_setting_runs_the_published_image_for_this_build(runpod_env, monkeypatch):
    from backend.app.remote_gpu_client import local_build_id

    monkeypatch.setattr(settings, "runpod_image", "")
    seen: dict = {}
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(_published_handler(200, seen)))
    provisioner = provisioners.get_provisioner()
    assert provisioner.configured()
    provisioner.start()
    build = local_build_id()
    assert build
    assert seen["body"]["image"] == f"ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu:{build}"
    assert any(url.endswith(f"/manifests/{build}") for url in seen["ghcr"])


def test_an_unpublished_build_refuses_before_spending(runpod_env, monkeypatch):
    """An edited app has a build id no release published: that pod could
    never pull its image, and would bill while it tried."""
    monkeypatch.setattr(settings, "runpod_image", "")
    seen: dict = {}
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(_published_handler(404, seen)))
    with pytest.raises(ProvisionerError, match="RUNPOD_IMAGE"):
        provisioners.get_provisioner().start()
    assert "body" not in seen


def test_a_private_or_missing_package_says_so_rather_than_retry(runpod_env, monkeypatch):
    """GHCR refuses the anonymous token outright for a package that is private
    or absent. That once surfaced as an illegal empty "Bearer " header and a
    misleading "try again"; it is the same answer as a missing tag."""
    monkeypatch.setattr(settings, "runpod_image", "")
    seen: dict = {}
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(_published_handler(200, seen, token_status=401)))
    with pytest.raises(ProvisionerError) as excinfo:
        provisioners.get_provisioner().start()
    assert "No public image" in str(excinfo.value)
    assert "try again" not in str(excinfo.value)
    assert "body" not in seen


def test_a_custom_image_skips_the_published_check(runpod_env, monkeypatch):
    """A private registry would fail an anonymous check it has no need to pass."""
    seen: dict = {}
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(_published_handler(404, seen)))
    provisioners.get_provisioner().start()
    assert "ghcr" not in seen
    assert seen["body"]["image"] == "example.invalid/wb-worker:abc123"


# ---- stop and adopt --------------------------------------------------------
def test_stop_terminates_and_forgets(runpod_env, monkeypatch):
    calls: list = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-abc"})
        return httpx.Response(204)

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    provisioner = provisioners.get_provisioner()
    provisioner.start()
    provisioner.stop()
    # Terminate, not stop: a stopped pod releases the GPU without promising it
    # back and keeps billing an attached volume.
    assert ("DELETE", "/v2/pods/pod-abc") in calls
    assert SessionStore().load() is None


def test_adopt_only_claims_sessions_this_app_recorded(runpod_env, monkeypatch):
    SessionStore().save(Session(id="someone-elses", provisioner="lambda-labs"))
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(lambda r: httpx.Response(200, json={})))
    assert provisioners.get_provisioner().adopt() is None


def test_adopt_keeps_an_unreachable_session_because_it_still_bills(runpod_env, monkeypatch):
    SessionStore().save(Session(id="pod-abc", provisioner="runpod", started_at=time.time()))

    def handler(request):
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    adopted = provisioners.get_provisioner().adopt()
    assert adopted is not None and adopted.id == "pod-abc"


def test_a_vanished_pod_is_forgotten(runpod_env, monkeypatch):
    SessionStore().save(Session(id="pod-gone", provisioner="runpod"))
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(lambda r: httpx.Response(404, json={})))
    session = provisioners.get_provisioner().status()
    assert session is not None and session.state == provisioners.ERROR
    assert SessionStore().load() is None


# ---- the HTTP surface ------------------------------------------------------
def test_session_route_reports_off_by_default(client):
    body = client.get("/api/remote-gpu/session").json()
    assert body["provisioner"] == "manual"
    assert body["running"] is False and body["state"] == "off"
    assert body["can_provision"] is False


def test_start_route_on_manual_explains_rather_than_500s(client):
    response = client.post("/api/remote-gpu/session")
    assert response.status_code == 400
    assert "REMOTE_GPU_PROVISIONER" in response.json()["detail"]


def test_stop_route_is_safe_with_nothing_running(client):
    assert client.request("DELETE", "/api/remote-gpu/session").status_code == 200


# ---- stop recovery: a stop that is not confirmed must never forget the pod ------
def _record(state: str = provisioners.READY, **extra) -> None:
    SessionStore().save(Session(id="pod-abc", provisioner="runpod", state=state,
                                base_url="https://pod-abc-8000.proxy.runpod.net",
                                started_at=time.time() - 600, hourly_usd=1.39, **extra))


def _fresh_provisioner():
    """A provisioner with no in-memory state: what a restarted process sees."""
    return provisioners.get_provisioner()


def test_a_confirmed_termination_clears_the_session(runpod_env, monkeypatch):
    _record()
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(lambda r: httpx.Response(204)))
    _fresh_provisioner().stop()
    assert SessionStore().load() is None


def test_a_pod_already_gone_counts_as_terminated(runpod_env, monkeypatch):
    _record()
    monkeypatch.setattr(runpod_mod.httpx, "Client",
                        _transport(lambda r: httpx.Response(404, json={})))
    _fresh_provisioner().stop()
    assert SessionStore().load() is None


@pytest.mark.parametrize("failure,state", [
    (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=r)),
     provisioners.STOP_UNCONFIRMED),
    (lambda r: httpx.Response(504, text="gateway timeout"), provisioners.STOP_UNCONFIRMED),
    (lambda r: httpx.Response(403, json={}), provisioners.STOP_FAILED),
    (lambda r: httpx.Response(500, text="boom"), provisioners.STOP_FAILED),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("no route", request=r)),
     provisioners.STOP_FAILED),
], ids=["timeout", "gateway", "forbidden", "server-error", "unreachable"])
def test_an_unconfirmed_stop_keeps_the_handle_through_a_restart(
        runpod_env, monkeypatch, failure, state):
    _record()
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(failure))
    with pytest.raises(ProvisionerError) as excinfo:
        _fresh_provisioner().stop()
    assert excinfo.value.code in {"stop_unconfirmed", "stop_failed"}
    assert "may still be billing" in str(excinfo.value)
    kept = SessionStore().load()
    assert kept is not None and kept.id == "pod-abc"
    assert kept.state == state and kept.stop_error and kept.stop_attempts == 1
    # A restarted process still sees it as ours and unresolved, even when the
    # provider is unreachable at startup.
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(
        lambda r: (_ for _ in ()).throw(httpx.ConnectError("down", request=r))))
    adopted = _fresh_provisioner().adopt()
    assert adopted is not None and adopted.unresolved_stop and adopted.observe_error


def test_an_unconfirmed_stop_is_reconciled_before_it_is_repeated(runpod_env, monkeypatch):
    """The earlier DELETE may have landed. Ask first; a 404 is the confirmation."""
    _record(state=provisioners.STOP_UNCONFIRMED, stop_error="ReadTimeout", stop_attempts=1)
    calls: list = []

    def handler(request):
        calls.append(request.method)
        return httpx.Response(404, json={})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    _fresh_provisioner().stop()
    assert calls == ["GET"]                      # no second DELETE
    assert SessionStore().load() is None


def test_a_retried_stop_repeats_the_delete_when_the_pod_still_exists(runpod_env, monkeypatch):
    _record(state=provisioners.STOP_FAILED, stop_error="403", stop_attempts=1)
    calls: list = []

    def handler(request):
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING"})
        return httpx.Response(204)

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    _fresh_provisioner().stop()
    assert calls == ["GET", "DELETE"]
    assert SessionStore().load() is None


def test_repeated_stops_are_safe(runpod_env, monkeypatch):
    _record()
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(lambda r: httpx.Response(204)))
    provisioner = _fresh_provisioner()
    provisioner.stop()
    provisioner.stop()                           # nothing recorded: a no-op
    assert SessionStore().load() is None


def test_a_status_poll_keeps_an_unresolved_stop(runpod_env, monkeypatch):
    """The provider saying "RUNNING" must not turn a failed stop back into
    a healthy ready session that nobody is trying to stop any more."""
    _record(state=provisioners.STOP_FAILED, stop_error="403", stop_attempts=2)
    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(
        lambda r: httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING",
                                            "runtime": {"ports": []}})))
    session = _fresh_provisioner().status()
    assert session.state == provisioners.STOP_FAILED and session.stop_attempts == 2
    assert session.observed_at > 0 and "stop not confirmed" in session.detail
    assert SessionStore().load().state == provisioners.STOP_FAILED


def test_a_status_poll_cannot_resurrect_a_session_stopped_meanwhile(runpod_env, monkeypatch):
    _record()
    provisioner = _fresh_provisioner()

    def handler(request):
        SessionStore().clear()                   # a concurrent stop wins the race
        return httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING",
                                         "runtime": {"ports": []}})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    provisioner.status()
    assert SessionStore().load() is None


def test_no_new_rental_while_a_stop_is_unresolved(runpod_env, monkeypatch):
    _record(state=provisioners.STOP_UNCONFIRMED, stop_error="timeout", stop_attempts=1)
    created: list = []

    def handler(request):
        if request.method == "POST":
            created.append(request)
            return httpx.Response(201, json={"id": "pod-second"})
        return httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING"})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    with pytest.raises(ProvisionerError) as excinfo:
        _fresh_provisioner().start()
    assert excinfo.value.code == "stop_unresolved" and not created


def test_forgetting_needs_the_recorded_id(runpod_env):
    _record(state=provisioners.STOP_FAILED)
    provisioner = _fresh_provisioner()
    assert provisioner.forget("pod-other") is False
    assert SessionStore().load() is not None
    assert provisioner.forget("pod-abc") is True
    assert SessionStore().load() is None


def test_stop_route_reports_an_unconfirmed_stop_and_keeps_the_url(
        runpod_env, monkeypatch, client):
    _record()
    data = settings.load_overrides()
    data["remote_gpu_base_url"] = "https://pod-abc-8000.proxy.runpod.net"
    settings.save_overrides(data)

    def handler(request):
        if request.method == "DELETE":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"id": "pod-abc", "status": "RUNNING",
                                         "runtime": {"ports": []}})

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    response = client.request("DELETE", "/api/remote-gpu/session")
    assert response.status_code == 502
    body = response.json()
    assert body["code"] == "stop_unconfirmed" and body["retryable"] is True
    assert body["state"]["pod_id"] == "pod-abc"
    assert body["state"]["state"] == provisioners.STOP_UNCONFIRMED
    assert body["state"]["possibly_billing"] is True
    assert "rpa_SECRETKEYVALUE" not in response.text
    assert settings.load_overrides().get("remote_gpu_base_url")
    shown = client.get("/api/remote-gpu/session").json()
    assert shown["state"] == provisioners.STOP_UNCONFIRMED and shown["stop_attempts"] == 1
    settings.save_overrides({k: v for k, v in settings.load_overrides().items()
                             if k != "remote_gpu_base_url"})


def test_forget_route_requires_the_matching_pod_id(runpod_env, client):
    _record(state=provisioners.STOP_FAILED)
    assert client.post("/api/remote-gpu/session/forget",
                       json={"pod_id": "pod-nope"}).status_code == 404
    assert SessionStore().load() is not None
    response = client.post("/api/remote-gpu/session/forget", json={"pod_id": "pod-abc"})
    assert response.status_code == 200 and response.json()["running"] is False
    assert SessionStore().load() is None


def test_canceling_a_job_never_touches_the_rental(runpod_env, monkeypatch, client):
    """Stopping inference is not stopping hardware."""
    _record()
    calls: list = []

    def handler(request):
        calls.append(request.method)
        return httpx.Response(204)

    monkeypatch.setattr(runpod_mod.httpx, "Client", _transport(handler))
    client.post("/api/jobs/999999/cancel")
    assert "DELETE" not in calls
    assert SessionStore().load() is not None
