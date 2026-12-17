import json

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.config import Settings
from backend.app.routers.remote_gpu import legacy_session_problem


@pytest.mark.parametrize("original", [
    b"not json",
    b"[]",
    b'{"remote_gpu_session": null}',
    b'{"remote_gpu_session": {"id": "pod-123", "provisioner": "runpod", "state": "stop_unconfirmed"}}',
    b'{"remote_gpu_session": {"id": "brush", "provisioner": "colab", "state": "starting"}}',
])
def test_previous_rental_state_is_not_rewritten(tmp_path, original):
    path = tmp_path / "runtime_settings.json"
    path.write_bytes(original)
    assert "v0.5.0" in (legacy_session_problem(path) or "")
    assert path.read_bytes() == original


def test_startup_refuses_before_opening_the_database(monkeypatch, tmp_path):
    path = tmp_path / "runtime_settings.json"
    original = b'{"remote_gpu_session":{"id":"pod-123","provisioner":"runpod"}}'
    path.write_bytes(original)
    monkeypatch.setattr(Settings, "runtime_overrides_path", property(lambda _: path))
    actions = []
    monkeypatch.setattr(main, "acquire_process_lock", lambda: actions.append("lock"))
    monkeypatch.setattr(main, "release_process_lock", lambda: actions.append("unlock"))
    monkeypatch.setattr(main, "init_db", lambda: pytest.fail("database opened before safety check"))

    with (pytest.raises(RuntimeError, match=r"saved cloud rental.*v0\.5\.0"),
          TestClient(main.app, base_url="http://localhost")):
        pass
    assert actions == ["lock", "unlock"]
    assert path.read_bytes() == original


def test_manual_configuration_is_accepted(tmp_path):
    path = tmp_path / "runtime_settings.json"
    assert legacy_session_problem(path) is None
    path.write_text(json.dumps({"remote_gpu_base_url": "https://worker.example",
                                "remote_gpu_last_stop": {"reason": "idle"}}))
    assert legacy_session_problem(path) is None


def test_rental_endpoint_reports_manual_and_mutations_do_not_modify_manual_url(
        client, monkeypatch, tmp_path):
    path = tmp_path / "runtime_settings.json"
    saved = b'{"remote_gpu_base_url": "https://worker.example"}'
    path.write_bytes(saved)
    monkeypatch.setattr(Settings, "runtime_overrides_path", property(lambda _: path))

    url = "/api/remote-gpu/session"
    report = client.get(url).json()
    assert report["provisioner"] == "manual" and report["can_provision"] is False
    for method, suffix in (("POST", ""), ("DELETE", ""), ("POST", "/forget")):
        answer = client.request(method, url + suffix, json={"pod_id": "pod-123"})
        assert answer.status_code == 410
        assert answer.json()["code"] == "provisioning_removed"
        assert "v0.5.0" in " ".join(answer.json()["suggestions"])
    assert path.read_bytes() == saved
