"""Development tools for trying the MCP surface: the stand-in session host,
the scratch-app launcher's guard and the MCP command-line client's helpers."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake = _load("dev_fake_worker")
scratch = _load("dev_scratch_app")
cli = _load("mcp_cli")
SECRET = {"X-API-Token": "s3cret"}


def _worker(**kw: Any) -> TestClient:
    return TestClient(fake.build_app(fake.Behaviour(secret="s3cret", build="b1", **kw)))


def _png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def _submit(worker: TestClient, kind: str, params: dict[str, Any], request_id: str = "r" * 16,
            files: dict[str, str] | None = None) -> int:
    body = {"kind": kind, "params": params, "files": files or {}, "loras": {}, "model": None,
            "request_id": request_id}
    return worker.post("/api/host/jobs", json=body, headers=SECRET).json()["job_id"]


def _finish(worker: TestClient, job_id: int, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        body = worker.get(f"/api/host/jobs/{job_id}", headers=SECRET).json()
        if body["status"] != "running" or time.monotonic() > deadline:
            return body
        time.sleep(0.05)


def _output(worker: TestClient, output: dict[str, Any]) -> bytes:
    return worker.get(f"/api/host/assets/{output['asset_id']}/file", headers=SECRET).content


def test_stand_in_refuses_a_wrong_token():
    worker = _worker()
    assert worker.get("/api/host/health").status_code == 401
    assert worker.post("/api/host/jobs", json={"kind": "image_colab"},
                       headers={"X-API-Token": "nope"}).status_code == 401


def test_stand_in_health_has_the_fields_the_app_reads():
    body = _worker().get("/api/host/health", headers=SECRET).json()
    for key in ("role", "kinds", "features", "queue_depth", "disk_free_gb", "build"):
        assert key in body
    assert body["role"] == "session_host" and body["build"] == "b1"
    assert {"image_colab", "image_edit", "inpaint_remote"} <= set(body["kinds"])


def test_stand_in_answers_a_batch_at_the_requested_size_deterministically():
    worker = _worker()
    params = {"prompt": "a cup", "batch": 3, "seed": 1, "width": 320, "height": 192}
    job = _submit(worker, "image_colab", params)
    assert _submit(worker, "image_colab", params) == job, "a retried request finds its job"
    body = _finish(worker, job)
    assert body["status"] == "done" and body["progress"] == 1.0
    images = [_output(worker, out) for out in body["outputs"]]
    assert len(images) == 3
    assert all(_png(raw).size == (320, 192) for raw in images)
    assert len(set(images)) == 3
    again = fake.placeholder("a cup", 2, 320, 192)
    assert again.tobytes() == _png(images[1]).convert("RGB").tobytes()
    assert worker.post(f"/api/host/jobs/{job}/ack", headers=SECRET).json()["acked"] is True
    assert worker.get(f"/api/host/jobs/{job}", headers=SECRET).status_code == 404


def test_stand_in_edit_keeps_the_first_inputs_aspect_and_night_is_clipped_black():
    import hashlib

    worker = _worker()
    source = io.BytesIO()
    Image.new("RGB", (600, 400), (200, 10, 10)).save(source, format="PNG")
    sha = hashlib.sha256(source.getvalue()).hexdigest()
    assert worker.put(f"/api/host/files/{sha}", content=source.getvalue(),
                      headers=SECRET).json()["created"] is True
    job = _submit(worker, "image_edit", {"prompt": "the street at night", "seed": 4,
                                         "image_paths": ["/client/a.png"]},
                  files={"/client/a.png": sha})
    img = _png(_output(worker, _finish(worker, job)["outputs"][0])).convert("L")
    assert img.size == (1248, 832)
    black = img.histogram()[0] + img.histogram()[1]
    assert black / (1248 * 832) > 0.25


def test_stand_in_delay_cancel_and_failure():
    worker = _worker(delay=30, fail_prompts=["explode"])
    slow = _submit(worker, "image_colab", {"prompt": "slow"}, request_id="k" * 16)
    running = worker.get(f"/api/host/jobs/{slow}", headers=SECRET).json()
    assert running["status"] == "running" and 0 <= running["progress"] < 1
    assert worker.get("/api/host/health", headers=SECRET).json()["queue_depth"] == 1
    assert worker.post(f"/api/host/requests/{'k' * 16}/ack",
                       headers=SECRET).json()["found"] is True
    failing = _submit(worker, "image_colab", {"prompt": "It will EXPLODE"},
                      request_id="f" * 16)
    body = _finish(worker, failing)
    assert body["status"] == "error" and "out of memory" in body["error"]
    video = _submit(worker, "t2v", {"prompt": "clip"}, request_id="v" * 16)
    assert "t2v" in _finish(worker, video)["error"]


def test_stand_in_slow_prompt_only_slows_matching_jobs():
    worker = _worker(slow_prompts=["panorama"], slow_delay=60)
    slow = _submit(worker, "image_colab", {"prompt": "A Panorama"}, request_id="s" * 16)
    quick = _submit(worker, "image_colab", {"prompt": "a cup"}, request_id="q" * 16)
    assert worker.get(f"/api/host/jobs/{slow}", headers=SECRET).json()["status"] == "running"
    assert _finish(worker, quick)["status"] == "done"


def test_scratch_app_refuses_the_real_output_directory(tmp_path):
    (tmp_path / "output").mkdir()
    (tmp_path / ".runtime" / "tmp").mkdir(parents=True)
    assert scratch.output_dir("bench", tmp_path) == (
        tmp_path / ".runtime" / "tmp" / "bench" / "output").resolve()
    (tmp_path / ".runtime" / "tmp" / "evil").symlink_to(tmp_path)
    with pytest.raises(scratch.Refused):
        scratch.output_dir("evil", tmp_path)
    for bad in ("../x", "stop", "", "a/b"):
        with pytest.raises(scratch.Refused):
            scratch.scratch_dir(bad, tmp_path)


def test_scratch_app_hides_the_gpu_and_points_at_the_stand_in(tmp_path):
    env = scratch.app_env("bench", 9000, 9001, "abc", tmp_path)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["PROBE_DEVICE"] == "true"
    assert env["WARM_UP"] == "false" and env["HF_HUB_OFFLINE"] == "1"
    assert env["API_TOKEN"] == "" and env["REMOTE_GPU_PROVISIONER"] == "manual"
    assert env["REMOTE_GPU_BASE_URL"] == "http://127.0.0.1:9001"
    assert env["REMOTE_GPU_SHARED_SECRET"] == "abc"


def test_cli_elides_data_urls_and_reads_arguments(tmp_path):
    url = "data:image/png;base64," + "A" * 100
    assert cli.elide({"data_url": url, "n": [url, 1]}) == {
        "data_url": "data:image/png;base64,<122 chars elided>",
        "n": ["data:image/png;base64,<122 chars elided>", 1]}
    path = tmp_path / "args.json"
    path.write_text('{"job_id": 3}')
    assert cli.parse_arguments(f"@{path}") == {"job_id": 3}
    assert cli.parse_arguments('{"a": 1}') == {"a": 1}
    assert cli.parse_arguments("-", io.StringIO('{"b": 2}')) == {"b": 2}
    with pytest.raises(ValueError):
        cli.parse_arguments("[1]")


def test_cli_counts_duplicated_structured_content_once():
    from mcp_types import CallToolResult, TextContent

    body = {"ok": True, "items": [1, 2]}
    same = CallToolResult(content=[TextContent(type="text", text=json.dumps(body))],
                          structured_content=body)
    assert cli.answer_chars(same) == len(json.dumps(body))
    apart = CallToolResult(content=[TextContent(type="text", text="hello")],
                           structured_content=body)
    assert cli.answer_chars(apart) == 5 + len(json.dumps(body))


def test_scratch_app_checks_the_library_inside_its_own_process(tmp_path, monkeypatch):
    from backend.app.config import settings

    current = str(settings.output_path)
    monkeypatch.setenv("OUTPUT_DIR", current)
    monkeypatch.setenv("PORT", "1")
    overrides = tmp_path / "app-env.json"
    overrides.write_text(json.dumps({"OUTPUT_DIR": current, "PORT": "1"}))
    assert scratch.apply_overrides(overrides) == settings.output_path.resolve()
    overrides.write_text(json.dumps({"OUTPUT_DIR": str(ROOT / "output"), "PORT": "1"}))
    with pytest.raises(scratch.Refused):
        scratch.apply_overrides(overrides)
