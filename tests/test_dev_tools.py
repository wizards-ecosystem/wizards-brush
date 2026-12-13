"""Development tools for trying the MCP surface: the stand-in Remote GPU worker,
the scratch-app launcher's guard and the MCP command-line client's helpers."""
from __future__ import annotations

import base64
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
SECRET = {"X-Gen-Secret": "s3cret"}


def _worker(**kw: Any) -> TestClient:
    return TestClient(fake.build_app(fake.Behaviour(secret="s3cret", build="b1", **kw)))


def _png(raw: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(raw)))


def _finish(worker: TestClient, token: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        body = worker.get(f"/result/{token}", headers=SECRET).json()
        if body["status"] != "running" or time.monotonic() > deadline:
            return body
        time.sleep(0.05)


def test_worker_refuses_a_wrong_secret():
    worker = _worker()
    assert worker.get("/health").status_code == 401
    assert worker.post("/image", json={"prompt": "x"},
                       headers={"X-Gen-Secret": "nope"}).status_code == 401


def test_worker_health_has_the_fields_the_app_reads():
    body = _worker().get("/health", headers=SECRET).json()
    for key in ("features", "worker_alive", "queue_depth", "disk_free_gb", "build"):
        assert key in body
    assert body["worker_alive"] is True and body["build"] == "b1"
    assert {"edit", "cancel", "ack"} <= set(body["features"])


def test_worker_answers_a_batch_at_the_requested_size_deterministically():
    worker = _worker()
    request = {"prompt": "a cup", "prompts": ["a cup", "a cup", "a cup"],
               "seeds": [1, 2, 3], "seed": 1, "width": 320, "height": 192,
               "client_job_id": "c1"}
    token = worker.post("/image", json=request, headers=SECRET).json()["token"]
    assert worker.post("/image", json=request, headers=SECRET).json()["token"] == token
    body = _finish(worker, token)
    assert body["status"] == "done" and body["progress"] == 1.0
    images = body["result"]["images_b64"]
    assert len(images) == 3
    assert all(_png(raw).size == (320, 192) for raw in images)
    assert len(set(images)) == 3
    again = fake.placeholder("a cup", 2, 320, 192)
    assert again.tobytes() == _png(images[1]).convert("RGB").tobytes()
    assert worker.post(f"/ack/{token}", headers=SECRET).json() == {"ok": True}
    assert worker.get(f"/result/{token}", headers=SECRET).status_code == 404


def test_worker_edit_keeps_the_first_inputs_aspect_and_night_is_clipped_black():
    worker = _worker()
    source = io.BytesIO()
    Image.new("RGB", (600, 400), (200, 10, 10)).save(source, format="PNG")
    raw = base64.b64encode(source.getvalue()).decode()
    token = worker.post("/edit", json={"prompt": "the street at night", "seed": 4,
                                       "images_b64": [raw]}, headers=SECRET).json()["token"]
    img = _png(_finish(worker, token)["result"]["image_b64"]).convert("L")
    assert img.size == (1248, 832)
    black = img.histogram()[0] + img.histogram()[1]
    assert black / (1248 * 832) > 0.25


def test_worker_delay_cancel_and_failure():
    worker = _worker(delay=30, fail_prompts=["explode"])
    slow = worker.post("/image", json={"prompt": "slow", "client_job_id": "k"},
                       headers=SECRET).json()["token"]
    running = worker.get(f"/result/{slow}", headers=SECRET).json()
    assert running["status"] == "running" and 0 <= running["progress"] < 1
    assert worker.get("/health", headers=SECRET).json()["queue_depth"] == 1
    assert worker.post("/cancel/client/k", headers=SECRET).json() == {"ok": True}
    assert worker.get(f"/result/{slow}", headers=SECRET).json()["error"] == "canceled"
    failing = worker.post("/image", json={"prompt": "It will EXPLODE"},
                          headers=SECRET).json()["token"]
    body = _finish(worker, failing)
    assert body["status"] == "error" and "out of memory" in body["error"]
    video = worker.post("/t2v", json={"prompt": "clip"}, headers=SECRET).json()["token"]
    assert "video" in _finish(worker, video)["error"]


def test_worker_slow_prompt_only_slows_matching_jobs():
    worker = _worker(slow_prompts=["panorama"], slow_delay=60)
    slow = worker.post("/image", json={"prompt": "A Panorama"}, headers=SECRET).json()["token"]
    quick = worker.post("/image", json={"prompt": "a cup"}, headers=SECRET).json()["token"]
    assert worker.get(f"/result/{slow}", headers=SECRET).json()["status"] == "running"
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
