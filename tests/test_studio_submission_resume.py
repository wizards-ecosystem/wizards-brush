from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image
from sqlmodel import SQLModel, create_engine, select

from backend.app import db
from backend.app.backends import local
from backend.app.config import settings
from backend.app.model_sources import revision_for
from backend.app.models import ExecutionPlan, Job
from backend.app.problems import RequestError, error_body
from backend.app.resources.catalogue import model_resource_id
from backend.app.routers import common, job_api, jobs, system
from backend.app.studio.resolver import Context, Slot
from backend.app.variant_sets.operations import registry_specs

MODEL = "black-forest-labs/FLUX.2-klein-4B"


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'brush.sqlite3'}")
    monkeypatch.setattr(type(settings), "hf_hub_path", property(lambda _: tmp_path / "cache"))
    monkeypatch.setattr(settings, "local_image_model", MODEL)
    monkeypatch.setattr(jobs, "_resident_models", lambda: ())
    monkeypatch.setattr(system, "remote_gpu_health", AsyncMock())
    repo = settings.hf_hub_path / ("models--" + MODEL.replace("/", "--"))
    snapshot = repo / "snapshots" / revision_for(MODEL)
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.bin").write_bytes(b"synthetic")
    monkeypatch.setattr(db, "_engine", engine)
    SQLModel.metadata.create_all(engine)
    monkeypatch.setattr("backend.app.engine.identify._index_path", lambda *_: None)
    monkeypatch.setattr("backend.app.studio.resolver._resident_models", lambda: ())
    enqueued = AsyncMock()
    monkeypatch.setattr(common, "enqueue", enqueued)
    context = Context(
        preset=lambda *_: None, resource=lambda _: None, adapter_path=lambda _: None,
        specs=registry_specs, slots=lambda: [Slot("local", "image", "klein", MODEL)],
        resource_for_repo=model_resource_id, asset=db.get_asset, asset_hash=lambda _: "",
        asset_file_exists=lambda row: Path(row.path).is_file(), local_unavailable=lambda: "",
        local_model_status=lambda repo: local._cache_status(repo)[0],
        remote_state=lambda: {"connected": False},
        finishing=list, hf_token=lambda: False,
    )
    read_context = AsyncMock(return_value=context)
    monkeypatch.setattr(job_api, "plan_context", read_context)
    app = FastAPI()
    for router in (system.router, job_api.router, jobs.router):
        app.include_router(router, prefix="/api")

    @app.exception_handler(RequestError)
    async def request_error(_request, exc):
        return JSONResponse(error_body(exc), status_code=exc.status_code)

    source = tmp_path / "synthetic.png"
    Image.new("RGB", (64, 64), (12, 34, 56)).save(source)
    asset = db.add_asset("image", source, width=64, height=64, generator="import")
    try:
        with TestClient(app) as client:
            yield client, asset.id, read_context, enqueued
    finally:
        engine.dispose()


def submit_edit(client, source_id):
    body = {
        "operation": "edit", "model": model_resource_id(MODEL), "prompt": "Make the square blue",
        "target": "local", "allow_remote": False, "inputs": {"images": [source_id]},
    }
    preview = client.post("/api/jobs", json={**body, "dry_run": True})
    assert preview.status_code == 200 and preview.json()["submittable"], preview.text
    prepared = preview.json()
    body.update(seed=prepared["seed"], request_id="brush-studio-edit-001",
                expected_plan_hash=prepared["plan"]["hashes"]["execution_plan_hash"])
    first = client.post("/api/jobs", json=body)
    assert first.status_code == 200 and not first.json()["duplicate"], first.text
    return body, first.json()["job_id"]


def test_resume_returns_the_original_job_after_the_source_is_trashed(studio):
    client, source_id, read_context, enqueued = studio
    body, job_id = submit_edit(client, source_id)
    assert db.delete_asset(source_id)
    read_context.reset_mock()
    retry = client.post("/api/jobs", json=body)
    assert retry.status_code == 200, retry.text
    assert retry.json()["job_id"] == job_id and retry.json()["duplicate"]
    conflict = client.post("/api/jobs", json={**body, "prompt": "Different edit"})
    assert conflict.status_code == 409 and conflict.json()["code"] == "request_conflict"
    read_context.assert_not_awaited()
    fresh = client.post("/api/jobs", json={**body, "request_id": "brush-studio-edit-002"})
    assert fresh.status_code == 404 and fresh.json()["field"] == "inputs.images.0"
    preview = client.post("/api/jobs", json={**body, "dry_run": True})
    assert preview.status_code == 404 and preview.json()["field"] == "inputs.images.0"
    enqueued.assert_awaited_once()
    with db.session() as session:
        assert len(list(session.exec(select(Job)))) == len(list(session.exec(select(ExecutionPlan)))) == 1


def test_resume_keeps_the_same_job_if_a_concurrent_submission_wins(studio, monkeypatch):
    client, source_id, _, enqueued = studio
    body, job_id = submit_edit(client, source_id)
    monkeypatch.setattr(db, "job_for_request", lambda _: None)
    retry = client.post("/api/jobs", json=body)
    assert retry.status_code == 200, retry.text
    assert retry.json()["job_id"] == job_id and retry.json()["duplicate"]
    enqueued.assert_awaited_once()
    with db.session() as session:
        assert len(list(session.exec(select(Job)))) == len(list(session.exec(select(ExecutionPlan)))) == 1


def test_retry_with_no_seed_recovers_the_original_random_run(studio, monkeypatch):
    client, source_id, read_context, enqueued = studio
    body = {"operation": "edit", "model": model_resource_id(MODEL), "prompt": "A blue square",
            "target": "local", "inputs": {"images": [source_id]}, "request_id": "random-edit-retry-001"}
    with monkeypatch.context() as patcher:
        patcher.setattr("secrets.randbelow", lambda _: 101)
        first = client.post("/api/jobs", json=body)
    assert first.status_code == 200 and not first.json()["duplicate"], first.text
    read_context.reset_mock()
    with monkeypatch.context() as patcher:
        patcher.setattr("secrets.randbelow", lambda _: 202)
        retry = client.post("/api/jobs", json=body)
    assert retry.status_code == 200 and retry.json() == {**first.json(), "duplicate": True}
    changed = client.post("/api/jobs", json={**body, "seed": 101})
    assert changed.status_code == 409 and changed.json()["code"] == "request_conflict"
    read_context.assert_not_awaited()
    enqueued.assert_awaited_once()
    job = db.get_job(first.json()["job_id"])
    assert db.get_plan(job.plan_id).plan["seed"]["base"] == 101
