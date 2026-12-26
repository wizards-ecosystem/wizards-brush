import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import create_engine

from backend.app import db, eta
from backend.app.models import Job
from backend.app.routers import jobs


@pytest.fixture
def queue_api(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    monkeypatch.setattr(db, "_engine", engine)
    monkeypatch.setattr(jobs, "_resident_models", lambda: ())
    Job.__table__.create(engine)
    app = FastAPI()
    app.include_router(jobs.router, prefix="/api")
    try:
        with TestClient(app) as client:
            yield client
    finally:
        engine.dispose()


def test_eta_counts_active_jobs_not_recent_history(queue_api, monkeypatch):
    rates = []

    def rate(kind):
        rates.append(kind)
        return 10., 3

    monkeypatch.setattr(eta, "rate_for", rate)
    with db.session() as s:
        s.add_all([Job(kind="image_local") for _ in range(205)])
        remote = Job(kind="image_colab")
        s.add(remote)
        s.flush()
        remote_id = remote.id
        s.add_all([Job(kind="image_local", status="done") for _ in range(205)])
        s.commit()
    lanes = queue_api.get("/api/jobs/eta").json()["lanes"]
    assert len(lanes["local"]["jobs"]) == 205
    assert set(lanes["remote"]["jobs"]) == {str(remote_id)}
    cost = eta.cost_of({}) * 10
    assert lanes["local"]["seconds"] == pytest.approx(205 * cost)
    assert lanes["remote"]["seconds"] == pytest.approx(cost)
    assert sorted(rates) == ["image_colab", "image_local"]


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="process timezone control unavailable")
@pytest.mark.parametrize("zone", ["MST7", "JST-9"])
def test_eta_measures_sqlite_utc_times_independently_of_host_timezone(queue_api, zone):
    prior = os.environ.get("TZ")
    try:
        os.environ["TZ"] = zone
        time.tzset()
        with db.session() as s:
            job = Job(kind="image_local", status="running", progress=0.5,
                      started_at=datetime.now(UTC) - timedelta(seconds=30))
            s.add(job)
            s.commit()
            s.refresh(job)
            assert job.started_at.tzinfo is None
            job_id = job.id
        row = queue_api.get("/api/jobs/eta").json()["lanes"]["local"]["jobs"][str(job_id)]
        assert row["confidence"] == "measured"
        assert row["seconds"] == pytest.approx(30, abs=3)
    finally:
        if prior is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = prior
        time.tzset()
