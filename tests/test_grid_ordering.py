from __future__ import annotations

import uuid
from pathlib import Path

from PIL import Image

from backend.app import db
from backend.app.config import settings


def test_archived_grid_keeps_order_parameters_and_original_media(client, no_queue):
    group_id = f"archive-{uuid.uuid4().hex}"
    queued = db.create_job("image_local", {
        "prompt": "a blue vase", "seed": 13, "params": {}, "grid_id": group_id,
        "grid": {"x": "4", "y": "", "x_param": "guidance"},
    }, group_id=group_id)
    done = db.create_job("image_local", {
        "prompt": "a blue vase", "seed": 13, "params": {}, "grid_id": group_id,
        "grid": {"x": "6", "y": "", "x_param": "guidance"},
    }, group_id=group_id)
    path = settings.images_dir / f"{group_id}.png"
    Image.new("RGB", (20, 20), "blue").save(path)
    asset = db.add_asset("image", path, width=20, height=20, job_id=done.id,
                         generator="local_image:image_local", meta={"seed": 13})
    assert db.mark_done(done.id, {"asset_ids": [asset.id]})

    result = client.get(f"/api/grids/{group_id}")
    assert result.status_code == 200
    grid = result.json()
    assert grid["x_param"] == "guidance" and grid["x_values"] == ["4", "6"]
    assert grid["kind"] == "image_local" and grid["y_values"] is None
    waiting, complete = grid["cells"]
    assert waiting["job_id"] == queued.id and waiting["status"] == "queued"
    assert complete["job_id"] == done.id and complete["asset"]["id"] == asset.id
    assert db.get_job(queued.id).params["seed"] == 13
    assert client.get(complete["asset"]["url"]).content == Path(path).read_bytes()


def test_new_sweeps_return_410_without_creating_jobs(client, no_queue):
    before = [job.id for job in db.list_jobs()]
    response = client.post("/api/generate/grid", json={
        "kind": "image_local", "payload": {"prompt": "vase", "seed": 13},
        "x": {"param": "guidance", "values": [4, 6]},
    })
    assert response.status_code == 410
    assert response.json()["code"] == "grid_authoring_removed"
    assert [job.id for job in db.list_jobs()] == before
    assert client.get("/api/grids/not-a-real-group").status_code == 404
