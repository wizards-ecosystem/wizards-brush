"""scripts/api_example.py, run for real against the app in-process.

The example is documentation that executes: if the API it demonstrates drifts,
this fails. Only the remote session and the edit model are stood in for: the
remote lane runs the real edit handler in this process with the pipeline
stubbed, so the jobs go through the real queue, the real edit handler,
finishing, validation, the Variant Set listener and the ZIP export.
"""
from __future__ import annotations

import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from backend.app import operations, queue
from backend.app.generators import pipelines

ROOT = Path(__file__).resolve().parent.parent


def _example():
    spec = importlib.util.spec_from_file_location("api_example", ROOT / "scripts" / "api_example.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_edit(images, *, prompt, cb, **_kwargs):
    shade = hashlib.sha256(prompt.encode()).digest()
    cb(1.0, "done")
    return Image.new("RGB", images[0].size, tuple(shade[:3]))


@pytest.fixture()
def session_here(monkeypatch):
    """The remote session is this process: its lane runs the kind's handler."""
    monkeypatch.setattr(queue, "_host_handler", operations.handler)
    monkeypatch.setattr(pipelines, "edit_image", _fake_edit)


def test_the_documented_round_trip_works(client, session_here, tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGBA", (96, 64), (200, 120, 40, 255)).save(photo)

    result = _example().run(client, photo, tmp_path / "out", tag="pytest-0001", wait_limit=60)

    assert result["status"] == "complete"
    assert [p.name for p in result["edited"]]
    names = sorted(p.relative_to(tmp_path / "out" / "set").as_posix() for p in result["outputs"])
    assert names == ["moss-green/front.png", "moss-green/side.png",
                     "slate-blue/front.png", "slate-blue/side.png"]
    for path in result["outputs"]:
        with Image.open(path) as img:
            assert img.size == (512, 512), "the stage's resize ran on every variant"
    with zipfile.ZipFile(result["archive"]) as archive:
        members = set(archive.namelist())
    assert "wizards-brush-manifest.json" in members
    assert {"slate-blue/front.png", "moss-green/side.png"} <= members


def test_rerunning_with_the_same_tag_does_not_duplicate_work(client, session_here, tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (10, 200, 90)).save(photo)
    example = _example()
    first = example.run(client, photo, tmp_path / "a", tag="pytest-0002", wait_limit=60)
    again = example.run(client, photo, tmp_path / "b", tag="pytest-0002", wait_limit=60)
    assert again["edit_job"] == first["edit_job"] and again["set"] == first["set"]
