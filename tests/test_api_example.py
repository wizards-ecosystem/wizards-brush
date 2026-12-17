"""The documented local edit and export against the running HTTP app."""
from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from backend.app import db
from backend.app.backends import local
from backend.app.generators import local_image

ROOT = Path(__file__).resolve().parent.parent


def _example():
    spec = importlib.util.spec_from_file_location("api_example", ROOT / "scripts" / "api_example.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def renderer(monkeypatch):
    monkeypatch.setattr(local, "_DEVICE", ("test CUDA device", 16.0))

    def edit(**args):
        assert args["mode"] == "reference_edit"
        assert len(args["references"]) == 1
        assert args["seed"] == 1234
        args["progress_cb"](1.0, "done")
        return Image.new("RGB", (args["width"], args["height"]), "blue")

    monkeypatch.setattr(local_image, "generate", edit)


def test_the_documented_round_trip_works(client, renderer, tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGBA", (96, 64), (200, 120, 40, 255)).save(photo)

    result = _example().run(client, photo, tmp_path / "out", tag="pytest-0001", wait_limit=60)

    job = db.get_job(result["edit_job"])
    assert job.kind == "image_edit_local" and job.backend_id == "local"
    assert job.plan_id is not None
    with Image.open(result["edited"]) as img:
        assert img.getpixel((0, 0)) == (0, 0, 255)
    with zipfile.ZipFile(result["archive"]) as archive:
        assert "wizards-brush-manifest.json" in archive.namelist()
        assert archive.read(result["edited"].name) == result["edited"].read_bytes()


def test_rerunning_with_the_same_tag_does_not_duplicate_work(client, renderer, tmp_path):
    photo = tmp_path / "photo.png"
    Image.new("RGB", (64, 64), (10, 200, 90)).save(photo)
    example = _example()
    first = example.run(client, photo, tmp_path / "a", tag="pytest-0002", wait_limit=60)
    again = example.run(client, photo, tmp_path / "b", tag="pytest-0002",
                        source_id=first["source"], wait_limit=60)
    assert again["edit_job"] == first["edit_job"]
    assert again["edited"].read_bytes() == first["edited"].read_bytes()
