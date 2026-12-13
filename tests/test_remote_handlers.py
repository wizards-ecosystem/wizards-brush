"""The large-pipeline job handlers: pipeline -> image -> asset -> meta.

These carry the most expensive work in the product, so a silent regression here
costs real GPU time. The pipelines module is stubbed at its run functions
(`generate_image`, `edit_image`, `inpaint_image`, `generate_video`); everything
downstream of them is exercised for real, including persistence and metadata.
The pipelines themselves are covered in test_pipelines.py.
"""
from __future__ import annotations

from itertools import pairwise

import pytest
from PIL import Image

from backend.app import db
from backend.app.generators import pipelines


def _png(w: int = 64, h: int = 48, color: str = "purple") -> Image.Image:
    return Image.new("RGB", (w, h), color)


def _images(monkeypatch, calls: list[dict], size=(64, 48)):
    def fake(variant, **kw):
        calls.append({"variant": variant, **kw})
        kw["cb"](0.5, "half")
        kw["cb"](1.0, "done")
        return _png(*size)

    monkeypatch.setattr(pipelines, "generate_image", fake)


def test_colab_image_persists_every_image_with_its_own_seed_and_prompt(client, no_queue, monkeypatch):
    from backend.app.routers import images

    calls: list[dict] = []
    _images(monkeypatch, calls)
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))

    job = db.create_job("image_colab", {})
    params = {
        "prompt": "a lighthouse", "negative_prompt": "blur", "seed": 500,
        "seed_mode": "increment", "batch": 3, "steps": 30, "guidance": 4.0,
        "quality": "Standard", "width": 1024, "height": 1024, "aspect": "1:1",
    }
    result = images._remote_image_handler(job.id, params, lambda f, m="", *, preview=None: None)

    assert len(result["asset_ids"]) == 3
    assets = [db.get_asset(i) for i in result["asset_ids"]]
    # increment seed mode must advance per image, and the meta must record it
    assert [a.meta["seed"] for a in assets] == [500, 501, 502]
    assert all(a.meta["prompt"] == "a lighthouse" for a in assets)
    assert all(a.meta["remote"] is True for a in assets)
    assert all(a.generator == "colab_a100" for a in assets)
    assert all((a.width, a.height) == (64, 48) for a in assets)
    # one pipeline call per image, each with its own seed, so a batch is
    # persisted image by image as it renders
    assert [c["seed"] for c in calls] == [500, 501, 502]
    assert all(c["prompt"] == "a lighthouse" and c["negative"] == "blur" for c in calls)


def test_a_skipped_item_is_left_out_and_the_batch_goes_on(client, no_queue, monkeypatch):
    from backend.app.queue import SkipItem
    from backend.app.routers import images

    def fake(variant, **kw):
        if kw["seed"] == 8:
            raise SkipItem()
        return _png(32, 32)

    monkeypatch.setattr(pipelines, "generate_image", fake)
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))

    job = db.create_job("image_colab", {})
    result = images._remote_image_handler(
        job.id, {"prompt": "x", "seed": 7, "seed_mode": "increment", "batch": 3, "steps": 30,
                 "guidance": 4.0, "width": 512, "height": 512},
        lambda *a, **k: None)
    assert [db.get_asset(i).meta["seed"] for i in result["asset_ids"]] == [7, 9]


def test_colab_image_reports_progress_across_the_whole_job(client, no_queue, monkeypatch):
    """Progress must stay monotonic and end near 1.0 — the UI bar depends on it."""
    from backend.app.routers import images

    _images(monkeypatch, [])
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))

    seen: list[float] = []
    job = db.create_job("image_colab", {})
    images._remote_image_handler(
        job.id, {"prompt": "x", "seed": 1, "batch": 2, "steps": 30,
                 "guidance": 4.0, "width": 512, "height": 512},
        lambda f, m="", *, preview=None: seen.append(f))

    # Monotonic to within float noise between one item's denoise window and
    # the next item's start. A 1e-9 dip is invisible in the UI.
    assert all(b >= a - 1e-9 for a, b in pairwise(seen)), \
        f"progress went backwards: {seen}"
    assert seen[0] >= 0.0 and seen[-1] <= 1.0


def test_colab_image_falls_back_to_stored_resolution_for_legacy_jobs(client, no_queue, monkeypatch):
    """A rerun of an old job has no width/height — derive them, don't send 0x0."""
    from backend.app.routers import images

    calls: list[dict] = []
    _images(monkeypatch, calls)
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))

    job = db.create_job("image_colab", {})
    images._remote_image_handler(
        job.id, {"prompt": "x", "seed": 1, "batch": 1, "steps": 30, "guidance": 4.0,
                 "resolution": "480p", "orientation": "landscape"},
        lambda *a, **k: None)
    assert calls[0]["width"] > 0 and calls[0]["height"] > 0


def test_a_pipeline_failure_propagates_instead_of_persisting_nothing_quietly(client, no_queue, monkeypatch):
    from backend.app.routers import images

    def boom(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(pipelines, "generate_image", boom)
    job = db.create_job("image_colab", {})
    with pytest.raises(RuntimeError, match="out of memory"):
        images._remote_image_handler(
            job.id, {"prompt": "x", "seed": 1, "batch": 1, "steps": 30,
                     "guidance": 4.0, "width": 512, "height": 512},
            lambda *a, **k: None)
    assert db.get_job(job.id).result.get("asset_ids") in (None, [])


def test_high_fidelity_edit_calls_inpaint_not_plus(client, no_queue, monkeypatch):
    from backend.app.config import settings
    from backend.app.generators import identity, parsing
    from backend.app.routers import images

    settings.ensure_dirs()
    src = settings.images_dir / "fid-src.png"
    Image.new("RGB", (64, 48), (20, 30, 40)).save(src)

    sent: list[str] = []

    def fake_inpaint(image, mask, **kw):
        sent.append("inpaint")
        assert mask.mode == "L"
        return _png(64, 48, "orange")

    def fake_edit(images_in, **kw):
        sent.append("edit")
        return _png(64, 48, "orange")

    monkeypatch.setattr(pipelines, "inpaint_image", fake_inpaint)
    monkeypatch.setattr(pipelines, "edit_image", fake_edit)
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))
    monkeypatch.setattr(identity, "_COMPARE", lambda a, b: 0.9)
    monkeypatch.setattr(
        parsing, "_PREDICT",
        lambda kind, img: Image.new("L", img.size, parsing.ATR_INDEX["upper-clothes"]))

    job = db.create_job("image_edit", {})
    images._remote_edit_handler(
        job.id,
        {"prompt": "a terracotta knit", "input_fidelity": "high", "image_path": str(src),
         "seed": 1, "steps": 4, "guidance": 1.0, "quality": "Draft", "strength": 0.75},
        lambda *a, **k: None)
    assert sent == ["inpaint"]

    sent.clear()
    images._remote_edit_handler(
        job.id,
        {"prompt": "make it night", "input_fidelity": "standard",
         "image_path": str(src), "image_paths": [str(src)],
         "seed": 1, "steps": 4, "guidance": 4.0},
        lambda *a, **k: None)
    assert sent == ["edit"]



def test_remote_inpaint_owns_crop_and_preserves_unmasked_source(client, no_queue, monkeypatch, tmp_path):
    """Nonzero context padding must not enable Diffusers' second crop/overlay."""
    from PIL import ImageChops, ImageOps

    from backend.app.generators import base
    from backend.app.routers import images

    source = Image.new("RGB", (320, 256), (20, 30, 40))
    source.paste((80, 90, 100), (0, 0, 64, 64))
    mask = Image.new("L", source.size, 0)
    mask.paste(255, (128, 96, 192, 160))
    source_path, mask_path = tmp_path / "source.png", tmp_path / "mask.png"
    source.save(source_path)
    mask.save(mask_path)
    crop_sizes = []

    def small_bucket(width, height, **kwargs):
        crop_sizes.append((width, height))
        return 64, 64

    def fake_inpaint(work, work_mask, **kwargs):
        assert "padding_mask_crop" not in kwargs, "the local plan owns crop/context"
        assert work.size == (64, 64)
        assert work_mask.size == (64, 64)
        assert work_mask.getpixel((0, 0)) == 0
        assert work_mask.getpixel((32, 32)) == 255
        # Real Qwen inpaint auto-selects dimensions. Local compositing must restore
        # the crop even when the returned raster differs from the request size.
        return _png(48, 48, "orange")

    monkeypatch.setattr(base, "dims_for_ratio", small_bucket)
    monkeypatch.setattr(pipelines, "inpaint_image", fake_inpaint)
    monkeypatch.setattr(images, "apply_image_post", lambda img, params, cb, **kw: (img, []))
    job = db.create_job("inpaint_remote", {})
    result = images._remote_inpaint_handler(
        job.id,
        {"prompt": "rose training clothes", "image_path": str(source_path), "mask_path": str(mask_path),
         "seed": 7, "steps": 4, "guidance": 4.0, "strength": 0.9, "quality": "High",
         "inpaint_area": "masked area", "mask_padding": 16, "mask_grow": 4, "mask_blur": 4},
        lambda *args, **kwargs: None)

    # Grow=4 then padding=16 and /16 outward snapping produces a 128px crop.
    # Dropping the user's padding would produce only 96px of context instead.
    assert crop_sizes == [(128, 128)]
    asset = db.get_asset(result["asset_ids"][0])
    assert asset.meta["mask_padding"] == 16
    with Image.open(asset.path) as rendered:
        assert rendered.size == source.size
        diff = ImageChops.difference(rendered.convert("RGB"), source)
        outside = ImageChops.multiply(diff, ImageOps.invert(mask).convert("RGB"))
        assert outside.getbbox() is None, "every unmasked source pixel, including face, stays exact"
        assert rendered.getpixel((160, 128)) != source.getpixel((160, 128))


def test_video_handlers_render_in_process_and_record_warnings(client, no_queue, monkeypatch):
    from backend.app.routers import videos

    calls: list[dict] = []

    def fake_video(mode, **kw):
        calls.append({"mode": mode, **kw})
        kw["warnings"].append("offloaded")
        kw["out"].write_bytes(b"mp4")
        return kw["out"]

    persisted: dict = {}

    def fake_persist(src, **kw):
        persisted.update(kw, exists=src.is_file())
        return 41

    monkeypatch.setattr(pipelines, "generate_video", fake_video)
    monkeypatch.setattr(videos, "persist_video_file", fake_persist)
    params = videos.build_params("t2v", {"prompt": "waves", "seed": 3, "engine": "wan"})
    job = db.create_job("t2v", params)
    result = videos._t2v_handler(job.id, params, lambda *a, **k: None)
    assert result == {"asset_ids": [41]}
    assert calls[0]["mode"] == "t2v" and calls[0]["engine"] == "wan" and calls[0]["image"] is None
    assert persisted["exists"] and persisted["generator"] == "colab_wan:t2v"
    assert persisted["meta"]["warnings"] == ["offloaded"]
