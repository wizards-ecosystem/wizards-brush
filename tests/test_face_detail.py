"""Identity-preserving face detail: the face mask, the blend, which faces are
re-rendered, how strength maps to a few-step schedule, and who asks for it."""
from __future__ import annotations

import math

import pytest
from PIL import Image, ImageChops, ImageOps

from backend.app import db
from backend.app.generators import detailer, latent_start, local_image
from backend.app.generators.detailer import Region

KLEIN = "black-forest-labs/FLUX.2-klein-4B"


def _face(cx: float, cy: float, scale: float, tilt: float = 0.0) -> Region:
    """A frontal face's five YuNet landmarks around (cx, cy), rotated by `tilt` degrees."""
    template = ((-0.5, -0.4), (0.5, -0.4), (0.0, 0.05), (-0.38, 0.45), (0.38, 0.45))
    a = math.radians(tilt)
    marks = tuple((cx + scale * (x * math.cos(a) - y * math.sin(a)),
                   cy + scale * (x * math.sin(a) + y * math.cos(a))) for x, y in template)
    half = 1.25 * scale
    return Region((round(cx - half), round(cy - half * 1.1), round(cx + half),
                   round(cy + half * 1.1)), "face", marks)


def _full_mask(region: Region, size: tuple[int, int]) -> Image.Image:
    crop = detailer.face_crop(region.box, *size)
    mask, _kind = detailer.face_mask(region, crop)
    full = Image.new("L", size, 0)
    full.paste(mask, crop[:2])
    return full


def _pattern(size: int = 768) -> Image.Image:
    data = bytes((x * 7 + y * 13 + (x * y) % 31) % 256 for y in range(size) for x in range(size))
    return Image.frombytes("L", (size, size), data).convert("RGB")


# ---- the mask -----------------------------------------------------------------------------------
def test_the_face_mask_covers_the_features_and_not_hair_or_shoulders():
    region = _face(384, 384, 24)
    mask = _full_mask(region, (768, 768))
    for point in region.landmarks or ():
        assert mask.getpixel((round(point[0]), round(point[1]))) > 200
    assert mask.getpixel((384, 384 - 45)) == 0, "hair above the brow"
    assert mask.getpixel((384, 384 + 60)) == 0, "neck and shoulders"
    assert mask.getpixel((384 - 50, 384)) == 0, "beside the head"
    assert detailer.face_outline(region)[1] == "landmarks"


def _major_axis_from_vertical(mask: Image.Image) -> float:
    """Degrees between the mask's long axis and the vertical, from its second moments."""
    width = mask.width
    points = [(i % width, i // width, v) for i, v in enumerate(mask.getdata()) if v]
    total = sum(v for *_xy, v in points)
    mx = sum(x * v for x, _y, v in points) / total
    my = sum(y * v for _x, y, v in points) / total
    mu20 = sum((x - mx) ** 2 * v for x, _y, v in points) / total
    mu02 = sum((y - my) ** 2 * v for _x, y, v in points) / total
    mu11 = sum((x - mx) * (y - my) * v for x, y, v in points) / total
    return math.degrees(0.5 * math.atan2(2 * mu11, mu02 - mu20))


def test_a_tilted_head_gets_a_tilted_mask():
    upright = _full_mask(_face(384, 384, 30), (768, 768))
    tilted = _full_mask(_face(384, 384, 30, tilt=35), (768, 768))
    assert abs(_major_axis_from_vertical(upright)) < 3
    assert abs(_major_axis_from_vertical(tilted)) == pytest.approx(35, abs=6)


def test_landmarks_that_do_not_describe_a_face_fall_back_to_the_box():
    region = Region((300, 300, 360, 366), "face", ((0.0, 0.0),) * 5)
    outline, kind = detailer.face_outline(region)
    assert kind == "box"
    assert all(300 <= x <= 360 and 300 <= y <= 366 for x, y in outline)


def test_the_crop_is_square_around_the_face_and_inside_the_image():
    assert detailer.face_crop((370, 360, 430, 426), 768, 768) == (314, 307, 486, 479)
    left, top, right, bottom = detailer.face_crop((0, 700, 60, 766), 768, 768)
    assert (left, bottom) == (0, 768) and right - left == bottom - top == 172
    assert detailer.render_side(172) == 768 and detailer.render_side(1200) == 1024


# ---- the blend ----------------------------------------------------------------------------------
def test_pixels_outside_the_mask_are_bit_identical_after_a_pass(monkeypatch):
    source = _pattern()
    region = _face(300, 420, 24)
    monkeypatch.setattr(detailer, "find_regions", lambda *_a, **_k: [region])
    monkeypatch.setattr(local_image, "generate", lambda **kw: ImageOps.invert(kw["image"]))
    detail = detailer.refine(source, model="custom/sdxl", steps=30)
    assert detail.refined == 1
    mask = _full_mask(region, source.size)
    untouched = ImageChops.multiply(ImageChops.difference(detail.image, source).convert("L"),
                                    ImageOps.invert(mask).point(lambda v: 255 if v == 255 else 0))
    assert untouched.getbbox() is None
    inside = ImageChops.difference(detail.image, source).convert("L").crop(
        (290, 410, 310, 430))
    assert sum(inside.getdata()) / (20 * 20) > 32


def test_a_pass_records_its_crop_mask_and_schedule(monkeypatch):
    region = _face(384, 400, 24)
    seen: dict = {}
    monkeypatch.setattr(detailer, "find_regions", lambda *_a, **_k: [region])
    monkeypatch.setattr(local_image, "generate", lambda **kw: (seen.update(kw), kw["image"])[1])
    reference = Image.new("RGB", (512, 512), "white")
    detail = detailer.refine(_pattern(), model=KLEIN, steps=4, denoise=0.35, prompt="on a pier",
                             loras=[{"path": "mira.safetensors", "weight": 1.25}],
                             references=[reference])
    [record] = detail.regions
    assert seen["mode"] == "img2img"
    assert seen["strength"] == 0.25 and seen["steps"] == 4
    assert seen["references"] == [reference]
    assert seen["loras"] == [{"path": "mira.safetensors", "weight": 1.25}]
    assert seen["prompt"] == "highly detailed face, on a pier. Use the person from image 1."
    assert (seen["width"], seen["height"]) == (768, 768)
    assert record["mode"] == "img2img" and record["mask"] == "landmarks"
    assert record["steps_run"] == 1 and record["start_sigma"] == pytest.approx(0.739, abs=1e-3)
    assert record["references"] == 1 and record["mask_area"] > 0
    assert detail.record()["references"] == 1


def test_a_model_without_reference_conditioning_details_without_them(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(detailer, "find_regions", lambda *_a, **_k: [_face(384, 400, 24)])
    monkeypatch.setattr(local_image, "generate", lambda **kw: (seen.update(kw), kw["image"])[1])
    warnings: list[str] = []
    detailer.refine(_pattern(), model="custom/sdxl", steps=30,
                    references=[Image.new("RGB", (64, 64))], warnings=warnings)
    assert seen["mode"] == "img2img" and seen["references"] is None
    assert seen["strength"] == 0.35
    assert "Identity references were not used" in warnings[0]


# ---- which faces --------------------------------------------------------------------------------
def test_only_small_faces_are_re_rendered_and_the_rest_are_counted(monkeypatch):
    small, large = _face(200, 400, 24), _face(560, 300, 48)
    assert detailer.is_small_face(small.box, 768, 768)
    assert not detailer.is_small_face(large.box, 768, 768)
    monkeypatch.setattr(detailer, "find_regions", lambda *_a, **_k: [large, small])
    monkeypatch.setattr(local_image, "generate", lambda **kw: kw["image"])
    detail = detailer.refine(_pattern(), model="custom/sdxl", steps=30, faces="small")
    assert (detail.detected, detail.refined, detail.skipped_large) == (2, 1, 1)
    assert detail.regions[0]["box"] == list(small.box)
    every = detailer.refine(_pattern(), model="custom/sdxl", steps=30, faces="all")
    assert (every.refined, every.skipped_large) == (2, 0)
    with pytest.raises(ValueError, match="faces must be one of"):
        detailer.refine(_pattern(), model="custom/sdxl", faces="large")


def test_the_small_face_threshold_is_the_measured_one():
    assert detailer.is_small_face((0, 0, 62, 85), 768, 768)
    assert not detailer.is_small_face((0, 0, 86, 110), 768, 768)
    assert detailer.is_small_face((0, 0, 86, 110), 1024, 1024)


# ---- never another model on a character ---------------------------------------------------------
def test_a_character_is_never_re_rendered_by_another_model():
    assert detailer.choose_model("local/klein", default="local/turbo", adapters=[{"path": "a"}],
                                 identity=True) == ("local/klein", None)
    with pytest.raises(detailer.ModelSwitchRefused, match="character adapter"):
        detailer.choose_model(None, default="local/turbo", adapters=[{"path": "a"}],
                              identity=False)
    with pytest.raises(detailer.ModelSwitchRefused, match="identity references"):
        detailer.choose_model(None, default="local/turbo", adapters=[], identity=True)
    model, warning = detailer.choose_model(None, default="local/turbo", adapters=[],
                                           identity=False)
    assert model == "local/turbo" and warning and "no character adapter" in warning


# ---- strength on a few-step schedule ------------------------------------------------------------
@pytest.mark.parametrize(("strength", "kept", "sigmas"), [
    (0.1, 1, [0.739]),
    (0.35, 1, [0.739]),
    (0.5, 2, [0.8947, 0.739]),
    (0.6, 2, [0.8947, 0.739]),
    (0.75, 3, [0.9622, 0.8947, 0.739]),
    (1.0, 4, [1.0, 0.9622, 0.8947, 0.739]),
])
def test_strength_keeps_whole_steps_of_the_four_step_schedule(strength, kept, sigmas):
    start = latent_start.plan(4, strength, 768, 768)
    assert start.kept == kept
    assert list(start.sigmas) == pytest.approx(sigmas, abs=1e-4)
    assert start.effective_strength == kept / 4
    assert local_image.effective_step_count("img2img", 4, strength, KLEIN) == kept


def test_a_strength_never_rounds_to_zero_steps_and_zero_is_refused():
    assert latent_start.kept_steps(4, 0.01) == 1
    with pytest.raises(ValueError, match="strength"):
        latent_start.kept_steps(4, 0.0)
    assert latent_start.base_sigmas(4) == pytest.approx([1.0, 0.75, 0.5, 0.25])
    assert local_image.effective_step_count("inpaint", 4, 0.35, KLEIN) == 2


# ---- who asks for it ----------------------------------------------------------------------------
def test_the_faces_finish_reaches_the_small_face_pass(monkeypatch):
    from backend.app.routers.common import apply_image_post
    from backend.app.routers.images import common_params

    params = common_params({"prompt": "a knight", "finish": "faces"}, "image_local")
    assert (params["post_detail"], params["detail_faces"]) == (True, "small")
    assert "detail_faces" not in common_params({"prompt": "a knight"}, "image_local")
    seen: dict = {}
    monkeypatch.setattr(detailer, "refine", lambda img, **kw: (
        seen.update(kw), detailer.Detail(img, refined=1, detected=1))[1])
    monkeypatch.setattr("backend.app.generators.postprocess.restore_faces",
                        lambda img, **_k: img)
    _img, applied = apply_image_post(Image.new("RGB", (64, 64)), params,
                                     lambda *a, **k: None, seed=4, model="local/model")
    assert seen["faces"] == "small"
    assert applied[0]["faces"] == "small" and applied[0]["operation"] == "detail"


def test_face_restore_is_left_out_when_the_faces_belong_to_a_character(monkeypatch):
    """GFPGAN redraws a face toward a generic one, so it does not run over a
    face rendered from identity references or by the detail pass with the
    image's adapters; any other image is restored as before."""
    from backend.app.routers.common import apply_image_post

    restored: list[int] = []

    def restore(img, **_kw):
        restored.append(1)
        return img

    monkeypatch.setattr("backend.app.generators.postprocess.restore_faces", restore)
    monkeypatch.setattr(detailer, "refine", lambda img, **kw: detailer.Detail(
        img, refined=1, detected=1, regions=[{"box": [0, 0, 8, 8], "references": 0}]))
    blank = Image.new("RGB", (64, 64))

    def run(params, **kw):
        warnings: list[str] = []
        _img, applied = apply_image_post(blank, params, lambda *a, **k: None, seed=1,
                                         model="local/model", warnings=warnings, **kw)
        return applied, warnings

    applied, warnings = run({"post_face": True}, identity_images=[blank])
    assert "face_restored" not in applied and not restored
    assert warnings == ["Face restore did not run: this image's faces follow its identity "
                        "references, and face restore redraws faces without them. Run the "
                        "face_restore tool on the result to apply it anyway."]
    applied, warnings = run({"post_face": True, "post_detail": True,
                             "loras": [{"path": "trained/mira.safetensors", "weight": 1.0}]})
    assert "face_restored" not in applied and not restored
    assert "the detail pass rendered its faces with the image's adapters" in warnings[0]
    applied, warnings = run({"post_face": True, "post_detail": True})
    assert applied[-1] == "face_restored" and restored == [1] and not warnings
    applied, warnings = run({"post_face": True,
                             "loras": [{"path": "style.safetensors", "weight": 1.0}]})
    assert applied == ["face_restored"] and not warnings


def test_a_reference_edit_details_with_its_identity_references(client, no_queue, monkeypatch,
                                                                 tmp_path):
    from backend.app.routers.images import _local_edit_handler

    paths = []
    for name, colour in (("base", "red"), ("face", "blue"), ("outfit", "green")):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), colour).save(path)
        paths.append(str(path))
    seen: dict = {}
    monkeypatch.setattr(local_image, "generate", lambda **kw: Image.new("RGB", (64, 64)))
    monkeypatch.setattr(detailer, "refine", lambda img, **kw: (
        seen.update(kw), detailer.Detail(img, refined=1, detected=1))[1])
    job = db.create_job("image_edit_local", {})
    _local_edit_handler(job.id, {
        "prompt": "on a pier", "seed": 3, "steps": 4, "model_variant": "klein",
        "image_paths": paths, "post_detail": True, "detail_faces": "small",
        "loras": [{"path": "mira.safetensors", "weight": 1.0}],
        "reference_plan": [{"role": "base", "asset_id": 1, "index": 1},
                           {"role": "identity", "asset_id": 2, "index": 2},
                           {"role": "outfit", "asset_id": 3, "index": 3}],
    }, lambda *a, **k: None)
    assert [r.getpixel((0, 0)) for r in seen["references"]] == [(0, 0, 255)]
    assert seen["faces"] == "small" and seen["loras"][0]["path"] == "mira.safetensors"


def test_the_detail_tool_stores_its_identity_references_for_rerun(client, tmp_path):
    from backend.app.routers.tools import TOOLS

    face = tmp_path / "face.png"
    Image.new("RGB", (32, 32)).save(face)
    ref = db.add_asset("image", face, width=32, height=32)
    gone = db.add_asset("image", face, width=32, height=32)
    db.delete_assets([gone.id])
    source = db.add_asset("image", face, width=32, height=32, meta={
        "model": KLEIN, "reference_plan": [
            {"role": "base", "asset_id": 999, "index": 1},
            {"role": "identity", "asset_id": ref.id, "index": 2},
            {"role": "identity", "asset_id": gone.id, "index": 3}]})
    params = TOOLS["detail"].build(source, {"detail_faces": "small"})
    assert params["identity_paths"] == [str(face)]
    assert params["detail_faces"] == "small"
    assert TOOLS["detail"].build(source, {})["detail_faces"] == "all"
