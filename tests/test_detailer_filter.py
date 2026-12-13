"""Detection size filtering, as a fraction of the image rather than in pixels."""
from __future__ import annotations

from PIL import Image

from backend.app.generators.detailer import (
    MAX_REGION_FRACTION,
    MIN_REGION_FRACTION,
    _filter_by_size,
)


def box(x0, y0, w, h):
    return (x0, y0, x0 + w, y0 + h)


def test_the_same_face_is_judged_differently_at_different_resolutions():
    """The whole point. A 64px face is background clutter in a 2048px render and
    the subject in a 256px one — an absolute threshold cannot express that."""
    face = box(0, 0, 64, 64)
    assert _filter_by_size([face], 256, 256) == [face], "the subject"
    assert _filter_by_size([face], 2048, 2048) == [], "clutter"


def test_a_region_below_the_floor_is_dropped():
    tiny = box(0, 0, 10, 10)
    assert _filter_by_size([tiny], 1024, 1024) == []


def test_a_region_covering_the_whole_image_is_dropped():
    """Detailing the entire frame is just a second generation pass."""
    whole = box(0, 0, 1000, 1000)
    assert _filter_by_size([whole], 1024, 1024) == []


def test_a_large_but_not_total_region_is_kept():
    big = box(0, 0, 700, 700)
    assert _filter_by_size([big], 1024, 1024) == [big]


def test_a_wide_region_is_kept_if_only_one_axis_is_oversized():
    """A full-width band is not the whole image; both axes must exceed the cap."""
    band = box(0, 400, 1000, 200)
    assert _filter_by_size([band], 1024, 1024) == [band]


def test_results_are_largest_first_so_truncation_keeps_what_matters():
    small, medium, large = box(0, 0, 100, 100), box(0, 0, 300, 300), box(0, 0, 600, 600)
    got = _filter_by_size([small, large, medium], 1024, 1024)
    assert got == [large, medium, small]


def test_the_thresholds_are_fractions_not_pixels():
    assert 0 < MIN_REGION_FRACTION < 1
    assert 0 < MAX_REGION_FRACTION <= 1


def test_an_empty_detection_list_is_handled():
    assert _filter_by_size([], 1024, 1024) == []


def test_a_zero_sized_image_does_not_divide_by_zero():
    assert _filter_by_size([box(0, 0, 10, 10)], 0, 0) == []


def test_refine_uses_the_selected_models_recipe(monkeypatch):
    from backend.app.generators import detailer, local_image

    monkeypatch.setattr(detailer, "find_regions",
                        lambda *_a, **_kw: [detailer.Region(box(200, 200, 100, 100), "face")])
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return kwargs["image"]

    monkeypatch.setattr(local_image, "generate", fake_generate)
    detail = detailer.refine(
        Image.new("RGB", (768, 768)), prompt="portrait", negative="blurry",
        model="custom/sdxl", steps=30, guidance=3.5,
    )
    assert detail.refined == 1
    assert captured["steps"] == 30
    assert captured["guidance"] == 3.5
    assert captured["negative_prompt"] == "blurry"
    assert captured["model"] == "custom/sdxl"


def test_refine_keeps_the_jobs_adapters_and_sampler(monkeypatch):
    from backend.app.generators import detailer, local_image

    monkeypatch.setattr(detailer, "find_regions", lambda *_a, **_kw: [
        detailer.Region(box(100, 100, 100, 100), "face"),
        detailer.Region(box(400, 400, 100, 100), "face")])
    captured = {}

    def generate(**kw):
        captured.update(kw)
        kw["warnings"].append("These LoRAs were not applied: character (file is gone)")
        return kw["image"]

    monkeypatch.setattr(local_image, "generate", generate)
    loras = [{"path": "character.safetensors", "weight": 0.8}]
    warnings: list[str] = []
    detailer.refine(Image.new("RGB", (768, 768)), model="custom/sdxl", loras=loras,
                    sampler="euler", warnings=warnings)
    assert captured["loras"] == loras
    assert captured["sampler"] == "euler"
    assert warnings == ["These LoRAs were not applied: character (file is gone)"]


def test_a_hand_is_prompted_as_a_hand(monkeypatch):
    from backend.app.generators import detailer, local_image

    found = {"face": [box(100, 100, 120, 120)], "hand": [box(400, 400, 110, 110)]}
    monkeypatch.setattr(detailer, "find_regions", lambda _img, targets=("face",): [
        detailer.Region(b, t) for t in targets for b in found[t]])
    prompts: list[str] = []
    def generate(**kw):
        prompts.append(kw["prompt"])
        return kw["image"]

    monkeypatch.setattr(local_image, "generate", generate)
    detail = detailer.refine(Image.new("RGB", (768, 768)), prompt="a knight",
                             model="custom/sdxl", targets=("face", "hand"))
    assert detail.refined == 2
    assert sorted(prompts) == ["highly detailed face, a knight", "highly detailed hand, a knight"]


def _faces(monkeypatch, *found):
    from backend.app.generators import identity

    monkeypatch.setattr(identity, "detect", lambda img: list(found))


def _yunet(x, y, w, h, score=0.95):
    from backend.app.generators import identity

    return identity.Face(box=(x, y, w, h), landmarks=((0.0, 0.0),) * 5, score=score)


def test_faces_come_from_the_identity_detector_as_pixel_corners(monkeypatch):
    from backend.app.generators.detailer import detect_regions

    _faces(monkeypatch, _yunet(100.5, 120.2, 200.0, 240.0))
    assert detect_regions(Image.new("RGB", (1024, 1024))) == [(100, 120, 300, 360)]


def test_face_boxes_are_clamped_filtered_and_largest_first(monkeypatch):
    from backend.app.generators.detailer import detect_regions

    _faces(monkeypatch,
           _yunet(-40, -30, 200, 200),
           _yunet(500, 500, 400, 400),
           _yunet(10, 900, 8, 8),
           _yunet(600, 100, 300, 300, score=0.3))
    assert detect_regions(Image.new("RGB", (1024, 1024)), ("face",)) == [
        (500, 500, 900, 900), (0, 0, 160, 170)]


def test_no_face_target_means_no_face_detection(monkeypatch):
    from backend.app.generators import detailer, identity

    def refuse(_img):
        raise AssertionError("face detector ran")

    monkeypatch.setattr(detailer, "_hand_boxes", lambda img: [(100, 100, 300, 300)])
    monkeypatch.setattr(identity, "detect", refuse)
    assert detailer.detect_regions(Image.new("RGB", (1024, 1024)), ("hand",)) == [
        (100, 100, 300, 300)]


def test_a_missing_opencv_is_a_refusal_not_a_crash(monkeypatch):
    import pytest

    from backend.app.generators import identity
    from backend.app.generators.detailer import detect_regions
    from backend.app.generators.postprocess import ToolUnavailable

    def detect(_img):
        raise ModuleNotFoundError("No module named 'cv2'")

    monkeypatch.setattr(identity, "detect", detect)
    with pytest.raises(ToolUnavailable, match="OpenCV"):
        detect_regions(Image.new("RGB", (512, 512)))
