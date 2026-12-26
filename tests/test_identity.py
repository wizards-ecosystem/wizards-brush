"""Face identity: aligned embeddings and the reference-set statistics over them.

Everything here is synthetic: geometry and embeddings are made up, no weights
are fetched and no photograph is read.
"""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.app import identity_eval as ev
from backend.app.generators import identity

LANDMARKS = ((40.0, 50.0), (72.0, 50.0), (56.0, 68.0), (43.0, 88.0), (69.0, 88.0))


def _face(size: float = 100.0, score: float = 0.95, x: float = 10.0) -> identity.Face:
    return identity.Face(box=(x, 12.0, size, size), landmarks=LANDMARKS, score=score)


def _axis(i: int, dim: int = 8, lean: float = 0.0) -> list[float]:
    v = [lean] * dim
    v[i] += 1.0
    return v


def _near(base: list[float], wobble: int, amount: float = 0.05) -> list[float]:
    v = list(base)
    v[wobble] += amount
    return v


def test_face_row_round_trips_the_detector_layout():
    face = _face()
    row = face.row()
    assert len(row) == 15
    assert row[4:14] == [v for point in LANDMARKS for v in point]
    assert identity.Face.from_row(row) == face
    assert face.size == 100.0


def test_detections_from_both_passes_merge_into_one_per_face():
    full = _face(size=100, score=0.91)
    same_reduced = _face(size=96, score=0.97)
    missed = _face(size=300, score=0.93, x=400)
    assert identity.merge([full], [same_reduced, missed]) == [missed, full]
    doubled = _face().scaled(2.0)
    assert doubled.box == (20.0, 24.0, 200.0, 200.0)
    assert doubled.landmarks[0] == (80.0, 100.0)


@pytest.mark.parametrize("size", [(160, 120), (241, 83)])
@pytest.mark.parametrize("angle", [-30, 30])
def test_rotated_face_landmarks_return_to_the_original_pixels(size, angle):
    image = Image.new("RGB", size)
    points = ((70, 25), (100, 25), (85, 40), (75, 55), (95, 55))
    colours = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255))
    draw = ImageDraw.Draw(image)
    for (x, y), colour in zip(points, colours, strict=True):
        draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill=colour)
    rotated = image.rotate(angle, expand=True)
    landmarks = []
    for colour in colours:
        pixels = [(x, y) for y in range(rotated.height) for x in range(rotated.width)
                  if rotated.getpixel((x, y)) == colour]
        landmarks.append((sum(x for x, _ in pixels) / len(pixels),
                          sum(y for _, y in pixels) / len(pixels)))
    xs, ys = zip(*landmarks, strict=True)
    face = identity.Face((min(xs) - 10, min(ys) - 10,
                          max(xs) - min(xs) + 20, max(ys) - min(ys) + 20),
                         tuple(landmarks), 0.95)
    restored = identity._unrotate(face, angle, image.size, rotated.size)
    assert restored is not None
    for actual, expected in zip(restored.landmarks, points, strict=True):
        assert actual == pytest.approx(expected, abs=0.3)
    left, top, width, height = restored.box
    assert 0 <= left < left + width <= image.width
    assert 0 <= top < top + height <= image.height
    assert all(left <= px <= left + width and top <= py <= top + height
               for px, py in restored.landmarks)
    assert restored.score == face.score


@pytest.mark.parametrize("normal_pass", [0, 1])
def test_normal_detections_do_not_trigger_rotation(monkeypatch, normal_pass):
    calls = []
    face = _face()

    def detect_at(image, weights):
        calls.append(image.size)
        assert len(calls) <= 2
        return [face] if len(calls) - 1 == normal_pass else []

    monkeypatch.setattr(identity, "_weight", lambda *args: "weights.onnx")
    monkeypatch.setattr(identity, "_detect_at", detect_at)
    found = identity.detect(Image.new("RGB", (1000, 800)))
    assert calls == [(1000, 800), (640, 512)]
    assert found == [face if normal_pass == 0 else face.scaled(1000 / 640)]


def test_rotation_fallback_merges_detections_in_source_coordinates(monkeypatch):
    calls = []
    image = Image.new("RGB", (200, 200))

    def detect_at(rotated, weights):
        calls.append(rotated.size)
        if rotated.size == image.size:
            return []
        x, y = rotated.width / 2, rotated.height / 2
        return [identity.Face((x - 20, y - 30, 40, 60),
                              ((x - 8, y - 8), (x + 8, y - 8), (x, y),
                               (x - 6, y + 10), (x + 6, y + 10)),
                              0.93 if len(calls) == 2 else 0.96)]

    monkeypatch.setattr(identity, "_weight", lambda *args: "weights.onnx")
    monkeypatch.setattr(identity, "_detect_at", detect_at)
    [found] = identity.detect(image)
    assert len(calls) == 3
    assert found.score == 0.96
    assert found.landmarks[2] == pytest.approx((100, 100), abs=0.4)
    assert found.box[0] < 100 < found.box[0] + found.box[2]
    assert found.box[1] < 100 < found.box[1] + found.box[3]


def test_missing_faces_stay_missing_after_bounded_rotation_fallback(monkeypatch):
    calls = []

    def detect_at(image, weights):
        calls.append(image.size)
        return []

    monkeypatch.setattr(identity, "_weight", lambda *args: "weights.onnx")
    monkeypatch.setattr(identity, "_detect_at", detect_at)
    assert identity.detect(Image.new("RGB", (1000, 800))) == []
    assert len(calls) == 6


def test_a_large_tilted_portrait_needs_both_reduction_and_rotation(monkeypatch):
    calls = []
    image = Image.new("RGB", (1000, 800))
    reduced = (640, 512)
    rotated = Image.new("RGB", reduced).rotate(-30, expand=True).size
    face = identity.Face((350, 250, 100, 120),
                         ((370, 280), (410, 280), (390, 310), (375, 340), (405, 340)), 0.95)

    def detect_at(candidate, weights):
        calls.append(candidate.size)
        return [face] if candidate.size == rotated and len(calls) == 5 else []

    monkeypatch.setattr(identity, "_weight", lambda *args: "weights.onnx")
    monkeypatch.setattr(identity, "_detect_at", detect_at)
    [found] = identity.detect(image)
    expected = identity._unrotate(face, -30, reduced, rotated)
    assert expected is not None
    assert found == expected.scaled(1000 / 640)
    assert len(calls) == 6


@pytest.mark.parametrize("face", [
    identity.Face((0, 0, 10, 10), ((0, 0),) * 5, 0.95),
    identity.Face((70, 70, 10, 10), ((float("nan"), 70),) * 5, 0.95),
    identity.Face((70, 70, -10, 10), ((75, 75),) * 5, 0.95),
])
def test_rotated_padding_and_invalid_geometry_are_not_faces(face):
    assert identity._unrotate(face, 30, (100, 100), (138, 138)) is None


def test_a_missing_face_is_no_score_never_a_pass(monkeypatch):
    monkeypatch.setattr(identity, "unavailable_reason", lambda: None)
    monkeypatch.setattr(identity, "detect", lambda img: [])
    img = Image.new("RGB", (64, 64))
    assert identity.compare(img, img) is None


def test_transparency_is_matted_onto_grey_not_its_hidden_colour():
    cutout = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    assert identity.as_rgb(cutout).getpixel((0, 0)) == identity.MATTE


def test_alignment_uses_the_detector_landmarks_and_embeddings_are_unit_length():
    """Numeric check in a child process; CI needs no imaging stack."""
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numeric embedding check needs the optional imaging environment")
    code = textwrap.dedent('''
        import numpy as np
        from PIL import Image
        from backend.app.generators import identity

        landmarks = ((40.0, 50.0), (72.0, 50.0), (56.0, 68.0), (43.0, 88.0), (69.0, 88.0))
        face = identity.Face(box=(10.0, 12.0, 100.0, 100.0), landmarks=landmarks, score=0.9)
        rows = []

        class Recognizer:
            def alignCrop(self, bgr, row):
                assert bgr.dtype == np.uint8 and bgr.shape == (140, 120, 3)
                assert bgr.flags.c_contiguous
                rows.append(np.asarray(row).tolist())
                return np.full((112, 112, 3), int(row[4]) % 256, dtype=np.uint8)

            def feature(self, aligned):
                assert aligned.shape == (112, 112, 3)
                return (np.arange(128, dtype=np.float32) + aligned.mean())[None] * 3.0

        identity._RECOGNIZER["sface"] = Recognizer()
        identity.unavailable_reason = lambda: None
        identity.detect = lambda img: [face]
        image = Image.new("RGB", (120, 140), (90, 60, 30))
        first = identity.embed(image, face)
        second = identity.embed(image, face)
        assert first.shape == (128,)
        assert abs(float(np.linalg.norm(first)) - 1.0) < 1e-6
        assert np.array_equal(first, second)
        assert rows[0][4:14] == [v for point in landmarks for v in point]
        assert rows[0][:4] == list(face.box) and abs(rows[0][14] - 0.9) < 1e-6
        assert abs(identity.compare(image, image) - 1.0) < 1e-6
    ''')
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_every_caller_takes_turns_with_the_shared_face_networks():
    """OpenCV's dnn::Net is not thread-safe. The profile scan, the identity
    validator and the edit handlers' check all reach the same recognizer, so no
    two forward passes may overlap, and it is built once."""
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("the concurrency check needs numpy")
    code = textwrap.dedent('''
        import sys, threading, time, types
        import numpy as np
        from PIL import Image

        state = {"inside": 0, "most": 0, "built": 0}
        guard = threading.Lock()

        def enter():
            with guard:
                state["inside"] += 1
                state["most"] = max(state["most"], state["inside"])
            time.sleep(0.002)
            with guard:
                state["inside"] -= 1

        class Recognizer:
            def alignCrop(self, bgr, row):
                enter()
                return np.zeros((112, 112, 3), dtype=np.uint8)

            def feature(self, aligned):
                enter()
                return np.ones((1, 128), dtype=np.float32)

        class Detector:
            def setInputSize(self, size):
                pass

            def detect(self, bgr):
                enter()
                row = [10, 10, 60, 60, 25, 30, 45, 30, 35, 40, 28, 50, 42, 50, 0.95]
                return 1, np.array([row], dtype=np.float32)

        def build(*args):
            time.sleep(0.01)
            state["built"] += 1
            return Recognizer()

        cv2 = types.ModuleType("cv2")
        cv2.FaceRecognizerSF = types.SimpleNamespace(create=build)
        cv2.FaceDetectorYN = types.SimpleNamespace(create=lambda *a: Detector())
        sys.modules["cv2"] = cv2

        from backend.app.generators import identity
        identity._weight = lambda *args: "weights.onnx"
        image = Image.new("RGB", (96, 96), (90, 60, 30))
        face = identity.Face(box=(10.0, 10.0, 60.0, 60.0),
                             landmarks=((25.0, 30.0), (45.0, 30.0), (35.0, 40.0),
                                        (28.0, 50.0), (42.0, 50.0)), score=0.95)
        work = [lambda: identity.embed(image, face), lambda: identity.detect(image),
                lambda: identity.compare(image, image)]
        threads = [threading.Thread(target=work[n % 3]) for n in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert state["built"] == 1, state
        assert state["most"] == 1, state
    ''')
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_scan_flags_unscoreable_images_instead_of_scoring_them():
    img = Image.new("RGB", (8, 8))
    calls = []

    def embed(image, face):
        calls.append(face)
        return _axis(0)

    def run(faces, **kw):
        return ev.scan("x", img, min_face_px=48, detect=lambda _: faces, embed=embed, **kw)

    assert run([]).status == "no_face"
    small = run([_face(size=30)])
    assert small.status == "too_small" and small.face_px == 30 and small.embedding is None
    both = run([_face(score=0.9), _face(score=0.8, x=200)])
    assert both.status == "multiple_faces" and both.face_count == 2
    assert calls == []
    one = run([_face(score=0.9), _face(size=20, score=0.95)])
    assert one.status == "ok" and one.scored and one.face_count == 2 and one.confidence == 0.9
    assert calls == [_face(score=0.9)]
    lost = ev.scan("x", img, detect=lambda _: [_face()], embed=lambda i, f: None)
    assert lost.status == "unreadable" and not lost.scored


def test_distribution_uses_linear_percentiles():
    d = ev.distribution([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (d["n"], d["mean"], d["median"], d["min"], d["max"]) == (5, 3.0, 3.0, 1.0, 5.0)
    assert d["p25"] == 2.0 and d["p5"] == pytest.approx(1.2)
    assert ev.distribution([]) == {"n": 0}


def test_reference_summary_finds_the_member_that_disagrees():
    base = _axis(0)
    refs = [_near(base, i, 0.05 * i) for i in range(1, 7)] + [_axis(7)]
    labels = [f"r{i}" for i in range(len(refs))]
    summary = ev.reference_summary(refs, labels)
    assert summary["outliers"] == ["r6"]
    assert math.isclose(math.fsum(v * v for v in summary["centroid"]), 1.0, rel_tol=1e-5)
    loo = {e["label"]: e["similarity"] for e in summary["leave_one_out"]}
    assert loo["r6"] < 0.5 < min(v for k, v in loo.items() if k != "r6")
    assert summary["pairwise_distribution"]["n"] == len(refs) * (len(refs) - 1) // 2


def test_outliers_need_four_scores_and_survive_a_zero_mad():
    assert ev.outliers([0.9, 0.1, 0.9]) == []
    assert ev.outliers([0.9, 0.9, 0.9, 0.9, 0.2]) == [4]
    assert ev.outliers([0.9, 0.9, 0.9, 0.9]) == []


def test_candidates_tell_a_near_copy_from_general_agreement():
    refs = [_axis(0, lean=0.5), _axis(1, lean=0.5), _axis(2, lean=0.5)]
    copy, general = _axis(1, lean=0.5), [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    rows = ev.candidate_scores(refs, ["a", "b", "c"], [copy, general])
    assert rows[0]["nearest_reference"] == "b" and rows[0]["nearest_similarity"] == 1.0
    assert rows[0]["near_copy"] is True and rows[0]["nearest_margin"] > 0
    assert rows[1]["near_copy"] is False
    assert rows[1]["centroid_similarity"] > rows[0]["centroid_similarity"]


def test_calibration_reports_what_it_achieved_on_this_data():
    _, separable = ev.calibrate([0.8, 0.7, 0.75], [0.1, 0.2, 0.3])
    assert separable["false_accept_rate"] == 0 and separable["false_reject_rate"] == 0
    assert 0.3 < separable["threshold"] <= 0.7
    _, overlap = ev.calibrate([0.9, 0.8, 0.5, 0.4], [0.6, 0.3, 0.2, 0.1])
    assert overlap["threshold"] == 0.4
    assert (overlap["false_accept_rate"], overlap["false_reject_rate"]) == (0.25, 0.0)
    _, strict = ev.calibrate([0.9, 0.8, 0.5, 0.4], [0.6, 0.3, 0.2, 0.1], max_false_accept=0.0)
    assert strict["threshold"] == 0.8 and strict["false_reject_rate"] == 0.5
    with pytest.raises(ValueError):
        ev.calibrate([0.5], [])


def test_rank_correlation():
    assert ev.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert ev.rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert ev.rank_correlation([1, 2], [1, 2]) is None
    assert ev.rank_correlation([1, 1, 1], [1, 2, 3]) is None


def _scanned(label, vector, face_px=100.0):
    return ev.FaceScan(label, "ok", face_count=1, face_px=face_px, confidence=0.9,
                       box=(0.0, 0.0, face_px, face_px), embedding=vector)


def test_report_invents_no_threshold_without_impostors():
    refs = [_scanned(f"r{i}", _near(_axis(0), i)) for i in range(1, 5)]
    cands = [_scanned("c1", _near(_axis(0), 5)), ev.FaceScan("c2", "no_face")]
    out = ev.report(refs, cands)
    assert out["threshold"] is None and "impostor" in out["threshold_note"]
    assert out["candidates"]["status_counts"] == {"ok": 1, "no_face": 1}
    images = {e["label"]: e for e in out["candidates"]["images"]}
    assert "centroid_similarity" in images["c1"] and "centroid_similarity" not in images["c2"]


def test_report_calibrates_against_impostors_and_marks_candidates():
    refs = [_scanned(f"r{i}", _near(_axis(0), i)) for i in range(1, 6)]
    fakes = [_scanned(f"i{i}", _axis(i)) for i in range(1, 5)] + [ev.FaceScan("i9", "too_small")]
    cands = [_scanned("same", _near(_axis(0), 6)), _scanned("other", _axis(6))]
    out = ev.report(refs, cands, fakes)
    assert out["threshold"]["false_accept_rate"] == 0 and out["threshold"]["impostors"] == 4
    accepted = {e["label"]: e["accepted"] for e in out["candidates"]["images"]}
    assert accepted == {"same": True, "other": False}
    assert len(out["impostors"]["images"]) == 5


def test_report_uses_unrounded_scores_and_cutoff_for_candidate_decisions():
    a = math.sqrt((1 + 0.50004) / 2)
    b = math.sqrt(1 - a * a)
    refs = [_scanned("r1", (a, b)), _scanned("r2", (a, -b))]

    def at(label, x):
        return _scanned(label, (x, math.sqrt(1 - x * x)))

    impostor = at("impostor", 0.50002)
    candidates = [at("below", 0.49998), impostor, ev.FaceScan("missing", "no_face"),
                  at("just above", 0.500045), at("above", 0.50006)]
    out = ev.report(refs, candidates, [impostor], max_false_accept=0.0)
    threshold = out["threshold"]
    assert threshold["threshold"] == 0.5
    assert (threshold["genuine"], threshold["impostors"]) == (2, 1)
    assert (threshold["false_accept_rate"], threshold["false_reject_rate"]) == (0.0, 0.0)
    by_label = {row["label"]: row for row in out["candidates"]["images"]}
    assert "accepted" not in by_label["missing"]
    assert [(by_label[label]["centroid_similarity"], by_label[label]["accepted"])
            for label in ("below", "impostor", "just above", "above")] == [
        (0.5, False), (0.5, False), (0.5, True), (0.5001, True)]


def test_report_needs_two_references():
    out = ev.report([_scanned("r", _axis(0))], [_scanned("c", _axis(0))])
    assert out["references"]["summary"] is None and "candidates" not in out


def test_report_script_reads_lists_and_keeps_reports_out_of_the_repo(tmp_path, capsys):
    from scripts import identity_report

    (tmp_path / "a.png").touch()
    listing = tmp_path / "refs.txt"
    listing.write_text("# references\na.png\n\n/abs/b.jpg\n")
    assert identity_report.expand([str(listing), str(tmp_path / "c.webp")]) == [
        tmp_path / "a.png", Path("/abs/b.jpg").resolve(), tmp_path / "c.webp"]
    inside = identity_report.ROOT / "identity-report.json"
    with pytest.raises(SystemExit):
        identity_report.main(["--references", str(listing), "--out", str(inside)])
    assert "inside the repository" in capsys.readouterr().err
    assert not inside.exists()
