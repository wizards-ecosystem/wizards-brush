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
from PIL import Image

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
    separable = ev.calibrate([0.8, 0.7, 0.75], [0.1, 0.2, 0.3])
    assert separable["false_accept_rate"] == 0 and separable["false_reject_rate"] == 0
    assert 0.3 < separable["threshold"] <= 0.7
    overlap = ev.calibrate([0.9, 0.8, 0.5, 0.4], [0.6, 0.3, 0.2, 0.1])
    assert overlap["threshold"] == 0.4
    assert (overlap["false_accept_rate"], overlap["false_reject_rate"]) == (0.25, 0.0)
    strict = ev.calibrate([0.9, 0.8, 0.5, 0.4], [0.6, 0.3, 0.2, 0.1], max_false_accept=0.0)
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
