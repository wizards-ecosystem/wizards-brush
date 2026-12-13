"""Face identity: landmark-aligned SFace embeddings.

Everything here is synthetic: geometry is made up, no weights are fetched and
no photograph is read.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import textwrap

import pytest
from PIL import Image

from backend.app.generators import identity

LANDMARKS = ((40.0, 50.0), (72.0, 50.0), (56.0, 68.0), (43.0, 88.0), (69.0, 88.0))


def _face(size: float = 100.0, score: float = 0.95, x: float = 10.0) -> identity.Face:
    return identity.Face(box=(x, 12.0, size, size), landmarks=LANDMARKS, score=score)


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
