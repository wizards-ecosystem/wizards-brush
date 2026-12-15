"""Face identity: OpenCV SFace embeddings of YuNet-detected, landmark-aligned faces.

Apache-2.0 weights from opencv_zoo, fetched on first use at pinned SHA-256.
InsightFace buffalo_l is not used (research-only weights). CLIP is the wrong
metric for a face. OpenCV and numpy are imported inside the functions that need
them.

SFace was trained on faces warped onto a fixed five-point template and fed as
raw 0-255 RGB, so every embedding goes through `FaceRecognizerSF.alignCrop` and
`FaceRecognizerSF.feature`, which are OpenCV's reference preprocessing. A face
without detector landmarks cannot be aligned, so it is never scored.
"""
from __future__ import annotations

import importlib.util
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from .. import log

logger = log.get("identity")

SFACE_URL = ("https://huggingface.co/opencv/face_recognition_sface/resolve/"
             "3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx")
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
SFACE_ID = "opencv/face_recognition_sface@2021dec"

YUNET_URL = ("https://huggingface.co/opencv/face_detection_yunet/resolve/"
             "main/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_ID = "opencv/face_detection_yunet@2023mar"
DETECTION_METHOD = f"{YUNET_ID}/2"

LICENSE = "Apache-2.0"
# OpenCV's published cosine threshold for SFace on aligned faces (its
# samples/dnn/face_detect.py). It is a general same-person bound, not one
# calibrated for any particular character.
SAME_PERSON_MIN = 0.363
MATTE = (128, 128, 128)
# YuNet's anchors stop at faces a few hundred pixels across: a close portrait at
# full resolution scores under its 0.9 cut-off. A second pass on a copy whose
# long side is this many pixels finds those, while the full-resolution pass
# keeps the small faces of a full-body shot.
DETECT_SIDE = 640
SAME_FACE_IOU = 0.3

_RECOGNIZER: dict[str, Any] = {"sface": None}
# OpenCV's dnn::Net is not thread-safe, and the profile scan, the identity
# validator and the edit handlers' check share one recognizer from different
# threads. Every network build and forward pass holds this lock.
_NETWORK = threading.RLock()
# Tests inject (source, output) -> score without downloading weights.
_COMPARE: Callable[[Image.Image, Image.Image], float | None] | None = None


@dataclass(frozen=True)
class Face:
    """One YuNet detection: box (x, y, w, h), five landmarks and confidence.

    Landmarks are YuNet's order: right eye, left eye, nose tip, right and left
    mouth corners, in image pixels.
    """
    box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    score: float

    @property
    def size(self) -> float:
        return min(self.box[2], self.box[3])

    def row(self) -> list[float]:
        """The 15-value detector row `FaceRecognizerSF.alignCrop` expects."""
        return [*self.box, *(v for point in self.landmarks for v in point), self.score]

    def scaled(self, factor: float) -> Face:
        return Face(box=(self.box[0] * factor, self.box[1] * factor,
                         self.box[2] * factor, self.box[3] * factor),
                    landmarks=tuple((x * factor, y * factor) for x, y in self.landmarks),
                    score=self.score)

    def overlap(self, other: Face) -> float:
        """Intersection over union of the two boxes."""
        ax, ay, aw, ah = self.box
        bx, by, bw, bh = other.box
        w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
        h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
        union = aw * ah + bw * bh - w * h
        return w * h / union if union > 0 else 0.0

    @classmethod
    def from_row(cls, row: Any) -> Face:
        values = [float(v) for v in row[:15]]
        points = tuple((values[4 + 2 * i], values[5 + 2 * i]) for i in range(5))
        return cls(box=(values[0], values[1], values[2], values[3]),
                   landmarks=points, score=values[14])


def unavailable_reason() -> str | None:
    if _COMPARE is not None:
        return None
    for module, name in (("cv2", "OpenCV"), ("numpy", "numpy")):
        if importlib.util.find_spec(module) is None:
            return (f"Face identity needs {name}, installed with the optional "
                    "processors by `make setup`.")
    return None


def as_rgb(img: Image.Image) -> Image.Image:
    """Upright RGB, with any transparency composited onto a neutral grey.

    A plain `convert("RGB")` would expose whatever colour a cutout stores under
    its transparent pixels, which the detector then reads as background.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        flat = Image.new("RGB", rgba.size, MATTE)
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return flat
    return img.convert("RGB")


def _weight(url: str, name: str, sha256: str) -> str:
    from .postprocess import download_weight

    return str(download_weight(url, name, sha256))


def _recognizer():
    with _NETWORK:
        if _RECOGNIZER["sface"] is None:
            import cv2

            _RECOGNIZER["sface"] = cv2.FaceRecognizerSF.create(
                _weight(SFACE_URL, SFACE_FILE, SFACE_SHA256), "")
        return _RECOGNIZER["sface"]


def _bgr(rgb: Image.Image):
    import numpy as np

    return np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])


def merge(full: list[Face], reduced: list[Face]) -> list[Face]:
    """One detection per face, strongest first.

    A face both passes found keeps its full-resolution detection, whose
    landmarks are the more precise; the reduced pass only adds faces the full
    pass missed.
    """
    kept = list(full)
    for face in sorted(reduced, key=lambda f: -f.score):
        if all(face.overlap(other) <= SAME_FACE_IOU for other in kept):
            kept.append(face)
    return sorted(kept, key=lambda f: -f.score)


def _detect_at(rgb: Image.Image, weights: str) -> list[Face]:
    import cv2

    bgr = _bgr(rgb)
    with _NETWORK:
        detector = cv2.FaceDetectorYN.create(weights, "", (rgb.width, rgb.height))
        detector.setInputSize((rgb.width, rgb.height))
        _retval, rows = detector.detect(bgr)
    return [] if rows is None else [Face.from_row(row) for row in rows]


def _unrotate(face: Face, angle: float, source: tuple[int, int],
              rotated: tuple[int, int]) -> Face | None:
    if (len(face.landmarks) != 5 or not all(math.isfinite(v) for v in face.row())
            or face.box[2] <= 0 or face.box[3] <= 0):
        return None
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def point(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - (rotated[0] - 1) / 2, y - (rotated[1] - 1) / 2
        return (cosine * dx - sine * dy + (source[0] - 1) / 2,
                sine * dx + cosine * dy + (source[1] - 1) / 2)

    landmarks = tuple(point(x, y) for x, y in face.landmarks)
    if any(not (0 <= x < source[0] and 0 <= y < source[1]) for x, y in landmarks):
        return None
    x, y, width, height = face.box
    corners = [point(px, py) for px in (x, x + width) for py in (y, y + height)]
    left = max(0.0, min(p[0] for p in corners))
    top = max(0.0, min(p[1] for p in corners))
    right = min(float(source[0]), max(p[0] for p in corners))
    bottom = min(float(source[1]), max(p[1] for p in corners))
    if right <= left or bottom <= top:
        return None
    return Face((left, top, right - left, bottom - top), landmarks, face.score)


def detect(img: Image.Image) -> list[Face]:
    """Full/reduced-resolution detections, with ±30° fallback when neither finds a face.

    Boxes and landmarks are in the upright source image's coordinates.
    """
    rgb = as_rgb(img)
    with _NETWORK:
        weights = _weight(YUNET_URL, YUNET_FILE, YUNET_SHA256)
    full = _detect_at(rgb, weights)
    long_side = max(rgb.size)
    candidates = [(rgb, 1.0)]
    if long_side > DETECT_SIDE:
        factor = DETECT_SIDE / long_side
        small = rgb.resize((max(1, round(rgb.width * factor)), max(1, round(rgb.height * factor))),
                           Image.Resampling.BILINEAR)
        full = merge(full, [face.scaled(1 / factor) for face in _detect_at(small, weights)])
        candidates.append((small, 1 / factor))
    if full:
        return sorted(full, key=lambda f: -f.score)
    for candidate, scale in candidates:
        tilted = []
        for angle in (-30, 30):
            rotated = candidate.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True,
                                       fillcolor=MATTE)
            for face in _detect_at(rotated, weights):
                if restored := _unrotate(face, angle, candidate.size, rotated.size):
                    tilted.append(restored.scaled(scale))
        if tilted:
            return merge([], tilted)
    return []


def embed(img: Image.Image, face: Face):
    """The L2-normalised SFace embedding of `face`, aligned on its landmarks."""
    import numpy as np

    bgr = _bgr(as_rgb(img))
    row = np.asarray(face.row(), dtype=np.float32)
    with _NETWORK:
        recognizer = _recognizer()
        aligned = recognizer.alignCrop(bgr, row)
        feature = np.asarray(recognizer.feature(aligned), dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(feature))
    if not np.isfinite(norm) or norm <= 0:
        return None
    return feature / norm


def compare(source: Image.Image, output: Image.Image) -> float | None:
    """Cosine similarity in [0, 1] between the strongest faces, or None if either is missing."""
    if _COMPARE is not None:
        return _COMPARE(source, output)
    if reason := unavailable_reason():
        raise RuntimeError(reason)
    embeddings = []
    for img in (source, output):
        faces = detect(img)
        if not faces or faces[0].size < 8:
            return None
        vector = embed(img, faces[0])
        if vector is None:
            return None
        embeddings.append(vector)
    import numpy as np

    return float(np.clip(np.dot(embeddings[0], embeddings[1]), 0.0, 1.0))
