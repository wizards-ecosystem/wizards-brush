"""ADetailer-style auto-detailer: detect faces/hands, re-render each region at low
denoise with the model that made the image, and blend it back.

Faces are found by the YuNet detector the identity checks use
(`identity.detect`, OpenCV, CPU); hands by mediapipe's hand landmarker, via the
optional [detailer] extra. A face is re-rendered by image-to-image on a crop
around it, so its pose and lighting come from the source pixels, and blended
back through a mask built from its five landmarks that covers the face and not
the hair or shoulders. A model that has an identity adapter on its face keeps
it: the pass runs the same model with the same adapters, and on a family that
takes reference images with the image's identity references too. Hands keep the
square masked inpaint. Every pass runs the local pipeline, so it serializes
under GPU_LOCK like every other local GPU op.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

from .. import log
from .postprocess import ToolUnavailable

logger = log.get("detailer")

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in pixels
Point = tuple[float, float]

_MIN_CONFIDENCE = 0.5
_DILATE = 0.30          # grow each detection box by 30% per side

# Size limits as a FRACTION of the image, not in pixels.
#
# "Too small to be worth detailing" is a relative judgement. An absolute pixel
# threshold silently changes meaning the moment the user changes resolution: a
# 64px face is background clutter in a 2048px render and the whole subject in a
# 256px one. Filtering by fraction keeps the intent stable across every tier.
# 5% of a side is roughly 50px at a 1024px output, which is about where a detail
# pass stops having enough signal to improve anything: the region is cropped,
# upscaled and re-diffused, and below that there is nothing to refine.
MIN_REGION_FRACTION = 0.05
MAX_REGION_FRACTION = 0.90   # larger than 90%: this is the whole image
_CROP_MIN = 512         # never inpaint a crop smaller than this
_CROP_RENDER = 768      # upscale the crop to this size for the refine pass
_FEATHER_PX = 24        # gaussian feather on the paste mask

# A face whose box side is below this fraction of sqrt(image area) is "small".
# Measured 2026-12-13 on FLUX.2 klein 4B with a trained character adapter at
# 768 px, by the longer side of the face box: faces of 69-85 px scored 0.52-0.55
# likeness and looked less like the character, faces from 110 px scored
# 0.58-0.79. The threshold sits between them (96 px at 768).
SMALL_FACE_FRACTION = 0.125
DETAIL_FACES = ("small", "all")
# The face crop is this many face-box sides across (0.8 of a side of context
# on each side), rendered at the model's working size.
FACE_CROP_SCALE = 2.6
FACE_RENDER_MIN = 768
FACE_RENDER_MAX = 1024


class ModelSwitchRefused(ValueError):
    """The detail pass would have to run another model over a character's face."""


@dataclass(frozen=True)
class Region:
    box: Box
    target: str
    landmarks: tuple[Point, ...] | None = None


@dataclass
class Detail:
    """A detail pass: the image and the account of what ran."""

    image: Image.Image
    refined: int = 0
    skipped_large: int = 0
    detected: int = 0
    regions: list[dict[str, Any]] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        out: dict[str, Any] = {"regions": self.refined, "detected": self.detected,
                               "skipped_large": self.skipped_large,
                               "references": max((r["references"] for r in self.regions),
                                                 default=0)}
        if self.regions:
            out["passes"] = self.regions
        return out


def detect_regions(img: Image.Image, targets: tuple[str, ...] = ("face",)) -> list[Box]:
    """Pixel boxes for the requested targets ('face', 'hand'), confidence-filtered,
    size-filtered and largest first."""
    return [r.box for r in find_regions(img, targets)]


def find_regions(img: Image.Image, targets: tuple[str, ...] = ("face",)) -> list[Region]:
    """`detect_regions` with each face's landmarks kept."""
    w, h = img.size
    found: list[Region] = []
    if "face" in targets:
        found.extend(_face_regions(img))
    if "hand" in targets:
        found.extend(Region(b, "hand") for b in _hand_boxes(img))
    clamped = [Region(_clamp_box(r.box, w, h), r.target, r.landmarks) for r in found]
    kept = set(_filter_by_size([r.box for r in clamped], w, h))
    regions = [r for r in clamped if r.box in kept]
    return sorted(regions, key=lambda r: _area(r.box), reverse=True)


def _face_regions(img: Image.Image) -> list[Region]:
    from . import identity

    try:
        faces = identity.detect(img)
    except ImportError as e:
        raise ToolUnavailable(
            "Auto-detail face detection needs OpenCV. "
            "Re-run `make setup` to install project-local optional processors."
        ) from e
    regions: list[Region] = []
    for face in faces:
        if face.score >= _MIN_CONFIDENCE:
            x, y, bw, bh = face.box
            regions.append(Region((int(x), int(y), int(x + bw), int(y + bh)), "face",
                                  tuple(face.landmarks) or None))
    return regions


def _hand_boxes(img: Image.Image) -> list[Box]:
    try:
        import mediapipe as mp
        import numpy as np
    except Exception as e:
        raise ToolUnavailable(
            "Auto-detail hand detection needs the 'detailer' extra (mediapipe). "
            "Re-run `make setup` to install project-local optional processors."
        ) from e

    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    boxes: list[Box] = []
    with mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=4,
            min_detection_confidence=_MIN_CONFIDENCE) as det:
        res = det.process(rgb)
        for lm in res.multi_hand_landmarks or []:
            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]
            boxes.append((int(min(xs) * w), int(min(ys) * h),
                          int(max(xs) * w), int(max(ys) * h)))
    return boxes


def _area(b: Box) -> int:
    return (b[2] - b[0]) * (b[3] - b[1])


def _filter_by_size(boxes: list[Box], w: int, h: int) -> list[Box]:
    """Drop detections that are too small or too large to be worth a pass.

    Sorted largest-first so that when `max_regions` truncates the list, the
    regions that survive are the ones most visible in the output.
    """
    kept: list[Box] = []
    for b in boxes:
        fw, fh = (b[2] - b[0]) / max(1, w), (b[3] - b[1]) / max(1, h)
        if fw < MIN_REGION_FRACTION or fh < MIN_REGION_FRACTION:
            continue
        if fw > MAX_REGION_FRACTION and fh > MAX_REGION_FRACTION:
            continue
        kept.append(b)
    if len(kept) != len(boxes):
        logger.debug("detailer: %d region(s) detected, %d worth refining",
                     len(boxes), len(kept))
    return sorted(kept, key=_area, reverse=True)


def is_small_face(box: Box, w: int, h: int) -> bool:
    """Whether a face box is small enough that its model rendered it poorly."""
    side = max(box[2] - box[0], box[3] - box[1])
    return side < SMALL_FACE_FRACTION * math.sqrt(max(1, w * h))


def _clamp_box(b: Box, w: int, h: int) -> Box:
    x0, y0, x1, y1 = b
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def _expand_box(b: Box, w: int, h: int) -> Box:
    """Dilate by _DILATE per side, enforce a square >= _CROP_MIN, snap to /16."""
    x0, y0, x1, y1 = b
    bw, bh = x1 - x0, y1 - y0
    cx, cy = x0 + bw / 2, y0 + bh / 2
    side = max(bw, bh) * (1 + 2 * _DILATE)
    side = max(side, _CROP_MIN)
    side = min(side, min(w, h))  # can't crop beyond the image
    side = max(16, (int(side) // 16) * 16)  # floor — rounding UP past min(w,h) would zero-pad the crop
    x0 = int(min(max(0, cx - side / 2), w - side))
    y0 = int(min(max(0, cy - side / 2), h - side))
    return x0, y0, x0 + side, y0 + side


def face_crop(b: Box, w: int, h: int) -> Box:
    """A square FACE_CROP_SCALE face sides across, centred on the face and kept
    inside the image (shifted at an edge, never padded)."""
    x0, y0, x1, y1 = b
    side = round(FACE_CROP_SCALE * max(x1 - x0, y1 - y0))
    side = max(16, min(side, w, h))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = round(min(max(0.0, cx - side / 2), w - side))
    top = round(min(max(0.0, cy - side / 2), h - side))
    return left, top, left + side, top + side


def render_side(crop_side: int) -> int:
    """The working size a crop is re-rendered at: upscaled to at least
    FACE_RENDER_MIN, never past FACE_RENDER_MAX, a multiple of 16."""
    side = min(FACE_RENDER_MAX, max(FACE_RENDER_MIN, crop_side))
    return side // 16 * 16


def _hull(points: Sequence[Point]) -> list[Point]:
    """Convex hull, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return list(pts)

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def face_outline(region: Region) -> tuple[list[Point], str]:
    """The face's mask outline in image pixels and how it was built.

    From landmarks: the convex hull of the eyes, nose tip and mouth corners plus
    a brow point above each eye and a chin point below the mouth, along the
    face's own eye-to-mouth axis so a tilted head keeps a tilted mask, then grown
    outward from its centre by 0.35 of the face scale (the larger of the eye
    distance and the eye-to-mouth distance). Without usable
    landmarks, an ellipse inside the detector box.
    """
    x0, y0, x1, y1 = region.box
    side = max(1, max(x1 - x0, y1 - y0))
    marks = region.landmarks
    if marks is not None and len(marks) == 5:
        r_eye, l_eye, nose, r_mouth, l_mouth = marks
        eyes = ((r_eye[0] + l_eye[0]) / 2, (r_eye[1] + l_eye[1]) / 2)
        mouth = ((r_mouth[0] + l_mouth[0]) / 2, (r_mouth[1] + l_mouth[1]) / 2)
        span = math.dist(eyes, mouth)
        scale = max(math.dist(r_eye, l_eye), span)
        inside = all(x0 - side / 2 <= x <= x1 + side / 2 and y0 - side / 2 <= y <= y1 + side / 2
                     for x, y in marks)
        if scale >= 0.15 * side and span > 0 and inside:
            down = ((mouth[0] - eyes[0]) / span, (mouth[1] - eyes[1]) / span)
            brow = 0.4 * scale
            chin = 0.45 * scale
            points = [r_eye, l_eye, nose, r_mouth, l_mouth,
                      (r_eye[0] - down[0] * brow, r_eye[1] - down[1] * brow),
                      (l_eye[0] - down[0] * brow, l_eye[1] - down[1] * brow),
                      (mouth[0] + down[0] * chin, mouth[1] + down[1] * chin)]
            hull = _hull(points)
            cx = sum(p[0] for p in hull) / len(hull)
            cy = sum(p[1] for p in hull) / len(hull)
            grow = 0.35 * scale
            outline = []
            for px, py in hull:
                d = math.hypot(px - cx, py - cy) or 1.0
                outline.append((px + (px - cx) / d * grow, py + (py - cy) / d * grow))
            return outline, "landmarks"
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = 0.42 * (x1 - x0), 0.46 * (y1 - y0)
    steps = 32
    return [(cx + rx * math.cos(2 * math.pi * i / steps),
             cy + ry * math.sin(2 * math.pi * i / steps)) for i in range(steps)], "box"


def feather_radius(region: Region) -> float:
    x0, y0, x1, y1 = region.box
    return max(2.0, 0.06 * max(x1 - x0, y1 - y0))


def face_mask(region: Region, crop: Box) -> tuple[Image.Image, str]:
    """The feathered blend mask for a face, in `crop`'s coordinates."""
    outline, kind = face_outline(region)
    left, top, right, bottom = crop
    mask = Image.new("L", (right - left, bottom - top), 0)
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in outline], fill=255)
    return mask.filter(ImageFilter.GaussianBlur(feather_radius(region))), kind


def paste(base: Image.Image, rendered: Image.Image, crop: Box, mask: Image.Image) -> Image.Image:
    """`base` with `rendered` (any size) scaled into `crop` through `mask`.
    Where the mask is 0 the result is `base`'s pixels, bit for bit."""
    left, top, right, bottom = crop
    out = base.copy()
    out.paste(rendered.convert(base.mode).resize((right - left, bottom - top),
                                                 Image.Resampling.LANCZOS),
              (left, top), mask)
    return out


def mask_area(mask: Image.Image) -> int:
    return sum(count for value, count in enumerate(mask.histogram()) if value)


def choose_model(source: str | None, *, default: str, adapters: Sequence[Any],
                 identity: bool) -> tuple[str, str | None]:
    """(the model the detail pass runs, a warning when it is not the image's own).

    `source` is the model that made the image when this install can run it.
    Otherwise the default model would re-render the face, which turns a
    character made with an adapter or identity references into a stranger, so
    that is refused; an image with neither runs the default and says so.
    """
    from ..modelprobe import short_name

    if source:
        return source, None
    if adapters or identity:
        why = "a character adapter" if adapters else "identity references"
        raise ModelSwitchRefused(
            f"the model that made this image does not run here, and re-rendering a face "
            f"made with {why} on {short_name(default)} would replace the character's face")
    return default, (f"The detail pass ran on {short_name(default)}: the model that made "
                     "this image does not run here, and the image carries no character "
                     "adapter or identity reference.")


def _face_pass(model: str) -> tuple[str, bool, int | None]:
    """(mode, whether it takes references, reference limit) for a face on `model`."""
    from ..engine.families import Operation
    from ..engine.identify import for_model, refusal

    identified = for_model(model)
    if identified.allows(Operation.IMAGE_TO_IMAGE):
        spec = identified.spec
        takes = bool(spec is not None and spec.latent_start)
        return "img2img", takes, spec.max_reference_images if spec is not None else None
    if identified.allows(Operation.INPAINT):
        return "inpaint", False, None
    raise ValueError(refusal(identified, Operation.IMAGE_TO_IMAGE))


def _peak_only(source: dict[str, float], target: dict[str, float] | None) -> None:
    if target is None:
        return
    for name, value in source.items():
        if name.startswith("peak_"):
            target[name] = max(float(target.get(name, 0.0)), float(value))


def refine(
    img: Image.Image, *, prompt: str = "", negative: str = "", denoise: float = 0.35,
    targets: tuple[str, ...] = ("face",), max_regions: int = 4, seed: int = 0,
    model: str | None = None, steps: int | None = None, guidance: float | None = None,
    loras: list[dict] | None = None, sampler: str = "default",
    references: Sequence[Image.Image] | None = None, faces: str = "all",
    warnings: list[str] | None = None,
    metrics: dict[str, float] | None = None,
    progress_cb: Callable[..., None] | None = None,
) -> Detail:
    """Detect regions and re-render each at low denoise with `model`.

    `loras` and `sampler` are the ones the image was made with: the region is
    re-rendered by the same model, and without its adapters a character LoRA's
    face would be replaced by the base model's. `references` are the image's
    identity references, conditioning each face on a family that takes them.
    `faces="small"` leaves a face at or above SMALL_FACE_FRACTION as it is.
    """
    from . import local_image, variants

    if faces not in DETAIL_FACES:
        raise ValueError(f"faces must be one of {', '.join(DETAIL_FACES)}, got {faces!r}")
    model = model or local_image.resolve_model(None)
    recipe = variants.by_repo(model)
    steps = max(1, int(steps if steps is not None else recipe.refine_steps if recipe else 12))
    guidance = float(guidance if guidance is not None else recipe.guidance if recipe else 1.0)

    found = [r for target in targets for r in find_regions(img, (target,))]
    found.sort(key=lambda r: _area(r.box), reverse=True)
    w, h = img.size
    detail = Detail(img, detected=len(found))
    if faces == "small":
        large = [r for r in found if r.target == "face" and not is_small_face(r.box, w, h)]
        detail.skipped_large = len(large)
        found = [r for r in found if r not in large]
    found = found[:max_regions]
    logger.info("detail: %d region(s) found, %d face(s) left as they are, %d to refine",
                detail.detected, detail.skipped_large, len(found))
    if not found:
        return detail

    out = img.convert("RGB").copy()
    region_warnings: list[str] = []
    face_mode: tuple[str, bool, int | None] | None = None
    for n, region in enumerate(found):
        if progress_cb:
            progress_cb(n / len(found), f"detailing region {n + 1}/{len(found)}")
        region_prompt = ", ".join(x for x in (f"highly detailed {region.target}", prompt) if x)
        region_metrics: dict[str, float] = {}
        if region.target == "face":
            face_mode = face_mode or _face_pass(model)
            out, record = _refine_face(
                out, region, face_mode, prompt=region_prompt, negative=negative, steps=steps,
                guidance=guidance, seed=seed + n, model=model, loras=list(loras or []),
                sampler=sampler, references=list(references or []), denoise=denoise,
                warnings=region_warnings, metrics=region_metrics)
        else:
            out, record = _refine_square(
                out, region, prompt=region_prompt, negative=negative, steps=steps,
                guidance=guidance, seed=seed + n, model=model, loras=list(loras or []),
                sampler=sampler, denoise=denoise, warnings=region_warnings,
                metrics=region_metrics)
        _peak_only(region_metrics, metrics)
        detail.regions.append(record)

    if progress_cb:
        progress_cb(1.0, "detail regions complete")
    if warnings is not None:
        warnings.extend(dict.fromkeys(t for t in region_warnings if t not in warnings))
    detail.image = out
    detail.refined = len(found)
    logger.info("refined %d region(s)", detail.refined)
    return detail


def _refine_face(
    out: Image.Image, region: Region, face_mode: tuple[str, bool, int | None], *,
    prompt: str, negative: str, steps: int, guidance: float, seed: int, model: str,
    loras: list[dict], sampler: str, references: list[Image.Image], denoise: float,
    warnings: list[str], metrics: dict[str, float],
) -> tuple[Image.Image, dict[str, Any]]:
    from .. import edit_prompt
    from ..engine.identify import family_key
    from . import local_image

    mode, takes_refs, limit = face_mode
    w, h = out.size
    crop = face_crop(region.box, w, h)
    side = render_side(crop[2] - crop[0])
    mask, kind = face_mask(region, crop)
    refs = references[:limit] if takes_refs and limit is not None else (
        references if takes_refs else [])
    if references and not takes_refs:
        warnings.append("Identity references were not used by the detail pass: this model "
                        "re-renders a face without reference images.")
    if refs:
        plan = [{"role": "identity", "index": i + 1} for i in range(len(refs))]
        prompt = edit_prompt.compose(prompt, plan, {}, family_key(model))
    record: dict[str, Any] = {"target": "face", "box": list(region.box), "crop": list(crop),
                              "render": side, "mode": mode, "mask": kind,
                              "mask_area": mask_area(mask), "references": len(refs),
                              "denoise": denoise}
    if mode == "img2img" and takes_refs:
        from .latent_start import plan as start_plan

        start = start_plan(steps, denoise, side, side)
        strength = start.effective_strength
        record.update(start.record())
    else:
        strength = max(0.1, min(denoise, 0.9))
        record.update(strength=strength, steps=steps,
                      steps_run=local_image.effective_step_count(mode, steps, strength, model))
    logger.info("detail face %s: crop %s rendered at %d, %s mask over %d px, %d reference(s), "
                "%s strength %.3f", list(region.box), list(crop), side, kind,
                record["mask_area"], len(refs), mode, strength)
    image = out.crop(crop).resize((side, side), Image.Resampling.LANCZOS)
    rendered = local_image.generate(
        mode=mode, prompt=prompt, negative_prompt=negative, steps=steps, guidance=guidance,
        seed=seed, width=side, height=side, image=image,
        mask=Image.new("L", (side, side), 255) if mode == "inpaint" else None,
        strength=strength, model=model, loras=loras, sampler=sampler,
        references=refs or None, progress_cb=None, warnings=warnings, metrics=metrics)
    return paste(out, rendered, crop, mask), record


def _refine_square(
    out: Image.Image, region: Region, *, prompt: str, negative: str, steps: int,
    guidance: float, seed: int, model: str, loras: list[dict], sampler: str,
    denoise: float, warnings: list[str], metrics: dict[str, float],
) -> tuple[Image.Image, dict[str, Any]]:
    from . import local_image

    w, h = out.size
    x0, y0, x1, y1 = _expand_box(region.box, w, h)
    side = x1 - x0
    strength = max(0.1, min(denoise, 0.9))
    crop = out.crop((x0, y0, x1, y1)).resize((_CROP_RENDER, _CROP_RENDER),
                                             Image.Resampling.LANCZOS)
    # Full-white mask: the whole (already tight) crop is re-rendered at low
    # denoise; the feather below blends it back seamlessly.
    refined = local_image.generate(
        mode="inpaint", prompt=prompt, negative_prompt=negative,
        steps=steps, guidance=guidance, seed=seed,
        width=_CROP_RENDER, height=_CROP_RENDER,
        image=crop, mask=Image.new("L", (_CROP_RENDER, _CROP_RENDER), 255),
        strength=strength, model=model, loras=loras, sampler=sampler, progress_cb=None,
        warnings=warnings, metrics=metrics,
    )
    paste_mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(paste_mask).rectangle(
        (_FEATHER_PX, _FEATHER_PX, side - _FEATHER_PX, side - _FEATHER_PX), fill=255)
    # Sigma must decay before the crop boundary. sigma=pad left ~22% of the
    # refined square visible at the edge; pad/3 is below 1% there.
    paste_mask = paste_mask.filter(ImageFilter.GaussianBlur(_FEATHER_PX / 3))
    record = {"target": region.target, "box": list(region.box), "crop": [x0, y0, x1, y1],
              "render": _CROP_RENDER, "mode": "inpaint", "mask": "square",
              "mask_area": mask_area(paste_mask), "references": 0, "denoise": denoise,
              "strength": strength, "steps": steps,
              "steps_run": local_image.effective_step_count("inpaint", steps, strength, model)}
    return paste(out, refined, (x0, y0, x1, y1), paste_mask), record
