"""The default technical pass: measurements every new image gets.

Each check measures one thing with a stated meaning and reports the number. The
warning bounds are heuristics chosen to flag only extremes; the docstrings
say where each came from. Sharpness, exposure and the perceptual hash are pure
Pillow. Faces are YuNet detections through `generators.identity` (OpenCV,
imported there and only when a check runs). Identity is a learned similarity,
so its tier is `estimate`.

Hands, anatomy, skin texture and text legibility are not checked here: no
licensed, validated detector for them exists, and small vision-language
models are near chance at it.
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from PIL import Image, ImageMath

from . import Region, Result, Status, ValidationContext, register

# Below this many pixels across, a face spans fewer than 8x8 latent cells of an
# SD-family VAE (downsampling factor 8), so eyes and mouth get one or two cells
# each. A heuristic for "detail here is unreliable", not a measured limit.
SMALL_FACE_PX = 64
# A face box this close to an edge (or past it) is treated as cut off.
BORDER_PX = 2

# Laplacian variance is measured on 8-bit luma scaled down to this long side, so
# images of different sizes are measured at one scale. Never scaled up.
SHARPNESS_SIDE = 1024
FACE_SHARPNESS_SIDE = 256
# On synthetic scenes of flat shapes at 1024 px, the variance is 295-508 sharp,
# 9.6-16 after a 1 px Gaussian blur and 1.5-2.3 after a 2 px blur. Below 5 the
# image is at least that soft everywhere.
SOFT_LAPLACIAN_VAR = 5.0

# Luma at or below BLACK_MAX, or at or above WHITE_MIN, counts as clipped.
BLACK_MAX = 1
WHITE_MIN = 254
# More than a quarter of the visible pixels clipped at one end. A deliberate
# plain black or white backdrop trips this too; it measures clipping, not intent.
CLIPPED_FRACTION = 0.25

# Difference hash: 64 bits from a 9x8 luma thumbnail. Unrelated synthetic scenes
# differ in 24-44 bits; the same scene with noise, a 3 px blur or a 12 px shift
# differs in 0-6. Eight or fewer differing bits is a near duplicate.
DUPLICATE_BITS = 8
MAX_SIBLINGS = 64

FACES_METHOD = "opencv.yunet@2023mar/faces-1"
SHARPNESS_METHOD = "pillow.laplacian-variance/1"
EXPOSURE_METHOD = "pillow.luma-clipping/1"
DUPLICATE_METHOD = "pillow.dhash64/1"


def _rgb(ctx: ValidationContext) -> Image.Image | None:
    if ctx.image is None:
        return None
    if "rgb" not in ctx.cache:
        from ..generators import identity

        ctx.cache["rgb"] = identity.as_rgb(ctx.image)
    rgb: Image.Image = ctx.cache["rgb"]
    return rgb


def faces(ctx: ValidationContext) -> list[Any] | str:
    """YuNet detections for the image, strongest first, or why there are none."""
    if "faces" not in ctx.cache:
        from ..generators import identity

        rgb = _rgb(ctx)
        reason = identity.unavailable_reason()
        if rgb is None:
            ctx.cache["faces"] = "the image could not be read"
        elif reason:
            ctx.cache["faces"] = reason
        else:
            try:
                ctx.cache["faces"] = identity.detect(rgb)
            except Exception as error:  # noqa: BLE001 - a missing weight is "unavailable"
                ctx.cache["faces"] = f"face detection failed: {error}"
    found: list[Any] | str = ctx.cache["faces"]
    return found


def _box(face: Any, size: tuple[int, int]) -> Region:
    """The face box clipped to the image, as integers."""
    x, y, w, h = face.box
    left, top = max(0, int(x)), max(0, int(y))
    right, bottom = min(size[0], round(x + w)), min(size[1], round(y + h))
    return left, top, max(0, right - left), max(0, bottom - top)


def _touches_border(face: Any, size: tuple[int, int]) -> bool:
    x, y, w, h = face.box
    return (x <= BORDER_PX or y <= BORDER_PX or x + w >= size[0] - BORDER_PX
            or y + h >= size[1] - BORDER_PX)


def check_faces(ctx: ValidationContext) -> Result | None:
    rgb = _rgb(ctx)
    if rgb is None:
        return None
    found = faces(ctx)
    if isinstance(found, str):
        return Result("faces", "warn", f"face detection could not run: {found}",
                      available=False)
    rows: list[dict[str, Any]] = []
    for face in found:
        issues = []
        if _touches_border(face, rgb.size):
            issues.append("cropped")
        if face.size < SMALL_FACE_PX:
            issues.append("small")
        rows.append({"box": list(_box(face, rgb.size)), "size_px": round(float(face.size), 1),
                     "confidence": round(float(face.score), 3), "issues": issues})
    details: dict[str, Any] = {
        "count": len(rows), "faces": rows, "small_face_px": SMALL_FACE_PX, "border_px": BORDER_PX,
        "note": f"Faces under {SMALL_FACE_PX} px are flagged as a heuristic: below that size "
                "detail is unreliable. A box touching an edge is flagged as a cropped head.",
    }
    flagged = [row for row in rows if row["issues"]]
    if not rows:
        return Result("faces", "pass", "no face detected", details, score=0.0,
                      threshold=SMALL_FACE_PX)
    if not flagged:
        return Result("faces", "pass", f"{len(rows)} face(s), none cropped or small", details,
                      score=float(len(rows)), threshold=SMALL_FACE_PX)
    worst = flagged[0]
    box = worst["box"]
    return Result("faces", "warn",
                  f"{len(flagged)} of {len(rows)} face(s) flagged: "
                  f"{', '.join(worst['issues'])} at {box[0]},{box[1]} "
                  f"({worst['size_px']:.0f} px)",
                  details, score=float(len(rows)), threshold=SMALL_FACE_PX,
                  region=(box[0], box[1], box[2], box[3]))


def _fit(img: Image.Image, side: int) -> Image.Image:
    if max(img.size) <= side:
        return img
    factor = side / max(img.size)
    return img.resize((max(1, round(img.width * factor)), max(1, round(img.height * factor))),
                      Image.Resampling.BILINEAR)


def _pixel(img: Image.Image) -> float:
    value = img.getpixel((0, 0))
    return float(value) if isinstance(value, (int, float)) else 0.0


def laplacian_variance(luma: Image.Image) -> float:
    """Variance of the 4-neighbour Laplacian of an 8-bit luma image, exactly,
    with Pillow only (a 1x1 box resize is the mean of a float image)."""
    f = luma.convert("F")
    w, h = f.size
    if w < 3 or h < 3:
        return 0.0
    lap = ImageMath.lambda_eval(
        lambda a: a["l"] + a["r"] + a["u"] + a["d"] - a["c"] * 4,
        c=f.crop((1, 1, w - 1, h - 1)), l=f.crop((0, 1, w - 2, h - 1)),
        r=f.crop((2, 1, w, h - 1)), u=f.crop((1, 0, w - 1, h - 2)), d=f.crop((1, 2, w - 1, h)))
    squared = ImageMath.lambda_eval(lambda a: a["x"] * a["x"], x=lap)
    mean = _pixel(lap.resize((1, 1), Image.Resampling.BOX))
    mean_sq = _pixel(squared.resize((1, 1), Image.Resampling.BOX))
    return max(0.0, mean_sq - mean * mean)


def check_sharpness(ctx: ValidationContext) -> Result | None:
    rgb = _rgb(ctx)
    if rgb is None:
        return None
    luma = rgb.convert("L")
    working = _fit(luma, SHARPNESS_SIDE)
    whole = laplacian_variance(working)
    details: dict[str, Any] = {
        "image_variance": round(whole, 3), "working_size": list(working.size),
        "face_working_side": FACE_SHARPNESS_SIDE,
        "scale": "relative, not calibrated: the variance of the Laplacian of 8-bit luma at "
                 "the working size. Compare images with each other; flat or smooth subjects "
                 "score low without being blurred.",
    }
    found = faces(ctx)
    soft_faces: list[dict[str, Any]] = []
    if isinstance(found, str):
        details["faces_unavailable"] = found
    else:
        measured = []
        for face in found:
            if face.size < SMALL_FACE_PX:
                continue
            box = _box(face, rgb.size)
            if box[2] < 3 or box[3] < 3:
                continue
            crop = luma.crop((box[0], box[1], box[0] + box[2], box[1] + box[3]))
            value = laplacian_variance(_fit(crop, FACE_SHARPNESS_SIDE))
            row = {"box": list(box), "variance": round(value, 3)}
            measured.append(row)
            if value < SOFT_LAPLACIAN_VAR:
                soft_faces.append(row)
        details["faces"] = measured
    if soft_faces:
        box = soft_faces[0]["box"]
        return Result("sharpness", "warn",
                      f"a face at {box[0]},{box[1]} is soft (Laplacian variance "
                      f"{soft_faces[0]['variance']:.2f} < {SOFT_LAPLACIAN_VAR})",
                      {**details, "soft_faces": soft_faces}, score=whole,
                      threshold=SOFT_LAPLACIAN_VAR, region=(box[0], box[1], box[2], box[3]))
    if whole < SOFT_LAPLACIAN_VAR:
        return Result("sharpness", "warn",
                      f"the whole image is soft (Laplacian variance {whole:.2f} < "
                      f"{SOFT_LAPLACIAN_VAR})", {**details, "whole_image": True},
                      score=whole, threshold=SOFT_LAPLACIAN_VAR)
    return Result("sharpness", "pass", f"Laplacian variance {whole:.1f}", details,
                  score=whole, threshold=SOFT_LAPLACIAN_VAR)


def check_exposure(ctx: ValidationContext) -> Result | None:
    if ctx.image is None:
        return None
    img = ctx.image
    has_alpha = "A" in img.getbands() or "transparency" in img.info
    rgba = img.convert("RGBA") if has_alpha else None
    luma = (rgba.convert("RGB") if rgba is not None else img.convert("RGB")).convert("L")
    visible = rgba.getchannel("A").point(lambda a: 255 if a > 8 else 0) if rgba else None
    hist = luma.histogram(mask=visible)
    total = sum(hist)
    if total == 0:
        return Result("exposure", "warn", "nothing visible to measure", available=False)
    black = sum(hist[: BLACK_MAX + 1]) / total
    white = sum(hist[WHITE_MIN:]) / total
    details = {"black_fraction": round(black, 4), "white_fraction": round(white, 4),
               "black_max": BLACK_MAX, "white_min": WHITE_MIN, "visible_pixels": total,
               "note": "A deliberate plain black or white backdrop is clipped too; this "
                       "measures clipping, not intent."}
    worst = max(black, white)
    if worst > CLIPPED_FRACTION:
        end = "black" if black >= white else "white"
        return Result("exposure", "warn",
                      f"{worst:.0%} of visible pixels are clipped at {end}", details,
                      score=worst, threshold=CLIPPED_FRACTION)
    return Result("exposure", "pass",
                  f"clipped: {black:.1%} black, {white:.1%} white", details,
                  score=worst, threshold=CLIPPED_FRACTION)


def dhash(img: Image.Image) -> int:
    """64-bit difference hash: is each pixel of a 9x8 luma thumbnail brighter
    than its right-hand neighbour."""
    px = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (px[y * 9 + x] > px[y * 9 + x + 1])
    return bits


def _hash_of(asset: Any) -> int | None:
    try:
        with Image.open(asset.path) as img:
            img.load()
            from ..generators import identity

            return dhash(identity.as_rgb(img))
    except (OSError, ValueError):
        return None


def check_near_duplicate(ctx: ValidationContext) -> Result | None:
    rgb = _rgb(ctx)
    if rgb is None:
        return None
    from .. import db, evaluations

    own = dhash(rgb)
    siblings = [a for a in db.sibling_assets(ctx.job_id, limit=MAX_SIBLINGS)
                if a.id != ctx.asset_id]
    stored = evaluations.stored_hashes([int(a.id) for a in siblings if a.id is not None])
    distances: list[tuple[int, int]] = []
    for sibling in siblings:
        sibling_id = int(sibling.id or 0)
        other = stored.get(sibling_id)
        if other is None:
            other = _hash_of(sibling)
        if other is not None:
            distances.append(((own ^ other).bit_count(), sibling_id))
    distances.sort()
    close = [{"asset_id": i, "distance": d} for d, i in distances if d <= DUPLICATE_BITS]
    details: dict[str, Any] = {"dhash": f"{own:016x}", "compared": len(distances),
                               "duplicate_bits": DUPLICATE_BITS, "duplicates": close}
    nearest = float(distances[0][0]) if distances else None
    if close:
        return Result("near_duplicate", "warn",
                      f"near duplicate of asset {close[0]['asset_id']} "
                      f"({close[0]['distance']} of 64 hash bits differ)",
                      details, score=nearest, threshold=DUPLICATE_BITS)
    message = (f"no near duplicate among {len(distances)} sibling(s)" if distances
               else "no sibling outputs to compare")
    return Result("near_duplicate", "pass", message, details, score=nearest,
                  threshold=DUPLICATE_BITS)


def _against_set(ctx: ValidationContext, ref: dict[str, Any], rgb: Image.Image) -> Result:
    from .. import profiles

    set_id = int(ref["reference_set"])
    revision = int(ref["revision"]) if ref.get("revision") is not None else None
    if ctx.asset_id is not None:
        found = profiles.score(set_id, [ctx.asset_id], revision)
        row = found["scores"][0]
    else:
        found = profiles.score_image(set_id, revision, rgb)
        row = found
    bound = found["threshold"]
    details = {"reference_set": found["id"], "revision": found["revision"],
               "threshold_source": bound["source"], "status": row.get("status"),
               "nearest_reference": row.get("nearest_reference")}
    similarity = row.get("similarity")
    if similarity is None:
        return Result("identity", "warn", f"no scoreable face ({row.get('status')})", details,
                      available=False, method=profiles.MODEL_ID)
    status: Status = "fail" if similarity + 1e-9 < bound["value"] else "pass"
    verb = "below" if status == "fail" else "at or above"
    return Result("identity", status,
                  f"similarity to {found['name']} {similarity:.3f} is {verb} "
                  f"{bound['value']:.3f} ({bound['source']} threshold)", details,
                  score=float(similarity), threshold=float(bound["value"]),
                  method=profiles.MODEL_ID)


def _against_asset(ref_id: int, rgb: Image.Image) -> Result:
    from .. import db
    from ..generators import identity

    method = f"{identity.SFACE_ID}+{identity.YUNET_ID}/compare-1"
    asset = db.get_asset(ref_id)
    details: dict[str, Any] = {"reference_asset": ref_id, "threshold_source": "general",
                               "note": "OpenCV's published SFace same-person cosine, not "
                                       "calibrated for any character."}
    if asset is None or asset.kind != "image":
        return Result("identity", "warn", f"reference asset {ref_id} is not a live image",
                      details, available=False, method=method)
    with Image.open(asset.path) as img:
        img.load()
        reference = identity.as_rgb(img)
    similarity = identity.compare(reference, rgb)
    if similarity is None:
        return Result("identity", "warn", "no face on the reference or the output", details,
                      available=False, method=method)
    bound = identity.SAME_PERSON_MIN
    status: Status = "fail" if similarity + 1e-9 < bound else "pass"
    return Result("identity", status,
                  f"similarity to asset {ref_id} {similarity:.3f} "
                  f"{'below' if status == 'fail' else 'at or above'} {bound}", details,
                  score=float(similarity), threshold=bound, method=method)


def check_identity(ctx: ValidationContext) -> Result | None:
    ref = ctx.params.get("identity_ref")
    rgb = _rgb(ctx)
    if not isinstance(ref, dict) or rgb is None:
        return None
    try:
        if ref.get("reference_set") is not None:
            return _against_set(ctx, ref, rgb)
        ids = ref.get("asset_ids") or []
        if ids:
            return _against_asset(int(ids[0]), rgb)
    except HTTPException as error:
        return Result("identity", "warn", f"identity could not run: {error.detail}",
                      {"identity_ref": ref}, available=False)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        return Result("identity", "warn", f"identity could not run: {error}",
                      {"identity_ref": ref}, available=False)
    return Result("identity", "warn", "identity_ref names no reference set or asset",
                  {"identity_ref": ref}, available=False)


register("faces", check_faces, default=True, method=FACES_METHOD,
         measures="face count, each face's box and size, cropped or small faces")
register("sharpness", check_sharpness, default=True, method=SHARPNESS_METHOD,
         measures="Laplacian variance over the image and over each face")
register("exposure", check_exposure, default=True, method=EXPOSURE_METHOD,
         measures="the share of visible pixels clipped at black and at white")
register("near_duplicate", check_near_duplicate, default=True, method=DUPLICATE_METHOD,
         measures="difference-hash distance to the other outputs of the same job and group")
register("identity", check_identity, default=True, tier="estimate",
         method="opencv.sface@2021dec/identity",
         measures="face similarity to the job's identity_ref")
