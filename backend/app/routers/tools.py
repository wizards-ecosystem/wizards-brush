"""Standalone post-processing tools applied to existing gallery assets:
upscale, face restore, detail, background matte (images), and frame
interpolation and extension (videos).

Handlers live at module level and are registered at import — like images.py /
videos.py — so a finished tool job can be re-run after a server restart.

`TOOLS` is the catalogue `POST /api/jobs` reads for tool kinds. Each entry
names its settings as registry-style controls (so one validator serves
generators and tools alike) and the function that turns a source asset plus
settings into the job's params.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from PIL import Image, ImageOps

from .. import db
from ..models import Asset
from ..queue import ProgressCb
from .common import (
    MAX_PROMPT,
    as_float,
    as_int,
    derivative_meta,
    persist_image,
    persist_video_file,
    snap_scale,
)

router = APIRouter(tags=["tools"])


def _src_image(p: dict) -> Image.Image:
    if not Path(p["src_path"]).exists():
        raise RuntimeError("source image file no longer exists")
    return Image.open(p["src_path"]).convert("RGB")


def _src_video(p: dict) -> Path:
    src = Path(p["src_path"])
    if not src.exists():
        raise RuntimeError("source video file no longer exists")
    return src


# ---- handlers (module-level + registered so rerun survives a restart) ------
def _upscale_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..generators import postprocess as pp

    scale = snap_scale(p.get("scale"))  # snapped here too so old job reruns are covered
    cb(0.2, "upscaling …")
    src = _src_image(p)
    img = pp.upscale_image(
        src, scale=scale,
        progress_cb=lambda f, m: cb(0.2 + 0.75 * f, m),
    )
    requested_size = (src.width * scale, src.height * scale)
    aid = persist_image(img, job_id=job_id, generator="upscale",
                        meta=derivative_meta(
                            p.get("src_meta"), operations="upscale", input_size=src.size,
                            output_size=img.size,
                            details={
                                "scale": scale,
                                "requested_size": {"width": requested_size[0],
                                                   "height": requested_size[1]},
                                "clamped": img.size != requested_size,
                                "max_side": pp.MAX_UPSCALE_SIDE,
                                "source_asset_id": p.get("source_asset_id"),
                            },
                        ), tag="upscaled")
    return {"asset_ids": [aid]}


def _face_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..generators import postprocess as pp

    cb(0.2, "restoring faces …")
    src = _src_image(p)
    img = pp.restore_faces(src, progress_cb=lambda f, m: cb(0.2 + 0.75 * f, m))
    aid = persist_image(img, job_id=job_id, generator="face_restore",
                        meta=derivative_meta(
                            p.get("src_meta"), operations="face_restore", input_size=src.size,
                            output_size=img.size,
                            details={"source_asset_id": p.get("source_asset_id")},
                        ), tag="restored")
    return {"asset_ids": [aid]}


def detail_model(src_meta: dict) -> tuple[str, bool]:
    """(the model the detail tool refines with, whether it made the image).

    The model that made the image when it is still a configured local variant;
    the default instead would silently change both the model and its CFG/step
    recipe. A session host runs the tool only when it resolves the same model.
    """
    from ..config import settings
    from ..generators import variants

    src_model = str(src_meta.get("model", ""))
    same_model = bool(variants.by_repo(src_model))
    return (src_model if same_model else settings.local_image_model), same_model


def identity_assets(src_meta: dict) -> list[int]:
    """The asset ids a source image's reference plan sent as identity, in order."""
    plan = src_meta.get("reference_plan")
    if not isinstance(plan, list):
        return []
    return [int(e["asset_id"]) for e in plan
            if isinstance(e, dict) and e.get("role") == "identity"
            and isinstance(e.get("asset_id"), int)]


def _detail_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..generators import detailer

    cb(0.1, "detecting regions …")
    src_meta = p.get("src_meta", {})
    warnings: list[str] = []
    model, same_model = detail_model(src_meta)
    loras = list(src_meta.get("loras") or [])
    identity = [Image.open(path).convert("RGB") for path in p.get("identity_paths") or []]
    model, switched = detailer.choose_model(
        model if same_model else None, default=model, adapters=loras,
        identity=bool(identity or identity_assets(src_meta)))
    if switched:
        warnings.append(switched)
    src = _src_image(p)
    denoise = as_float(p.get("denoise"), 0.35, 0.1, 0.9)
    targets = tuple(p.get("targets") or ["face"])
    faces = str(p.get("detail_faces") or "all")
    detail = detailer.refine(
        src,
        prompt=p.get("prompt", ""), negative=str(src_meta.get("negative_prompt", "")),
        denoise=denoise,
        targets=targets,
        seed=int(src_meta.get("seed", 0) or 0),
        model=model,
        loras=loras if same_model else [],
        sampler=str(src_meta.get("sampler") or "default") if same_model else "default",
        references=identity if same_model else [], faces=faces,
        warnings=warnings,
        progress_cb=cb,
    )
    if detail.refined == 0:
        if detail.skipped_large:
            raise RuntimeError(
                f"every detected face ({detail.skipped_large}) is already large enough; "
                "nothing to refine. Send detail_faces \"all\" to re-render them anyway")
        raise RuntimeError("no faces/hands detected — nothing to refine")
    aid = persist_image(detail.image, job_id=job_id, generator="detail",
                        meta=derivative_meta(
                            src_meta, operations="detail", input_size=src.size,
                            output_size=detail.image.size,
                            details={
                                **detail.record(), "denoise": denoise,
                                "targets": list(targets), "faces": faces, "model": model,
                                "adapters": [str(a.get("path") if isinstance(a, dict) else a)
                                             for a in loras] if same_model else [],
                                "source_asset_id": p.get("source_asset_id"),
                            },
                        ) | ({"warnings": warnings} if warnings else {}), tag="detailed")
    return {"asset_ids": [aid]}


def _interpolate_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..config import settings
    from ..generators import postprocess as pp
    from ..utils.io import stamp_name

    cb(0.2, "interpolating frames …")
    src = _src_video(p)
    factor = snap_scale(p.get("factor"), default=2)  # RIFE passes are ×2/×4
    settings.ensure_dirs()
    # stamp_name, not a deterministic "<src>_x2.mp4": rerunning the tool on the
    # same source must not overwrite the previous result's file out from under
    # its asset row.
    dst = settings.videos_dir / stamp_name(f"{src.stem}_x{factor}", "mp4")
    pp.interpolate_video(src, dst, factor=factor, method=p.get("method", "rife"))
    size = (int(p.get("src_width") or 0), int(p.get("src_height") or 0))
    meta = derivative_meta(
        p.get("src_meta"), operations="interpolate", input_size=size, output_size=size,
        details={
            "factor": factor, "method": p.get("method", "rife"),
            "source_asset_id": p.get("source_asset_id"),
        },
    )
    aid = persist_video_file(
        dst, job_id=job_id, generator="interpolate", meta=meta, tag="interpolated",
        post_interpolate=False, cb=cb,
    )
    return {"asset_ids": [aid]}


def _extend_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..config import settings
    from ..generators import postprocess as pp
    from ..utils.io import last_frame_png, require_video_output_space
    from .videos import _frame_from_png, _render

    src = _src_video(p)
    cb(0.05, "extracting last frame …")
    first = _frame_from_png(last_frame_png(src))
    settings.ensure_dirs()
    seg = settings.videos_dir / f"_seg_{job_id}_ext.mp4"
    concat = settings.videos_dir / f"_concat_{job_id}.mp4"
    size = (int(p.get("src_width") or 0), int(p.get("src_height") or 0))
    meta = derivative_meta(
        {**p.get("src_meta", {}), "prompt": p["prompt"], "seed": p["seed"],
         "num_frames": p["num_frames"]},
        operations="extend_video", input_size=size, output_size=size,
        details={
            "source_asset_id": p.get("source_asset_id"),
            "added_frames": p["num_frames"], "fps": p["fps"],
        },
    )
    try:
        # The extension is rendered at the source clip's resolution and
        # orientation, or the two cannot be concatenated.
        _render(job_id, "i2v", {**p, "engine": "wan"},
                lambda f, m, preview=None: cb(0.05 + 0.75 * f, m, preview=preview),
                prompt=p["prompt"], negative=p["negative_prompt"], seed=int(p["seed"]),
                out=seg, image=first)
        cb(0.85, "stitching …")
        require_video_output_space(settings.videos_dir, [src, seg])
        pp.concat_videos([src, seg], concat)
        # Persist by moving the file — the stitched clip never rides through RAM.
        aid = persist_video_file(concat, job_id=job_id, generator="extend_video", meta=meta,
                                 tag="extended", post_interpolate=False, cb=cb)
    finally:
        seg.unlink(missing_ok=True)
        concat.unlink(missing_ok=True)  # no-op after a successful move
    return {"asset_ids": [aid]}


# Background matte: BiRefNet-lite (MIT) via onnxruntime; see generators/matting.py.
# "cutout" keeps the subject on transparency; "mask" and "inverse_mask" save the
# matte itself as a reusable mask asset (white = change), selecting the subject
# or everything around it for inpainting and Variant Set stages.
MATTE_MODES = ("cutout", "mask", "inverse_mask")


def _matte_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..generators import matting

    if reason := matting.unavailable_reason():
        raise RuntimeError(reason)
    if not Path(p["src_path"]).exists():
        raise RuntimeError("source image file no longer exists")
    mode = p.get("mode") if p.get("mode") in MATTE_MODES else "cutout"
    with Image.open(p["src_path"]) as opened:
        opened.load()
        # Keep an existing alpha channel: a cutout of a cutout must stay cut.
        src = opened.convert("RGBA" if "A" in opened.getbands() else "RGB")
    cb(0.15, "finding the subject …")
    details: dict[str, Any] = {"mode": mode, "source_asset_id": p.get("source_asset_id"),
                               "model": matting.MODEL_ID, "license": matting.LICENSE}
    if mode == "cutout":
        img, record = matting.remove_background(src)
        details["transparent_fraction"] = record["transparent_fraction"]
        generator, tag = "matte:cutout", "cutout"
    else:
        img = matting.predict_matte(src)
        if mode == "inverse_mask":
            img = ImageOps.invert(img)
        generator, tag = "mask", "mask"
    cb(0.9, "saving …")
    meta = derivative_meta(p.get("src_meta"), operations="matte", input_size=src.size,
                           output_size=img.size, details=details)
    if generator == "mask":
        # The same record an uploaded mask carries, so pickers treat both alike.
        meta["mask"] = {"source": "matte", "mode": mode,
                        "source_asset_id": p.get("source_asset_id")}
    aid = persist_image(img, job_id=job_id, generator=generator, meta=meta, tag=tag)
    return {"asset_ids": [aid]}


def _region_mask_handler(job_id: int, p: dict, cb: ProgressCb) -> dict:
    from ..generators import parsing

    if reason := parsing.unavailable_reason():
        raise RuntimeError(reason)
    if not Path(p["src_path"]).exists():
        raise RuntimeError("source image file no longer exists")
    with Image.open(p["src_path"]) as opened:
        opened.load()
        src = opened.convert("RGB")
    region = str(p.get("region") or "").strip().lower().replace(" ", "-")
    click_x, click_y = int(p.get("click_x", -1)), int(p.get("click_y", -1))
    cb(0.2, "parsing regions …")
    if click_x >= 0 and click_y >= 0:
        region = parsing.region_at(src, click_x, click_y)
    if not region:
        raise RuntimeError("choose a region or click a point on the subject")
    mask = parsing.mask_for(src, region, grow=int(p.get("grow", 4) or 4))
    if mask.getbbox() is None:
        raise RuntimeError(f"region {region!r} is empty on this image")
    cb(0.9, "saving …")
    details = {"region": region, "source_asset_id": p.get("source_asset_id"),
               "model": parsing.SCHP_ID, "license": parsing.SCHP_LICENSE}
    meta = derivative_meta(p.get("src_meta"), operations="region_mask", input_size=src.size,
                           output_size=mask.size, details=details)
    meta["mask"] = {"source": "schp", "region": region,
                    "source_asset_id": p.get("source_asset_id")}
    aid = persist_image(mask.convert("L"), job_id=job_id, generator="mask", meta=meta,
                        tag="mask")
    return {"asset_ids": [aid]}


# ---- the tool catalogue -------------------------------------------------------
def _source(a: Asset) -> dict[str, Any]:
    return {"src_path": a.path, "src_meta": a.meta, "source_asset_id": a.id,
            "src_width": a.width, "src_height": a.height}


def _upscale_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    return {**_source(a), "scale": snap_scale(raw.get("scale", 4))}


def _face_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    return _source(a)


def _detail_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    from ..generators.detailer import DETAIL_FACES

    targets = [t for t in (raw.get("targets") or ["face"]) if t in ("face", "hand")]
    faces = raw.get("detail_faces", "all")
    identity = [asset.path for asset_id in identity_assets(a.meta)
                if (asset := db.get_asset(asset_id)) is not None]
    return {**_source(a), "prompt": str(raw.get("prompt") or "")[:MAX_PROMPT],
            "denoise": as_float(raw.get("denoise"), 0.35, 0.1, 0.9),
            "targets": targets or ["face"],
            "detail_faces": faces if faces in DETAIL_FACES else "all",
            **({"identity_paths": identity} if identity else {})}


def _interpolate_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    return {**_source(a), "factor": snap_scale(raw.get("factor", 2), default=2),
            "method": str(raw.get("method") or "rife")}


def _extend_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    from ..prompt_engine import resolve_negative
    from ..utils.seeds import resolve_seed

    frames = as_int(raw.get("num_frames"), 49, 1, 129)
    meta = a.meta
    return {
        **_source(a), "prompt": str(raw.get("prompt") or "")[:MAX_PROMPT],
        "negative_prompt": resolve_negative("i2v", "", True),
        "num_frames": max(25, min(((frames - 1) // 4) * 4 + 1, 121)),  # Wan 4k+1
        "steps": as_int(raw.get("steps"), 40, 1, 100),
        "guidance": as_float(raw.get("guidance"), 5.0, 0.0, 30.0),
        "fps": as_int(raw.get("fps"), 20, 8, 30),
        "seed": resolve_seed(raw.get("seed", -1)),
        "speed_mode": bool(raw.get("speed_mode", False)),
        # Extension must be generated at the source clip's size or concat fails.
        "resolution": meta.get("resolution") or "720p",
        "orientation": meta.get("orientation") or "portrait",
    }


def _matte_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    mode = raw.get("mode", "cutout")
    return {**_source(a), "mode": mode if mode in MATTE_MODES else "cutout"}


def _region_mask_params(a: Asset, raw: dict[str, Any]) -> dict[str, Any]:
    from ..generators import parsing

    region = str(raw.get("region") or "").strip().lower().replace(" ", "-")
    if region and region not in parsing.REGIONS and region not in parsing.ATR_INDEX:
        region = ""
    return {**_source(a), "region": region,
            "click_x": as_int(raw.get("click_x"), -1, -1, 16384),
            "click_y": as_int(raw.get("click_y"), -1, -1, 16384),
            "grow": as_int(raw.get("grow"), 4, 0, 32)}


@dataclass(frozen=True)
class Tool:
    """A tool's form and builder; its inputs, output and handler are its executor's."""
    kind: str
    title: str
    description: str
    controls: tuple[dict[str, Any], ...]
    build: Callable[[Asset, dict[str, Any]], dict[str, Any]]
    unavailable: Callable[[], str | None] = lambda: None


def _matte_unavailable() -> str | None:
    from ..generators import matting

    return matting.unavailable_reason()


def _region_mask_unavailable() -> str | None:
    from ..generators import parsing

    return parsing.unavailable_reason()


_SEED_CONTROL = {"name": "seed", "label": "Seed", "type": "number", "default": -1,
                 "min": -1, "max": 2**32 - 1}

TOOLS: dict[str, Tool] = {t.kind: t for t in (
    Tool("upscale", "Upscale", "Real-ESRGAN, 2x or 4x.",
         ({"name": "scale", "label": "Scale", "type": "select", "default": 4,
           "options": [2, 4]},),
         _upscale_params),
    Tool("face_restore", "Face restore", "GFPGAN over every detected face.",
         (), _face_params),
    Tool("detail", "Detail",
         "Re-render detected faces or hands at low denoise with the image's own model, "
         "adapters and identity references, blended back through a face-tight mask.",
         ({"name": "prompt", "label": "Prompt", "type": "textarea", "default": ""},
          {"name": "denoise", "label": "Denoise", "type": "slider", "default": 0.35,
           "min": 0.1, "max": 0.9, "step": 0.05},
          {"name": "targets", "label": "Targets", "type": "multiselect", "default": ["face"],
           "options": ["face", "hand"]},
          {"name": "detail_faces", "label": "Faces", "type": "select", "default": "all",
           "options": ["all", "small"]}),
         _detail_params),
    Tool("matte", "Background matte",
         "Cut the subject out onto transparency, or save it (or its surroundings) as a mask.",
         ({"name": "mode", "label": "Output", "type": "select", "default": "cutout",
           "options": list(MATTE_MODES)},),
         _matte_params, _matte_unavailable),
    Tool("region_mask", "Region mask",
         "SCHP / BiSeNet mask for hair, face, clothes, mouth or eyes.",
         ({"name": "region", "label": "Region", "type": "select", "default": "upper-clothes",
           "options": ["hair", "face", "upper-clothes", "clothes", "mouth", "eyes",
                       "subject_minus_face"]},
          {"name": "click_x", "label": "Click X", "type": "number", "default": -1,
           "min": -1, "max": 16384},
          {"name": "click_y", "label": "Click Y", "type": "number", "default": -1,
           "min": -1, "max": 16384},
          {"name": "grow", "label": "Grow (px)", "type": "slider", "default": 4,
           "min": 0, "max": 32}),
         _region_mask_params, _region_mask_unavailable),
    Tool("interpolate", "Interpolate", "Multiply a clip's frame rate.",
         ({"name": "factor", "label": "Factor", "type": "select", "default": 2,
           "options": [2, 4]},
          {"name": "method", "label": "Method", "type": "select", "default": "rife",
           "options": ["rife", "minterpolate"]}),
         _interpolate_params),
    Tool("extend_video", "Extend video",
         "Continue a clip from its last frame on the Remote GPU and stitch the result.",
         ({"name": "prompt", "label": "Prompt", "type": "textarea", "default": ""},
          {"name": "num_frames", "label": "Frames", "type": "slider", "default": 49,
           "min": 25, "max": 121, "step": 4, "strict_step": True},
          {"name": "steps", "label": "Steps", "type": "slider", "default": 40,
           "min": 1, "max": 100},
          {"name": "guidance", "label": "Guidance", "type": "slider", "default": 5.0,
           "min": 0.0, "max": 30.0, "step": 0.5},
          {"name": "fps", "label": "FPS", "type": "slider", "default": 20, "min": 8, "max": 30},
          _SEED_CONTROL,
          {"name": "speed_mode", "label": "Speed mode", "type": "toggle", "default": False}),
         _extend_params),
)}


@router.post("/tools/enrich-all")
async def enrich_all() -> dict:
    """Backfill: queue captioning for every asset without a caption."""
    from .. import enrichment

    rows, _total = db.search_assets(limit=100000)
    n = 0
    for a in rows:
        if not a.caption:
            assert a.id is not None
            enrichment.enqueue(a.id)
            n += 1
    return {"ok": True, "queued": n}
