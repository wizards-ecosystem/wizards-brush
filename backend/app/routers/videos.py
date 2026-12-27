"""Video generation: Text→Video, Image→Video and long video with the large video pipelines."""
from __future__ import annotations

from collections.abc import Sequence

from ..config import settings
from ..models import JobKind
from ..presets import CAMERA_OPTIONS, apply_camera, quality_steps
from ..prompt_engine import clamp_seed, prepare_prompt, resolve_negative
from ..queue import ProgressCb
from ..utils.seeds import resolve_seed
from .common import (
    MAX_PROMPT,
    as_float,
    as_int,
    normalize_request_id,
    persist_video_file,
    video_meta_base,
)


def _video_params(p: dict, kind: str) -> dict:
    # Normalize FIRST: an unknown engine string is coerced to "wan", so it must
    # also get Wan's frame clamp — branching on the raw value would let a bogus
    # engine smuggle a non-4k+1 frame count into a Wan job.
    camera = p.get("camera", "none")
    camera = camera if camera in CAMERA_OPTIONS else "none"
    engine = p.get("engine", "wan")
    engine = engine if engine in ("wan", "hunyuan", "ltx") else "wan"
    frames = as_int(p.get("num_frames"), 49, 1, 129)
    if engine == "wan":
        # Enforce Wan's 4k+1 frame rule (from the model tuning guide).
        frames = max(25, min(((frames - 1) // 4) * 4 + 1, 121))
    else:
        frames = max(9, min(frames, 129))
    speed = bool(p.get("speed_mode", False)) and engine == "wan"
    quality = p.get("quality", "Standard")
    steps = as_int(p.get("steps"), 40, 1, 100) if quality == "Custom" else quality_steps("video", quality, 40)
    guidance = as_float(p.get("guidance"), 5.0, 0.0, 30.0)
    negative = resolve_negative(kind, p.get("negative_prompt", ""),
                                bool(p.get("auto_negative", True)) and engine == "wan")
    if speed:
        # Lightning distill regime: few steps, CFG 1, negative ignored.
        steps, guidance, negative = min(as_int(p.get("steps"), 4, 1, 100), 8), 1.0, ""
    return {
        "request_id": normalize_request_id(p.get("request_id")),
        # Baked into the prompt here rather than at send time, so what is stored
        # in the job is exactly what the model saw — a rerun cannot drift, and
        # the gallery's "reuse prompt" carries the move with it.
        "prompt": apply_camera((p.get("prompt", "") or ""), camera)[:MAX_PROMPT],
        "camera": camera,
        "negative_prompt": negative[:MAX_PROMPT],
        "quality": quality,
        "num_frames": frames,
        "steps": max(1, min(steps, 100)),
        "guidance": guidance,
        "fps": as_int(p.get("fps"), 20, 8, 30),
        "seed": resolve_seed(p.get("seed")),
        "orientation": p.get("orientation", "portrait"),
        "resolution": p.get("resolution", "720p"),
        "post_interpolate": bool(p.get("post_interpolate", False)),
        "engine": engine,
        "speed_mode": speed,
        "prompt_syntax": (str(p.get("prompt_syntax"))
                          if p.get("prompt_syntax") in {"a1111", "literal"} else "literal"),
    }


def _open_frame(path: str):
    from PIL import Image

    with Image.open(path) as opened:
        opened.load()
        return opened.copy()


def _render(job_id: int, mode: str, params: dict, cb: ProgressCb, *, prompt: str,
            negative: str, seed: int, out, image=None, warnings: list[str] | None = None,
            last_image=None, speed: bool | None = None):
    from ..generators import pipelines
    from ..queue import load_reporter

    return pipelines.generate_video(
        mode, engine=params.get("engine", "wan"), prompt=prompt, negative=negative, seed=seed,
        num_frames=params["num_frames"], steps=params["steps"], guidance=params["guidance"],
        fps=params["fps"], resolution=params.get("resolution", "720p"),
        orientation=params.get("orientation", "portrait"), out=out, cb=cb, image=image,
        last_image=last_image,
        speed=bool(params.get("speed_mode", False)) if speed is None else speed,
        warnings=warnings, report=load_reporter(job_id, mode),
        cached_only=bool(params.get("cached_only", False)))


def _video_handler(kind: str):
    def handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
        from ..utils.io import stamp_name

        seed = int(params.get("seed", 0))
        syntax = str(params.get("prompt_syntax", "literal"))
        prompt = prepare_prompt(params["prompt"], 0, seed=seed, syntax=syntax)
        negative = prepare_prompt(params["negative_prompt"], 0, seed=seed, syntax=syntax)
        image = last = None
        if kind == "i2v":
            if not params.get("image_path"):
                raise RuntimeError("Image → Video requires an input image.")
            image = _open_frame(params["image_path"])
            if params.get("last_image_path"):  # FLF2V: optional last-frame conditioning
                last = _open_frame(params["last_image_path"])
        cb(0.05, f"rendering {kind.upper()} …")
        settings.ensure_dirs()
        rendered = settings.videos_dir / f"_render_{stamp_name(kind, 'mp4')}"
        warnings: list[str] = []
        try:
            _render(job_id, kind, params, lambda f, m, preview=None: cb(
                        0.05 + 0.8 * f, m, preview=preview),
                    prompt=prompt, negative=negative, seed=int(params["seed"]),
                    out=rendered, image=image, last_image=last, warnings=warnings)
            cb(0.85, "saving clip …")
            from ..generators.pipelines import video_model_for

            engine = params.get("engine", "wan")
            model = video_model_for(engine)
            meta = {"prompt": prompt, "negative_prompt": negative,
                    "seed": params["seed"], **video_meta_base(params),
                    "model": model, "engine": engine, "kind": kind}
            if warnings:
                meta["warnings"] = warnings
            asset_id = persist_video_file(
                rendered, job_id=job_id, generator=f"colab_wan:{kind}", meta=meta,
                tag=kind, post_interpolate=params["post_interpolate"], cb=cb,
            )
        finally:
            rendered.unlink(missing_ok=True)  # no-op after persist moves it
        return {"asset_ids": [asset_id]}

    return handler


def build_params(kind: str, raw: dict, image_paths: Sequence[str] = (),
                 last_image_path: str | None = None) -> dict:
    """The complete params a video job of `kind` persists, its inputs given as files.

    The job API, Variant Sets and the resolver all build here, so a job does
    not depend on which of them queued it.
    """
    if kind == JobKind.long_video.value:
        return _long_params(raw)
    params = _video_params(raw, kind)
    if kind == JobKind.i2v.value:
        params["image_path"] = image_paths[0]
        if last_image_path:  # FLF2V (first+last frame) — optional
            params["last_image_path"] = last_image_path
    return params


_t2v_handler = _video_handler("t2v")
_i2v_handler = _video_handler("i2v")


# ---- Long video: chained shots on the A100, stitched locally ---------------
def _long_params(p: dict) -> dict:
    params = _video_params(p, JobKind.long_video.value)
    params["shots"] = max(2, min(6, int(p.get("shots", 3))))
    return params


def _long_video_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    from pathlib import Path

    from ..config import settings
    from ..generators import postprocess as pp
    from ..utils.io import last_frame_png, require_video_output_space

    shots = params["shots"]
    shot_prompts: list[str] = []
    shot_negatives: list[str] = []
    last_frame = None
    warnings: list[str] = []
    settings.ensure_dirs()
    seg_paths: list[Path] = []
    concat = settings.videos_dir / f"_concat_{job_id}.mp4"
    try:
        for i in range(shots):
            span0 = i / shots
            # Seed the wildcard picks so an expensive rerun stays reproducible.
            shot_seed = clamp_seed(params["seed"] + i)
            syntax = str(params.get("prompt_syntax", "literal"))
            shot_prompt = prepare_prompt(params["prompt"], i, seed=shot_seed, syntax=syntax)
            shot_negative = prepare_prompt(
                params["negative_prompt"], i, seed=shot_seed, syntax=syntax)
            shot_prompts.append(shot_prompt)
            shot_negatives.append(shot_negative)
            sp = settings.videos_dir / f"_seg_{job_id}_{i}.mp4"
            seg_paths.append(sp)
            _render(job_id, "t2v" if i == 0 else "i2v", {**params, "engine": "wan"},
                    lambda f, m, preview=None, _s=span0, _i=i: cb(
                        _s + 0.85 * f / shots, f"shot {_i + 1}/{shots}: {m}", preview=preview),
                    prompt=shot_prompt, negative=shot_negative, seed=shot_seed, out=sp,
                    image=last_frame, warnings=warnings, speed=False)
            if i < shots - 1:
                cb((i + 1) / shots * 0.85, f"linking shot {i + 2}/{shots}")
                last_frame = _frame_from_png(last_frame_png(sp))

        # Stitch from disk: six maximum-size clips never accumulate in RAM.
        cb(0.88, f"stitching {shots} shots")
        meta = {"prompt": shot_prompts[0], "prompts": shot_prompts,
                "negative_prompt": shot_negatives[0], "negative_prompts": shot_negatives,
                "shots": shots, **video_meta_base(params),
                "seconds_est": round(shots * params["num_frames"] / max(1, params["fps"]), 1),
                "model": settings.video_model, "kind": "long_video"}
        if warnings:
            meta["warnings"] = sorted(set(warnings))
        require_video_output_space(settings.videos_dir, seg_paths)
        pp.concat_videos(seg_paths, concat)
        # Persist by moving the file — the stitched clip never rides through RAM.
        asset_id = persist_video_file(concat, job_id=job_id, generator="long_video", meta=meta,
                                      tag="long",
                                      post_interpolate=params.get("post_interpolate", False), cb=cb)
    finally:
        for p in [*seg_paths, concat]:
            Path(p).unlink(missing_ok=True)  # concat unlink is a no-op after a successful move

    return {"asset_ids": [asset_id]}


def _frame_from_png(data: bytes):
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        return opened.convert("RGB")
