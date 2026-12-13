"""Image generation endpoints: local model (txt2img/img2img/inpaint) + Remote GPU.

Requests are multipart so img2img/inpaint can attach files; pure-text generators
send only the `payload` JSON field. Each endpoint enqueues a worker job.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from fastapi import APIRouter, Form, HTTPException, UploadFile
from PIL import Image

from .. import finishing, operations
from ..config import settings
from ..edit_references import EditRequest
from ..engine.families import Operation, SchedulerKind, required_for
from ..engine.identify import family_key, for_model, refusal
from ..generators import schedulers
from ..generators.base import batch_for, dims_for, dims_for_ratio
from ..generators.identity import SAME_PERSON_MIN
from ..loras import sanitize as sanitize_loras
from ..models import JobKind
from ..outpaint import DEFAULT_PCT, DIRECTIONS, MAX_PCT, MIN_PCT, OUTPAINT_STRENGTH
from ..presets import QUALITY_STEPS, TRANSPARENT_BG_INVARIANT, quality_steps
from ..prompt_engine import count_variants, expand_all, resolve_negative, with_photoreal_negative
from ..queue import ProgressCb
from ..utils.seeds import resolve_seed
from .common import (
    MAX_PROMPT,
    apply_image_post,
    as_float,
    as_int,
    image_meta,
    image_progress_window,
    item_seed_prompts,
    normalize_request_id,
    parse_payload,
    persist_image,
    require_upload,
    resolve_finish,
    save_upload,
    submit,
    submit_fanout,
)

router = APIRouter(tags=["images"])

def require_local_gpu() -> None:
    """Reject only a completed negative probe; unknown startup state may queue."""
    from ..backends.local import unavailable_reason

    if reason := unavailable_reason():
        raise HTTPException(status_code=503, detail=reason)


def _resolved_variant(p: dict, device: str) -> str:
    """The variant name this request actually resolved to, for persistence."""
    from ..generators import variants

    return variants.get(p.get("model_variant"),
                        lane="local" if device == "local" else "colab").name


def require_model_access(params: dict) -> None:
    """Refuse a cold gated fetch before uploads are copied or a job is queued."""
    from ..generators import variants

    if reason := variants.access_reason(params.get("model_variant"), lane="local"):
        raise HTTPException(status_code=409, detail=reason)


def _local_edit_default() -> str | None:
    from ..generators import variants

    capable = variants.capable(Operation.REFERENCE_EDIT)
    return capable[0].name if capable else None


def local_model_for(kind: str, p: dict) -> dict | None:
    """The local model a job of `kind` with params `p` runs on: `variant`, its
    `family`, and the `options` (variant, family) the kind can choose from. None
    for a kind that is not a local model-keyed image kind."""
    from ..generators import variants

    row = operations.executor(kind)
    if row.backend != "local" or row.profile is None or not row.model_keyed:
        return None
    operation = required_for(row.operation, row.backend)
    choices = (variants.available("local") if operation is None
               else variants.capable(operation))
    name = p.get("model_variant") or (_local_edit_default()
                                      if kind == JobKind.image_edit_local.value else None)
    chosen = variants.get(name, lane="local")
    return {"variant": chosen.name, "family": family_key(variants.repo_of(chosen)),
            "options": [{"variant": v.name, "family": family_key(variants.repo_of(v))}
                        for v in choices]}


def common_params(p: dict, kind: str) -> dict:
    """The sanitized params every image route persists for a raw payload.

    Public because it is the one validation boundary for image jobs: the
    generate routes, X/Y grid cells and Variant Set children all derive their
    params here, so a value that is clamped for one is clamped for all.
    """
    row = operations.executor(kind)
    profile = row.profile
    assert profile is not None, f"{kind} is not an image kind"
    # Steps and width/height apply only under their "Custom" selector. A request
    # that sets them and leaves the selector out asked for exactly those values.
    if p.get("steps") is not None and "quality" not in p:
        p = {**p, "quality": "Custom"}
    if (p.get("width") or p.get("height")) and "aspect" not in p:
        p = {**p, "aspect": "Custom"}
    if (kind == JobKind.image_edit_local.value and not p.get("model_variant")
            and (default := _local_edit_default())):
        p = {**p, "model_variant": default}
    device, group = profile.device, profile.step_group
    def_guidance, def_steps = profile.guidance, profile.steps
    # Each local model has its own step tier and CFG regime — a distilled 8-step
    # model and a real-CFG one cannot share either. The catalogue in
    # generators/variants.py holds both, so this is a lookup rather than a chain
    # of per-model branches that has to be extended for every new model.
    #
    # def_guidance only applies when the caller omits `guidance` entirely, which
    # the UI never does — it ships the variant-aware value via the control's
    # defaults_by map. This stays as the floor for API clients that send neither.
    # The a100 lane is one device serving whatever checkpoint is configured, and
    # SDXL needs different numbers from Qwen-Image on every axis: area, steps and
    # CFG. Resolved from the model's own family rather than assumed.
    family = ""
    scheduler_kind = None
    if device == "a100":
        from ..generators import variants

        # image_edit has no picker — it is a separate model — so it resolves to
        # the lane default and behaves exactly as before.
        remote_variant = variants.get(p.get("model_variant"), lane="colab")
        family = family_key(variants.repo_of(remote_variant))
        if kind == "image_colab":
            group, def_guidance, def_steps = (remote_variant.steps_group,
                                              remote_variant.guidance,
                                              remote_variant.default_steps)
        # A family row still wins over the variant's declared tier: an SDXL
        # checkpoint configured into either slot needs SDXL's numbers.
        if f"a100_{family}" in QUALITY_STEPS:
            group, def_guidance, def_steps = f"a100_{family}", 3.5, 30
    if group == "local":
        from ..generators import variants

        variant = variants.get(p.get("model_variant"), lane="local")
        group, def_guidance, def_steps = (
            variant.steps_group, variant.guidance, variant.default_steps)
        # The local lane serves several architectures now, so it needs the same
        # family-aware sizing the Remote GPU lane does — an SDXL checkpoint must keep
        # its ~1.05 MP bucket rather than inherit the card's DiT-shaped budget.
        identified = for_model(variants.repo_of(variant))
        family = identified.family
        operation = required_for(row.operation, row.backend)
        if operation is not None and not identified.allows(operation):
            raise HTTPException(status_code=400, detail=refusal(identified, operation))
        scheduler_kind = identified.spec.scheduler_kind if identified.spec else None
    # Lightning speed mode (Remote GPU): distilled 4-step regime, CFG 1, no negative.
    speed = bool(p.get("speed_mode", False)) and group == "a100"
    if speed:
        def_guidance, def_steps = 1.0, 4
        p = {**p, "quality": "Custom", "steps": min(int(p.get("steps", 4) or 4), 8),
             "guidance": 1.0, "auto_negative": False, "negative_prompt": ""}
    finish, post_detail, post_face, post_upscale = resolve_finish(p)
    quality = p.get("quality", "Standard")
    tier = quality if quality in ("Draft", "Standard", "High", "Ultra") else "Standard"
    custom_steps = as_int(p.get("steps"), def_steps, 1, 100)
    steps = custom_steps if quality == "Custom" else quality_steps(group, quality, def_steps)
    # Explicit width/height only apply when the aspect picker is on "Custom" — otherwise
    # a preset aspect always wins (a stale custom W/H left in the form must not leak through).
    # Inpaint always returns the source canvas: an aspect picker would imply it
    # can change framing while simultaneously promising to preserve unmasked
    # pixels, which is impossible. Img2img may still deliberately crop.
    aspect = ("Match input" if kind in {JobKind.inpaint.value, JobKind.inpaint_remote.value}
              else p.get("aspect", "1:1"))
    if aspect == "Custom":
        cw, ch = as_int(p.get("width"), 0, 0, 8192), as_int(p.get("height"), 0, 0, 8192)
        if not cw and not ch:
            cw = ch = 1024
        cw, ch = cw or ch, ch or cw  # if only one given, square off the provided side
        width, height = dims_for(device=device, width=cw, height=ch, family=family)
    else:
        width, height = dims_for(aspect=aspect, tier=tier, device=device, family=family)
    result = {
        "request_id": normalize_request_id(p.get("request_id")),
        "prompt": (p.get("prompt", "") or "")[:MAX_PROMPT],
        "raw_prompt": (p.get("raw_prompt", p.get("prompt", "")) or "")[:MAX_PROMPT],
        "style_ids": [str(x) for x in (p.get("style_ids") or []) if isinstance(x, str)][:32],
        "negative_prompt": resolve_negative(kind, p.get("negative_prompt", ""),
                                            bool(p.get("auto_negative", False)))[:MAX_PROMPT],
        "quality": quality,
        # Validated here rather than in the handler: params are persisted and
        # replayed on rerun, so a path that escaped LORA_DIR would be replayed
        # too. sanitize() drops anything that no longer resolves.
        "loras": sanitize_loras(p.get("loras")) if device == "local" else [],
        # Unknown values are rejected in schedulers.apply(); normalise here so a
        # stale draft cannot smuggle one through to a rerun, and so a sampler
        # left selected while the hidden picker followed a model switch does not
        # reach a model of the other scheduler kind.
        "sampler": _sampler_for(p.get("sampler"), scheduler_kind),
        "steps": max(1, min(steps, 100)),
        "guidance": as_float(p.get("guidance"), def_guidance, 0.0, 30.0),
        "seed": resolve_seed(p.get("seed")),
        "seed_mode": p.get("seed_mode", "increment"),
        # Capped by a pixel budget, not a flat count: a High-tier 16:9 batch of
        # 8 is roughly four times the VRAM of a Draft 1:1 batch of 8, and
        # treating them as equal is how a batch that worked yesterday OOMs today
        # because the aspect changed.
        "batch": batch_for(width, height, device=device,
                           requested=as_int(p.get("batch"), 1, 1, 8)),
        "width": width, "height": height, "aspect": aspect,
        "strength": as_float(p.get("strength"), 0.6, 0.05, 1.0),
        # One "Finishing" choice in the UI, expanded to the flags the pipeline
        # reads. Both are persisted: the preset so the form round-trips on
        # rerun, the flags so the job still records precisely what ran.
        "finish": finish,
        "post_upscale": post_upscale,
        "post_face": post_face,
        "post_scale": as_int(p.get("post_scale"), 4, 2, 4),
        "post_detail": post_detail,
        "detail_prompt": (p.get("detail_prompt", "") or "")[:MAX_PROMPT],
        "combinatorial": bool(p.get("combinatorial", False)),
        "speed_mode": speed,
        # New forms state their syntax. Legacy rows lack this key and handlers
        # interpret absence as literal, so old parentheses keep their meaning.
        "prompt_syntax": (str(p.get("prompt_syntax"))
                          if p.get("prompt_syntax") in {"a1111", "literal"} else "literal"),
        # The resolved name, not the raw request: an unknown or unconfigured
        # variant falls back, and storing the unresolved string would let a
        # rerun pick a different model than the run it is reproducing.
        "model_variant": _resolved_variant(p, device),
    }
    # Named finishing processors after the preset's steps (app/finishing.py).
    # Validated here like everything else that is replayed on rerun, and only
    # recorded when present so an ordinary job's params are unchanged.
    try:
        finish_steps = finishing.sanitize_steps(p.get("finish_steps"))
    except finishing.FinishingError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    if finish_steps:
        result["finish_steps"] = finish_steps
    if finish == "photoreal":
        result["negative_prompt"] = with_photoreal_negative(result["negative_prompt"])
    if kind in {JobKind.inpaint.value, JobKind.inpaint_remote.value}:
        area = str(p.get("inpaint_area", "masked area"))
        result.update({
            "inpaint_area": area if area in {"masked area", "whole image"} else "masked area",
            "mask_grow": as_int(p.get("mask_grow"), 4, 0, 128),
            "mask_padding": as_int(p.get("mask_padding"), 64, 0, 512),
            "mask_blur": as_int(p.get("mask_blur"), 4, 0, 64),
        })
    if kind in {JobKind.image_edit.value, JobKind.inpaint_remote.value, JobKind.image_colab.value}:
        fidelity = str(p.get("input_fidelity", "standard")).lower()
        result["input_fidelity"] = fidelity if fidelity in {"standard", "high"} else "standard"
        background = str(p.get("background", "opaque")).lower()
        result["background"] = background if background in {"opaque", "transparent"} else "opaque"
        if result["background"] == "transparent":
            chain = list(result.get("finish_steps") or [])
            if not any(isinstance(step, dict) and step.get("processor") == "background_removal"
                       for step in chain):
                chain.append({"processor": "background_removal"})
            try:
                result["finish_steps"] = finishing.sanitize_steps(chain)
            except finishing.FinishingError as error:
                raise HTTPException(status_code=400, detail=str(error)) from None
    if kind in {JobKind.inpaint_remote.value, JobKind.image_edit.value}:
        region = str(p.get("region") or "").strip().lower().replace(" ", "-")
        if region:
            result["region"] = region
        pid = p.get("parent_asset_id")
        if pid not in (None, "", 0, "0"):
            result["parent_asset_id"] = as_int(pid, 0, 1, 2**31 - 1)
        if p.get("face_identity_min") is not None:
            result["face_identity_min"] = as_float(p.get("face_identity_min"), SAME_PERSON_MIN, 0.0, 1.0)
    return result


_common_params = common_params  # the historical name, still imported by callers


def refuse_adjusted(raw: dict, params: dict) -> None:
    """Refuse an explicit size or batch that `common_params` had to change.

    Custom sizes snap to /16 and fit the device's side limit, and a batch
    fits the card. The builder keeps doing both for stored jobs; a new request
    is refused instead, with the values that would run, so nothing it asked
    for is quietly reduced.
    """
    from ..problems import RequestError

    if params.get("aspect") == "Custom":
        width, height = int(params["width"]), int(params["height"])
        for side in ("width", "height"):
            if side in raw and float(raw[side]) != params[side]:
                raise RequestError(
                    400, f"{side} {raw[side]} cannot run as asked: this model renders sides "
                         f"that are multiples of 16 within its size limit, which makes "
                         f"{width}x{height}",
                    code="out_of_range", field=side,
                    suggestions=[f"Use width {width} and height {height}."])
    if "batch" in raw and int(float(raw["batch"])) != params["batch"]:
        raise RequestError(
            400, f"batch {raw['batch']} is more than this machine runs in one job; "
                 f"the most is {params['batch']}",
            code="out_of_range", field="batch",
            suggestions=[f"Use batch {params['batch']} or less."])


def attach_inputs(kind: str, params: dict, image_paths: Sequence[str] = (),
                  mask_path: str | None = None) -> dict:
    """Attach input files to `params` exactly as the upload routes do.

    Paths are already saved (an upload) or already owned (a gallery asset).
    Match-input sizing is resolved here, before the job is queued, so the
    persisted width/height are the ones the job will actually use.
    """
    paths = list(image_paths)
    row = operations.executor(kind)
    if row.inputs.max_images > 1 or row.operation == "edit":
        params["image_paths"] = paths
        return params
    if row.single_input:
        params["image_path"] = paths[0]
    if row.inputs.mask == "required":
        params["mask_path"] = mask_path
    if kind in (JobKind.img2img.value, JobKind.inpaint.value):
        _size_uploaded_input(params, params["image_path"])
    return params


def control_extras(params: dict, raw: dict) -> dict:
    """ControlNet's own controls, read from the raw payload."""
    params["control_mode"] = raw.get("control_mode", "canny")
    params["control_weight"] = as_float(raw.get("control_weight"), 0.7, 0.0, 1.0)
    return params


def _sampler_for(raw: object, scheduler_kind: SchedulerKind | None) -> str:
    name = str(raw or "default").lower()
    if name not in schedulers.OPTIONS or not schedulers.usable(name, scheduler_kind):
        return "default"
    return name


def outpaint_extras(params: dict, raw: dict) -> dict:
    """Outpaint's direction and growth, read from the raw payload."""
    params["direction"] = (raw.get("direction") if raw.get("direction") in DIRECTIONS else "all")
    params["expand_pct"] = max(MIN_PCT, min(as_int(raw.get("expand_pct"), DEFAULT_PCT, MIN_PCT, MAX_PCT),
                                            MAX_PCT))
    return params


def build_params(kind: str, raw: dict, image_paths: Sequence[str] = (),
                 mask_path: str | None = None, *, edit: EditRequest | None = None,
                 path_of: Callable[[int], str] | None = None) -> dict:
    """The complete params the generate route for `kind` would persist.

    For callers that already hold their inputs as files — Variant Set children
    reuse a gallery asset rather than an upload — so they queue a job that is
    indistinguishable from one a person submitted through the form. An edit
    given references by role passes them as `edit`, with `path_of` to find
    each asset's file, instead of `image_paths`.
    """
    params = common_params(raw, kind)
    if kind == JobKind.control_local.value:
        control_extras(params, raw)
    elif kind == JobKind.outpaint.value:
        outpaint_extras(params, raw)
    if edit is not None:
        assert path_of is not None, "an edit with references needs path_of"
        return attach_references(kind, params, edit, path_of)
    return attach_inputs(kind, params, image_paths, mask_path)


def edit_model(kind: str, params: dict) -> str:
    """The model an edit job runs: the chosen local variant, or the remote edit model."""
    if operations.executor(kind).backend == "local":
        from ..generators import variants

        return variants.repo_of(variants.get(params.get("model_variant"), lane="local"))
    return settings.qwen_edit_model


def attach_references(kind: str, params: dict, edit: EditRequest,
                      path_of: Callable[[int], str]) -> dict:
    """Allocate an edit's references to its model and record the plan on `params`.

    `image_paths` holds the files in the order the model receives them, and
    `reference_plan` says which role and asset each one is. The composed
    model prompt is stored as `model_prompt`; `prompt` stays as written.
    """
    from .. import edit_prompt, edit_references
    from ..problems import RequestError

    if params.get("input_fidelity") == "high":
        raise RequestError(400, "input_fidelity 'high' is a masked inpaint of one image and "
                                "cannot use references; use 'standard'",
                           code="invalid_request", field="input_fidelity")
    model = edit_model(kind, params)
    limit, label = edit_references.capacity(kind, model)
    plan = edit_references.allocate(edit.groups, limit, base=edit.base, model=label)
    params.pop("image_path", None)
    params["image_paths"] = [path_of(int(entry["asset_id"])) for entry in plan]
    params["reference_plan"] = plan
    if edit.skipped:
        params["reference_skipped"] = list(edit.skipped)
    prompts = edit_references.profile_prompts(edit.groups)
    if prompts:
        params["reference_prompts"] = prompts
    if (ref := edit_references.identity_ref(plan, edit.groups)) is not None:
        params["identity_ref"] = ref
    params["model_prompt"] = edit_prompt.compose(params["prompt"], plan, prompts,
                                                 family_key(model))
    prompt_limit = operations.executor(kind).prompt_chars
    if prompt_limit is not None:
        sent = _prompt_for_remote(params["model_prompt"], params)
        if len(sent) > prompt_limit:
            written = len(params["prompt"])
            allowed = max(0, prompt_limit - (len(sent) - written))
            raise RequestError(
                400, f"with these references the prompt may be at most {allowed} characters; "
                     f"it is {written}",
                code="invalid_request", field="prompt")
    return params


def _match_input_dimensions(params: dict, image: Image.Image, model: str) -> tuple[int, int]:
    """Resolve a source ratio into this model's quality-aware pixel bucket."""
    if params.get("aspect") != "Match input":
        return int(params.get("width") or 0), int(params.get("height") or 0)
    quality = str(params.get("quality", "Standard"))
    tier = quality if quality in {"Draft", "Standard", "High", "Ultra"} else "Standard"
    width, height = dims_for_ratio(
        image.width, image.height, tier=tier, device="local", family=family_key(model),
    )
    params["width"], params["height"] = width, height
    return width, height


def _size_uploaded_input(params: dict, path: str) -> None:
    """Persist truthful match-input dimensions before the job is queued."""
    if params.get("aspect") != "Match input":
        return
    from ..generators import variants

    model = variants.repo_of(variants.get(params.get("model_variant"), lane="local"))
    with Image.open(path) as uploaded:
        _match_input_dimensions(params, uploaded, model)


# ---- local image ----------------------------------------------------------
def _local_handler(mode: str):
    def handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
        from ..generators import local_image
        from ..queue import SkipItem, load_reporter

        image = Image.open(params["image_path"]).convert("RGB") if params.get("image_path") else None
        mask = Image.open(params["mask_path"]).convert("L") if params.get("mask_path") else None
        model = local_image.resolve_model(params.get("model_variant"))
        edit_plan = None
        # Missing inpaint_area means this is a legacy queued/rerun job. Preserve
        # its old cover-fit/output behavior exactly. Every new request records
        # the field and gets non-destructive source compositing.
        if mode == "inpaint" and "inpaint_area" in params and image is not None and mask is not None:
            from ..inpaint import plan_inpaint

            edit_plan = plan_inpaint(
                image, mask, regional=params.get("inpaint_area") == "masked area",
                padding=int(params.get("mask_padding", 64)),
                grow=int(params.get("mask_grow", 4)),
            )
            image, mask = edit_plan.input_image, edit_plan.input_mask
        asset_ids = []
        batch = max(1, int(params.get("batch", 1)))
        # width/height are 0 for legacy jobs → local_image falls back to res_for().
        w, h = int(params.get("width") or 0), int(params.get("height") or 0)
        if edit_plan is not None and edit_plan.regional:
            w, h = _match_input_dimensions(
                {**params, "aspect": "Match input"}, edit_plan.input_image, model)
        elif image is not None:
            w, h = _match_input_dimensions(params, image, model)
        if edit_plan is not None and image is not None and mask is not None and w and h:
            # Scaled, not cover-cropped: composite() maps the result back by
            # the inverse scale, so a crop here would shift the new pixels
            # against the source they are blended into.
            image = image.resize((w, h), Image.Resampling.LANCZOS)
            mask = mask.resize((w, h), Image.Resampling.NEAREST)
        # Legacy queued jobs and replayed params may still have `steps=None` or
        # `guidance=None` from older saved rows. Coerce them before casting so a
        # restart can resume the queue instead of immediately cratering every job.
        default_steps = 9
        default_guidance = 1.0
        safe_steps = params.get("steps")
        safe_guidance = params.get("guidance")
        if safe_steps is None:
            safe_steps = default_steps
        if safe_guidance is None:
            safe_guidance = default_guidance
        for i in range(batch):
            item_start, denoise_end, item_end = image_progress_window(params, i, batch)
            cb(item_start, f"image {i + 1}/{batch}")  # also the per-item cancellation point
            seed, prompt, negative = item_seed_prompts(params, i)
            # Per item, not per job: a batch can legitimately differ if an
            # adapter file disappears midway through it.
            warnings: list[str] = []
            metrics: dict[str, float] = {}
            try:
                img = local_image.generate(
                    mode=mode, prompt=prompt, negative_prompt=negative,
                    steps=int(safe_steps), guidance=float(safe_guidance),
                    seed=seed, width=w, height=h,
                    resolution=params.get("resolution", "720p"),
                    orientation=params.get("orientation", "portrait"),
                    image=image, mask=mask, strength=float(params.get("strength", 0.6)),
                    model=model, loras=params.get("loras") or [],
                    sampler=params.get("sampler", "default"),
                    report=load_reporter(job_id, mode),
                    warnings=warnings,
                    metrics=metrics,
                    progress_cb=lambda f, m, preview=None, _start=item_start, _end=denoise_end: cb(
                        _start + (_end - _start) * f, m, preview=preview),
                )
            except SkipItem:
                continue  # user skipped this batch item — move on to the next
            # Size BEFORE post-processing: that is what a rerun should request.
            # image_meta otherwise records the upscaled dimensions, and "reuse
            # all" feeds them back as generation dims.
            gen_w, gen_h = img.size
            if edit_plan is not None:
                img = edit_plan.composite(img, blur=int(params.get("mask_blur", 4)))
            img, post = apply_image_post(
                img, params, cb, start=denoise_end, end=item_end, metrics=metrics,
                warnings=warnings, seed=seed, model=model)
            effective_steps = local_image.effective_step_count(
                mode, int(safe_steps), float(params.get("strength", 0.6)), model)
            edit_meta = ({
                "inpaint_area": params.get("inpaint_area"),
                "mask_grow": params.get("mask_grow"),
                "mask_padding": params.get("mask_padding"),
                "mask_blur": params.get("mask_blur"),
                "canvas_width": edit_plan.source.width,
                "canvas_height": edit_plan.source.height,
            } if edit_plan is not None else {})
            meta = image_meta(params, img, prompt=prompt, seed=seed,
                              negative_prompt=negative,
                              width=gen_w, height=gen_h, post=post,
                              aspect=params.get("aspect", ""), mode=mode, model=model,
                              loras=params.get("loras") or [],
                              sampler=params.get("sampler", "default"),
                              effective_steps=effective_steps,
                              **metrics,
                              **edit_meta,
                              warnings=warnings)
            asset_ids.append(persist_image(img, job_id=job_id, generator=f"local_image:{mode}",
                                            meta=meta, tag=mode, params=params))
        return {"asset_ids": asset_ids}

    return handler


_txt2img_handler = _local_handler("txt2img")
_img2img_handler = _local_handler("img2img")
_inpaint_handler = _local_handler("inpaint")


def _identity_check(img: Image.Image, params: dict, plan: Sequence[dict[str, Any]],
                    paths: Sequence[str], warnings: list[str]) -> dict[str, Any] | None:
    """Score an output against the job's `identity_ref`; a miss is a warning.

    Runs on the CPU in the queue's worker thread, after the generation has
    released the GPU lock.
    """
    ref = params.get("identity_ref")
    if not ref:
        return None
    from .. import profiles

    source = None
    if ref.get("asset_ids"):
        first = next((n for n, e in enumerate(plan) if e.get("role") == "identity"), None)
        if first is not None and first < len(paths):
            try:
                with Image.open(paths[first]) as opened:
                    opened.load()
                    source = opened.copy()
            except OSError:
                source = None
    minimum = params.get("face_identity_min")
    record = profiles.judge(img, ref, source=source,
                            minimum=float(minimum) if minimum is not None else None)
    if warning := profiles.identity_warning(record):
        warnings.append(warning)
    return record


def _model_prompt(params: dict, prompt: str, plan: Sequence[dict[str, Any]],
                  family: str) -> str:
    """What the model is sent for one item: the stored `model_prompt` when the
    item's prompt is the job's as written, else the same composition over the
    item's expansion of it."""
    from .. import edit_prompt

    descriptions = params.get("reference_prompts") or {}
    stored = params.get("model_prompt")
    if isinstance(stored, str) and prompt == params.get("prompt"):
        return stored
    return edit_prompt.compose(prompt, plan, descriptions, family)


def _reference_warnings(params: dict) -> list[str]:
    """A sentence naming the reference set entries left out because they were unusable."""
    skipped = params.get("reference_skipped") or []
    if not skipped:
        return []
    named = ", ".join(f"{e['role']} #{e['asset_id']} ({e['reason']})" for e in skipped)
    return [f"Skipped reference images that could not be used: {named}."]


def _reference_meta(plan: Sequence[dict[str, Any]], model_prompt: str,
                    identity: dict[str, Any] | None) -> dict[str, Any]:
    """The metadata keys a role-aware edit adds; none for a plain edit."""
    if not plan:
        return {}
    out: dict[str, Any] = {"model_prompt": model_prompt, "reference_plan": list(plan)}
    if identity is not None:
        out["identity"] = identity
    return out


def _local_edit_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    """FLUX.2 klein reference editing: every image in `image_paths`, in order."""
    from ..generators import local_image
    from ..queue import SkipItem, load_reporter

    paths = list(params.get("image_paths") or [])
    if not paths:
        raise RuntimeError("A local edit needs a base image or a reference, and none was "
                           "attached. If this is a rerun, the original upload may have been swept.")
    references = []
    for path in paths:
        with Image.open(path) as opened:
            references.append(opened.convert("RGB"))
    plan = list(params.get("reference_plan") or [])
    model = local_image.resolve_model(params.get("model_variant"))
    family = family_key(model)
    has_base = not plan or plan[0].get("role") == "base"
    w, h = ((0, 0) if has_base
            else (int(params.get("width") or 0), int(params.get("height") or 0)))
    quality = str(params.get("quality") or "Standard")
    tier = quality if quality in local_image.QUALITY_TIERS else "Standard"
    steps = as_int(params.get("steps"), 4, 1, 100)
    guidance = as_float(params.get("guidance"), 1.0, 0.0, 30.0)
    asset_ids = []
    batch = max(1, int(params.get("batch", 1)))
    for i in range(batch):
        item_start, denoise_end, item_end = image_progress_window(params, i, batch)
        cb(item_start, f"image {i + 1}/{batch}")
        seed, prompt, negative = item_seed_prompts(params, i)
        model_prompt = _model_prompt(params, prompt, plan, family)
        warnings = _reference_warnings(params)
        metrics: dict[str, float] = {}
        try:
            img = local_image.generate(
                mode="reference_edit", prompt=model_prompt, negative_prompt=negative,
                steps=steps, guidance=guidance, seed=seed, width=w, height=h,
                references=references, quality=tier, model=model,
                loras=params.get("loras") or [], sampler=params.get("sampler", "default"),
                report=load_reporter(job_id, "reference_edit"),
                warnings=warnings, metrics=metrics,
                progress_cb=lambda f, m, preview=None, _start=item_start, _end=denoise_end: cb(
                    _start + (_end - _start) * f, m, preview=preview),
            )
        except SkipItem:
            continue
        gen_w, gen_h = img.size
        img, post = apply_image_post(
            img, params, cb, start=denoise_end, end=item_end, metrics=metrics,
            warnings=warnings, seed=seed, model=model)
        identity = _identity_check(img, params, plan, paths, warnings)
        meta = image_meta(params, img, prompt=prompt, seed=seed, negative_prompt=negative,
                          width=gen_w, height=gen_h, post=post,
                          aspect="Match input" if has_base else params.get("aspect", ""),
                          mode="reference_edit", model=model, inputs=len(paths),
                          loras=params.get("loras") or [],
                          sampler=params.get("sampler", "default"),
                          effective_steps=local_image.effective_step_count(
                              "reference_edit", steps, 1.0, model),
                          **_reference_meta(plan, model_prompt, identity),
                          **metrics, warnings=warnings)
        asset_ids.append(persist_image(img, job_id=job_id,
                                       generator="local_image:reference_edit",
                                       meta=meta, tag="edit", params=params))
    return {"asset_ids": asset_ids}


def fanout_variants(params: dict) -> list[dict] | None:
    """The per-job overrides of a combinatorial prompt, or None when it does not fan out."""
    if not params.get("combinatorial"):
        return None
    if count_variants(params.get("prompt", "")) <= 1:
        return None
    return [{"prompt": v, "batch": 1, "combinatorial": False}
            for v in expand_all(params.get("prompt", ""), cap=32)]


async def maybe_fanout(kind: str, params: dict, handler) -> dict | None:
    """Combinatorial toggle: queue one job per {a|b|c} combination (batch 1 each)."""
    variants = fanout_variants(params)
    if variants is None:
        return None
    return await submit_fanout(kind, params, handler, variants)


@router.post("/generate/image/local")
async def gen_local(payload: str = Form(...)) -> dict:
    require_local_gpu()
    params = common_params(parse_payload(payload), JobKind.image_local.value)
    require_model_access(params)
    fanned = await maybe_fanout(JobKind.image_local.value, params, _txt2img_handler)
    return fanned or await submit(JobKind.image_local.value, params, _txt2img_handler)


@router.post("/generate/image/img2img")
async def gen_img2img(payload: str = Form(...), image: UploadFile | None = None) -> dict:
    require_local_gpu()
    params = common_params(parse_payload(payload), JobKind.img2img.value)
    require_model_access(params)
    attach_inputs(JobKind.img2img.value, params, [require_upload(await save_upload(image))])
    return await submit(JobKind.img2img.value, params, _img2img_handler)


@router.post("/generate/image/inpaint")
async def gen_inpaint(payload: str = Form(...), image: UploadFile | None = None,
                      mask: UploadFile | None = None) -> dict:
    require_local_gpu()
    params = common_params(parse_payload(payload), JobKind.inpaint.value)
    require_model_access(params)
    image_path = require_upload(await save_upload(image))
    mask_path = require_upload(await save_upload(mask), "mask image")
    attach_inputs(JobKind.inpaint.value, params, [image_path], mask_path)
    return await submit(JobKind.inpaint.value, params, _inpaint_handler)


# ---- outpainting (local; inpaint on an extended canvas) -------------------
def _outpaint_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    from ..generators import local_image
    from ..outpaint import build, composite, plan, refine_priming
    from ..queue import SkipItem, load_reporter

    src = Image.open(params["image_path"]).convert("RGB")
    # Old queued rows can contain explicit nulls. dict.get(default) does not use
    # its default when the key exists with None, so normalize once before any
    # casts and let restart/resume run the same safe values as a fresh request.
    expand_pct = as_int(params.get("expand_pct"), DEFAULT_PCT, MIN_PCT, MAX_PCT)
    steps = as_int(params.get("steps"), 9, 1, 100)
    guidance = as_float(params.get("guidance"), 1.0, 0.0, 30.0)
    strength = as_float(params.get("strength"), OUTPAINT_STRENGTH, 0.05, 1.0)
    p = plan(src.width, src.height, params.get("direction", "all"), expand_pct)
    canvas, mask = build(src, p)
    # Continue image structure into the new area rather than smearing the border.
    # Best effort: falls back to build()'s canvas if OpenCV is unavailable.
    canvas = refine_priming(canvas, p)
    model = local_image.resolve_model(params.get("model_variant"))
    # The final canvas follows the source, but diffusion still has to stay in
    # the selected model's safe pixel bucket. Generate a proportional working
    # canvas and scale only the invented surroundings back; composite() restores
    # the original source pixels at their native resolution afterwards.
    from ..generators.base import dims_for

    work_w, work_h = dims_for(
        device="local", tier=str(params.get("quality") or "Standard"),
        width=p.canvas_w, height=p.canvas_h, family=family_key(model),
    )
    # Scaled to the working size rather than cover-cropped by the pipeline,
    # so resizing the result back lines its border up with the source.
    canvas = canvas.resize((work_w, work_h), Image.Resampling.LANCZOS)
    mask = mask.resize((work_w, work_h), Image.Resampling.NEAREST)
    asset_ids = []
    batch = max(1, int(params.get("batch", 1)))

    for i in range(batch):
        item_start, denoise_end, item_end = image_progress_window(params, i, batch)
        cb(item_start, f"extending {i + 1}/{batch}")
        seed, prompt, negative = item_seed_prompts(params, i)
        warnings: list[str] = []
        metrics: dict[str, float] = {}
        try:
            img = local_image.generate(
                mode="inpaint", prompt=prompt,
                negative_prompt=negative,
                steps=steps, guidance=guidance,
                seed=seed, width=work_w, height=work_h,
                image=canvas, mask=mask,
                # Measured, not assumed. The first implementation pinned this at
                # 0.95 on the theory that outpainting always paints new territory
                # so the primed canvas is worthless. That was wrong, and it was
                # the actual cause of the visible rectangle around the source: at
                # 0.95 the model ignores the edge-extended priming and invents its
                # own exposure. A sweep put the worst-channel seam at 3.2 levels
                # for 0.65, 4.8 for 0.80 and -15.6 for 0.95 — the cliff sits
                # between 0.80 and 0.95, and 0.65 produces a genuinely continuous
                # image. The priming smear is tonal guidance for the model, not
                # content to be preserved.
                strength=strength,
                model=model, loras=params.get("loras") or [],
                sampler=params.get("sampler", "default"),
                report=load_reporter(job_id, "outpaint"), warnings=warnings, metrics=metrics,
                progress_cb=lambda f, m, preview=None, _start=item_start, _end=denoise_end: cb(
                    _start + (_end - _start) * f, m, preview=preview),
            )
        except SkipItem:
            continue
        # Restore the true source pixels before any post-processing, so an
        # upscale or detail pass works on the composited image rather than on
        # the VAE's slightly-shifted copy of the original.
        if img.size != (p.canvas_w, p.canvas_h):
            img = img.resize((p.canvas_w, p.canvas_h), Image.Resampling.LANCZOS)
        img = composite(img, src, p)
        gen_w, gen_h = img.size
        img, post = apply_image_post(
            img, params, cb, start=denoise_end, end=item_end, metrics=metrics,
            warnings=warnings, seed=seed, model=model)
        effective_steps = local_image.effective_step_count(
            "inpaint", steps, strength, model)
        meta = image_meta(params, img, prompt=prompt, seed=seed, aspect="Custom",
                          negative_prompt=negative,
                          width=gen_w, height=gen_h, post=post,
                          mode="outpaint", model=model, loras=params.get("loras") or [],
                          sampler=params.get("sampler", "default"),
                          direction=params.get("direction", "all"),
                          expand_pct=expand_pct,
                          effective_steps=effective_steps,
                          **metrics,
                          warnings=warnings)
        asset_ids.append(persist_image(img, job_id=job_id, generator="local_image:outpaint",
                                       meta=meta, tag="outpaint", params=params))
    return {"asset_ids": asset_ids}


@router.post("/generate/image/outpaint")
async def gen_outpaint(payload: str = Form(...), image: UploadFile | None = None) -> dict:
    require_local_gpu()
    raw = parse_payload(payload)
    params = common_params(raw, JobKind.outpaint.value)
    require_model_access(params)
    attach_inputs(JobKind.outpaint.value, params, [require_upload(await save_upload(image))])
    outpaint_extras(params, raw)
    return await submit(JobKind.outpaint.value, params, _outpaint_handler)


# ---- Remote GPU image (batched in a single round-trip) ----------------------
def _remote_image_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    from ..generators.base import res_for
    from ..remote_gpu_client import decode_remote_image, run_remote

    batch = max(1, int(params.get("batch", 1)))
    w, h = int(params.get("width") or 0), int(params.get("height") or 0)
    if not (w and h):  # legacy job: derive from stored resolution/orientation
        w, h = res_for(params.get("resolution", "720p"), params.get("orientation", "portrait"))
    pairs = [item_seed_prompts(params, i) for i in range(batch)]
    seeds = [seed for seed, _prompt, _negative in pairs]
    prompts = [prompt for _seed, prompt, _negative in pairs]
    negatives = [negative for _seed, _prompt, negative in pairs]
    if params.get("background") == "transparent":
        prompts = [_prompt_for_remote(p, params) for p in prompts]
    cb(0.05, f"Remote GPU generating {batch} image(s) …")
    from ..generators import variants

    # Which configured remote image model to run. Resolved here rather than
    # passed through raw so a stored job names a variant the worker knows,
    # and recorded in the metadata below so the asset says what made it.
    remote_variant = variants.get(params.get("model_variant"), lane="colab")
    required_feature = "image_alt" if remote_variant.name == "alt" else None
    if required_feature:
        # This handler executes in the queue's worker thread, so a synchronous
        # refresh is safe here.  Do not trust a possibly empty startup cache:
        # older workers fall back from an unknown variant to their primary
        # model, which would make a custom-slot test falsely look successful.
        import asyncio

        from ..remote_gpu_client import remote_gpu_health

        health = asyncio.run(remote_gpu_health())
        if not health.get("connected") or required_feature not in set(health.get("features") or []):
            raise RuntimeError(
                f"The connected Remote GPU does not advertise its {remote_variant.name} image slot. "
                "Restart the Remote GPU worker with the regenerated runner before queuing this model."
            )
    resp = run_remote("/image", {
        "model_variant": remote_variant.name,
        "prompt": prompts[0], "prompts": prompts,
        "negative_prompt": negatives[0], "negative_prompts": negatives,
        "steps": int(params.get("steps", 30)), "guidance": float(params.get("guidance", 4.0)),
        "seed": seeds[0], "seeds": seeds, "width": w, "height": h,
        "speed": bool(params.get("speed_mode", False)),
    }, progress_cb=lambda f, m, preview=None: cb(0.05 + 0.8 * f, m, preview=preview),
        job_id=job_id)
    from ..queue import release_device

    release_device(job_id)

    images_b64 = resp.get("images_b64") or [resp["image_b64"]]
    if not isinstance(images_b64, list) or not images_b64 or len(images_b64) > batch:
        raise RuntimeError("Remote GPU returned an invalid image batch")
    asset_ids = []
    for i, b64 in enumerate(images_b64):
        cb(0.85 + 0.1 * (i / max(1, len(images_b64))), f"saving {i + 1}/{len(images_b64)}")
        raw = decode_remote_image(b64, max_side=max(w, h), max_pixels=w * h)
        gen_w, gen_h = raw.size
        post_start = 0.85 + 0.15 * (i / max(1, len(images_b64)))
        post_end = 0.85 + 0.15 * ((i + 1) / max(1, len(images_b64)))
        warnings: list[str] = []
        img, post = apply_image_post(raw, params, cb, start=post_start, end=post_end,
                                     warnings=warnings,
                                     seed=seeds[i] if i < len(seeds) else seeds[0])
        meta = image_meta(params, img, width=gen_w, height=gen_h, post=post, warnings=warnings,
                          prompt=prompts[i] if i < len(prompts) else prompts[0],
                          seed=seeds[i] if i < len(seeds) else seeds[0],
                          negative_prompt=negatives[i] if i < len(negatives) else negatives[0],
                          aspect=params.get("aspect", ""),
                          model=variants.repo_of(remote_variant), loras=[],
                          remote=True)
        asset_ids.append(persist_image(img, job_id=job_id, generator="colab_a100", meta=meta,
                                       tag="a100", params=params))
    return {"asset_ids": asset_ids}


@router.post("/generate/image/remote")
@router.post("/generate/image/colab", deprecated=True)
async def gen_remote(payload: str = Form(...)) -> dict:
    params = common_params(parse_payload(payload), JobKind.image_colab.value)
    fanned = await maybe_fanout(JobKind.image_colab.value, params, _remote_image_handler)
    return fanned or await submit(JobKind.image_colab.value, params, _remote_image_handler)


# ---- Remote GPU image editing (Qwen-Image-Edit, 1-3 input images) -----------
_FACE_IDENTITY_MIN = SAME_PERSON_MIN
_TRANSPARENT_INVARIANT = TRANSPARENT_BG_INVARIANT


def _png_b64(img: Image.Image) -> str:
    import base64
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _release_remote(job_id: int) -> None:
    from ..queue import release_device

    release_device(job_id)


def _prompt_for_remote(prompt: str, params: dict) -> str:
    text = (prompt or "").rstrip().rstrip(",")
    if params.get("background") == "transparent" and _TRANSPARENT_INVARIANT not in text:
        text = f"{text}, {_TRANSPARENT_INVARIANT}" if text else _TRANSPARENT_INVARIANT
    return text


def _high_fidelity_mask(image: Image.Image, params: dict) -> Image.Image:
    from ..generators import parsing

    region = str(params.get("region") or "").strip()
    if region:
        return parsing.mask_for(image, region)
    return parsing.protect_face_mask(image)


def _save_mask(mask: Image.Image) -> str:
    from ..utils.io import save_image

    return str(save_image(mask.convert("L"), "mask").path)


def _remote_edit_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    import base64

    from ..remote_gpu_client import decode_remote_image, run_remote

    if str(params.get("input_fidelity") or "standard") == "high":
        return _remote_inpaint_handler(job_id, params, cb, from_edit=True)

    paths = params.get("image_paths") or ([params["image_path"]] if params.get("image_path") else [])
    if not paths:
        raise RuntimeError("Image Edit requires at least one input image.")
    images_b64 = []
    for p in paths:
        with open(p, "rb") as f:
            images_b64.append(base64.b64encode(f.read()).decode())
    seed, written, negative = item_seed_prompts(params, 0)
    plan = list(params.get("reference_plan") or [])
    prompt = _prompt_for_remote(written, params)
    model_prompt = _prompt_for_remote(
        _model_prompt(params, written, plan, family_key(settings.qwen_edit_model)), params)
    cb(0.05, "Remote GPU editing …")
    resp = run_remote("/edit", {
        "prompt": model_prompt, "negative_prompt": negative,
        "steps": int(params.get("steps", 30)), "guidance": float(params.get("guidance", 4.0)),
        "seed": seed, "images_b64": images_b64,
        "speed": bool(params.get("speed_mode", False)),
    }, progress_cb=lambda f, m, preview=None: cb(0.05 + 0.85 * f, m, preview=preview),
        job_id=job_id)
    _release_remote(job_id)
    raw = decode_remote_image(resp["image_b64"])
    gen_w, gen_h = raw.size
    warnings = _reference_warnings(params)
    img, post = apply_image_post(raw, params, cb, start=0.9, end=1.0, warnings=warnings,
                                 seed=seed)
    identity = _identity_check(img, params, plan, paths, warnings)
    meta = image_meta(params, img, prompt=prompt, seed=seed, inputs=len(paths),
                      negative_prompt=negative,
                      width=gen_w, height=gen_h, post=post, warnings=warnings,
                      model=settings.qwen_edit_model, remote=True,
                      input_fidelity=params.get("input_fidelity", "standard"),
                      background=params.get("background", "opaque"),
                      **_reference_meta(plan, model_prompt, identity))
    aid = persist_image(img, job_id=job_id, generator="colab_edit", meta=meta, tag="edit",
                         params=params)
    return {"asset_ids": [aid]}


def _remote_inpaint_handler(job_id: int, params: dict, cb: ProgressCb,
                            *, from_edit: bool = False) -> dict:
    from ..generators.base import dims_for_ratio
    from ..inpaint import plan_inpaint
    from ..remote_gpu_client import decode_remote_image, run_remote

    source_path = params.get("image_path") or (params.get("image_paths") or [None])[0]
    if not source_path:
        raise RuntimeError("Remote inpaint requires a source image.")
    source = Image.open(source_path).convert("RGB")
    mask_path = params.get("mask_path")
    if mask_path:
        mask = Image.open(mask_path).convert("L")
    else:
        if str(params.get("input_fidelity") or "standard") != "high" and not params.get("region"):
            raise RuntimeError("Remote inpaint requires a mask.")
        cb(0.04, "building identity mask …")
        mask = _high_fidelity_mask(source, params)
        mask_path = _save_mask(mask)
        params["mask_path"] = mask_path
    plan = plan_inpaint(
        source, mask, regional=params.get("inpaint_area", "masked area") == "masked area",
        padding=int(params.get("mask_padding", 64)),
        grow=int(params.get("mask_grow", 4)),
    )
    quality = str(params.get("quality") or "Standard")
    tier = quality if quality in {"Draft", "Standard", "High", "Ultra"} else "Standard"
    family = family_key(settings.qwen_edit_model)
    work_w, work_h = dims_for_ratio(
        plan.input_image.width, plan.input_image.height, tier=tier, device="a100",
        family=family,
    )
    seed, prompt, negative = item_seed_prompts(params, 0)
    prompt = _prompt_for_remote(prompt, params)
    warnings: list[str] = list(params.get("warnings") or [])
    if from_edit:
        warnings.append("High fidelity used masked inpaint rather than a full-frame restyle.")
        extra = (params.get("image_paths") or [])[1:]
        if extra:
            warnings.append(
                "High fidelity inpaint uses the first image as the identity lock; "
                f"{len(extra)} extra reference(s) were not sent.")

    def _once(current_seed: int, strength: float) -> Image.Image:
        cb(0.08, "Remote GPU inpainting …")
        work = plan.input_image.resize((work_w, work_h), Image.Resampling.LANCZOS)
        work_mask = plan.input_mask.resize((work_w, work_h), Image.Resampling.NEAREST)
        resp = run_remote("/inpaint", {
            "prompt": prompt, "negative_prompt": negative,
            "steps": int(params.get("steps", 30)),
            "guidance": float(params.get("guidance", 4.0)),
            "seed": current_seed, "image_b64": _png_b64(work), "mask_b64": _png_b64(work_mask),
            "strength": float(strength),
            # plan_inpaint already owns the padded crop and lossless source overlay.
            # Diffusers resizes its image but not the mask before its own overlay,
            # so asking it to crop again can fail after rendering with a size mismatch.
            "padding_mask_crop": None,
            "speed": bool(params.get("speed_mode", False)),
        }, progress_cb=lambda f, m, preview=None: cb(0.08 + 0.72 * f, m, preview=preview),
            job_id=job_id)
        generated = decode_remote_image(resp["image_b64"], max_side=max(work_w, work_h),
                                        max_pixels=work_w * work_h)
        return plan.composite(generated, blur=int(params.get("mask_blur", 4)))

    strength = float(params.get("strength", 0.75))
    img = _once(seed, strength)
    gate = params.get("face_identity_min")
    if gate is None and (from_edit or str(params.get("input_fidelity")) == "high"):
        gate = _FACE_IDENTITY_MIN
    if gate is not None:
        try:
            from ..generators import identity

            score = identity.compare(source, img)
        except Exception as error:  # noqa: BLE001 — a missing runtime must not fail the job
            warnings.append(f"face identity skipped: {error}")
            score = None
        if score is not None and score < float(gate):
            cb(0.82, "identity lock missed — retrying once …")
            img = _once(seed + 1, min(1.0, strength + 0.1))
            try:
                score = identity.compare(source, img)
            except Exception:  # noqa: BLE001
                score = None
        if score is not None:
            params["face_identity"] = round(float(score), 4)
            if score < float(gate):
                warnings.append(
                    f"face similarity {score:.2f} is below the {float(gate):.2f} lock")
    _release_remote(job_id)

    gen_w, gen_h = img.size
    img, post = apply_image_post(img, params, cb, start=0.88, end=1.0, warnings=warnings)
    meta = image_meta(
        params, img, prompt=prompt, seed=seed, negative_prompt=negative,
        width=gen_w, height=gen_h, post=post, warnings=warnings,
        model=settings.qwen_edit_model, remote=True, mode="inpaint",
        inpaint_area=params.get("inpaint_area"),
        mask_grow=params.get("mask_grow"), mask_padding=params.get("mask_padding"),
        mask_blur=params.get("mask_blur"), canvas_width=plan.source.width,
        canvas_height=plan.source.height, mask_path=mask_path, source_path=source_path,
        input_fidelity=params.get("input_fidelity", "standard"),
        background=params.get("background", "opaque"),
        face_identity=params.get("face_identity"),
        parent_asset_id=params.get("parent_asset_id") or params.get("source_asset_id"),
    )
    aid = persist_image(img, job_id=job_id, generator="colab_inpaint", meta=meta,
                        tag="inpaint", params=params)
    return {"asset_ids": [aid]}


@router.post("/generate/image/edit")
async def gen_edit(payload: str = Form(...), image: UploadFile | None = None,
                   image_2: UploadFile | None = None,
                   image_3: UploadFile | None = None) -> dict:
    params = common_params(parse_payload(payload), JobKind.image_edit.value)
    paths = [await save_upload(f) for f in (image, image_2, image_3) if f is not None]
    attach_inputs(JobKind.image_edit.value, params, [p for p in paths if p])
    if not params["image_paths"]:
        raise HTTPException(status_code=400, detail="input image required")
    return await submit(JobKind.image_edit.value, params, _remote_edit_handler)


@router.post("/generate/image/edit-local")
async def gen_edit_local(payload: str = Form(...), image: UploadFile | None = None) -> dict:
    require_local_gpu()
    params = common_params(parse_payload(payload), JobKind.image_edit_local.value)
    require_model_access(params)
    attach_inputs(JobKind.image_edit_local.value, params,
                  [require_upload(await save_upload(image))])
    return await submit(JobKind.image_edit_local.value, params, _local_edit_handler)


@router.post("/generate/image/inpaint-remote")
async def gen_inpaint_remote(payload: str = Form(...), image: UploadFile | None = None,
                             mask: UploadFile | None = None) -> dict:
    params = common_params(parse_payload(payload), JobKind.inpaint_remote.value)
    image_path = require_upload(await save_upload(image))
    mask_file = await save_upload(mask)
    mask_path = require_upload(mask_file, "mask image") if mask_file else None
    if mask_path is None and not (params.get("region") or params.get("input_fidelity") == "high"):
        raise HTTPException(status_code=400, detail="mask image required")
    attach_inputs(JobKind.inpaint_remote.value, params, [image_path], mask_path)
    return await submit(JobKind.inpaint_remote.value, params, _remote_inpaint_handler)


# ---- local ControlNet (experimental; registry entry gated on ENABLE_CONTROLNET) ----
def _control_handler(job_id: int, params: dict, cb: ProgressCb) -> dict:
    from ..generators import control_pre, local_image
    from ..queue import SkipItem, load_reporter

    if not params.get("image_path"):
        raise RuntimeError("ControlNet requires an input image.")
    src = Image.open(params["image_path"]).convert("RGB")
    cb(0.02, f"preprocessing ({params.get('control_mode', 'canny')}) …")
    control = control_pre.preprocess(src, params.get("control_mode", "canny"))
    asset_ids = []
    batch = max(1, int(params.get("batch", 1)))
    w, h = int(params.get("width") or 1024), int(params.get("height") or 1024)
    for i in range(batch):
        item_start, denoise_end, item_end = image_progress_window(params, i, batch)
        cb(item_start, f"image {i + 1}/{batch}")
        seed, prompt, negative = item_seed_prompts(params, i)
        metrics: dict[str, float] = {}
        try:
            img = local_image.generate_control(
                prompt=prompt, negative_prompt=negative,
                steps=int(params.get("steps", 8)), guidance=float(params.get("guidance", 1.0)),
                seed=seed, width=w, height=h, control_image=control,
                control_weight=float(params.get("control_weight", 0.7)),
                metrics=metrics,
                report=load_reporter(job_id, "control"),
                progress_cb=lambda f, m, preview=None, _start=item_start, _end=denoise_end: cb(
                    _start + (_end - _start) * f, m, preview=preview),
            )
        except SkipItem:
            continue
        gen_w, gen_h = img.size
        warnings: list[str] = []
        img, post = apply_image_post(
            img, params, cb, start=denoise_end, end=item_end, metrics=metrics,
            warnings=warnings, seed=seed, model=settings.local_image_model)
        meta = image_meta(params, img, prompt=prompt, seed=seed,
                          negative_prompt=negative,
                          width=gen_w, height=gen_h, post=post, warnings=warnings,
                          control_mode=params.get("control_mode"),
                          control_weight=params.get("control_weight"),
                          model=settings.local_image_model, **metrics)
        asset_ids.append(persist_image(img, job_id=job_id, generator="local_image:control",
                                        meta=meta, tag="control", params=params))
    return {"asset_ids": asset_ids}


@router.post("/generate/image/control")
async def gen_control(payload: str = Form(...), image: UploadFile | None = None) -> dict:
    require_local_gpu()
    p = parse_payload(payload)
    params = common_params(p, JobKind.control_local.value)
    control_extras(params, p)
    attach_inputs(JobKind.control_local.value, params, [require_upload(await save_upload(image))])
    return await submit(JobKind.control_local.value, params, _control_handler)

