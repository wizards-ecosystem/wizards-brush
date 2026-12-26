"""Shared route helpers: job submission, upload checks, post-processing."""
from __future__ import annotations

import contextlib
import io
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

from .. import db, log, operations
from ..config import settings
from ..models import AssetKind, ExecutionPlan, Job
from ..prompt_engine import MAX_PROMPT_CHARS, prepare_prompt, seed_for
from ..queue import ProgressCb
from ..queue import submit as enqueue
from ..utils.io import save_image, stamp_name

logger = log.get("post")


class TemporaryFileResponse(FileResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            Path(self.path).unlink(missing_ok=True)


class ErrorDetail(BaseModel):
    """The body of a refused request.

    `detail` is always present. Job refusals also carry `code` and, when the
    server knows them, `field`, `valid_options` and `suggestions`.
    """
    detail: str = Field(description="What went wrong, written for the caller to act on.")
    code: str | None = Field(default=None, description="Stable machine-readable code.")
    field: str | None = Field(default=None, description="The input to change, when known.")
    valid_options: list[Any] | None = Field(
        default=None, description="Legal values for `field`, when the set is known.")
    suggestions: list[str] | None = Field(
        default=None, description="Up to three short corrections.")
    retryable: bool | None = Field(
        default=None, description="Whether the same request can succeed later, when known.")
    state: dict[str, Any] | None = Field(
        default=None, description="What the refusal left behind, when it changed something.")


_ERROR_TEXT = {
    400: "The request is invalid; `detail` names the setting or input to change.",
    401: "Missing or wrong `X-API-Token` (only when the server sets API_TOKEN).",
    404: "No such id, or the asset is in the trash.",
    409: "The current state does not allow it; `detail` says why.",
    502: "A provider did not confirm the action; `state` says what is still recorded.",
    503: "Not possible on this machine right now, for example the Remote GPU is offline.",
}


def error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI entries for the refusals a route can answer with, so the document
    describes failures as well as successes."""
    return {code: {"model": ErrorDetail, "description": _ERROR_TEXT[code]} for code in codes}


MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # generous for a local single-user app
MAX_UPLOAD_PIXELS = 64_000_000
MAX_UPLOAD_SIDE = 16_384
MAX_PROMPT = MAX_PROMPT_CHARS  # public route alias; one cap in prompt_engine
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


def normalize_request_id(raw: object) -> str | None:
    """A bounded opaque client submission id, or None for legacy callers."""
    value = str(raw or "").strip()
    if not value:
        return None
    if not _REQUEST_ID.fullmatch(value):
        raise HTTPException(
            status_code=400,
            detail="request_id must be 16-128 letters, numbers, underscores, or hyphens",
        )
    return value


def as_int(v: Any, default: int, lo: int, hi: int) -> int:
    """Clamped int coercion for schemaless params — a bad value falls back to the
    default instead of 500ing the route or blowing up later in the handler."""
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        n = default
    return max(lo, min(n, hi))


def as_float(v: Any, default: float, lo: float, hi: float) -> float:
    try:
        n = float(v)
    except (TypeError, ValueError):
        n = default
    return max(lo, min(n, hi))


def snap_scale(v: Any, default: int = 4) -> int:
    """The registry offers ×2 or ×4 for upscale/interpolation — snap anything else."""
    return 2 if as_int(v, default, 1, 4) <= 2 else 4


# ---- generation helpers (shared by image/video handlers) ------------------
def item_seed_prompt(params: dict[str, Any], i: int) -> tuple[int, str]:
    """The per-batch-item (seed, expanded prompt) pair. Every image handler derives
    both the same way — keep it in one place so seed_mode / wildcard expansion can't
    drift between txt2img, img2img, ControlNet, and the Remote GPU batch path."""
    seed = seed_for(int(params.get("seed", 0) or 0), i, params.get("seed_mode", "increment"))
    prompt = prepare_prompt(
        params.get("prompt", ""), i, seed=seed,
        syntax=str(params.get("prompt_syntax", "literal")),
    )
    return seed, prompt


def item_seed_prompts(params: dict[str, Any], i: int) -> tuple[int, str, str]:
    """Positive and negative use the same documented expansion and syntax."""
    seed, prompt = item_seed_prompt(params, i)
    negative = prepare_prompt(
        params.get("negative_prompt", ""), i, seed=seed,
        syntax=str(params.get("prompt_syntax", "literal")),
    )
    return seed, prompt, negative


_DERIVATIVE_SUMMARY_KEYS = frozenset({
    "upscaled", "face_restored", "detailed", "interpolated", "extended_from",
})


def _size_record(size: tuple[int, int]) -> dict[str, int]:
    return {"width": max(0, int(size[0])), "height": max(0, int(size[1]))}


def _legacy_post_record(value: Any) -> dict[str, Any] | None:
    """Turn the pre-v1 string form into the structured, append-only form.

    Old rows used strings such as ``upscaled_x4`` and copied a tool's summary
    keys over the previous tool's. Keeping those strings readable lets a newly
    derived asset preserve the whole ancestry without a destructive DB
    migration.
    """
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str) or not value:
        return None
    if value.startswith("upscaled_x"):
        scale = value.removeprefix("upscaled_x")
        return {
            "operation": "upscale",
            **({"scale": int(scale)} if scale.isdigit() else {}),
        }
    names = {"detailed": "detail", "face_restored": "face_restore"}
    return {"operation": names.get(value, value)}


def derivative_meta(
    src_meta: dict[str, Any] | None,
    *,
    operations: str | list[str] | list[dict[str, Any]],
    input_size: tuple[int, int],
    output_size: tuple[int, int],
    details: dict[str, Any] | None = None,
    inherit_diagnostics: bool = False,
) -> dict[str, Any]:
    """Build portable metadata for pixels derived from an existing result.

    ``width``/``height`` always describe *this file*. The ancestor's diffusion
    size is retained separately as ``generation_width``/``generation_height``;
    :func:`metadata.parameters_text` deliberately uses those values so its
    A1111 recipe remains the ancestor's recipe. ``post`` is an append-only list
    of records, so a second upscale cannot erase the first.

    Diagnostics are local to the job that emitted them. A standalone derivative
    therefore drops inherited warnings/ignored controls, while inline finishing
    can retain diagnostics produced by the same generation job.
    """
    meta = dict(src_meta or {})
    if not inherit_diagnostics:
        meta.pop("warnings", None)
        meta.pop("ignored_params", None)
    for key in _DERIVATIVE_SUMMARY_KEYS:
        meta.pop(key, None)

    in_w, in_h = (max(0, int(input_size[0])), max(0, int(input_size[1])))
    out_w, out_h = (max(0, int(output_size[0])), max(0, int(output_size[1])))
    generation_w = int(meta.get("generation_width") or meta.get("width") or in_w)
    generation_h = int(meta.get("generation_height") or meta.get("height") or in_h)
    meta.update({
        "generation_width": generation_w,
        "generation_height": generation_h,
        "width": out_w,
        "height": out_h,
    })

    history: list[dict[str, Any]] = []
    prior = meta.pop("post", [])
    if not isinstance(prior, list):
        prior = [prior]
    for value in prior:
        if record := _legacy_post_record(value):
            history.append(record)

    requested: list[Any] = operations if isinstance(operations, list) else [operations]
    current = (in_w, in_h)
    for index, value in enumerate(requested):
        record = _legacy_post_record(value)
        if not record:
            continue
        operation = str(record.get("operation") or "postprocess")
        next_size = current
        if operation == "upscale" and record.get("scale"):
            scale = max(1, int(record["scale"]))
            next_size = (current[0] * scale, current[1] * scale)
        # A finishing processor measures its own output (a resize changes the
        # size with no scale to infer it from), and that measurement wins.
        own = record.get("output_size")
        if isinstance(own, dict) and own.get("width") and own.get("height"):
            next_size = (int(own["width"]), int(own["height"]))
        if index == len(requested) - 1:
            # The encoder's actual result is authoritative over an advertised
            # scale (and over rounding performed by a particular tool).
            next_size = (out_w, out_h)
        record.update({
            "input_size": _size_record(current),
            "output_size": _size_record(next_size),
        })
        if details and len(requested) == 1:
            record.update(details)
        history.append(record)
        current = next_size
    meta["post"] = history
    return meta


def image_meta(params: dict[str, Any], img: Image.Image, *, prompt: str, seed: int,
               **extra: Any) -> dict[str, Any]:
    """Common metadata for a saved image. Handlers add their own keys (mode, model,
    control_mode, remote, …) via **extra — this fixes the shared keys so they can't
    silently diverge across generators.

    An empty `warnings` list is dropped rather than recorded. "Nothing went
    wrong" is the normal case, and a key that is present and empty on every
    successful image trains people to stop reading it.
    """
    from ..models import PARAM_SCHEMA_VERSION

    meta = {
        "_v": params.get("_v", PARAM_SCHEMA_VERSION),
        "prompt": prompt,
        "negative_prompt": params.get("negative_prompt", ""),
        "seed": seed,
        "steps": params.get("steps"),
        "guidance": params.get("guidance"),
        "width": img.width,
        "height": img.height,
        "quality": params.get("quality", ""),
        "raw_prompt": params.get("raw_prompt", prompt),
        "style_ids": params.get("style_ids") or [],
        "model_variant": params.get("model_variant", ""),
        "strength": params.get("strength"),
        "sampler": params.get("sampler", ""),
        "finish": params.get("finish", ""),
        **extra,
    }
    # Variant Set lineage — the set, item, combination and source assets that
    # produced this file. Only Variant Set children carry it, so an ordinary
    # asset's metadata is unchanged.
    variant = params.get("variant")
    if isinstance(variant, dict) and variant:
        meta["variant"] = variant
    if not meta.get("warnings"):
        meta.pop("warnings", None)
    # Inline finishing is still a derivative. Split its file dimensions from
    # the diffusion recipe in the same form used by standalone tools.
    post = meta.get("post")
    if isinstance(post, list) and post:
        input_size = (int(meta.get("width") or img.width), int(meta.get("height") or img.height))
        meta = derivative_meta(
            {k: v for k, v in meta.items() if k != "post"},
            operations=post,
            input_size=input_size,
            output_size=img.size,
            inherit_diagnostics=True,
        )
    return meta


def video_meta_base(params: dict[str, Any]) -> dict[str, Any]:
    """The render settings shared by every video meta dict (single clip + long
    stitched). Handlers add prompt/seed/model/engine/kind around it."""
    return {
        "num_frames": params["num_frames"],
        "steps": params["steps"],
        "guidance": params["guidance"],
        "fps": params["fps"],
        "quality": params["quality"],
        "resolution": params["resolution"],
        "orientation": params["orientation"],
    }


def validate_upload_dimensions(data: bytes) -> tuple[int, int]:
    """Inspect an untrusted image before a decoder can allocate its full canvas."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception as exc:
        raise ValueError("upload is not a valid image") from exc
    if (width <= 0 or height <= 0 or width > MAX_UPLOAD_SIDE or height > MAX_UPLOAD_SIDE
            or width * height > MAX_UPLOAD_PIXELS):
        raise ValueError(
            f"image dimensions exceed {MAX_UPLOAD_SIDE}px per side or "
            f"{MAX_UPLOAD_PIXELS:,} pixels"
        )
    return width, height


def load_uploaded_image(data: bytes) -> Image.Image:
    validate_upload_dimensions(data)
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            return ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:
        raise ValueError("upload is not a valid image") from exc


def model_key_for(kind: str, params: dict[str, Any]) -> str | None:
    """Which model this job will need, resolved once at creation.

    Returns the resolved model *id* rather than the UI variant name, because the
    id is what the pipeline caches are keyed by — comparing variants would go
    wrong the moment two variants resolve to the same model (which is exactly
    what happens when LOCAL_IMAGE_MODEL_HQ is unset).

    Only executors marked `model_keyed` run through a resident pipeline that
    must be swapped to serve another model, on the local card or the A100,
    which holds one 35-58 GB image model at a time. None means the job never
    makes anything reload: the remote lanes with no model choice, plus tools.
    """
    row = operations.find(kind)
    if row is None or not row.model_keyed:
        return None
    try:
        from ..generators import variants

        return variants.resolve(params.get("model_variant"), lane=row.variant_lane)
    except Exception:  # noqa: BLE001 — a key we cannot resolve costs one swap, not a job
        return None


def _submission_response(job) -> dict[str, Any]:
    """The original single/fan-out identity for a duplicate submission."""
    if job.group_id:
        siblings = db.list_jobs_by_group(job.group_id)
        ids = [int(sibling.id) for sibling in siblings if sibling.id is not None]
        return {"job_id": ids[0], "job_ids": ids, "group_id": job.group_id}
    return {"job_id": int(job.id)}


async def _create_and_enqueue(
    kind: str, params: dict[str, Any], handler: Callable, *, group_id: str | None,
    request_id: str | None, record_history: bool = True, plan: ExecutionPlan | None = None,
    request_digest: str | None = None, backend_id: str | None = None,
    model_key: str | None = None,
) -> tuple[Job, bool]:
    """Create or recover one ordinary job; only a new row is enqueued.

    The single place a job is born. Every submission path — a plain generate,
    a grid cell, a combinatorial prompt, a Variant Set child — goes through
    here, so model-key resolution and history cannot differ between them.
    """
    job, created = db.create_job_once(
        kind, params, group_id=group_id,
        model_key=model_key if model_key is not None else model_key_for(kind, params),
        request_id=request_id, plan=plan, request_digest=request_digest,
        backend_id=backend_id,
    )
    if not created:
        return job, False
    if record_history and not _for_client(request_id):
        # Record the prompt for history/recall (no-op for tool jobs with no prompt).
        with contextlib.suppress(Exception):  # history is best-effort, never block a job
            db.add_history(kind, params.get("prompt", ""), params.get("negative_prompt", ""), params)
    assert job.id is not None  # committed row always has a pk
    await enqueue(kind, job.id, handler)
    return job, True


async def submit(kind: str, params: dict[str, Any], handler: Callable,
                 group_id: str | None = None, request_id: str | None = None) -> dict:
    """Create or recover one idempotent job, enqueueing only a new row."""
    params = dict(params)
    embedded_request_id = params.pop("request_id", None)
    request_id = normalize_request_id(request_id or embedded_request_id)
    job, created = await _create_and_enqueue(
        kind, params, handler, group_id=group_id, request_id=request_id)
    if not created:
        return _submission_response(job)
    return {"job_id": job.id}


async def submit_group(
    kind: str, handler: Callable, children: Sequence[dict[str, Any]], *, group_id: str,
    request_ids: Sequence[str | None] | None = None, record_history: bool = True,
) -> list[tuple[Job, bool]]:
    """Fan out into sibling jobs sharing `group_id`: the one fan-out primitive.

    Each child is an ordinary job of `kind` — individually cancelable,
    rerunnable, reorderable and resumable after a restart — and each dict in
    `children` is persisted verbatim as that job's params. X/Y grids,
    combinatorial prompts and Variant Sets all produce their children here.

    `request_ids` gives each child its own idempotency key. A child whose key
    already names a job *in this group* is recovered rather than created (a
    retried Variant Set submission). A key that names a job in a *different*
    group means this whole fan-out already happened under an earlier request,
    so the loop stops there instead of duplicating that request's siblings; the
    caller decides what to return.

    Returns (job, created) per child submitted, in order.
    """
    out: list[tuple[Job, bool]] = []
    for index, params in enumerate(children):
        request_id = request_ids[index] if request_ids is not None else None
        job, created = await _create_and_enqueue(
            kind, dict(params), handler, group_id=group_id, request_id=request_id,
            record_history=record_history,
        )
        out.append((job, created))
        if not created and job.group_id != group_id:
            break
    return out


async def submit_fanout(kind: str, base_params: dict[str, Any], handler: Callable,
                        variants: list[dict[str, Any]], request_id: str | None = None) -> dict:
    """Fan one request out into N sibling jobs sharing a group_id (combinatorial
    prompts, X/Y grids). Each child is an ordinary job — individually cancelable,
    rerunnable, and reorderable."""
    import uuid

    base_params = dict(base_params)
    request_id = normalize_request_id(
        request_id
        or base_params.pop("request_id", None)
        or (variants[0].get("request_id") if variants else None)
    )
    if request_id and (existing := db.job_for_request(request_id)) is not None:
        return _submission_response(existing)

    group_id = uuid.uuid4().hex
    children: list[dict[str, Any]] = []
    for variant in variants:
        params = {**base_params, **variant, "grid_id": group_id}
        params.pop("request_id", None)  # only the first child owns the group identity
        children.append(params)
    submitted = await submit_group(
        kind, handler, children, group_id=group_id,
        request_ids=[request_id if index == 0 else None for index in range(len(children))],
    )
    first, created = submitted[0]
    if not created:  # a concurrent retry recovered the original group
        return _submission_response(first)
    job_ids = [int(job.id) for job, _created in submitted if job.id is not None]
    return {"job_id": job_ids[0], "job_ids": job_ids, "group_id": group_id}


# ---- finishing presets ----------------------------------------------------
# The UI asks one question ("Finishing") where it used to ask four. This is the
# expansion: preset -> (detail, face, upscale).
#
# The individual post_* flags remain the wire format, so nothing downstream had
# to learn about presets and a stored job still describes exactly which steps
# ran. Upscale is deliberately absent from "faces": it is by far the most
# expensive step and quadruples the file, which is a choice, not a polish.
_FINISH_STEPS: dict[str, tuple[bool, bool, bool]] = {
    "none": (False, False, False),
    "photoreal": (False, False, False),  # photography look; never GFPGAN
    "faces": (True, True, False),
    "upscale": (False, False, True),
    "faces + upscale": (True, True, True),
}


def resolve_finish(p: dict) -> tuple[str, bool, bool, bool]:
    """(normalised finish, detail, face, upscale) for a submitted request.

    An unrecognised value — including the absent key on a job saved before this
    control existed — means "custom", and the individual post_* flags decide.
    That is what keeps a rerun of an old job identical to its first run: those
    jobs carry post_upscale/post_face and no `finish` at all, and reading them
    as the "none" preset would silently drop the steps they were queued with.
    """
    name = str(p.get("finish", "") or "").strip().lower()
    steps = _FINISH_STEPS.get(name)
    if steps is None:
        return "custom", bool(p.get("post_detail")), bool(p.get("post_face")), bool(p.get("post_upscale"))
    return name, *steps


# ---- post-processing applied inline after a generation --------------------
def _adapter_name(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("path") or entry.get("name") or "")
    return str(entry)


def _post_failed(warnings: list[str] | None, step: str, error: Exception) -> None:
    if warnings is not None:
        reason = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        warnings.append(f"{step} did not run: {reason.rstrip('.')}.")


def _character_faces(params: dict, applied: Sequence[Any],
                     identity_images: Sequence[Image.Image]) -> str:
    """Why this image's faces belong to a character, or "" when they do not.

    GFPGAN restores a face toward a generic one. Measured 2026-12-13 on FLUX.2
    klein with a trained character adapter: two faces the detail pass had just
    rendered scored 0.75 and 0.66 likeness, and 0.46 and 0.51 after face
    restore, below where they started before the detail pass."""
    if identity_images or params.get("identity_ref"):
        return "this image's faces follow its identity references"
    detail = next((step for step in applied
                   if isinstance(step, dict) and step.get("operation") == "detail"), None)
    if detail and detail.get("regions") and detail.get("adapters"):
        return "the detail pass rendered its faces with the image's adapters"
    return ""


def apply_image_post(
    img: Image.Image, params: dict, cb: ProgressCb, *, start: float = 0.85, end: float = 1.0,
    metrics: dict[str, float] | None = None, warnings: list[str] | None = None,
    seed: int | None = None, model: str | None = None,
    identity_images: Sequence[Image.Image] = (),
) -> tuple[Image.Image, list[Any]]:
    """Run optional detailer / upscale / face-restore on a freshly generated image.

    Returns (image, applied) — the names of the steps that actually ran, so the
    metadata can record what happened to it. Without that, an upscaled asset is
    indistinguishable from a natively large one, and "reuse all" reads the
    post-processed dimensions back as generation dimensions.

    Every step catches broadly (not just ToolUnavailable): the expensive part —
    the generation — already succeeded, so a post step crashing (CUDA OOM, a
    mediapipe runtime error) must degrade to the un-postprocessed image, never
    discard it. Cancel/skip still propagates via the progress callback.

    `finish_steps` (see app/finishing.py) run after the preset's steps, in the
    order given. A step that fails is reported in `warnings`, when the caller
    passes a list, and never appears in `applied`.

    `seed` is the batch item's own seed and `model` the local model that made
    the image, and `identity_images` the job's identity references, which the
    detail pass conditions each face on where the model takes them. A job from
    another lane passes no model: its variant name means a different model
    here, so the detail pass runs the local default without the job's adapters
    and says so, unless the job has adapters or an identity reference, when it
    does not run at all (`detailer.choose_model`). `detail_faces` "small"
    re-renders only faces below `detailer.SMALL_FACE_FRACTION`; a job stored
    without it re-renders every face, as it did."""
    applied: list[Any] = []
    steps = params.get("finish_steps") or []
    if not (params.get("post_detail") or params.get("post_face") or params.get("post_upscale")
            or steps):
        return img, applied  # common path: no post steps — skip importing the tool stack

    from ..generators import postprocess as pp
    from ..queue import CancelledJob, SkipItem

    enabled = [
        name for name, on in (
            ("detail", params.get("post_detail")),
            ("face", params.get("post_face")),
            ("upscale", params.get("post_upscale")),
            ("steps", bool(steps)),
        ) if on
    ]

    def emit(fraction: float, message: str, preview: bytes | None = None) -> None:
        cb(start + (end - start) * max(0.0, min(fraction, 1.0)), message, preview=preview)

    def stage(name: str) -> tuple[float, float]:
        index = enabled.index(name)
        return index / len(enabled), (index + 1) / len(enabled)

    if params.get("post_detail"):
        lo, hi = stage("detail")
        emit(lo, "auto-detailing")
        try:
            from ..generators import detailer, local_image, variants

            loras = list(params.get("loras") or [])
            detail_model, switched = detailer.choose_model(
                model, default=local_image.resolve_model(None), adapters=loras,
                identity=bool(identity_images or params.get("identity_ref")))
            if switched and warnings is not None:
                warnings.append(switched)
            recipe = variants.by_repo(detail_model)
            detail_seed = int(seed if seed is not None else params.get("seed", 0) or 0)
            detail_steps = recipe.refine_steps if recipe else None
            detail_guidance = recipe.guidance if recipe else None
            faces = str(params.get("detail_faces") or "all")
            detail = detailer.refine(
                img, prompt=params.get("detail_prompt", ""),
                negative=params.get("negative_prompt", ""),
                steps=detail_steps, guidance=detail_guidance, seed=detail_seed,
                model=detail_model,
                loras=loras if model else [],
                sampler=str(params.get("sampler") or "default") if model else "default",
                references=list(identity_images) if model else [], faces=faces,
                warnings=warnings, metrics=metrics,
                progress_cb=lambda f, m, preview=None: emit(lo + (hi - lo) * f, m, preview),
            )
            img = detail.image
            applied.append({"operation": "detail", "model": detail_model, **detail.record(),
                            "faces": faces, "seed": detail_seed, "steps": detail_steps,
                            "guidance": detail_guidance,
                            "adapters": [_adapter_name(a) for a in loras] if model else []})
        except (CancelledJob, SkipItem):
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("auto-detail skipped: %s", e)
            _post_failed(warnings, "Auto-detail", e)
            emit(hi, f"auto-detail skipped: {e}")
        else:
            emit(hi, "auto-detail complete")
    character = _character_faces(params, applied, identity_images)
    if params.get("post_face") and character:
        lo, hi = stage("face")
        if warnings is not None:
            warnings.append(f"Face restore did not run: {character}, and face restore redraws "
                            "faces without them. Run the face_restore tool on the result to "
                            "apply it anyway.")
        emit(hi, "face restore left out to keep the character's face")
    elif params.get("post_face"):
        lo, hi = stage("face")
        emit(lo, "restoring faces")
        try:
            img = pp.restore_faces(
                img, progress_cb=lambda f, m: emit(lo + (hi - lo) * f, m))
            applied.append("face_restored")
        except (CancelledJob, SkipItem):
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("face restore skipped: %s", e)
            _post_failed(warnings, "Face restore", e)
            emit(hi, f"face restore skipped: {e}")
        else:
            emit(hi, "face restore complete")
    if params.get("post_upscale"):
        lo, hi = stage("upscale")
        scale = snap_scale(params.get("post_scale"))
        emit(lo, f"upscaling ×{scale}")
        try:
            source_size = img.size
            img = pp.upscale_image(
                img, scale=scale,
                progress_cb=lambda f, m: emit(lo + (hi - lo) * f, m),
            )
            clamped = img.size != (source_size[0] * scale, source_size[1] * scale)
            applied.append({
                "operation": "upscale",
                "scale": scale,
                "requested_size": _size_record(
                    (source_size[0] * scale, source_size[1] * scale)
                ),
                "clamped": clamped,
                "max_side": pp.MAX_UPSCALE_SIDE,
            })
            if clamped and warnings is not None:
                warnings.append(f"Upscale ×{scale} was limited to {img.width}×{img.height} "
                                f"by the {pp.MAX_UPSCALE_SIDE} px size ceiling.")
        except (CancelledJob, SkipItem):
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning("upscale skipped: %s", e)
            _post_failed(warnings, "Upscale", e)
            emit(hi, f"upscale skipped: {e}")
        else:
            emit(hi, "upscale complete")
    if steps:
        from .. import finishing

        lo, hi = stage("steps")
        img, records = finishing.run_steps(
            img, list(steps), lambda f, m: emit(lo + (hi - lo) * f, m), warnings)
        applied.extend(records)
    # `applied` only lists steps that SUCCEEDED — a step that degraded to a
    # warning must not claim credit in the metadata.
    return img, applied


def image_progress_window(params: dict, index: int, batch: int) -> tuple[float, float, float]:
    """(item start, denoise end, item end) with real room for finishing."""
    count = max(1, int(batch))
    item_start, item_end = index / count, (index + 1) / count
    has_post = bool(params.get("post_detail") or params.get("post_face") or params.get("post_upscale")
                    or params.get("finish_steps"))
    denoise_end = item_start + (item_end - item_start) * (0.85 if has_post else 1.0)
    return item_start, denoise_end, item_end


def _announce_asset(asset_id: int, job_id: int, kind: str) -> None:
    """Tell subscribers a finished asset exists, before the job that made it ends.

    A batch is ONE job, so a client that only refreshes on the job's terminal
    event sees nothing until the last image of eight is done — the first seven
    were already on disk and in the database, just unannounced. This is the
    missing edge.

    Deliberately carries ids only, not the asset row: the client refetches
    through the normal endpoint, so there is one serialization path for an asset
    instead of two that can disagree. Never fatal — an announcement that fails
    costs a late refresh, and the terminal job event still forces one.
    """
    try:
        from ..queue import hub

        hub.emit({"type": "asset", "id": asset_id, "job_id": job_id, "kind": kind})
    except Exception:  # a notification must never fail an asset already on disk
        logger.debug("could not announce asset %s", asset_id, exc_info=True)


def _stamp_client(meta: dict, job_id: int) -> dict:
    """Copy the submitting client into output metadata. The column is the record;
    the file's provenance has to carry it too, or an export loses it."""
    if meta.get("client"):
        return meta
    job = db.get_job(job_id)
    client = job.client if job is not None else ""
    if not client:
        return meta
    return {**meta, "client": client}


def persist_image(img: Image.Image, *, job_id: int, generator: str, meta: dict, tag: str,
                  params: dict[str, Any] | None = None) -> int:
    """Save an image, record it, and queue enrichment.

    `params` is the job's parameter dict as the handler received it. Pass it and
    the saved metadata reports which controls were sent but never read; omit it
    and nothing is reported. It is a separate argument because `meta` is a
    *derived* dict built by `image_meta` — it has no read history of its own, so
    handing it to the tracker asks the wrong object what happened.
    """
    meta = _stamp_client(meta, job_id)
    meta = _honest_meta(meta, job_id, params)
    # Embedded in the file itself, not only in the database: provenance and the
    # A1111-style parameters block travel with the image when it is exported.
    saved = save_image(img, tag, meta=meta, kind=generator)
    if saved.metadata_error:
        warning = (
            "Portable metadata could not be embedded in this PNG; its recipe remains "
            "available in The Wizard's Brush library."
        )
        current = list(meta.get("warnings") or [])
        if warning not in current:
            current.append(warning)
        meta = {**meta, "warnings": current,
                "metadata_embed_error": saved.metadata_error}
    asset = db.add_asset(AssetKind.image.value, saved.path, thumb=saved.thumb,
                         width=saved.width, height=saved.height,
                         job_id=job_id, generator=generator, meta=meta,
                         content_hash=saved.content_hash, size_bytes=saved.size_bytes,
                         mime_type="image/png")
    assert asset.id is not None
    if not _job_for_client(job_id):
        _enrich(asset.id)
        if generator != "mask":
            _evaluate(asset.id)
    _announce_asset(asset.id, job_id, "image")
    return asset.id


def _honest_meta(meta: dict, job_id: int, params: dict[str, Any] | None = None) -> dict:
    """Strip parameters the handler never read, and record which they were.

    Metadata that lists a setting which had no effect is worse than metadata that
    omits it: re-running from it produces something different and nothing says
    why. See app/params.py.

    The read history lives on `params` — the TrackedParams the queue handed the
    handler — not on `meta`, which `image_meta` built fresh. So the unused set is
    computed from `params`, and any key of that name is then dropped from `meta`
    too, since a value the handler never looked at did not shape this image.
    """
    from ..params import split_metadata

    _kept, ignored = split_metadata(params if params is not None else meta)
    # A remote worker can supply its own fixed adapter. That adapter is derived
    # by the handler (rather than read from the public request's loras
    # control), so it must remain provenance even when the unused-control audit
    # sees an empty request-side loras value.
    if meta.get("loras"):
        ignored = [key for key in ignored if key != "loras"]
    if not ignored:
        return meta
    dropped = set(ignored)
    kept = {k: v for k, v in meta.items() if k not in dropped}
    kept["ignored_params"] = ignored
    logger.debug("job %s: params sent but never read: %s", job_id, ignored)
    return kept


def _for_client(request_id: str | None) -> bool:
    """A session host's job for a client: the client adopts its outputs and runs
    history, captions and checks on its own copies, so the host runs none."""
    from ..remote.host import REQUEST_PREFIX

    return bool(request_id) and str(request_id).startswith(REQUEST_PREFIX)


def _job_for_client(job_id: int) -> bool:
    job = db.get_job(job_id)
    return job is not None and _for_client(job.request_id)


def _enrich(asset_id: int) -> None:
    """Queue async captioning; must never block or fail a save."""
    try:
        from .. import enrichment

        enrichment.enqueue(asset_id)
    except Exception:  # noqa: BLE001
        pass


def _evaluate(asset_id: int) -> None:
    """Queue the default evaluation pass; must never block or fail a save."""
    try:
        from .. import enrichment

        enrichment.enqueue_evaluation(asset_id)
    except Exception:
        logger.debug("could not queue evaluation of asset %s", asset_id, exc_info=True)


def persist_video(data: bytes, *, job_id: int, generator: str, meta: dict, tag: str,
                  post_interpolate: bool, cb: ProgressCb) -> int:
    """Persist raw mp4 bytes (Remote GPU downloads arrive in memory)."""

    settings.ensure_dirs()
    tmp = settings.videos_dir / f"_persist_{stamp_name(tag, 'mp4')}"
    tmp.write_bytes(data)
    return persist_video_file(tmp, job_id=job_id, generator=generator, meta=meta, tag=tag,
                              post_interpolate=post_interpolate, cb=cb)


def persist_video_file(src: Path, *, job_id: int, generator: str, meta: dict, tag: str,
                       post_interpolate: bool, cb: ProgressCb) -> int:
    """Persist a finished video that already lives on disk — MOVED (not copied)
    into videos_dir, so a multi-hundred-MB stitched clip never round-trips
    through RAM just to be written back out."""
    import shutil

    from ..generators import postprocess as pp
    from ..utils.io import require_video_output_space, video_thumb

    settings.ensure_dirs()
    path = settings.videos_dir / stamp_name(tag, "mp4")
    shutil.move(str(src), path)
    thumb, w, h = video_thumb(path, path.name)
    if post_interpolate:
        cb(0.95, "interpolating frames")
        try:
            out = path.with_name(path.stem + "_smooth.mp4")
            require_video_output_space(path.parent, [path])
            pp.interpolate_video(path, out, factor=2)
            new_thumb, nw, nh = video_thumb(out, out.name)  # refresh poster + dims
            if new_thumb:
                thumb, w, h = new_thumb, nw, nh
            path.unlink(missing_ok=True)
            path = out
        except Exception as e:  # noqa: BLE001
            logger.warning("interpolate skipped: %s", e)
            cb(0.97, f"interpolate skipped: {e}")
    # The video is moved into place rather than written here (a stitched clip can
    # be hundreds of MB and must not round-trip through RAM), so it is hashed by
    # streaming the file rather than the write-and-hash path images take.
    from ..utils.hashing import hash_file

    digest = hash_file(path) or ""
    meta = _stamp_client(meta, job_id)
    asset = db.add_asset(AssetKind.video.value, path, thumb=thumb, width=w, height=h,
                         job_id=job_id, generator=generator, meta=meta,
                         content_hash=digest,
                         size_bytes=path.stat().st_size if path.exists() else 0,
                         mime_type="video/mp4")
    assert asset.id is not None
    if settings.effective_bool("embed_metadata"):
        _write_video_sidecar(path, asset_id=asset.id, job_id=job_id, generator=generator,
                             width=w, height=h, content_hash=digest, meta=meta)
    if not _job_for_client(job_id):
        _enrich(asset.id)
    _announce_asset(asset.id, job_id, "video")
    return asset.id


def _write_video_sidecar(
    path: Path, *, asset_id: int, job_id: int, generator: str, width: int, height: int,
    content_hash: str, meta: dict,
) -> None:
    """Write portable metadata beside MP4 without re-encoding a large clip."""

    from ..version import get_version

    payload = {
        "schema": "wizards-brush-video/v1",
        "app": {"name": "The Wizard's Brush", "version": get_version()},
        "asset_id": asset_id,
        "job_id": job_id,
        "filename": path.name,
        "generator": generator,
        "width": width,
        "height": height,
        "content_hash": content_hash,
        "generation": meta,
    }
    sidecar = path.with_suffix(path.suffix + ".json")
    temporary = sidecar.with_suffix(sidecar.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(sidecar)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        logger.warning("video metadata sidecar skipped: %s", error)
