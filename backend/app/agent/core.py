"""The agent adapter: service calls in, compact JSON out.

Nothing here generates pixels or decides anything the HTTP API does not. Each
function validates its arguments with the API's own models, calls the service
the route calls, and returns plain JSON with paths shown relative to the app
folder. Refusals are `RequestError`s, the API's problem objects. MCP uses it,
so a job it submits is the job the form and `POST /api/jobs` submit.
"""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..models import AssetRead, JobRead
from ..problems import RequestError, as_request_error, close_suggestions
from ..redaction import redact
from ..routers import assets, job_api
from ..routers.job_api import DryRunResult, JobCreate, JobSubmission, JobWait

_DATA_PREFIX = "data:image/"
_TERMINAL = frozenset({"done", "error", "canceled"})
IMPORT_MAX_PATHS = 50
EXPORT_MAX_FILES = 100
VIEW_MAX_ASSETS = 24
VIEW_DEFAULT_PX = 768
VIEW_MIN_PX = 128
VIEW_MAX_PX = 2048
FETCH_MAX_BYTES = 16 * 1024 * 1024
MASK_MAX_BYTES = 16 * 1024 * 1024
ARTIFACT_MAX_BYTES = 16 * 1024 * 1024
SEARCH_MAX = 50
LIST_PAGE = 50
LIST_MAX = 200
WAIT_MAX_SECONDS = 60.0

def _json(value: Any) -> Any:
    return jsonable_encoder(value)


def invalid(error: ValidationError, prefix: str = "") -> RequestError:
    """A pydantic refusal in the shape of a refused setting."""
    first: Any = error.errors()[0] if error.errors() else {}
    path = ".".join(str(part) for part in first.get("loc") or () if part != "body")
    field = ".".join(p for p in (prefix, path) if p) or None
    message = str(first.get("msg") or "invalid request")
    return RequestError(400, f"{field}: {message}" if field else message,
                        code="invalid_request", field=field)


def parse[M: BaseModel](model: type[M], data: Any, field: str = "body") -> M:
    """`data` checked by the API's own model, refused as a problem object."""
    try:
        return model.model_validate(data if data is not None else {})
    except ValidationError as error:
        raise invalid(error, field) from None


def need(value: Any, field: str, action: str) -> Any:
    if value is None:
        raise RequestError(400, f"{action} needs {field}", code="missing_input", field=field)
    return value


# ---- views ---------------------------------------------------------------------------------
def public_job(row: JobRead) -> dict[str, Any]:
    return row.model_dump(mode="json")


def job_view(row: JobRead, *, full: bool = False) -> dict[str, Any]:
    if full:
        return public_job(row)
    out: dict[str, Any] = {"id": row.id, "kind": row.kind, "status": row.status,
                           "progress": round(float(row.progress or 0.0), 3)}
    if row.message:
        out["message"] = row.message
    if row.error:
        out["error"] = row.error.strip().splitlines()[-1][:400]
    for name in ("group_id", "plan_id"):
        if getattr(row, name) is not None:
            out[name] = getattr(row, name)
    return out


def estimate(kind: str, params: dict[str, Any], job_id: int | None = None) -> dict[str, Any]:
    """`{estimate: {seconds, confidence}}` from past runs of the kind: a job's time
    left once running, or its run time, never its wait in the queue. Empty when
    there is too little history to say."""
    from .. import db, eta

    row = db.get_job(job_id) if job_id is not None else None
    if row is None:
        found = eta.for_params(kind, params)
    elif row.status == "running":
        found = eta.for_running(row)
    elif row.status == "queued":
        found = eta.for_queued(row)
    else:
        return {}
    if found.seconds is None:
        return {}
    return {"estimate": {"seconds": round(found.seconds), "confidence": found.confidence,
                         "excludes": "time waiting in the queue"}}


def _mime(asset: AssetRead) -> str:
    from .. import db

    content = db.content_of(int(asset.id))
    if content is not None and content.mime_type:
        return content.mime_type
    return "video/mp4" if asset.kind == "video" else "image/png"


def public_asset(asset: AssetRead) -> dict[str, Any]:
    """The whole asset record, with `file_url`, MIME type, warnings and plan."""
    from .. import db

    data = asset.model_dump(mode="json")
    data["meta"] = redact(data.get("meta") or {})
    data["file_url"] = f"/api/assets/{asset.id}/file"
    data["mime_type"] = _mime(asset)
    meta = asset.meta or {}
    warnings = meta.get("warnings")
    data["warnings"] = list(warnings) if isinstance(warnings, list) else []
    if asset.kind == "video":
        frames, fps = meta.get("num_frames"), meta.get("fps")
        data["duration_s"] = (round(float(frames) / float(fps), 3)
                              if isinstance(frames, (int, float)) and isinstance(fps, (int, float))
                              and fps else None)
    job = db.get_job(int(asset.job_id)) if asset.job_id is not None else None
    data["plan_id"] = job.plan_id if job is not None else None
    return data


def evaluation_brief(summary: dict[str, Any]) -> dict[str, Any]:
    """The summary with `worst` over checks that ran: one that could not run is
    counted, never a flag."""
    counts = summary.get("counts") or {}
    worst = next((s for s in ("fail", "warn") if counts.get(s)), "pass")
    return {**summary, "worst": worst}


def asset_view(asset: AssetRead, *, full: bool = False) -> dict[str, Any]:
    if full:
        return public_asset(asset)
    out: dict[str, Any] = {"id": asset.id, "kind": asset.kind, "width": asset.width,
                           "height": asset.height, "file_url": f"/api/assets/{asset.id}/file"}
    if asset.job_id is not None:
        out["job_id"] = asset.job_id
    if asset.rating:
        out["rating"] = asset.rating
    if asset.favorite:
        out["favorite"] = True
    if asset.tags:
        out["tags"] = list(asset.tags)
    if asset.evaluation:
        out["evaluation"] = evaluation_brief(asset.evaluation)
    if asset.deleted_at is not None:
        out["trashed"] = True
    warnings = (asset.meta or {}).get("warnings")
    if isinstance(warnings, list) and warnings:
        out["warnings"] = list(warnings)
    return out


def assets_by_id(ids: list[int], *, full: bool = False,
                 include_trashed: bool = False) -> list[dict[str, Any]]:
    """Asset views in the order given, each with its evaluation summary."""
    from .. import db, evaluations
    from ..models import Asset

    if include_trashed:
        with db.session() as s:
            rows = [r for r in (s.get(Asset, i) for i in ids) if r is not None]
    else:
        rows = db.get_assets(ids)
    by_id = {int(r.id): r for r in rows if r.id is not None}
    summaries = evaluations.summaries(list(by_id))
    return [asset_view(AssetRead.of(by_id[i], evaluation=summaries.get(i)), full=full)
            for i in ids if i in by_id]


# ---- discovery -----------------------------------------------------------------------------
async def describe(kind: str) -> dict[str, Any]:
    """One kind, including the JSON Schema `POST /api/jobs` enforces."""
    catalogue = await job_api.live_catalogue()
    if kind in catalogue:
        return catalogue[kind].model_dump(mode="json")
    known = sorted(catalogue)
    raise RequestError(
        404, f"unknown kind '{kind}'",
        code="kind_unavailable", field="kind", valid_options=known,
        suggestions=close_suggestions(kind, known) or ["Call capabilities to see what runs here."],
    )


def _models(info: job_api.JobKindInfo) -> list[str]:
    found = ((info.params.get("properties") or {}).get("model_variant") or {}).get("enum")
    return [str(v) for v in found] if isinstance(found, list) else []


async def capabilities(kind: str | None = None, *, intent_schema: bool = False) -> dict[str, Any]:
    """What runs where, the intent vocabulary, saved references by name, limits."""
    if kind is not None:
        return await describe(kind)
    from .. import db, finishing, intents, profiles, reference_summaries, references, sessions
    from ..backends import local as local_backend
    from ..studio import catalogue as presets
    from ..studio import targets

    catalogue = await job_api.live_catalogue()
    remote = await job_api.remote_state()
    operations: dict[str, list[dict[str, Any]]] = {}
    for info in catalogue.values():
        row: dict[str, Any] = {"backend": info.backend, "kind": info.kind,
                               "available": info.available}
        if not info.available:
            row["reason"] = info.unavailable_reason
        if models := _models(info):
            row["models"] = models
        operations.setdefault(info.operation, []).append(row)
    saved: dict[str, list[dict[str, Any]]] = {kind_: [] for kind_ in references.KINDS}
    for item in await asyncio.to_thread(reference_summaries.listing):
        entry: dict[str, Any] = {"id": item["id"], "name": item["name"],
                                 "revision": item["head_revision"]}
        if item.get("character"):
            entry["character"] = item["character"]["name"]
        if item.get("health"):
            entry["health"] = item["health"]["state"]
        if item.get("adapters"):
            entry["adapters"] = await asyncio.to_thread(_character_adapters, int(item["id"]))
        saved[item["kind"]].append(entry)
    schema = intents.schema()
    intent: dict[str, Any] = {
        "operations": {row["operation"]: row["meaning"] for row in schema["operations"]},
        "roles": {row["role"]: row["meaning"] for row in schema["roles"]},
        "settings": schema["settings"],
        "mask_shape": "intent.mask or run inputs.mask may be {box: [x0, y0, x1, y1]}, "
                      "{ellipse: [...]} or {polygon: [[x, y], ...]} in fractions 0-1 of the "
                      "target from its top-left, with feather and invert; it is stored as a "
                      "mask asset.",
        "turn": "{parent_id, text, intent: {operation, target, mask, count, keep, references: "
                "{role: [asset ids] | {reference_set, revision?, asset_ids?}}, prompt}, "
                "state: {references, settings}, compile, dry_run, request_id}. "
                "asset_ids selects ordered candidates within the role. The full character "
                "set still determines identity scoring and adapter lookup.",
    }
    if intent_schema:
        intent["schema"] = {"intent": schema["intent"], "state": schema["state"],
                            "refusals": schema["refusals"]}
    return _json({
        "operations": operations,
        "remote_gpu": {"connected": bool(remote.get("connected")),
                       "reason": job_api.remote_blocker(remote),
                       "routing": {
                           "turn": "This machine when it can run the operation, else the "
                                   "Remote GPU if connected; state.settings.backend pins one.",
                           "run_kind": "The kind names where it runs.",
                           "run_preset": targets.policy()}},
        "local_gpu": local_backend.gpu_state(),
        "intent": intent,
        "characters": saved["character"], "outfits": saved["outfit"],
        "styles": saved["style"], "scenes": saved["scene"], "reference_sets": saved["generic"],
        "presets": [{"id": p["id"], "name": p["name"], "operation": p["operation"]}
                    for p in presets.listing()],
        "recipes": [{"slug": r.slug, "name": r.name, "kind": r.kind} for r in _recipes()],
        "collections": [{"id": c.id, "name": c.name, "assets": n}
                        for c, n in await asyncio.to_thread(db.list_collections)],
        "finishing": [p["name"] for p in finishing.describe() if p["available"]],
        "limits": {"count": 8, "turn_jobs": sessions.MAX_JOBS,
                   "references_per_role": sessions.MAX_REFERENCE_IDS,
                   "score_assets": profiles.MAX_SCORE_ASSETS, "prompt_chars": 8000,
                   "fetch_bytes": FETCH_MAX_BYTES, "wait_seconds": WAIT_MAX_SECONDS,
                   "search_page": SEARCH_MAX},
    })


def _character_adapters(set_id: int) -> list[dict[str, Any]]:
    """A character's attached adapters and the local model variants that apply them."""
    from ..training import adapters

    return [{"resource": a["resource"], "family": a["family"], "scale": a["scale"],
             "trigger": a["trigger"], "installed": a["path"] is not None,
             "variants": adapters.usable_variants(a) if a["path"] is not None else []}
            for a in adapters.attached(set_id)]


def _recipes() -> list[Any]:
    from .. import db

    return list(db.list_recipes(200))


# ---- jobs ----------------------------------------------------------------------------------
async def submit(body: JobCreate) -> JobSubmission | DryRunResult | job_api.PreparedPlan:
    return await job_api.create_job(body)


def _shape_in(request: dict[str, Any]) -> Any:
    from ..mask_shapes import MaskShape

    inputs = request.get("inputs")
    mask = inputs.get("mask") if isinstance(inputs, dict) else None
    if not isinstance(mask, dict):
        return None
    return parse(MaskShape, mask, field="request.inputs.mask")


async def run_shaped(request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None,
                                                         DryRunResult | None]:
    """A run request whose inputs.mask is a shape, drawn on inputs.images[0].

    Returns the request with the stored mask's id in its place and the account
    of the shape. A dry run draws the shape to check it and stores nothing: the
    job is judged with the target standing in for the mask, which has its size.
    """
    from .. import mask_shapes

    shape = _shape_in(request)
    if shape is None:
        return request, None, None
    inputs = dict(request["inputs"])
    images = inputs.get("images") or []
    target = images[0] if isinstance(images, list) and images else None
    if not isinstance(target, int) or isinstance(target, bool):
        target = None
    dry = bool(request.get("dry_run"))
    if dry and ("recipe" in request or not request.get("kind")):
        raise RequestError(400, "a mask shape is checked in a dry run only in the kind form",
                           code="invalid_request", field="request.inputs.mask",
                           suggestions=["Send {kind, params, inputs} with dry_run, or run "
                                        "without dry_run."])
    resolved = await asyncio.to_thread(
        mask_shapes.resolve, shape, target, field="request.inputs.mask",
        target_field="request.inputs.images", persist=not dry)
    account = resolved.account
    assert account is not None
    if not dry:
        inputs["mask"] = resolved.asset_id
        return {**request, "inputs": inputs}, account, None
    body = parse(JobCreate, {**request, "inputs": {**inputs, "mask": target}}, field="request")
    checked = await job_api.create_job(body)
    assert isinstance(checked, DryRunResult)
    checked.params.pop("mask_path", None)
    return request, account, checked


async def wait(job_id: int, timeout: float) -> JobWait:
    return await job_api.wait_job(job_id, timeout)


async def job(job_id: int) -> JobRead:
    from .. import db

    row = db.get_job(job_id)
    if row is None:
        raise RequestError(
            404, "job not found", code="not_found", field="job_id",
            suggestions=["Check the job id, or submit the job again."],
        )
    return JobRead.of(row)


def plan_view(plan: job_api.PreparedPlan, *, full: bool = False) -> dict[str, Any]:
    if full:
        return plan.model_dump(mode="json")
    body = plan.plan
    return _json({"dry_run": True, "ready": plan.ready, "submittable": plan.submittable,
                  "seed": plan.seed, "duplicate": plan.duplicate, "job_id": plan.job_id,
                  "hashes": body.get("hashes"), "readiness": body.get("readiness")})


async def stored_plan(plan_id: int) -> dict[str, Any]:
    return _json((await job_api.read_plan(plan_id)).model_dump())


async def cancel(job_id: int, *, wait_seconds: float = 0.0) -> dict[str, Any]:
    """Cancel through the queue the jobs route uses, then say what really happened.

    Queued work is removed and settles at once. A running job is only asked to
    stop: the lane checks at its next progress step, and a Remote GPU job's own
    polling loop sends the worker its cancel. Until the job row settles that is
    `cancellation_requested`, never "canceled".
    """
    from .. import db, queue

    row = db.get_job(job_id)
    if row is None:
        raise RequestError(404, "job not found", code="not_found", field="job_id",
                           suggestions=["Check the job id."])
    before = row.status
    if before in _TERMINAL:
        return {"job_id": job_id, "state": "already_settled", "status": before,
                "changed": False, "settled": True}
    lane = queue.lane_of(row)
    changed = queue.cancel(job_id)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, min(float(wait_seconds), WAIT_MAX_SECONDS))
    current = db.get_job(job_id)
    while (current is not None and current.status not in _TERMINAL
           and loop.time() < deadline):
        await asyncio.sleep(0.1)
        current = db.get_job(job_id)
    status = current.status if current is not None else before
    settled = status in _TERMINAL
    if before == "queued" and settled:
        state = "removed_from_queue"
    elif settled:
        state = "canceled" if status == "canceled" else "settled_otherwise"
    else:
        state = "cancellation_requested"
    out: dict[str, Any] = {"job_id": job_id, "state": state, "status": status,
                           "changed": changed, "settled": settled, "lane": lane}
    if not settled:
        out["note"] = (
            "The worker is told to stop by the job's own polling loop; cancellation is "
            "unconfirmed until the job settles. Outputs already saved are kept."
            if lane == "remote" else
            "The lane stops the job at its next progress step; it is not canceled until it "
            "settles. Outputs already saved are kept.")
    return out


async def rerun(job_id: int, *, reseed: bool) -> dict[str, Any]:
    from .. import reruns

    return _json(await reruns.rerun(job_id, reseed=reseed))


async def replay(job_id: int, *, mode: str, dry_run: bool,
                 request_id: str | None) -> JobSubmission | job_api.PreparedPlan:
    body = parse(job_api.ReplayBody, {"mode": mode, "dry_run": dry_run,
                                      "request_id": request_id}, field="")
    return await job_api.replay(job_id, body)


async def run_recipe(request: dict[str, Any]) -> dict[str, Any]:
    from .. import recipes

    key = request.get("recipe")
    if not isinstance(key, str) or not key:
        raise RequestError(400, "request.recipe must be a recipe id, slug or name",
                           code="invalid_request", field="request.recipe")
    body = parse(recipes.RecipeRunBody, {k: v for k, v in request.items() if k != "recipe"},
                 field="request")
    return await recipes.run(key, body)


# ---- images in -----------------------------------------------------------------------------
def decode_data_url(value: str, field: str = "images") -> bytes:
    """Bytes from an image data URL. http(s) URLs are refused so this cannot fetch."""
    if value.startswith(("http://", "https://", "//")):
        raise RequestError(
            400, "images must be asset ids or data URLs; http URLs are not accepted",
            code="invalid_request", field=field,
            suggestions=["Import the file first, or pass a data:image/...;base64 URL."],
        )
    if not value.startswith(_DATA_PREFIX) or ";base64," not in value:
        raise RequestError(
            400, "image data URLs must look like data:image/png;base64,...",
            code="invalid_request", field=field,
            suggestions=["Pass a base64 data:image URL, or an integer asset id."],
        )
    payload = value.split(",", 1)[1]
    try:
        data = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise RequestError(
            400, "data URL is not valid base64",
            code="invalid_request", field=field,
            suggestions=["Base64-encode the image bytes after the comma."],
        ) from exc
    if not data:
        raise RequestError(400, "empty upload", code="invalid_request", field=field)
    return data


async def import_image(
    data: bytes,
    *,
    role: Literal["source", "mask"] = "source",
    filename: str = "",
    tags: list[str] | None = None,
    collection_id: int | None = None,
) -> AssetRead:
    from .. import db

    asset_id = await asyncio.to_thread(assets.import_bytes, data, role=role, filename=filename,
                                       tags=tags, collection_id=collection_id)
    stored = db.get_asset(asset_id)
    assert stored is not None
    return AssetRead.of(stored)


def _collection(value: int | str, field: str, *, create: bool = True) -> int | str:
    """A collection id for an id or a known name. A new name is returned as it is,
    to be made by `_made` once the request is known to be good; with `create`
    off an unknown name is refused."""
    from .. import db

    known = {int(c.id or 0): c.name for c, _n in db.list_collections()}
    if isinstance(value, int) and not isinstance(value, bool):
        if value not in known:
            raise RequestError(404, f"collection {value} not found", code="not_found",
                               field=field, valid_options=sorted(known))
        return value
    name = str(value).strip()
    if not name:
        raise RequestError(400, "a collection name may not be empty", code="invalid_request",
                           field=field)
    for cid, existing in known.items():
        if existing == name:
            return cid
    if not create:
        raise RequestError(404, f"collection '{name}' not found", code="not_found",
                           field=field, valid_options=sorted(known.values()))
    return name


def _made(collection: int | str) -> int:
    from .. import db

    if isinstance(collection, int):
        return collection
    return int(db.create_collection(collection).id or 0)


async def _check_mask(data: bytes, source_asset_id: int | None, field: str) -> None:
    from .. import db

    if len(data) > MASK_MAX_BYTES:
        raise RequestError(400, f"a mask is at most {MASK_MAX_BYTES >> 20} MB",
                           code="invalid_mask", field=field)
    try:
        image = await asyncio.to_thread(assets.validate_image_bytes, data, "mask")
    except HTTPException as exc:
        raise RequestError(400, str(exc.detail), code="invalid_mask", field=field) from None
    if source_asset_id is not None:
        source = db.get_asset(source_asset_id)
        if source is None or source.kind != "image":
            raise RequestError(404, f"source asset {source_asset_id} is not a gallery image",
                               code="not_found", field="source_asset_id")
        if (image.width, image.height) != (source.width, source.height):
            raise RequestError(
                400, f"the mask is {image.width}x{image.height} but the source is "
                     f"{source.width}x{source.height}; a mask must match its image",
                code="invalid_mask", field=field,
                suggestions=["Make the mask at the source image's size."])


def _read_local(text: str, field: str) -> tuple[Path, bytes]:
    from ..routers.common import MAX_UPLOAD_BYTES
    from .files import local_path, regular_file

    path = local_path(text, field)
    regular_file(path, field, MAX_UPLOAD_BYTES)
    try:
        return path, path.read_bytes()
    except OSError as error:
        raise RequestError(400, f"{path} cannot be read ({error.strerror or 'refused'})",
                           code="invalid_request", field=field) from None


async def import_paths(paths: list[str], *, role: Literal["source", "mask"],
                       source_asset_id: int | None, tags: list[str],
                       collection: int | str | None) -> dict[str, Any]:
    """Import image files from this machine, in order. Each takes the upload's
    checks; a file that fails is listed with its reason and the rest are kept."""
    from .. import db

    if not 1 <= len(paths) <= IMPORT_MAX_PATHS:
        raise RequestError(400, f"paths takes 1 to {IMPORT_MAX_PATHS} files",
                           code="out_of_range", field="paths")
    if role == "mask" and len(paths) != 1:
        raise RequestError(400, "a mask is imported one file at a time", code="invalid_request",
                           field="paths")
    target = None if collection is None else _collection(collection, "collection")
    imported: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for index, text in enumerate(paths):
        field = f"paths[{index}]"
        try:
            path, data = await asyncio.to_thread(_read_local, str(text), field)
            if role == "mask":
                await _check_mask(data, source_asset_id, field)
            stored = await import_image(data, role=role, filename=path.name, tags=tags,
                                        collection_id=target if isinstance(target, int)
                                        else None)
        except HTTPException as exc:
            problem = as_request_error(exc)
            failed.append({"index": index, "path": str(text), "code": problem.code,
                           "detail": str(problem.detail)})
            continue
        imported.append({**asset_view(stored), "path": str(path)})
    if not imported:
        first = failed[0]
        raise RequestError(400, f"no file was imported; paths[{first['index']}]: "
                                f"{first['detail']}", code=first["code"],
                           field=f"paths[{first['index']}]", state={"failed": failed})
    if isinstance(target, str):
        db.add_to_collection(_made(target), [int(a["id"]) for a in imported])
    return _json({"assets": imported, "failed": failed})


async def import_asset(data_url: str, *, role: Literal["source", "mask"],
                       source_asset_id: int | None, tags: list[str],
                       collection: int | str | None, filename: str) -> AssetRead:
    """Store an image (or a mask, white = change) in the gallery, with the checks
    the upload route applies. A mask with a source must match its size."""
    from .. import db

    data = decode_data_url(data_url, field="data_url")
    if role == "mask":
        await _check_mask(data, source_asset_id, "data_url")
    target = None if collection is None else _collection(collection, "collection")
    stored = await import_image(data, role=role, filename=filename or f"{role}.png",
                                tags=tags,
                                collection_id=target if isinstance(target, int) else None)
    if isinstance(target, str):
        db.add_to_collection(_made(target), [int(stored.id)])
    return stored


# ---- the gallery ---------------------------------------------------------------------------
def _collection_id(value: int | str | None) -> int | None:
    if value is None or isinstance(value, int):
        return value
    return int(_collection(value, "collection", create=False))


async def search(*, q: str | None, kind: str | None, favorite: bool | None, min_rating: int,
                 collection: int | str | None, semantic: bool, limit: int, cursor: str | None,
                 trashed: bool, full: bool, has_findings: bool = False) -> dict[str, Any]:
    from .. import db, gallery
    from ..asset_paging import InvalidCursor

    limit = min(max(limit, 1), SEARCH_MAX)
    if trashed:
        try:
            found = await asyncio.to_thread(db.page_assets, limit=limit, cursor=cursor,
                                            sort="newest", deleted=True, with_total=not cursor)
        except InvalidCursor as error:
            raise RequestError(400, str(error), code="invalid_request", field="cursor") from None
        items = [AssetRead.of(a) for a in found.rows]
        page: dict[str, Any] = {"total": found.total, "next_cursor": found.next_cursor}
    else:
        result = await asyncio.to_thread(
            gallery.search, limit=limit, kind=kind, favorite=favorite, min_rating=min_rating,
            q=q, collection_id=_collection_id(collection), semantic=semantic, cursor=cursor,
            has_findings=has_findings)
        items = result["items"]
        page = {k: result.get(k) for k in ("total", "next_cursor", "ranked_by") if k in result}
    return _json({**page, "items": [asset_view(item, full=full) for item in items]})


def annotate(asset_ids: list[int], *, rating: int | None, favorite: bool | None,
             tags: list[str] | None, add_tags: list[str] | None,
             collection_add: list[int | str] | None, collection_remove: list[int | str] | None,
             trash: bool | None) -> dict[str, Any]:
    """Rating, favourite, tags, collections and the trash, for each asset."""
    from .. import db
    from ..models import Asset

    if not asset_ids:
        raise RequestError(400, "asset_ids may not be empty", code="missing_input",
                           field="asset_ids")
    if rating is not None and not 0 <= rating <= 5:
        raise RequestError(400, "rating must be between 0 and 5", code="out_of_range",
                           field="rating")
    with db.session() as s:
        missing = [i for i in asset_ids if s.get(Asset, i) is None]
    if missing:
        raise RequestError(404, f"asset {missing[0]} does not exist", code="not_found",
                           field="asset_ids")
    adding = [_collection(v, "collection_add") for v in collection_add or []]
    removing = [_collection(v, "collection_remove", create=False)
                for v in collection_remove or []]
    live = {int(a.id) for a in db.get_assets(asset_ids) if a.id is not None}
    edits = (rating, favorite, tags, add_tags)
    if trash is not False and any(v is not None for v in edits) \
            and (gone := [i for i in asset_ids if i not in live]):
        raise RequestError(409, f"asset {gone[0]} is in the trash; restore it first",
                           code="conflict", field="asset_ids",
                           suggestions=["Send trash: false to restore it."])
    if trash is False:
        db.restore_assets(asset_ids)
    clean = None if tags is None else [t.strip()[:64] for t in tags if t.strip()][:20]
    for asset_id in asset_ids:
        fields: dict[str, Any] = {}
        if rating is not None:
            fields["rating"] = rating
        if favorite is not None:
            fields["favorite"] = favorite
        current = clean
        if add_tags:
            row = db.get_asset(asset_id)
            base = current if current is not None else list(row.tags if row else [])
            current = list(dict.fromkeys([*base, *[t.strip()[:64] for t in add_tags
                                                    if t.strip()]]))[:20]
        if current is not None:
            fields["tags"] = current
        if fields:
            db.update_asset(asset_id, **fields)
    for target in adding:
        db.add_to_collection(_made(target), asset_ids)
    for target in removing:
        db.remove_from_collection(_made(target), asset_ids)
    if trash:
        db.delete_assets(asset_ids)
    return _json({"assets": assets_by_id(asset_ids, include_trashed=True)})


def asset_bytes(asset_id: int) -> tuple[bytes, str, dict[str, Any]]:
    """(bytes, mime type, public view) of a stored image, bounded."""
    from pathlib import Path

    from .. import db

    row = db.get_asset(asset_id)
    if row is None:
        raise RequestError(404, "asset not found", code="not_found", field="asset_id")
    view = {k: v for k, v in public_asset(AssetRead.of(row)).items() if v is not None}
    path = Path(row.path)
    elsewhere = "export action files writes it to a folder; view_assets shows it smaller."
    if row.kind != "image":
        raise RequestError(400, "only images are returned inline", code="invalid_request",
                           field="asset_id", suggestions=[elsewhere])
    if not path.is_file():
        raise RequestError(409, "the asset's file is missing", code="conflict", field="asset_id")
    size = path.stat().st_size
    if size > FETCH_MAX_BYTES:
        raise RequestError(
            413, f"the file is {size >> 20} MB; inline fetch is capped at "
                 f"{FETCH_MAX_BYTES >> 20} MB", code="too_large", field="asset_id",
            suggestions=[elsewhere])
    return path.read_bytes(), str(view.get("mime_type") or "image/png"), view


# ---- evaluations ---------------------------------------------------------------------------
def _evaluation_view(found: dict[str, Any]) -> dict[str, Any]:
    checks = []
    for check in found["checks"]:
        latest = check["results"][0] if check["results"] else {}
        checks.append({"check": check["check"], "tier": check["tier"],
                       "status": check["status"], "message": latest.get("message", "")})
    return {"asset_id": found["asset_id"], "evaluated": found["evaluated"],
            "summary": evaluation_brief(found["summary"]) if found["summary"] else None,
            "checks": checks,
            "not_assessed": [row["aspect"] for row in found["not_assessed"]]}


def _corrections_view(found: dict[str, Any]) -> dict[str, Any]:
    keep = ("finding", "check", "issue", "message", "tool", "why", "attempts_left")
    return {"asset_id": found["asset_id"], "root_asset_id": found["root_asset_id"],
            "proposals": [{k: p[k] for k in keep if k in p} for p in found["proposals"]],
            "not_proposed": [{"finding": p["finding"], "reason": p["reason"]}
                             for p in found["not_proposed"]],
            "attempts": len(found["attempts"]),
            "not_assessed": [row["aspect"] for row in found["not_assessed"]]}


async def evaluate(asset_id: int, action: str, *, checks: list[str] | None,
                   finding: str | None, full: bool) -> dict[str, Any]:
    from .. import corrections, evaluations
    from ..routers.evaluations import CorrectionRequest, EvaluateRequest

    if action == "read":
        found = await asyncio.to_thread(evaluations.read, asset_id)
    elif action == "run":
        body = parse(EvaluateRequest, {"checks": checks}, field="")
        found = await asyncio.to_thread(evaluations.run, asset_id, body.checks)
    elif action == "corrections":
        await asyncio.to_thread(evaluations.require_image, asset_id)
        proposed = await asyncio.to_thread(corrections.proposals, asset_id)
        return _json(proposed if full else _corrections_view(proposed))
    else:
        body_ = parse(CorrectionRequest, {"finding": need(finding, "finding", "correct")},
                      field="")
        return _json(await corrections.run(asset_id, body_.finding))
    return _json(found if full else _evaluation_view(found))


# ---- pages ---------------------------------------------------------------------------------
class ListPage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=LIST_PAGE, ge=1, le=LIST_MAX)
    offset: int = Field(default=0, ge=0)


def paged(key: str, rows: list[Any], body: dict[str, Any] | None) -> dict[str, Any]:
    """One page of `rows` as `{key: [...], next_offset}`; `next_offset` is None on the last."""
    page = parse(ListPage, body)
    end = page.offset + page.limit
    return {key: rows[page.offset:end], "next_offset": end if len(rows) > end else None}


# ---- sessions ------------------------------------------------------------------------------
class SessionListOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    include_archived: bool = False


def _session_row(row: dict[str, Any]) -> dict[str, Any]:
    cover = row.get("cover") or {}
    return {"id": row["id"], "title": row["title"], "head_turn_id": row["head_turn_id"],
            "turns": row.get("turn_count"), "archived": row["archived"],
            "updated_at": row["updated_at"], "cover_asset_id": cover.get("id")}


async def session(action: str, session_id: int | None, body: dict[str, Any] | None
                  ) -> dict[str, Any]:
    from .. import client_tag, sessions
    from ..routers.sessions import SessionCreate, SessionPatch

    if action == "start":
        made = parse(SessionCreate, body)
        return _json(await asyncio.to_thread(sessions.create_session, made.title,
                                             client=client_tag.current()))
    if action == "list":
        options = parse(SessionListOptions, body or {})
        found = await asyncio.to_thread(sessions.list_sessions, limit=options.limit,
                                        offset=options.offset,
                                        include_archived=options.include_archived)
        return _json({"sessions": [_session_row(r) for r in found["sessions"]],
                      "next_offset": found["next_offset"]})
    sid = need(session_id, "session_id", action)
    if action == "get":
        return _json(await asyncio.to_thread(sessions.get_session, sid))
    patch = parse(SessionPatch, body)
    return _json(await asyncio.to_thread(sessions.update_session, sid, title=patch.title,
                                         archived=patch.archived,
                                         head_turn_id=patch.head_turn_id))


def turn_view(view: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    """A turn with its jobs, outputs (each with its evaluation summary) and the
    compiler's account. Compact unless `full`."""
    from .. import evaluations

    outputs = [AssetRead.model_validate(a) for a in view.get("outputs") or []]
    summaries = evaluations.summaries([int(a.id) for a in outputs])
    keys: tuple[str, ...] = ("id", "session_id", "parent_id", "status", "text", "intent",
                             "state", "selected", "missing", "children")
    out: dict[str, Any] = {k: view[k] for k in keys if k in view}
    jobs = view.get("jobs") or []
    if "compiled" in view:
        compiled = view["compiled"]
        if not full and jobs and isinstance(compiled, dict):
            compiled = {k: v for k, v in compiled.items() if k not in {"jobs", "execution"}}
        out["compiled"] = compiled
    if "duplicate" in view:
        out["duplicate"] = view["duplicate"]
    out["jobs"] = [job_view(JobRead.model_validate(j), full=full) for j in jobs]
    out["outputs"] = [asset_view(a.model_copy(update={"evaluation": summaries.get(int(a.id))}),
                                 full=full) for a in outputs]
    if not full:
        _lift_shared_warnings(out)
    if full:
        out.update({k: view[k] for k in ("group_id", "client", "created_at") if k in view})
    return _json(out)


def dry_turn_view(sent: dict[str, Any], *, full: bool = False) -> dict[str, Any]:
    """A dry-run turn with its estimate. Compact unless `full`: identical compiled
    jobs are listed once, as `compiled.job_count` already says how many there are."""
    compiled = sent.get("compiled")
    if not isinstance(compiled, dict):
        return sent
    jobs = list(compiled.get("jobs") or [])
    execution = list(compiled.get("execution", jobs) or [])
    seconds, confidence = 0.0, "estimated"
    for job in execution:
        found = estimate(str(job.get("kind")), dict(job.get("params") or {})).get("estimate")
        if found is None:
            break
        seconds += found["seconds"]
    else:
        if execution:
            sent = {**sent, "estimate": {"seconds": round(seconds), "confidence": confidence,
                                         "excludes": "time waiting in the queue"}}
    if not full:
        unique = [job for n, job in enumerate(jobs) if job not in jobs[:n]]
        compact = {**compiled, "jobs": unique}
        if "execution" in compiled:
            compact["execution"] = [job for n, job in enumerate(execution)
                                    if job not in execution[:n]]
        sent = {**sent, "compiled": compact}
    return sent


def _lift_shared_warnings(out: dict[str, Any]) -> None:
    """A warning every output carries is said once, at the top."""
    outputs = out["outputs"]
    if len(outputs) < 2:
        return
    shared = [w for w in outputs[0].get("warnings", [])
              if all(w in o.get("warnings", []) for o in outputs[1:])]
    if not shared:
        return
    out["warnings"] = shared
    for item in outputs:
        rest = [w for w in item.get("warnings", []) if w not in shared]
        if rest:
            item["warnings"] = rest
        else:
            item.pop("warnings", None)


async def send_turn(session_id: int | None, body: dict[str, Any]) -> dict[str, Any]:
    """Record a turn. Without `session_id` a session is started for it, and kept
    only if the turn is recorded. A body with no jobs and no `compile` is compiled."""
    from .. import client_tag, sessions
    from ..routers.sessions import TurnCreate

    raw = dict(body or {})
    if "compile" not in raw and not raw.get("jobs"):
        raw["compile"] = True
    turn = parse(TurnCreate, raw)
    if session_id is None and turn.request_id:
        session_id = await asyncio.to_thread(sessions.session_of_request, turn.request_id)
    if turn.parent_id is not None:
        owner = await asyncio.to_thread(sessions.session_of_turn, turn.parent_id)
        if owner is None:
            raise RequestError(404, f"turn {turn.parent_id} does not exist", code="not_found",
                               field="parent_id")
        if session_id is not None and session_id != owner:
            raise RequestError(400, f"turn {turn.parent_id} is in session {owner}, not "
                                    f"{session_id}", code="invalid_request", field="session_id",
                               suggestions=["Omit session_id: parent_id names the session."])
        session_id = owner
    started = session_id is None
    if session_id is None:
        title = " ".join(turn.text.split())[:120]
        made = await asyncio.to_thread(sessions.create_session, title,
                                       client=client_tag.current())
        session_id = int(made["id"])
    try:
        result = await sessions.create_turn(
            session_id, parent_id=turn.parent_id, text=turn.text, intent=turn.intent,
            state=turn.state, jobs=turn.jobs, request_id=turn.request_id,
            client=client_tag.current(), compile=turn.compile, dry_run=turn.dry_run)
    except BaseException:
        if started:
            await asyncio.to_thread(sessions.discard_if_empty, session_id)
        raise
    if result.get("dry_run"):
        if started:
            await asyncio.to_thread(sessions.discard_if_empty, session_id)
        return _json({"session_id": None if started else session_id, **result})
    return result


async def read_turn(session_id: int, turn_id: int) -> dict[str, Any]:
    from .. import sessions

    return await asyncio.to_thread(sessions.get_turn, session_id, turn_id)


async def select(session_id: int, turn_id: int, body: dict[str, Any] | None) -> dict[str, Any]:
    from .. import sessions
    from ..routers.sessions import Selection

    chosen = parse(Selection, body)
    return await asyncio.to_thread(sessions.set_selection, session_id, turn_id, chosen.asset_ids)


# ---- references ----------------------------------------------------------------------------
def _reference_row(item: dict[str, Any]) -> dict[str, Any]:
    out = {k: item[k] for k in ("id", "name", "kind", "head_revision", "archived", "counts",
                                "portrait_asset_id")}
    if item.get("character"):
        out["character"] = item["character"]
    if item.get("health"):
        out["health"] = item["health"]
    return out


class ReferenceFlat(BaseModel):
    """The short form of a new reference set: its images fill the kind's own role."""
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    kind: Literal["generic", "character", "outfit", "style", "scene"] = "generic"
    description: str = Field(default="", max_length=1000)
    prompt: str = Field(default="", max_length=600)
    images: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=16)


def role_of_kind(kind: str) -> str:
    from .. import references as sets

    return sets.REQUIRED_ROLE.get(kind, "reference")


def _reference_help(kind: str | None, error: RequestError) -> RequestError:
    """A refused save, with a minimal working example and the roles the kind takes."""
    from .. import references as sets

    chosen = kind if kind in sets.KINDS else "character"
    example = json.dumps({"name": "Mara", "kind": chosen, "description": "short silver hair",
                          "images": [12, 13]})
    roles = (f"A {chosen} set's images become its '{role_of_kind(chosen)}' role"
             + (f"; with definition.roles it takes only {', '.join(sets.ROLES)}."
                if chosen != "generic" else "; any role names are allowed."))
    return RequestError(error.status_code, str(error.detail), code=error.code,
                        field=error.field, valid_options=error.valid_options,
                        suggestions=[f"Send body {example}.", roles, *(error.suggestions or [])],
                        retryable=error.retryable, state=error.state)


def _reference_create(body: dict[str, Any] | None) -> tuple[str, str, dict[str, Any]]:
    """(name, kind, definition) from the full form {name, kind, definition} or the
    short form {name, kind, description, prompt, images}."""
    from ..routers.reference_sets import ReferenceSetCreate

    raw = dict(body or {})
    kind = raw.get("kind") if isinstance(raw.get("kind"), str) else None
    try:
        if "definition" in raw:
            made = parse(ReferenceSetCreate, raw)
            return made.name, made.kind, made.definition
        flat = parse(ReferenceFlat, raw)
    except RequestError as error:
        raise _reference_help(kind, error) from None
    definition: dict[str, Any] = {
        "description": flat.description,
        "roles": [{"role": role_of_kind(flat.kind),
                   "entries": [{"asset_id": i} for i in flat.images]}]}
    if flat.prompt and flat.kind != "generic":
        definition["profile"] = {"prompt": flat.prompt}
    return flat.name, flat.kind, definition


def identity_check(made: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Each identity reference of a character as the face cache knows it. Nothing is
    scanned here: an image with no cached scan is `not_scanned`."""
    from .. import profiles

    if made.get("kind") != "character":
        return None
    roles = {r["role"]: r for r in made["definition"].get("roles", [])}
    ids = [int(e["asset_id"]) for e in roles.get("identity", {}).get("entries", [])]
    cached = profiles.cached_scans(ids)
    rows = []
    for asset_id in ids:
        found = cached.get(asset_id)
        row: dict[str, Any] = {"asset_id": asset_id,
                               "status": found.status if found else "not_scanned"}
        if found is not None and found.face_px:
            row["face_px"] = round(found.face_px, 1)
        rows.append(row)
    return rows


def _saved_set(made: dict[str, Any]) -> dict[str, Any]:
    out = made
    check = identity_check(made)
    if check is not None:
        out = {**out, "identity_check": check}
        unusable = [r["asset_id"] for r in check if r["status"] not in ("ok", "not_scanned")]
        if unusable:
            out["note"] = (f"Assets {unusable} have no single usable face, so generation will "
                           "not use them for identity. Replace them with clear face images.")
        elif any(r["status"] == "not_scanned" for r in check):
            out["note"] = ("Faces are not scanned yet; references action identity scans them "
                           "and reports any that cannot be used.")
    return out


async def references(action: str, reference_set: int | None, revision: int | None,
                     body: dict[str, Any] | None, *, kind: str | None,
                     include_archived: bool, full: bool) -> dict[str, Any]:
    from .. import client_tag, profiles, reference_summaries
    from .. import references as sets
    from ..routers.reference_sets import (
        IdentityScoreRequest,
        ReferenceSetUpdate,
    )

    if action == "list":
        if kind is not None and kind not in sets.KINDS:
            raise RequestError(400, f"kind must be one of {', '.join(sets.KINDS)}",
                               code="invalid_option", field="kind", valid_options=list(sets.KINDS))
        rows = await asyncio.to_thread(reference_summaries.listing,
                                       include_archived=include_archived, kind=kind)
        return _json(paged("reference_sets", rows if full else [_reference_row(r) for r in rows],
                           body))
    if action == "save" and reference_set is None:
        name, set_kind, definition = _reference_create(body)
        try:
            created = await asyncio.to_thread(sets.create, name, definition, kind=set_kind,
                                              client=client_tag.current())
        except RequestError as error:
            if error.status_code != 400 or not (error.field or "").startswith("definition"):
                raise
            raise _reference_help(set_kind, error) from None
        return _json(_saved_set(created))
    set_id = need(reference_set, "reference_set", action)
    if action == "get":
        return _json(await asyncio.to_thread(sets.get, set_id, revision))
    if action == "save":
        edit = parse(ReferenceSetUpdate, body)
        return _json(_saved_set(await asyncio.to_thread(
            sets.update, set_id, edit.definition, base_revision=edit.base_revision,
            name=edit.name, client=client_tag.current())))
    if action in ("archive", "unarchive"):
        return _json(await asyncio.to_thread(sets.archive, set_id, action == "archive"))
    if action == "identity":
        return _json(await asyncio.to_thread(profiles.identity_summary, set_id, revision))
    scoring = parse(IdentityScoreRequest, body)
    return _json(await asyncio.to_thread(profiles.score, set_id, scoring.asset_ids,
                                         scoring.revision or revision))


# ---- presets and recipes -------------------------------------------------------------------
async def presets(action: str, preset: str | None, revision: int | None,
                  body: dict[str, Any] | None, *, q: str | None,
                  include_archived: bool) -> Any:
    from .. import client_tag
    from ..routers.studio import PresetClone, PresetUpdate
    from ..studio import catalogue

    if action == "list":
        rows = catalogue.listing(include_archived=include_archived, query=q)
        return _json(paged("presets", [{k: r[k] for k in ("id", "name", "description", "origin",
                                                          "operation", "revision", "tags",
                                                          "archived")}
                                       for r in rows], body))
    if action == "save":
        if not isinstance(body, dict):
            raise RequestError(400, "save needs body: a preset definition",
                               code="missing_input", field="body")
        return _json(catalogue.create(body, client=client_tag.current()))
    preset_id = need(preset, "preset", action)
    if action == "get":
        return _json(catalogue.get(preset_id, revision))
    if action == "revisions":
        return _json({"revisions": catalogue.history(preset_id)})
    if action == "update":
        edit = parse(PresetUpdate, body)
        return _json(catalogue.update(preset_id, edit.definition,
                                      base_revision=edit.base_revision,
                                      client=client_tag.current(), on_conflict=edit.on_conflict))
    if action == "clone":
        copy = parse(PresetClone, body)
        return _json(catalogue.clone(preset_id, revision=copy.revision, name=copy.name,
                                     new_id=copy.id, client=client_tag.current()))
    return _json(catalogue.archive(preset_id, action == "archive"))


async def recipes(action: str, recipe: str | None, body: dict[str, Any] | None,
                  *, full: bool) -> dict[str, Any]:
    from .. import client_tag, db
    from .. import recipes as saved

    if action == "list":
        page = parse(ListPage, body)
        found = db.list_recipes(page.offset + page.limit + 1)
        rows = [saved.public_recipe(r, summary=True) for r in found]
        if not full:
            rows = [{k: r[k] for k in ("id", "slug", "name", "kind", "description",
                                       "input_schema")} for r in rows]
        return _json(paged("recipes", rows, body))
    if action == "get":
        return _json(saved.public_recipe(saved.find(need(recipe, "recipe", action))))
    write = parse(saved.RecipeWrite, body)
    row = (saved.create(write, client=client_tag.current()) if recipe is None
           else saved.update(recipe, write))
    return _json(saved.public_recipe(row))


# ---- variant sets and exports --------------------------------------------------------------
def _variant_error(error: Exception) -> RequestError:
    from ..variant_sets import service

    assert isinstance(error, service.VariantSetError)
    return RequestError(error.status, error.detail,
                        code="not_found" if error.status == 404 else
                        "conflict" if error.status == 409 else "invalid_request",
                        field="variant_set")


async def variant_set(action: str, set_id: int | None, item: int | None,
                      body: dict[str, Any] | None, *, timeout: float,
                      items: bool) -> dict[str, Any]:
    from ..routers.variant_sets import RerunBody, RetryBody
    from ..variant_sets import requests, service

    try:
        if action == "preview":
            return _json(await requests.preview(parse(requests.PreviewBody, body)))
        if action == "create":
            return _json(await requests.create(parse(requests.CreateSetBody, body)))
        sid = need(set_id, "variant_set", action)
        if action == "status":
            parse(ListPage, body)
            found = await requests.wait(sid, max(0.0, min(timeout, WAIT_MAX_SECONDS)),
                                        items=items)
            if not items:
                return _json(found)
            page = paged("items", found["set"]["items"], body)
            return _json({**found, "set": {**found["set"], "items": page["items"]},
                          "next_offset": page["next_offset"]})
        if action == "cancel":
            return _json(await service.cancel(sid))
        if action == "retry":
            again = parse(RetryBody, body)
            return _json(await service.retry(sid, include_canceled=again.include_canceled))
        options = parse(RerunBody, body)
        rerun = await service.rerun_item(sid, need(item, "item", action),
                                         reseed=options.reseed, cascade=options.cascade)
        return _json(service.item_views([rerun])[0])
    except service.VariantSetError as error:
        raise _variant_error(error) from None


async def export(action: str, set_id: int | None, artifact_id: int | None,
                 profile: dict[str, Any] | None) -> dict[str, Any]:
    from .. import artifacts, client_tag
    from ..config import settings
    from ..spritesheet import ExportProfile
    from ..variant_sets import service, sprites

    if action == "artifact":
        row = await asyncio.to_thread(artifacts.get, need(artifact_id, "artifact", action))
        return _json(artifacts.view(row))
    sid = need(set_id, "variant_set", action)
    chosen = parse(ExportProfile, need(profile, "profile", action), field="profile")
    try:
        if action == "sprites_preview":
            return _json(await asyncio.to_thread(sprites.preview, sid, chosen))
        return _json(await asyncio.to_thread(
            sprites.export, sid, chosen, include_generation=settings.effective_bool(
                "embed_metadata"), client=client_tag.current()))
    except service.VariantSetError as error:
        raise _variant_error(error) from None


def _snippet(asset: Any, limit: int = 100) -> str | None:
    prompt = (asset.meta or {}).get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    text = " ".join(prompt.split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def render_view(asset_ids: list[int], max_px: int = VIEW_DEFAULT_PX
                ) -> tuple[bytes, str, dict[str, Any]]:
    """One image downsized, or a labelled contact sheet of several, to look at.
    Returns (bytes, mime type, the map of cells to asset ids)."""
    from PIL import Image

    from .. import db
    from .imaging import contact_sheet, fit, view_bytes

    if not 1 <= len(asset_ids) <= VIEW_MAX_ASSETS:
        raise RequestError(400, f"asset_ids takes 1 to {VIEW_MAX_ASSETS} assets",
                           code="out_of_range", field="asset_ids")
    if not VIEW_MIN_PX <= max_px <= VIEW_MAX_PX:
        raise RequestError(400, f"max_px is {VIEW_MIN_PX} to {VIEW_MAX_PX}",
                           code="out_of_range", field="max_px")
    rows = {int(a.id): a for a in db.get_assets(asset_ids) if a.id is not None}
    pictures: list[Any] = []
    for index, asset_id in enumerate(asset_ids):
        row = rows.get(asset_id)
        field = f"asset_ids[{index}]"
        if row is None:
            raise RequestError(404, f"asset {asset_id} does not exist or is in the trash",
                               code="not_found", field=field)
        if row.kind != "image":
            raise RequestError(400, f"asset {asset_id} is a {row.kind}; only images are shown",
                               code="invalid_request", field=field,
                               suggestions=["Fetch a video from its file_url."])
        try:
            with Image.open(row.path) as opened:
                opened.load()
                pictures.append(opened.copy())
        except OSError:
            raise RequestError(409, f"asset {asset_id}'s file is missing or unreadable",
                               code="conflict", field=field) from None
    cells: list[dict[str, Any]] = []
    if len(pictures) == 1:
        shown = fit(pictures[0], max_px)
        boxes = [(0, 0, shown.width, shown.height)]
    else:
        shown, boxes = contact_sheet(pictures, [str(i) for i in asset_ids], max_px)
    for index, (asset_id, (x, y, w, h)) in enumerate(zip(asset_ids, boxes, strict=True)):
        row = rows[asset_id]
        cell: dict[str, Any] = {"cell": index, "asset_id": asset_id, "box": [x, y, w, h],
                                "width": row.width, "height": row.height}
        if snippet := _snippet(row):
            cell["prompt"] = snippet
        cells.append(cell)
    data, mime = view_bytes(shown)
    return data, mime, {"view": "image" if len(pictures) == 1 else "sheet",
                        "width": shown.width, "height": shown.height, "mime_type": mime,
                        "bytes": len(data), "cells": cells}


class Resize(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_px: int | None = Field(default=None, ge=16, le=8192)
    width: int | None = Field(default=None, ge=16, le=8192)
    height: int | None = Field(default=None, ge=16, le=8192)


def _resized(resize: Resize | None, size: tuple[int, int]) -> tuple[int, int] | None:
    if resize is None:
        return None
    width, height = size
    if resize.max_px is not None:
        if resize.width is not None or resize.height is not None:
            raise RequestError(400, "resize takes max_px, or width and height, not both",
                               code="invalid_request", field="resize")
        scale = resize.max_px / max(width, height)
        return max(1, round(width * scale)), max(1, round(height * scale))
    if resize.width is not None and resize.height is not None:
        return resize.width, resize.height
    if resize.width is not None:
        return resize.width, max(1, round(height * resize.width / width))
    if resize.height is not None:
        return max(1, round(width * resize.height / height)), resize.height
    raise RequestError(400, "resize needs max_px, or width and/or height",
                       code="missing_input", field="resize")


def transform_asset(asset_id: int, *, crop: list[float] | None, resize: dict[str, Any] | None,
                    rotate: int, flip: str | None) -> dict[str, Any]:
    """A new gallery image cut from `asset_id`: crop, then rotate clockwise and flip, then
    resize. The source is recorded as its lineage and is never changed."""
    from PIL import Image

    from .. import db
    from ..models import AssetKind
    from ..routers.common import derivative_meta
    from ..utils.io import save_image
    from .imaging import crop_box, transform

    source = db.get_asset(asset_id)
    if source is None:
        raise RequestError(404, f"asset {asset_id} does not exist or is in the trash",
                           code="not_found", field="asset_id")
    if source.kind != "image":
        raise RequestError(400, f"asset {asset_id} is a {source.kind}; only images are "
                                "transformed", code="invalid_request", field="asset_id")
    if rotate not in (0, 90, 180, 270):
        raise RequestError(400, "rotate is 0, 90, 180 or 270", code="invalid_option",
                           field="rotate", valid_options=[0, 90, 180, 270])
    sizing = parse(Resize, resize, field="resize") if resize is not None else None
    try:
        with Image.open(source.path) as opened:
            opened.load()
            image = opened.copy()
    except OSError:
        raise RequestError(409, f"asset {asset_id}'s file is missing or unreadable",
                           code="conflict", field="asset_id") from None
    box = None
    if crop is not None:
        if len(crop) != 4:
            raise RequestError(400, "crop is [x0, y0, x1, y1]", code="invalid_request",
                               field="crop")
        if any(not 0.0 <= v <= 1.0 for v in crop):
            raise RequestError(400, f"crop is in fractions from 0 to 1; got {crop}",
                               code="out_of_range", field="crop")
        box = crop_box(crop, image.size)
        if box[2] <= box[0] or box[3] <= box[1]:
            raise RequestError(400, f"crop {crop} leaves no pixels of a "
                                    f"{image.width}x{image.height} image",
                               code="invalid_request", field="crop",
                               suggestions=["Give x0 < x1 and y0 < y1."])
        if box == (0, 0, image.width, image.height):
            box = None
    cut = (box[2] - box[0], box[3] - box[1]) if box is not None else image.size
    turned = (cut[1], cut[0]) if rotate in (90, 270) else cut
    size = _resized(sizing, turned)
    if box is None and not rotate and flip is None and size in (None, turned):
        raise RequestError(400, "nothing to change: the result would be the same image",
                           code="invalid_request", field="asset_id",
                           suggestions=["Send crop, resize, rotate or flip."])
    out = transform(image, box=box, rotate=rotate, flip=flip, size=size)
    details: dict[str, Any] = {"source_asset_id": asset_id, "rotate": rotate}
    if box is not None:
        details["crop"] = list(box)
    if flip is not None:
        details["flip"] = flip
    if size is not None:
        details["resize"] = list(size)
    meta = derivative_meta(source.meta, operations="transform", input_size=image.size,
                           output_size=out.size, details=details)
    generator = "mask" if source.generator == "mask" else "transform"
    if generator == "mask":
        meta["mask"] = {"source": "transform", "source_asset_id": asset_id}
    saved = save_image(out, generator, meta=meta, kind=generator)
    row = db.add_asset(AssetKind.image.value, saved.path, thumb=saved.thumb,
                       width=saved.width, height=saved.height, generator=generator,
                       meta=meta, content_hash=saved.content_hash, size_bytes=saved.size_bytes,
                       mime_type="image/png")
    assert row.id is not None
    return _json({"asset": asset_view(AssetRead.of(row)), "source_asset_id": asset_id,
                  "applied": details})


def slug(text: str, words: int = 6) -> str:
    import re

    parts = re.findall(r"[a-z0-9]+", text.lower())[:words]
    return "-".join(parts)[:48].strip("-")


def _default_name(asset: Any) -> str:
    prompt = (asset.meta or {}).get("prompt")
    tail = slug(prompt) if isinstance(prompt, str) else ""
    return f"asset-{asset.id}-{tail}" if tail else f"asset-{asset.id}"


def _file_name(given: str | None, asset: Any, suffix: str, index: int) -> str:
    from .imaging import format_of_suffix

    field = f"names[{index}]"
    if given is None:
        return _default_name(asset) + suffix
    name = given.strip()
    if (not name or name in (".", "..") or "/" in name or "\\" in name or "\x00" in name
            or name.startswith(".")):
        raise RequestError(400, f"{field} must be a bare file name, without folders",
                           code="invalid_request", field=field)
    stem, dot, ext = name.rpartition(".")
    given_suffix = f".{ext.lower()}" if dot else ""
    if given_suffix == suffix:
        return name
    named = format_of_suffix(given_suffix) if given_suffix else None
    if named is None:
        return name + suffix
    if named == format_of_suffix(suffix):
        return name
    raise RequestError(400, f"{field} ends in .{ext} but the file is {suffix[1:]}",
                       code="invalid_request", field=field,
                       suggestions=[f"Name it {stem}{suffix}, or leave the extension out."])


def _export_one(asset: Any, fmt: str, max_px: int | None, *, generation: bool,
                provenance: bool) -> tuple[bytes, str, int, int]:
    """(bytes, file suffix, width, height) of one asset as it is to be written."""
    from PIL import Image

    from .imaging import FORMATS, carries_generation, encode, fit, format_of_suffix
    from .imaging import generation_text as text_of

    source = Path(asset.path)
    if not source.is_file():
        raise RequestError(409, f"asset {asset.id}'s file is missing", code="conflict",
                           field="asset_ids")
    own = format_of_suffix(source.suffix)
    if asset.kind != "image" or own is None:
        if fmt != "original" or max_px is not None:
            raise RequestError(400, f"asset {asset.id} is a {asset.kind}; it is written only "
                                    "as it is, with format original and no max_px",
                               code="invalid_request", field="format")
        return source.read_bytes(), source.suffix.lower(), int(asset.width or 0), \
            int(asset.height or 0)
    with Image.open(source) as opened:
        opened.load()
        info = text_of(opened)
        image = opened.copy()
    keep_bytes = (fmt == "original" and max_px is None
                  and (generation or not carries_generation(info)))
    if keep_bytes:
        return source.read_bytes(), FORMATS[own][1], image.width, image.height
    chosen = own if fmt == "original" else fmt
    shown = fit(image, max_px)
    data = encode(shown, chosen, info, generation=generation, provenance=provenance)
    return data, FORMATS[chosen][1], shown.width, shown.height


def export_files(asset_ids: list[int], folder: str, *, fmt: str, max_px: int | None,
                 names: list[str] | None, overwrite: bool) -> dict[str, Any]:
    """Write gallery assets into a folder on this machine. Every name is judged
    before anything is written; each file lands whole or not at all."""
    from .. import db
    from ..config import settings
    from .files import exists, local_path, write_new

    if not 1 <= len(asset_ids) <= EXPORT_MAX_FILES:
        raise RequestError(400, f"asset_ids takes 1 to {EXPORT_MAX_FILES} assets",
                           code="out_of_range", field="asset_ids")
    if names is not None and len(names) != len(asset_ids):
        raise RequestError(400, f"names has {len(names)} entries for {len(asset_ids)} assets",
                           code="invalid_request", field="names")
    if fmt not in ("original", "png", "jpg", "webp"):
        raise RequestError(400, f"format {fmt!r} is not png, jpg, webp or original",
                           code="invalid_option", field="format",
                           valid_options=["original", "png", "jpg", "webp"])
    target = local_path(folder, "dir")
    app_output = settings.output_path
    if target == app_output or app_output in target.parents:
        raise RequestError(400, "dir is inside the app's own output folder",
                           code="invalid_request", field="dir",
                           suggestions=["Choose a folder in the project you are working on."])
    if target.exists() and not target.is_dir():
        raise RequestError(400, f"{target} exists and is not a folder", code="invalid_request",
                           field="dir")
    rows = {int(a.id): a for a in db.get_assets(asset_ids) if a.id is not None}
    if missing := [i for i in asset_ids if i not in rows]:
        raise RequestError(404, f"asset {missing[0]} does not exist or is in the trash",
                           code="not_found", field="asset_ids")
    generation = settings.effective_bool("embed_metadata")
    provenance = settings.effective_bool("embed_provenance")
    planned: list[tuple[int, bytes, str, int, int]] = []
    seen: set[str] = set()
    for index, asset_id in enumerate(asset_ids):
        data, suffix, width, height = _export_one(rows[asset_id], fmt, max_px,
                                                  generation=generation, provenance=provenance)
        name = _file_name(names[index] if names is not None else None, rows[asset_id], suffix,
                          index)
        if name in seen:
            raise RequestError(400, f"two files would be named {name}", code="invalid_request",
                               field="names" if names is not None else "asset_ids")
        seen.add(name)
        if not overwrite and (target / name).exists():
            raise exists(target / name)
        planned.append((asset_id, data, name, width, height))
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RequestError(400, f"{target} cannot be created ({error.strerror or 'refused'})",
                           code="invalid_request", field="dir") from None
    written: list[dict[str, Any]] = []
    for asset_id, data, name, width, height in planned:
        path = write_new(target, name, data, overwrite=overwrite)
        written.append({"asset_id": asset_id, "path": str(path), "bytes": len(data),
                        "width": width, "height": height})
    return {"dir": str(target), "files": written}


def artifact_bytes(artifact_id: int) -> tuple[bytes, dict[str, Any]]:
    """An artifact's bytes for clients that cannot fetch file_url, within a cap."""
    from pathlib import Path

    from .. import artifacts

    row = artifacts.get(artifact_id)
    if row.size_bytes > ARTIFACT_MAX_BYTES:
        raise RequestError(413, f"artifact {artifact_id} is {row.size_bytes} bytes; fetch "
                                f"{artifacts.view(row)['file_url']} with the API token instead",
                           code="too_large", field="artifact")
    return Path(row.path).read_bytes(), _json(artifacts.view(row))


# ---- canvas --------------------------------------------------------------------------------
async def canvas(action: str, project_id: int | None, revision: int | None,
                 body: dict[str, Any] | None, *, include_archived: bool) -> dict[str, Any]:
    from .. import canvas as documents
    from .. import client_tag, db
    from ..routers.canvas import CanvasCreate, CanvasSave, FlattenBody, LayerAdd

    if action == "list":
        return _json(paged("canvases", await asyncio.to_thread(
            documents.listing, include_archived=include_archived), body))
    if action == "create":
        made = parse(CanvasCreate, body)
        return _json(await asyncio.to_thread(documents.create, made.name, made.document,
                                             client=client_tag.current()))
    pid = need(project_id, "canvas", action)
    if action == "get":
        return _json(await asyncio.to_thread(documents.get, pid, revision))
    if action == "save":
        edit = parse(CanvasSave, body)
        return _json(await asyncio.to_thread(documents.save, pid, edit.document,
                                             base_revision=edit.base_revision, name=edit.name,
                                             client=client_tag.current()))
    if action == "flatten":
        options = parse(FlattenBody, body)
        result = await asyncio.to_thread(documents.flatten, pid, options.revision or revision,
                                         allow_missing=options.allow_missing)
        asset = db.get_asset(result["asset_id"])
        return _json({**result, "asset": asset_view(AssetRead.of(asset)) if asset else None})
    layer = parse(LayerAdd, body)
    return _json(await asyncio.to_thread(
        documents.add_layer, pid, base_revision=layer.base_revision, asset_id=layer.asset_id,
        job_id=layer.job_id, name=layer.name, from_layer=layer.from_layer,
        mask_id=layer.mask_id, client=client_tag.current()))


# ---- training ------------------------------------------------------------------------------
class TrainingDelete(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detach: bool = Field(default=False, description="Remove the adapter from the character "
                                                    "first, as a new revision.")


_ESTIMATE = ("automated estimate: face likeness to held-out references by the app's face "
             "model, not a judgement of the adapter")


def training_plan_view(plan: dict[str, Any]) -> dict[str, Any]:
    """What a run would do, without crops, hashes or captions."""
    data = plan["dataset"]
    fit = plan["fit"]
    return {
        "character": plan["reference_set"], "ready": plan["ready"], "problems": plan["problems"],
        "references": data["counts"], "framings": data.get("framings", {}),
        "train": [i["asset_id"] for i in data["items"] if i["role"] == "train"],
        "holdout": [i["asset_id"] for i in data["items"] if i["role"] == "holdout"],
        "rejected": [{"asset_id": i["asset_id"], "reason": i.get("reason", "")}
                     for i in data["items"] if i["role"] == "rejected"],
        "upscaled": [i["asset_id"] for i in data["items"] if i.get("upscale")],
        "settings": plan["settings"], "device": plan["device"], "trigger": plan["trigger"],
        "base_model": plan["base_model"], "target_model": plan["target_model"]["id"],
        "estimate_minutes": plan["estimate_minutes"],
        "peak_vram_gb": fit.get("peak_vram_gb"), "fits": fit["fits"],
        **({"would_fit": fit["would_fit"]} if fit.get("would_fit") else {}),
        **({"fit_note": fit["note"]} if fit.get("note") else {}),
        "estimate": plan["estimate"],
    }


def training_view(run: dict[str, Any], *, full: bool) -> dict[str, Any]:
    """A run from `runs.view`: phase, progress, the chosen checkpoint, its likeness
    estimates and whether its adapter was attached."""
    job = run.get("job") or {}
    adapter = run.get("adapter")
    out: dict[str, Any] = {
        "id": run["id"], "character": run["reference_set"]["id"],
        "status": run["status"], "phase": run["phase"], "device": run["device"],
        "progress": round(float(job.get("progress") or 0.0), 3), "job_id": job.get("id"),
        "chosen": ({"step": run["chosen_step"], "scale": adapter["scale"] if adapter else None}
                   if run.get("chosen_step") is not None else None),
        "attached": bool(adapter and adapter.get("attached_revision")),
    }
    if run.get("error"):
        out["error"] = run["error"].strip().splitlines()[-1][:400]
    if not full:
        return out
    evaluation = run.get("evaluation") or {}
    confirmation = evaluation.get("confirmation") or {}
    out.update({
        "message": job.get("message") or "",
        "settings": {k: run["settings"].get(k) for k in ("steps", "rank", "resolution",
                                                         "checkpoint_every", "seed")},
        "trigger": run["trigger"], "references": run["dataset"]["counts"],
        "checkpoints_saved": [c["step"] for c in run.get("checkpoints") or []],
        "adapter": ({k: adapter[k] for k in ("resource", "family", "scale", "trigger",
                                              "attached_revision")} if adapter else None),
        "created_at": run["created_at"], "finished_at": run["finished_at"],
        **({"restarts": run["metrics"]["restarts"]} if run["metrics"].get("restarts") else {}),
    })
    if evaluation:
        out["estimates"] = {
            "label": _ESTIMATE,
            "baseline_likeness": (evaluation.get("baseline") or {}).get("likeness"),
            "checkpoints": [{k: c.get(k) for k in ("step", "likeness", "copy_gap", "rejected")}
                            for c in evaluation.get("checkpoints") or []],
            "confirmation": ({k: confirmation.get(k) for k in
                              ("pairs", "gain", "t", "min_gain", "min_t", "passes")}
                             if confirmation else None),
        }
    return out


async def training(action: str, character: int | None, run_id: int | None,
                   body: dict[str, Any] | None, request_id: str | None) -> dict[str, Any]:
    from ..routers.training import (
        TrainingCreateRequest,
        TrainingPlanRequest,
        TrainingResumeRequest,
    )
    from ..training import runs, service

    if action == "plan":
        set_id = need(character, "character", action)
        planning = parse(TrainingPlanRequest, body)
        return _json(training_plan_view(await asyncio.to_thread(
            service.plan, set_id, planning.settings, planning.revision,
            with_captions=planning.captions, device=planning.device)))
    if action == "start":
        set_id = need(character, "character", action)
        made = parse(TrainingCreateRequest, body)
        started = await service.start(
            set_id, made.settings, made.revision,
            request_id=request_id or made.request_id,
            caption_overrides=made.captions, device=made.device)
        return _json({**training_view(started, full=False), "duplicate": started["duplicate"]})
    if action == "list":
        found = await asyncio.to_thread(lambda: [runs.view(r) for r in runs.listing(character)])
        return _json({"runs": [training_view(r, full=False) for r in found]})
    rid = need(run_id, "run_id", action)
    if action == "get":
        one = await asyncio.to_thread(lambda: runs.view(runs.require(rid)))
        return _json(training_view(one, full=True))
    if action == "resume":
        resuming = parse(TrainingResumeRequest, body)
        return _json(training_view(await service.resume(rid, resuming.device), full=False))
    if action == "cancel":
        row = await asyncio.to_thread(runs.require, rid)
        if row.job_id is None:
            return {"run_id": rid, "state": "already_settled",
                    "status": runs.effective_status(row), "changed": False, "settled": True}
        return {"run_id": rid, **await cancel(int(row.job_id))}
    options = parse(TrainingDelete, body)
    return _json(await service.remove(rid, detach=options.detach))
