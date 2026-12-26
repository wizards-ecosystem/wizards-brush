"""Gallery: list / search / organize / fetch / delete / export generated assets."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field
from starlette.types import Receive, Scope, Send

from .. import db, evaluations, gallery, scoring
from ..asset_paging import InvalidCursor
from ..config import settings
from ..models import AssetKind, AssetRead
from .common import error_responses

router = APIRouter(tags=["assets"])


@router.post("/metadata/read")
async def read_metadata(image: UploadFile) -> dict:
    """Inspect an image for generation settings without saving/adopting it."""
    from ..metadata import read_image_metadata
    from .common import MAX_UPLOAD_BYTES, validate_upload_dimensions

    data = await image.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="empty image")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"image too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)",
        )
    try:
        validate_upload_dimensions(data)
        return await asyncio.to_thread(read_image_metadata, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/assets", responses=error_responses(400))
async def list_assets(
    limit: int = 120, offset: int = 0, kind: str | None = None, generator: str | None = None,
    favorite: bool | None = None, min_rating: int = 0, q: str | None = None,
    since_days: int | None = None, sort: str = "newest", collection_id: int | None = None,
    semantic: bool = False,
    cursor: Annotated[str | None, Query(description=(
        "Continue after the page that returned this `next_cursor`. Stable while assets "
        "are added or trashed; not combinable with `offset`."))] = None,
    exclude_generator: Annotated[
        str | None, Query(description="Leave out this exact generator.")] = None,
    has_findings: Annotated[bool, Query(description=(
        "Only assets whose latest result of some check is a warning or a failure, "
        "measured or estimated. Checks that could not run do not count."))] = False,
) -> dict:
    """The gallery query (see `gallery`). `semantic=true` ranks by meaning and
    falls back to the keyword search when embeddings are unavailable."""
    return await asyncio.to_thread(
        gallery.search, limit=limit, offset=offset, kind=kind, generator=generator,
        favorite=favorite, min_rating=min_rating, q=q, since_days=since_days, sort=sort,
        collection_id=collection_id, semantic=semantic, cursor=cursor,
        exclude_generator=exclude_generator, has_findings=has_findings)


@router.post("/assets/{asset_id}/used")
async def mark_used(asset_id: int) -> dict:
    """Record that this asset was actually used, not merely viewed.

    Called when an image is exported, downloaded, remixed, or sent to a tool.
    Favouriting is intent; this is behaviour, and the two disagree often enough
    that keeping them apart is what makes "show me what actually worked"
    answerable.
    """
    if db.get_asset(asset_id) is None:
        raise HTTPException(status_code=404, detail="asset not found")
    db.mark_used(asset_id)
    a = db.get_asset(asset_id)
    return {"ok": True, "used_count": int(a.used_count or 0) if a else 0}


# ---- trash ----------------------------------------------------------------
# Deletes are reversible now. bulk-delete and DELETE /assets/{id} move rows to
# the trash; only /assets/trash/purge touches the filesystem.
@router.get("/assets/trash", responses=error_responses(400))
async def list_trash(limit: int = 120, offset: int = 0, cursor: str | None = None) -> dict:
    """Trashed assets, newest first, paged like `GET /assets`."""
    if cursor and offset:
        raise HTTPException(status_code=400, detail="pass either cursor or offset, not both")
    try:
        found = db.page_assets(limit=min(limit, 500), offset=offset, cursor=cursor,
                               sort="newest", deleted=True, with_total=not cursor)
    except InvalidCursor as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    return {"items": [AssetRead.of(a) for a in found.rows], "total": found.total,
            "limit": limit, "offset": offset, "next_cursor": found.next_cursor}


@router.post("/assets/restore")
async def restore(req: IdsReq) -> dict:
    return {"ok": True, "restored": db.restore_assets(req.ids)}


@router.post("/assets/trash/purge")
async def purge(req: IdsReq) -> dict:
    """Permanently delete. Empty `ids` empties the whole trash."""
    return {"ok": True, "purged": db.purge_deleted(req.ids or None)}


@router.get("/assets/view", response_class=Response,
            responses={200: {"content": {"image/jpeg": {}, "image/png": {}},
                             "description": "One image downsized, or a contact sheet."},
                       **error_responses(400, 404)})
async def view_assets(
    ids: Annotated[str, Query(description="Comma-separated asset ids, 1 to 24.")],
    max_px: Annotated[int, Query(description="Longest side of one image, 128 to 2048; a "
                                             "contact sheet is at most twice this.")] = 768,
) -> Response:
    """The view the MCP `view_assets` tool returns. `X-Brush-Cells` holds the
    cell map as JSON: each cell's asset id, box, size and prompt snippet."""
    import json

    from ..agent import core

    try:
        asset_ids = [int(part) for part in ids.split(",") if part.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="ids must be comma-separated asset ids") \
            from None
    data, mime, cells = await asyncio.to_thread(core.render_view, asset_ids, max_px)
    return Response(content=data, media_type=mime,
                    headers={"X-Brush-Cells": json.dumps(cells["cells"])})


class TransformReq(BaseModel):
    crop: list[float] | None = Field(default=None, description="[x0, y0, x1, y1] in fractions "
                                                               "of the source.")
    resize: dict[str, int] | None = Field(default=None,
                                          description="{max_px} or {width, height}.")
    rotate: Literal[0, 90, 180, 270] = Field(default=0, description="Degrees clockwise.")
    flip: Literal["horizontal", "vertical"] | None = None


@router.post("/assets/{asset_id}/transform", responses=error_responses(400, 404))
async def transform_asset(asset_id: int, req: TransformReq) -> dict:
    """Crop, then rotate and flip, then resize into a new asset; the source is unchanged."""
    from ..agent import core

    return await asyncio.to_thread(core.transform_asset, asset_id, crop=req.crop,
                                   resize=req.resize, rotate=req.rotate, flip=req.flip)


@router.get("/assets/{asset_id}", responses=error_responses(404))
async def get_asset(asset_id: int) -> AssetRead:
    a = db.get_asset(asset_id)
    if not a:
        raise HTTPException(status_code=404, detail="asset not found")
    return AssetRead.of(a, evaluation=evaluations.summaries([asset_id]).get(asset_id))


@router.get("/assets/{asset_id}/file", response_class=FileResponse,
            responses={200: {"content": {"image/png": {}, "video/mp4": {}},
                             "description": "The asset's original file."},
                       **error_responses(404)})
async def get_asset_file(
    asset_id: int,
    download: bool = Query(False, description="Send as an attachment with its file name."),
) -> FileResponse:
    """The original file, authenticated like the rest of /api.

    `/files/...` URLs are for the browser: with API_TOKEN set they accept only
    the HttpOnly session cookie, so a program holding the token in a header
    fetches bytes here instead. Trashed assets are not served.
    """
    a = db.get_asset(asset_id)
    if not a:
        raise HTTPException(status_code=404, detail="asset not found")
    path = Path(a.path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="the asset's file is missing from disk")
    import mimetypes

    media = mimetypes.guess_type(a.filename)[0] or (
        "video/mp4" if a.kind == AssetKind.video.value else "application/octet-stream")
    return FileResponse(path, media_type=media, filename=a.filename,
                        content_disposition_type="attachment" if download else "inline")


def _import_image(data: bytes, role: str) -> Image.Image:
    """Decode an untrusted upload for the library, keeping what matters.

    Transparency survives — a cut-out product shot is exactly the kind of
    source a Variant Set starts from — and a mask becomes single-channel.
    Orientation is applied, and everything else the file carried (EXIF,
    location, the original encoder's chunks) is dropped by the re-encode.
    """
    from PIL import ImageChops, ImageOps

    from .common import validate_upload_dimensions

    validate_upload_dimensions(data)
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened)
    except Exception as exc:
        raise ValueError("upload is not a valid image") from exc
    if image.mode in {"I;16", "I;16L", "I;16B", "I;16N"}:
        samples = image.convert("I")
        gray = samples.point(lambda v: v / 257 + 0.5).convert("L")
        key = image.info.get("transparency")
        gray.info.clear()
        if isinstance(key, int) and 0 <= key <= 65535:
            opaque = bytearray([255]) * 65536
            opaque[key] = 0
            coverage = samples.point(opaque, "L")
            if role == "mask":
                return ImageChops.multiply(gray, coverage)
            rgba = gray.convert("RGBA")
            rgba.putalpha(coverage)
            return rgba
        return gray if role == "mask" else gray.convert("RGB")
    if role == "mask":
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            return ImageChops.multiply(rgba.convert("L"), rgba.getchannel("A"))
        return image.convert("L")
    alpha = "A" in image.getbands() or "transparency" in image.info
    return image.convert("RGBA" if alpha else "RGB")


def validate_image_bytes(data: bytes, role: str) -> Image.Image:
    """Decode an upload and apply the library's checks, without writing it.

    A dry run uses this so a data URL is judged the same way as an import
    and then discarded. `import_bytes` is this plus the save.
    """
    from .common import MAX_UPLOAD_BYTES

    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"upload too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)",
        )
    try:
        image = _import_image(data, role)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    if role == "mask" and image.getbbox() is None:
        raise HTTPException(
            status_code=400,
            detail="the mask is empty: white marks what should change",
        )
    return image


def import_bytes(
    data: bytes,
    *,
    role: Literal["source", "mask"] = "source",
    filename: str = "",
    tags: list[str] | None = None,
    collection_id: int | None = None,
) -> int:
    """Store image bytes in the library and return the new asset id.

    The upload route and the agent core both call this, so a data URL and a
    multipart file take the same checks. Raises HTTPException on a bad input.
    """
    from ..utils.io import save_image
    from .common import MAX_UPLOAD_BYTES, _enrich

    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"upload too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)",
        )
    if collection_id is not None and not any(
        c.id == collection_id for c, _n in db.list_collections()
    ):
        raise HTTPException(status_code=404, detail=f"collection {collection_id} not found")
    clean_tags = [tag.strip()[:64] for tag in (tags or []) if tag.strip()][:20]
    original = Path(filename or "").name[:200]
    image = validate_image_bytes(data, role)
    saved = save_image(image, "mask" if role == "mask" else "import")
    meta: dict = (
        {"mask": {"source": "upload"}} if role == "mask"
        else {"import": {"filename": original, "mode": image.mode}}
    )
    asset = db.add_asset(
        AssetKind.image.value, saved.path, thumb=saved.thumb,
        width=saved.width, height=saved.height,
        generator="mask" if role == "mask" else "import", meta=meta,
        content_hash=saved.content_hash, size_bytes=saved.size_bytes,
        mime_type="image/png",
    )
    assert asset.id is not None
    asset_id = int(asset.id)
    if clean_tags:
        db.update_asset(asset_id, tags=clean_tags)
    if collection_id is not None:
        db.add_to_collection(collection_id, [asset_id])
    if role != "mask":
        _enrich(asset_id)  # captions make an import searchable like anything generated
    return asset_id


@router.post("/assets/import", responses=error_responses(400, 404))
async def import_asset(
    file: UploadFile,
    role: Literal["source", "mask"] = Form(
        "source", description="`mask` stores a single-channel mask (white = change)."),
    tags: str = Form("", description="Comma-separated tags."),
    collection_id: int | None = Form(None, description="Also add it to this collection."),
) -> AssetRead:
    """Bring an image into the library so jobs and Variant Sets can use it by id.

    PNG, JPEG, WebP and the other formats Pillow reads, up to the upload
    limits. The file is re-encoded as PNG with its transparency intact.
    """
    from .common import MAX_UPLOAD_BYTES

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    clean_tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    asset_id = await asyncio.to_thread(
        import_bytes, data, role=role, filename=file.filename or "",
        tags=clean_tags, collection_id=collection_id,
    )
    stored = db.get_asset(asset_id)
    assert stored is not None
    return AssetRead.of(stored)


def _first_frame_png(p: Path) -> bytes:
    from ..utils.io import first_frame

    buf = io.BytesIO()
    first_frame(p).save(buf, "PNG")
    return buf.getvalue()


@router.get("/assets/{asset_id}/frame")
async def get_frame(asset_id: int, which: str = "last") -> Response:
    """A single frame of a video asset as PNG (used by 'Extend' to prefill i2v)."""
    import asyncio

    from ..utils.io import last_frame_png

    a = db.get_asset(asset_id)
    if not a or a.kind != "video":
        raise HTTPException(status_code=404, detail="video asset not found")
    p = Path(a.path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="video file missing")
    try:
        # ffmpeg decode of a long clip takes seconds — never block the event loop
        # (it also carries the jobs WebSocket).
        if which == "first":
            data = await asyncio.to_thread(_first_frame_png, p)
        else:
            data = await asyncio.to_thread(last_frame_png, p)
    except Exception:  # noqa: BLE001 — corrupt/zero-frame file
        raise HTTPException(status_code=422, detail="could not decode a frame from this video") from None
    return Response(content=data, media_type="image/png")


class FavReq(BaseModel):
    favorite: bool


class RatingReq(BaseModel):
    rating: int


class HumanGradeReq(BaseModel):
    """The two answers required to make a review comparable."""
    prompt_fidelity: int = Field(ge=1, le=5)
    visual_quality: int = Field(ge=1, le=5)
    notes: str = Field(default="", max_length=800)


class TagsReq(BaseModel):
    tags: list[str]


class IdsReq(BaseModel):
    ids: list[int]


@router.post("/assets/{asset_id}/favorite")
async def set_favorite(asset_id: int, req: FavReq) -> dict:
    a = db.update_asset(asset_id, favorite=req.favorite)
    return {"ok": bool(a)}


@router.get("/scores")
async def scores() -> dict:
    """How each model and adapter is doing, from the ratings given so far.

    Derived on read rather than kept as a running total: ratings change, images
    get trashed, and a stored counter would drift out of agreement with the
    library it claims to describe. The scan is over one indexed column on a
    single-user database.
    """
    return scoring.leaderboards()


@router.post("/assets/{asset_id}/rating")
async def set_rating(asset_id: int, req: RatingReq) -> dict:
    a = db.update_asset(asset_id, rating=max(0, min(req.rating, 5)))
    return {"ok": bool(a)}


@router.post("/assets/{asset_id}/grade")
async def set_human_grade(asset_id: int, req: HumanGradeReq) -> dict:
    """Save a rubric review and its rounded quick-star equivalent atomically."""
    grade, rating = scoring.build_human_grade(req.model_dump())
    a = db.set_asset_grade(asset_id, grade, rating)
    return {"ok": bool(a), "rating": rating, "grade": grade}


@router.post("/assets/{asset_id}/tags")
async def set_tags(asset_id: int, req: TagsReq) -> dict:
    clean = [t.strip() for t in req.tags if t.strip()][:20]
    a = db.update_asset(asset_id, tags=clean)
    return {"ok": bool(a), "tags": clean}


@router.post("/assets/bulk-delete")
async def bulk_delete(req: IdsReq) -> dict:
    return {"ok": True, "deleted": db.delete_assets(req.ids)}


class _ExportResponse(FileResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            Path(self.path).unlink(missing_ok=True)


@router.post("/assets/export")
async def export_zip(req: IdsReq) -> FileResponse:
    """Zip originals plus a durable library manifest.

    Media bytes alone lose ratings, rubric grades, tags, captions, job/model
    identity and video settings. The manifest makes an export a portable record,
    while individual video sidecars keep each clip self-describing on its own.
    Spooled to disk, not BytesIO — a selection of videos is easily multi-GB.
    """
    import os
    import tempfile

    from .. import exports

    settings.ensure_dirs()
    include_generation = settings.effective_bool("embed_metadata")
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=settings.temp_path)
    os.close(fd)

    def _build() -> None:
        rows = db.get_assets(req.ids)  # one SELECT, not one session per id
        selected = {asset.id: asset for asset in rows}
        ordered = [selected[asset_id] for asset_id in req.ids if asset_id in selected]
        exports.write_zip(Path(tmp), [exports.Entry(asset) for asset in ordered],
                          include_generation=include_generation)

    try:
        await asyncio.to_thread(_build)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise
    return _ExportResponse(tmp, media_type="application/zip", filename="gen-export.zip")


@router.delete("/assets/{asset_id}")
async def delete_asset(asset_id: int) -> dict:
    return {"ok": db.delete_asset(asset_id)}
