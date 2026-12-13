"""`/api/host/*`: what a session host serves to the installs that send it jobs.

Every route answers 404 unless this install runs with `SESSION_HOST=true`, and
`main.py` refuses that setting without `API_TOKEN`, whose middleware is the
auth. See `remote/host.py` for the trust boundary.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import queue
from ..config import settings
from ..problems import RequestError
from ..remote import host
from .common import error_responses, submit


def _hosting() -> None:
    if not settings.session_host:
        raise RequestError(404, "this install is not a session host", code="not_found")


router = APIRouter(prefix="/host", tags=["host"], dependencies=[Depends(_hosting)],
                   include_in_schema=False)


class HostJobCreate(BaseModel):
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict,
                                  description="Each path a *_path(s) param names -> the "
                                              "SHA-256 of its uploaded bytes.")
    loras: dict[str, str] = Field(default_factory=dict,
                                  description="Each adapter name under LORA_DIR -> the "
                                              "SHA-256 of its uploaded bytes.")
    model: str | None = Field(default=None, description="The repo the client resolved "
                                                        "model_variant to.")
    request_id: str


@router.get("/health")
async def health() -> dict[str, Any]:
    return await asyncio.to_thread(host.health)


@router.head("/files/{sha256}", responses=error_responses(400, 404))
async def has_file(sha256: str) -> Response:
    return Response(status_code=200 if host.has_upload(sha256) else 404)


@router.put("/files/{sha256}", responses=error_responses(400))
async def put_file(sha256: str, request: Request) -> dict[str, Any]:
    created = await host.store_upload(sha256, request.stream())
    return {"sha256": sha256, "created": created}


@router.post("/jobs", responses=error_responses(400, 409))
async def create(body: HostJobCreate) -> dict[str, Any]:
    from .. import db, operations

    request_id = host.request_id_for(body.request_id)
    if (existing := db.job_for_request(request_id)) is not None:
        assert existing.id is not None
        host.touch(existing.id)
        return {"job_id": existing.id, "duplicate": True}
    if (live := await asyncio.to_thread(host.live_for, body.kind, body.params)) is not None:
        host.touch(live)
        return {"job_id": live, "duplicate": True}
    params = await asyncio.to_thread(host.admit, body.kind, body.params, body.files,
                                     body.loras, body.model)
    handler = operations.handler(body.kind)
    assert handler is not None
    result = await submit(body.kind, params, handler, request_id=request_id)
    job_id = int(result["job_id"])
    host.touch(job_id)
    queue.hub.watch(job_id)
    settled = db.get_job(job_id)
    if settled is None or settled.status in ("done", "error", "canceled"):
        queue.hub.unwatch(job_id)
    return {"job_id": job_id, "duplicate": bool(result.get("duplicate"))}


@router.get("/jobs/{job_id}", responses=error_responses(404))
async def read(job_id: int) -> dict[str, Any]:
    job = host.owned(job_id)
    found = queue.latest_preview(job_id)
    return await asyncio.to_thread(host.view, job, found[0] if found else 0)


@router.get("/jobs/{job_id}/preview", responses=error_responses(404))
async def preview(job_id: int) -> Response:
    host.owned(job_id)
    found = queue.latest_preview(job_id)
    if found is None:
        return Response(status_code=204)
    return Response(content=found[1], media_type="image/jpeg")


@router.post("/jobs/{job_id}/cancel", responses=error_responses(404))
async def cancel(job_id: int) -> dict[str, Any]:
    host.owned(job_id)
    return {"job_id": job_id, "changed": queue.cancel(job_id)}


@router.post("/jobs/{job_id}/skip", responses=error_responses(404))
async def skip(job_id: int) -> dict[str, Any]:
    host.owned(job_id)
    return {"job_id": job_id, "changed": queue.skip(job_id)}


@router.post("/jobs/{job_id}/ack", responses=error_responses(404))
async def ack(job_id: int) -> dict[str, Any]:
    job = host.owned(job_id)
    await asyncio.to_thread(host.ack, job)
    return {"job_id": job_id, "acked": True}


@router.post("/requests/{client_id}/ack", responses=error_responses(400))
async def ack_request(client_id: str) -> dict[str, Any]:
    """Cancel and acknowledge by the client's request id: a restarted client has
    no host job id, only the request id it stored before submitting."""
    job = host.by_client(client_id)
    if job is not None:
        await asyncio.to_thread(host.ack, job)
    return {"request_id": client_id, "found": job is not None}


@router.get("/assets/{asset_id}/file", responses=error_responses(404))
async def asset_file(asset_id: int) -> FileResponse:
    path = host.owned_asset_path(asset_id)
    if not path.is_file():
        raise RequestError(404, "the output file is gone", code="not_found", field="asset_id")
    return FileResponse(path)


@router.get("/training/{key}/adapter", responses=error_responses(404))
async def training_adapter(key: str) -> FileResponse:
    """The chosen checkpoint of a finished training run a client sent here."""
    from ..training import hosted

    path = await asyncio.to_thread(hosted.adapter_file, key)
    if path is None:
        raise RequestError(404, "no finished run with a chosen adapter under this key",
                           code="not_found", field="key")
    return FileResponse(path, media_type="application/octet-stream")


@router.post("/training/{key}/release", responses=error_responses(400))
async def training_release(key: str) -> dict[str, Any]:
    """The client is done with a training run: delete its state, references and
    probes here."""
    from ..training import hosted

    return await asyncio.to_thread(hosted.release, key)
