"""Running a local kind on the connected session host.

The queue calls `run` for a job whose kind runs locally and whose params say
`device: "remote"`. It uploads the files the params name (once per content),
submits the job to the host's `/api/host/jobs`, relays progress and previews,
and saves each output as a local asset through `persist_image` /
`persist_video_file` as the host persists it, so a batch arrives image by image.

The one Remote GPU URL is probed at `/api/host/health` by `remote_gpu_client`,
which calls `remember` or `forget`. The transport, bounded reads and secret
redaction are `remote_gpu_client`'s.

Submit is safe to retry: the host keys a job by the request id this install
stored before the first attempt, so a retry after a lost response finds the
job the first attempt made. A job this install stops tracking (a failure here,
a restart) is acknowledged by that request id, which cancels it on the host.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .. import db, log, operations
from ..config import settings
from . import files

logger = log.get("host-client")

HEALTH_PATH = "/api/host/health"
POLL_SECONDS = 1.0
POLL_MISSES = 10
STALL_SECONDS = 1800.0
CONTROL_TIMEOUT = 30.0
SUBMIT_TIMEOUT = 120.0
SUBMIT_ATTEMPTS = 5
MAX_VIDEO_SECONDS = 600.0
MAX_VIDEO_FPS = 60.0
MAX_VIDEO_FRAMES = 36_000
UPLOAD_TIMEOUT = 600.0
DOWNLOAD_TIMEOUT = 300.0
MAX_IMAGE_BYTES = 96 * 1024 * 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024
_NOT_SENT = ("device", "identity_ref", "face_identity_min")
_TAG = re.compile(r"[^a-z0-9_-]")

_HOST: dict[str, Any] = {}
_LOCK = threading.Lock()
_HASHES: dict[tuple[str, int, int], str] = {}


class HostJobError(RuntimeError):
    """A job the session host ran and could not finish. `tip` keeps the local
    error rules from reading the host's failure as this machine's. The host's
    error already carries its own traceback when it has one, so the job stores
    the message alone, without this machine's polling stack."""

    refusal = True

    def __init__(self, message: str, tip: str = "") -> None:
        super().__init__(message)
        self.tip = tip or "The job failed on the session host; its message says why."


# ---- which host, and what it can do -----------------------------------------------------
def remember(health: Mapping[str, Any]) -> None:
    with _LOCK:
        _HOST.clear()
        _HOST.update(health)


def forget() -> None:
    with _LOCK:
        _HOST.clear()


def last_host() -> dict[str, Any] | None:
    """The connected session host's last health answer, or None."""
    with _LOCK:
        return dict(_HOST) if _HOST else None


def can_run(kind: str) -> bool:
    host = last_host()
    return host is not None and kind in (host.get("kinds") or [])


def resident_models() -> tuple[str, ...]:
    host = last_host()
    return tuple(str(m) for m in (host or {}).get("resident_models") or [])


async def status(max_age: float = 15.0) -> dict[str, Any] | None:
    """The session host, re-probed with the Remote GPU when older than `max_age`."""
    from .. import remote_gpu_client

    await remote_gpu_client.remote_gpu_status(max_age)
    return last_host()


def blocker(kind: str, host: Mapping[str, Any] | None) -> str | None:
    """Why `kind` cannot be sent to the session host now, or None."""
    row = operations.find(kind)
    if row is None:
        return f"{kind} is not a job kind."
    if row.host_refusal:
        return f"{kind} cannot run on a session host: {row.host_refusal}"
    if host is None:
        return ("No remote session is connected. Start a Brush install with SESSION_HOST=true "
                "and API_TOKEN set, and put its URL and token in Settings -> Connections, or "
                "send params.device = \"local\" to run it on this machine.")
    if kind not in (host.get("kinds") or []):
        return f"The connected session host cannot run {kind} now."
    return None


# ---- the transport ----------------------------------------------------------------------
@contextlib.contextmanager
def _session() -> Iterator[httpx.Client]:
    from .. import remote_gpu_client

    url, secret = remote_gpu_client.connection()
    if not url:
        raise RuntimeError("No session host is connected: no Remote GPU URL is set.")
    with httpx.Client(base_url=url, headers={"X-API-Token": secret},
                      timeout=CONTROL_TIMEOUT) as http:
        yield http


def _redacted(text: str) -> str:
    from ..remote_gpu_client import redacted

    return redacted(text)


def _call(http: httpx.Client, method: str, path: str, *, limit: int,
          timeout: float = CONTROL_TIMEOUT, **kwargs: Any) -> tuple[int, bytes]:
    from ..remote_gpu_client import _sync_request

    try:
        return _sync_request(http, method, path, limit=limit, timeout=timeout, **kwargs)
    except (httpx.TransportError, httpx.TimeoutException) as error:
        raise RuntimeError(f"Session host unreachable: {_redacted(str(error))}") from error


def _json(data: bytes) -> dict[str, Any]:
    from ..remote_gpu_client import _json_object

    return _json_object(data, "session host")


def _refusal(code: int, data: bytes) -> tuple[str, str]:
    """(message, code) from a host's problem body."""
    try:
        body = _json(data)
    except RuntimeError:
        return data[:300].decode("utf-8", errors="replace"), ""
    return str(body.get("detail") or body), str(body.get("code") or "")


# ---- uploads ----------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        known = _HASHES.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _LOCK:
        _HASHES[key] = value
    return value


def _chunks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as handle:
        yield from iter(lambda: handle.read(1 << 20), b"")


def _upload(http: httpx.Client, sha: str, path: Path, *, force: bool = False) -> None:
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES

    if not force:
        code, _ = _call(http, "HEAD", f"/api/host/files/{sha}", limit=MAX_CONTROL_RESPONSE_BYTES)
        if code == 200:
            return
    code, data = _call(http, "PUT", f"/api/host/files/{sha}", limit=MAX_CONTROL_RESPONSE_BYTES,
                       timeout=UPLOAD_TIMEOUT, content=_chunks(path),
                       headers={"Content-Length": str(path.stat().st_size)})
    if code != 200:
        message, _ = _refusal(code, data)
        raise RuntimeError(f"Session host refused an upload ({code}): {_redacted(message)}")


def outgoing(kind: str, params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path],
                                                            dict[str, Path], str | None]:
    """(params to send, client path -> file, adapter name -> file, model repo).

    An adapter missing here is dropped from what is sent, as the local
    handler would drop it; the host never substitutes its own copy.
    """
    from .. import loras

    sent = {key: value for key, value in params.items() if key not in _NOT_SENT}
    if isinstance(sent.get("loras"), list):
        sent["loras"] = list(sent["loras"])
    if isinstance(sent.get("src_meta"), Mapping):
        sent["src_meta"] = dict(sent["src_meta"])
        if isinstance(sent["src_meta"].get("loras"), list):
            sent["src_meta"]["loras"] = list(sent["src_meta"]["loras"])
    adapters: dict[str, Path] = {}
    for _where, entries, index in reversed(list(files.lora_entries(sent))):
        name = files.lora_name(entries[index])
        found = loras.resolve_path(name) if name else None
        if found is None:
            del entries[index]
        else:
            adapters[name] = found
    inputs: dict[str, Path] = {}
    for key, paths in files.file_values(sent).items():
        for raw in paths:
            path = Path(raw)
            if not path.is_file():
                raise RuntimeError(f"{key}: an input file is missing from disk; if this is a "
                                   "rerun, the original upload may have been swept.")
            inputs[raw] = path
    from .host import resolved_model

    return sent, inputs, adapters, resolved_model(kind, params)


def _client_id(job_id: int) -> str:
    """The host's idempotency key for this job: stored before submit, so a retry
    after a lost response finds the same host job."""
    job = db.get_job(job_id)
    if job is not None and job.remote_client_id:
        return job.remote_client_id
    client_id = uuid.uuid4().hex
    db.set_remote_identity(job_id, client_id)
    return client_id


def _submit(http: httpx.Client, kind: str, sent: dict[str, Any], inputs: dict[str, Path],
            adapters: dict[str, Path], model: str | None, client_id: str) -> int:
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES

    shas = {raw: _sha256(path) for raw, path in inputs.items()}
    adapter_shas = {name: _sha256(path) for name, path in adapters.items()}
    every = {**{shas[r]: p for r, p in inputs.items()},
             **{adapter_shas[n]: p for n, p in adapters.items()}}
    body = {"kind": kind, "params": sent, "files": shas, "loras": adapter_shas,
            "model": model, "request_id": client_id}
    for sha, path in every.items():
        _upload(http, sha, path)
    reuploaded = False
    for attempt in range(SUBMIT_ATTEMPTS):
        try:
            code, data = _call(http, "POST", "/api/host/jobs", limit=MAX_CONTROL_RESPONSE_BYTES,
                               timeout=SUBMIT_TIMEOUT, json=body)
        except RuntimeError as error:
            if attempt == SUBMIT_ATTEMPTS - 1:
                raise
            logger.info("submit to the session host failed (%s); retrying", error)
            time.sleep(min(2 ** attempt, 10))
            continue
        if code == 200:
            job_id = _json(data).get("job_id")
            if not isinstance(job_id, int):
                raise RuntimeError("Session host returned an invalid job id")
            return job_id
        message, problem = _refusal(code, data)
        if problem == "missing_upload" and not reuploaded:
            reuploaded = True
            for sha, path in every.items():
                _upload(http, sha, path, force=True)
            continue
        if code in (502, 503, 504) and attempt < SUBMIT_ATTEMPTS - 1:
            time.sleep(min(2 ** attempt, 10))
            continue
        if code >= 500:
            raise RuntimeError(f"Session host error {code}: {_redacted(message)}")
        raise HostJobError(f"Session host refused the job ({code}): {_redacted(message)}",
                           tip="The session host refused this job; its message says what to "
                               "change.")
    raise RuntimeError("Session host did not accept the job")


def fetch_to(http: httpx.Client, path: str, target: Path, *, limit: int, sha256: str) -> None:
    """Stream a host file to `target`, replacing it only once the bytes are whole
    and hash to `sha256`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    size = 0
    try:
        with http.stream("GET", path, headers={"Accept-Encoding": "identity"},
                         timeout=DOWNLOAD_TIMEOUT) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Session host download failed ({response.status_code})")
            with partial.open("wb") as out:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise RuntimeError("A session host download exceeded its size limit")
                    digest.update(chunk)
                    out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError("A session host download did not match its SHA-256")
        partial.replace(target)
    except (httpx.TransportError, httpx.TimeoutException) as error:
        raise RuntimeError(f"Session host unreachable: {_redacted(str(error))}") from error
    finally:
        partial.unlink(missing_ok=True)


def post(path: str, http: httpx.Client | None = None) -> dict[str, Any] | None:
    """POST to the connected host, on `http` or a new session; its JSON answer, or
    None when it could not be reached or refused. For best-effort calls."""
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES

    try:
        with contextlib.ExitStack() as stack:
            session = http or stack.enter_context(_session())
            code, data = _call(session, "POST", path, limit=MAX_CONTROL_RESPONSE_BYTES)
        return _json(data) if code == 200 else None
    except Exception:
        logger.debug("POST %s to the session host failed", path, exc_info=True)
        return None


# ---- outputs ----------------------------------------------------------------------------
def _download(http: httpx.Client, output: Mapping[str, Any]) -> bytes:
    limit = MAX_VIDEO_BYTES if output.get("kind") == "video" else MAX_IMAGE_BYTES
    code, data = _call(http, "GET", f"/api/host/assets/{int(output['asset_id'])}/file",
                       limit=limit, timeout=DOWNLOAD_TIMEOUT)
    if code != 200:
        raise RuntimeError(f"Session host output download failed ({code})")
    if hashlib.sha256(data).hexdigest() != output.get("sha256"):
        raise RuntimeError("A session host output did not match its SHA-256")
    return data


def _write_video(path: Path, data: bytes) -> None:
    """Write a downloaded clip and probe it before anything decodes a frame."""
    import shutil

    from ..remote_gpu_client import (
        MAX_REMOTE_VIDEO_PIXELS,
        MAX_REMOTE_VIDEO_SIDE,
        MIN_REMOTE_DISK_RESERVE_BYTES,
    )
    from ..utils.io import validate_video_file

    if shutil.disk_usage(path.parent).free < len(data) + MIN_REMOTE_DISK_RESERVE_BYTES:
        raise RuntimeError("Not enough free disk space to save the session host's video")
    path.write_bytes(data)
    try:
        validate_video_file(path, max_side=MAX_REMOTE_VIDEO_SIDE,
                            max_pixels=MAX_REMOTE_VIDEO_PIXELS, max_seconds=MAX_VIDEO_SECONDS,
                            max_fps=MAX_VIDEO_FPS, max_frames=MAX_VIDEO_FRAMES)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _image(data: bytes):
    from PIL import Image

    from ..remote_gpu_client import MAX_REMOTE_IMAGE_PIXELS, MAX_REMOTE_IMAGE_SIDE

    try:
        with Image.open(io.BytesIO(data)) as opened:
            width, height = opened.size
            if (width <= 0 or height <= 0 or max(width, height) > MAX_REMOTE_IMAGE_SIDE
                    or width * height > MAX_REMOTE_IMAGE_PIXELS):
                raise RuntimeError("A session host image exceeded the safe size limit")
            opened.load()
            return opened.copy()
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError("Session host returned an invalid image") from error


def _meta(output: Mapping[str, Any], host: Mapping[str, Any], host_job: int) -> dict[str, Any]:
    raw = output.get("meta")
    meta = {k: v for k, v in (raw.items() if isinstance(raw, Mapping) else [])
            if k not in ("client", "metadata_embed_error")}
    device = host.get("device") if isinstance(host.get("device"), Mapping) else {}
    meta["ran_on"] = {"device": "remote", "gpu": (device or {}).get("name"),
                      "host_version": host.get("version"), "host_job_id": host_job}
    return meta


def _judge_identity(img: Any, params: Mapping[str, Any], meta: dict[str, Any]) -> None:
    """The identity check the local handler would make, made here: a character
    reference set and its face embeddings live in this install's database."""
    if not params.get("identity_ref"):
        return
    from ..routers.images import _identity_check

    warnings = list(meta.get("warnings") or [])
    record = _identity_check(img.convert("RGB"), dict(params),
                             list(params.get("reference_plan") or []),
                             list(params.get("image_paths") or []), warnings)
    if record is not None:
        meta["identity"] = record
    if warnings:
        meta["warnings"] = warnings


def _adopt(http: httpx.Client, job_id: int, params: Mapping[str, Any],
           output: Mapping[str, Any], host: Mapping[str, Any], host_job: int) -> int:
    from ..routers.common import persist_image, persist_video_file

    data = _download(http, output)
    generator = str(output.get("generator") or "remote")
    tag = _TAG.sub("", generator.split(":")[-1].lower()) or "remote"
    meta = _meta(output, host, host_job)
    if output.get("kind") == "video":
        from ..utils.io import stamp_name

        settings.ensure_dirs()
        temporary = settings.videos_dir / f"_persist_{stamp_name(tag, 'mp4')}"
        _write_video(temporary, data)
        try:
            return persist_video_file(temporary, job_id=job_id, generator=generator, meta=meta,
                                      tag=tag, post_interpolate=False, cb=lambda *a, **k: None)
        finally:
            temporary.unlink(missing_ok=True)
    img = _image(data)
    _judge_identity(img, params, meta)
    return persist_image(img, job_id=job_id, generator=generator, meta=meta, tag=tag)


# ---- the job ----------------------------------------------------------------------------
@dataclass
class Exchange:
    """What a kind whose work is not image or video outputs sends, and what it
    does with the host's answer: `observe` sees every state polled, `finish` the
    done one before the job is acknowledged, and returns the job's result."""
    sent: dict[str, Any]
    inputs: dict[str, Path]
    model: str | None
    observe: Callable[[Mapping[str, Any]], None]
    finish: Callable[[httpx.Client, Mapping[str, Any]], dict[str, Any]]


def run(job_id: int, kind: str, params: Mapping[str, Any],
        cb: Callable[..., None], exchange: Exchange | None = None) -> dict[str, Any]:
    """Run one job on the session host; the handler-shaped result with local ids."""
    from ..queue import SkipItem
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES, MAX_PREVIEW_BYTES

    host = last_host()
    if (why := blocker(kind, host)) is not None:
        raise HostJobError(why, tip=why)
    assert host is not None
    if exchange is None:
        sent, inputs, adapters, model = outgoing(kind, params)
    else:
        sent, inputs, adapters, model = exchange.sent, exchange.inputs, {}, exchange.model
    client_id = _client_id(job_id)
    cb(0.01, "sending to the session host")
    with _session() as http:
        try:
            host_job = _submit(http, kind, sent, inputs, adapters, model, client_id)
        except HostJobError:
            raise
        except BaseException:
            abandon(client_id)
            raise
        adopted: dict[int, int] = {}
        order: list[int] = []
        last_seq = 0
        misses = 0
        last_change, last_seen = time.monotonic(), None
        last_load: tuple[str, str] | None = None
        try:
            while True:
                try:
                    code, data = _call(http, "GET", f"/api/host/jobs/{host_job}",
                                       limit=MAX_CONTROL_RESPONSE_BYTES)
                    if code >= 500:
                        raise RuntimeError(f"Session host error {code}")
                    if code != 200:
                        message, _ = _refusal(code, data)
                        raise HostJobError(f"Session host lost the job ({code}): "
                                           f"{_redacted(message)}")
                    state = _json(data)
                    misses = 0
                except HostJobError:
                    raise
                except RuntimeError as error:
                    misses += 1
                    if misses > POLL_MISSES:
                        raise RuntimeError(f"Session host connection lost: {error}") from error
                    cb(max(0.02, last_seen[0] if last_seen else 0.02),
                       "session host link hiccup, retrying")
                    time.sleep(min(POLL_SECONDS * misses, 15))
                    continue
                if exchange is not None:
                    exchange.observe(state)
                for output in state.get("outputs") or []:
                    remote_id = int(output["asset_id"])
                    if remote_id not in adopted:
                        adopted[remote_id] = _adopt(http, job_id, params, output, host, host_job)
                        order.append(remote_id)
                status = str(state.get("status") or "")
                progress = float(state.get("progress") or 0.0)
                message = str(state.get("message") or status)
                load = state.get("load") if isinstance(state.get("load"), Mapping) else None
                if load is not None and status == "running":
                    stage = (str(load.get("stage") or ""), str(load.get("detail") or ""))
                    if stage != last_load:
                        last_load = stage
                        _relay_load(job_id, kind, *stage)
                    if stage[0] != "ready":
                        message = " ".join(part for part in stage if part)
                preview = None
                seq = int(state.get("preview_seq") or 0)
                if seq > last_seq:
                    last_seq = seq
                    with contextlib.suppress(RuntimeError):
                        code, body = _call(http, "GET", f"/api/host/jobs/{host_job}/preview",
                                           limit=MAX_PREVIEW_BYTES)
                        preview = body if code == 200 and body else None
                seen = (progress, message, status, len(adopted))
                now = time.monotonic()
                if seen != last_seen:
                    last_change, last_seen = now, seen
                if status == "done":
                    result = ({"asset_ids": [adopted[i] for i in order]} if exchange is None
                              else exchange.finish(http, state))
                    _ack(http, host_job)
                    return {**result, "host_job_id": host_job}
                if status == "error":
                    _ack(http, host_job)
                    raise HostJobError(f"Session host job failed: "
                                       f"{_redacted(str(state.get('error') or 'unknown'))}",
                                       tip=_redacted(str(state.get("tip") or "")))
                if status == "canceled":
                    _ack(http, host_job)
                    raise HostJobError("The job was canceled on the session host.")
                try:
                    cb(progress, f"session host: {message}" if message else "session host",
                       preview=preview)
                except SkipItem:
                    with contextlib.suppress(RuntimeError):
                        _call(http, "POST", f"/api/host/jobs/{host_job}/skip",
                              limit=MAX_CONTROL_RESPONSE_BYTES)
                if status == "running" and now - last_change > STALL_SECONDS:
                    raise RuntimeError(f"Session host job stalled: no progress for "
                                       f"{STALL_SECONDS:g} seconds")
                time.sleep(POLL_SECONDS)
        except BaseException:
            _ack(http, host_job)
            raise


def _relay_load(job_id: int, kind: str, stage: str, detail: str) -> None:
    from ..queue import hub

    hub.emit({"type": "model_load", "id": job_id, "kind": kind, "stage": stage,
              "detail": f"session host: {detail}" if detail else "session host"})


def _ack(http: httpx.Client, host_job: int) -> None:
    """Let the host delete the job's outputs and uploads; its TTL reclaims them
    when this never arrives."""
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES

    try:
        _call(http, "POST", f"/api/host/jobs/{host_job}/ack", limit=MAX_CONTROL_RESPONSE_BYTES)
    except Exception:
        logger.debug("ack of host job %s failed", host_job, exc_info=True)


def abandon(client_id: str) -> bool:
    """Cancel and acknowledge on the remote session a job this install stopped
    tracking when it restarted, by the request id stored before submitting.
    Best effort: startup must not wait on a session that is gone."""
    from ..remote_gpu_client import MAX_CONTROL_RESPONSE_BYTES

    try:
        with _session() as http:
            code, data = _call(http, "POST", f"/api/host/requests/{client_id}/ack",
                               limit=MAX_CONTROL_RESPONSE_BYTES)
        return code == 200 and bool(_json(data).get("found"))
    except Exception:
        logger.debug("abandoning host request %s failed", client_id, exc_info=True)
        return False

