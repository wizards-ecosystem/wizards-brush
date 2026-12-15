"""The session host: this install running jobs another install sends.

A host is an ordinary install with `SESSION_HOST=true`. Its jobs are ordinary
jobs on its own local lane, so handlers, `GPU_LOCK`, cancel, progress and
`persist_image` run unmodified; this module only admits them, describes them
and cleans up after them.

Trust boundary: a client names files only by the SHA-256 of bytes it uploaded,
and adapters only by a relative name under LORA_DIR. Every path a job reads is
one this module wrote under `files_dir()` or `LORA_DIR`, and any other
absolute path in the params is refused.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC
from pathlib import Path, PurePath
from typing import Any

from sqlmodel import select

from .. import db, log, operations
from ..config import settings
from ..models import Job, JobStatus
from ..problems import RequestError
from ..redaction import redact, redact_text
from ..security import HOST_UPLOAD_BYTES as UPLOAD_MAX_BYTES
from . import files

logger = log.get("host")

REQUEST_PREFIX = "host-"
TTL_SECONDS = 6 * 3600
SWEEP_EVERY = 60.0
LEASE_SECONDS = 600.0
_TERMINAL = frozenset({JobStatus.done.value, JobStatus.error.value, JobStatus.canceled.value})
_SUFFIX = re.compile(r"\.[a-z0-9]{1,8}")
_CLIENT_ID = re.compile(r"[A-Za-z0-9_-]{16,96}")

_OUTPUT_SHA: dict[int, str] = {}
_SEEN: dict[int, float] = {}
_PLACED: dict[tuple[str, int, int], str] = {}
_PLACING: dict[str, threading.Lock] = {}
_LOCK = threading.Lock()
_LAST_SWEEP = [float("-inf")]


def startup_problem() -> str | None:
    """Why this install must not start as a session host, or None."""
    if settings.session_host and not settings.api_token:
        return ("SESSION_HOST=true needs API_TOKEN: the token is the only thing between "
                "the network and this machine's GPU. Set API_TOKEN, and give clients the "
                "same value as their Remote GPU secret.")
    return None


def files_dir() -> Path:
    path = settings.output_path / "host-files"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---- what this host can do ------------------------------------------------------------
def runnable_kinds() -> list[str]:
    """Kinds this install could run now for a client."""
    from ..routers import tools
    from ..variant_sets.operations import registry_specs

    specs = registry_specs()
    out = []
    for row in operations.executors(lambda e: e.host_runnable):
        if row.kind in tools.TOOLS:
            if tools.TOOLS[row.kind].unavailable() is None:
                out.append(row.kind)
        elif row.kind in specs and not specs[row.kind].get("unavailable_reason"):
            out.append(row.kind)
        elif row.category == "training":
            from ..training import hosted

            if hosted.available():
                out.append(row.kind)
    return out


def model_slots() -> dict[str, str]:
    from ..generators import pipelines, variants

    return {**{v.name: variants.repo_of(v) for v in variants.available("local")},
            **pipelines.model_slots()}


_VIDEO_KINDS = frozenset({"t2v", "i2v"})


def resolved_model(kind: str, params: Mapping[str, Any]) -> str | None:
    """The repo a job of `kind` would load on this install, None when it loads none.

    The client sends its own answer and a host refuses to run a different model,
    so both sides must ask this one function.
    """
    row = operations.find(kind)
    if row is None:
        return None
    from ..generators import pipelines, variants

    if row.category == "training":
        from ..training import hosted

        return hosted.target_for(params)
    if row.model_keyed:
        return variants.resolve(params.get("model_variant"), lane=row.variant_lane)
    if row.backend == "remote" and row.operation in ("edit", "inpaint"):
        return settings.qwen_edit_model
    if row.backend == "remote" and row.output == "video":
        engine = str(params.get("engine") or "wan") if kind in _VIDEO_KINDS else "wan"
        return pipelines.video_model_for(engine) or None
    if kind == "detail":
        from ..routers.tools import detail_model

        meta = params.get("src_meta")
        return detail_model(dict(meta) if isinstance(meta, Mapping) else {})[0]
    return None


def health() -> dict[str, Any]:
    from ..backends.local import gpu_state
    from ..generators import pipelines
    from ..generators.local_image import resident_models
    from ..generators.registry import lora_variants
    from ..hardware import active
    from ..utils.hostmem import probe
    from ..version import build_id, get_version

    gpu = gpu_state()
    memory = probe()
    try:
        disk = round(shutil.disk_usage(settings.output_path).free / 1024 ** 3, 1)
    except OSError:
        disk = None
    return {
        "role": "session_host",
        "version": get_version(),
        "build": build_id(),
        "device": {"name": gpu.get("device"), "vram_total_gb": gpu.get("vram_gb"),
                   "vram_free_gb": gpu.get("free_vram_gb"), "profile": active().name},
        "kinds": runnable_kinds(),
        "features": pipelines.features(),
        "lora_variants": lora_variants(),
        "models": model_slots(),
        "resident_models": [*resident_models(), *pipelines.resident_models()],
        "image_variant": pipelines.resident_image_variant(),
        "disk_free_gb": disk,
        "host_ram_total_gb": _gib(memory.total_bytes),
        "host_ram_available_gb": _gib(memory.available_bytes),
        "queue_depth": len(db.queued_jobs_for_lane()),
    }


def _gib(value: int | None) -> float | None:
    return None if value is None else round(value / 1024 ** 3, 1)


# ---- uploads ----------------------------------------------------------------------------
def _sha(value: str, field: str) -> str:
    if not files.SHA256.fullmatch(value):
        raise RequestError(400, f"{field} is not a lowercase hex SHA-256", code="invalid_request",
                           field=field)
    return value


def upload_path(sha256: str) -> Path:
    return files_dir() / _sha(sha256, "sha256")


def has_upload(sha256: str) -> bool:
    return upload_path(sha256).is_file()


async def store_upload(sha256: str, chunks: Any) -> bool:
    """Write an upload verified against its name. True when it was new."""
    target = upload_path(sha256)
    if target.is_file():
        async for _chunk in chunks:
            pass
        return False
    temporary = target.with_name(f".{sha256}.{uuid.uuid4().hex}.part")
    digest = hashlib.sha256()
    size = 0
    try:
        with temporary.open("wb") as out:
            async for chunk in chunks:
                size += len(chunk)
                if size > UPLOAD_MAX_BYTES:
                    raise RequestError(413, "upload exceeds the session host's size limit",
                                       code="too_large", field="body")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise RequestError(400, "the uploaded bytes do not hash to the SHA-256 in the URL",
                               code="hash_mismatch", field="sha256")
        temporary.replace(target)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _materialise(sha256: str, client_path: str) -> str:
    """The host path for an uploaded file, keeping the client's suffix for decoders
    that read it (video tools)."""
    source = upload_path(sha256)
    if not source.is_file():
        raise RequestError(409, f"file {sha256} has not been uploaded", code="missing_upload",
                           field=f"files.{sha256}", suggestions=["PUT it, then submit again."])
    suffix = PurePath(client_path.replace("\\", "/")).suffix.lower()
    if not _SUFFIX.fullmatch(suffix):
        return str(source)
    named = source.with_name(sha256 + suffix)
    if not named.exists():
        try:
            os.link(source, named)
        except OSError:
            shutil.copyfile(source, named)
    return str(named)


def _rewrite_files(params: dict[str, Any], uploaded: Mapping[str, str]) -> None:
    for key, paths in files.file_values(params).items():
        rewritten = []
        for client_path in paths:
            sha = uploaded.get(client_path)
            if sha is None:
                raise RequestError(400, f"params.{key} names a file that is not in files",
                                   code="missing_input", field=f"params.{key}",
                                   suggestions=["Map every path in a *_path(s) param to the "
                                                "SHA-256 of its uploaded bytes."])
            rewritten.append(_materialise(_sha(sha, f"files.{client_path}"), client_path))
        params[key] = rewritten if isinstance(params[key], list) else rewritten[0]
    for key in list(params):
        if files.is_file_key(key):
            continue
        if (where := files.stray_path(params[key], key)) is not None:
            raise RequestError(400, f"params.{where} is an absolute path; a session host reads "
                                    "only files uploaded to it", code="invalid_request",
                               field=f"params.{where}")


def _place_loras(params: Mapping[str, Any], uploaded: Mapping[str, str]) -> None:
    """Put each adapter the params name at the same relative name under LORA_DIR."""
    root = settings.loras_dir.resolve()
    for where, entries, index in files.lora_entries(params):
        name = files.lora_name(entries[index])
        if not name:
            continue
        field = f"params.{where}[{index}]"
        if not files.safe_lora_name(name):
            raise RequestError(400, f"{field} is not a relative .safetensors name under LORA_DIR",
                               code="invalid_request", field=field)
        target = (root / name).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise RequestError(400, f"{field} leaves LORA_DIR", code="invalid_request",
                               field=field) from None
        sha = uploaded.get(name)
        if sha is None:
            raise RequestError(400, f"{field} names an adapter that is not in loras",
                               code="missing_input", field=field)
        source = upload_path(_sha(sha, f"loras.{name}"))
        if not source.is_file():
            raise RequestError(409, f"adapter {name} has not been uploaded",
                               code="missing_upload", field=f"loras.{name}",
                               suggestions=["PUT it, then submit again."])
        _place(name, field, source, target, sha)


def _place(name: str, field: str, source: Path, target: Path, sha: str) -> None:
    """Make `target` the uploaded adapter, atomically: a reader sees no file or
    the whole one. One name is placed by one request at a time, and a placed
    file's hash is remembered by size and mtime so a submit never rehashes it."""
    with _LOCK:
        lock = _PLACING.setdefault(name, threading.Lock())
    with lock:
        if target.exists():
            if _placed_sha(target) != sha:
                raise RequestError(409, f"{field}: this host already has a different {name}",
                                   code="conflict", field=field,
                                   suggestions=["Rename the adapter on one machine."])
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
        try:
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        _remember_placed(target, sha)


def _placed_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def _remember_placed(path: Path, sha: str) -> None:
    with _LOCK:
        _PLACED[_placed_key(path)] = sha


def _placed_sha(path: Path) -> str:
    key = _placed_key(path)
    with _LOCK:
        known = _PLACED.get(key)
    if known is not None:
        return known
    digest = _file_sha256(path)
    with _LOCK:
        _PLACED[key] = digest
    return digest


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---- jobs -------------------------------------------------------------------------------
def request_id_for(client_id: str) -> str:
    if not _CLIENT_ID.fullmatch(client_id):
        raise RequestError(400, "request_id must be 16-96 letters, numbers, underscores or "
                                "hyphens", code="invalid_request", field="request_id")
    return REQUEST_PREFIX + client_id


def admit(kind: str, params: Mapping[str, Any], uploaded: Mapping[str, str],
          loras: Mapping[str, str], model: str | None) -> dict[str, Any]:
    """The params a host job stores, or a refusal naming the field."""
    row = operations.find(kind)
    if row is None or not row.host_runnable:
        reason = row.host_refusal if row is not None and row.host_refusal else (
            "it is not a job kind a session host runs")
        raise RequestError(400, f"{kind} cannot run on a session host: {reason}",
                           code="invalid_request", field="kind")
    if kind not in runnable_kinds():
        raise RequestError(409, f"this session host cannot run {kind} now", code="unavailable",
                           field="kind")
    clean = {**params, "device": "local"}
    here = resolved_model(kind, clean)
    if here is not None and here != model:
        raise RequestError(
            409, f"the client resolved model_variant {clean.get('model_variant')!r} to {model}, "
                 f"but this host resolves it to {here}; it will not run a different model",
            code="model_mismatch", field="model",
            suggestions=["Configure the same repo for that slot on both machines."])
    _rewrite_files(clean, uploaded)
    _place_loras(clean, loras)
    if row.category == "training":
        from ..training import hosted

        clean = hosted.admit(clean)
    return clean


def live_for(kind: str, params: Mapping[str, Any]) -> int | None:
    """A live host job a new submission takes over instead of starting another:
    a training run's job keeps running while its client reconnects."""
    row = operations.find(kind)
    if row is None or row.category != "training":
        return None
    from ..training import hosted

    return hosted.live_job(params)


def owned(job_id: int) -> Job:
    """A job this host made for a client; any other job is not found. Asking
    about it renews the client's lease on it."""
    job = db.get_job(job_id)
    if job is None or not (job.request_id or "").startswith(REQUEST_PREFIX):
        raise RequestError(404, "no such host job", code="not_found", field="job_id")
    touch(job_id)
    return job


def touch(job_id: int) -> None:
    with _LOCK:
        _SEEN[job_id] = time.monotonic()


def by_client(client_id: str) -> Job | None:
    """The host job a client submitted under `client_id`, if it reached this host."""
    return db.job_for_request(request_id_for(client_id))


def owned_asset_path(asset_id: int) -> Path:
    asset = db.get_asset(asset_id)
    if asset is None or asset.job_id is None:
        raise RequestError(404, "no such host asset", code="not_found", field="asset_id")
    owned(asset.job_id)
    return Path(asset.path)


def _output_sha(asset_id: int, path: str) -> str:
    with _LOCK:
        known = _OUTPUT_SHA.get(asset_id)
    if known is not None:
        return known
    digest = _file_sha256(Path(path))
    with _LOCK:
        _OUTPUT_SHA[asset_id] = digest
    return digest


def view(job: Job, preview_seq: int) -> dict[str, Any]:
    assert job.id is not None
    outputs = []
    for asset in db.get_assets(db.asset_ids_for_job(job.id)):
        if asset.id is None or not Path(asset.path).is_file():
            continue
        outputs.append({"asset_id": asset.id, "kind": asset.kind, "generator": asset.generator,
                        "meta": redact(asset.meta), "sha256": _output_sha(asset.id, asset.path),
                        "size": Path(asset.path).stat().st_size})
    from .. import queue

    result = {k: v for k, v in job.result.items() if k not in ("asset_ids", "partial")}
    stage = queue.load_stage(job.id)
    training = None
    if job.kind == "adapter_train":
        from ..training import hosted

        training = hosted.state(job)
    return {"load": {"stage": stage[0], "detail": redact_text(stage[1])} if stage else None,
            **({"training": training} if training is not None else {}),
            "job_id": job.id, "status": job.status, "progress": job.progress,
            "message": redact_text(job.message or ""), "error": _first_line(job.error),
            "tip": redact_text(job.tip or ""), "result": redact(result), "outputs": outputs,
            "preview_seq": preview_seq}


def _first_line(error: str) -> str:
    """The failure without the traceback that follows it in the stored error."""
    head = (error or "").split("\nTraceback", 1)[0].strip()
    return redact_text(head.splitlines()[0] if head else "")


def ack(job: Job) -> None:
    """Delete a job's outputs and the uploads no unfinished host job still reads."""
    assert job.id is not None
    if job.status not in _TERMINAL:
        from .. import queue

        queue.cancel(job.id)
    _drop_outputs(job.id)
    drop_uploads(upload_names(job.params), keep=live_uploads())


def _drop_outputs(job_id: int) -> None:
    ids = db.asset_ids_for_job(job_id)
    if ids:
        db.delete_assets(ids)
        db.purge_deleted(ids)
    with _LOCK:
        for asset_id in ids:
            _OUTPUT_SHA.pop(asset_id, None)


def upload_names(params: Mapping[str, Any]) -> set[str]:
    root = files_dir()
    out = set()
    for paths in files.file_values(params).values():
        for path in paths:
            candidate = Path(path)
            if candidate.parent == root:
                out.add(candidate.name.split(".", 1)[0])
    return out


def host_jobs() -> list[Job]:
    with db.session() as s:
        return list(s.exec(select(Job).where(
            Job.request_id.like(f"{REQUEST_PREFIX}%"))))  # type: ignore[union-attr]


def live_uploads() -> set[str]:
    names: set[str] = set()
    for job in host_jobs():
        if job.status not in _TERMINAL:
            names |= upload_names(job.params)
    return names


def drop_uploads(names: Iterable[str], *, keep: set[str]) -> None:
    root = files_dir()
    for name in names:
        if name in keep or not files.SHA256.fullmatch(name):
            continue
        for path in root.glob(f"{name}*"):
            with contextlib.suppress(OSError):
                path.unlink()


def _expire_leases(jobs: list[Job], clock: float) -> None:
    """Cancel an unfinished job no client has asked about for LEASE_SECONDS: its
    client failed it, stopped, or lost the network for good. A job this process
    has not seen yet (it restarted) starts its lease now."""
    from .. import queue

    expired = []
    with _LOCK:
        for job in jobs:
            if job.id is None:
                continue
            if job.status in _TERMINAL:
                _SEEN.pop(job.id, None)
                continue
            if clock - _SEEN.setdefault(job.id, clock) > LEASE_SECONDS:
                _SEEN.pop(job.id, None)
                expired.append(job.id)
    for job_id in expired:
        logger.info("canceling host job %s: no client has asked about it for %ds",
                    job_id, int(LEASE_SECONDS))
        queue.cancel(job_id)


def run_sweeper(stop: threading.Event) -> None:
    """Sweep every SWEEP_EVERY seconds until `stop` is set, so leases expire and
    unacknowledged outputs go even while no client is calling."""
    while not stop.wait(SWEEP_EVERY):
        try:
            sweep()
        except Exception:
            logger.warning("host sweep failed", exc_info=True)


def sweep(now: float | None = None, *, force: bool = False) -> None:
    """Reclaim what clients never acked: outputs of jobs finished more than the TTL
    ago, and uploads that old that no unfinished job reads."""
    clock = time.monotonic()
    if not force and clock - _LAST_SWEEP[0] < SWEEP_EVERY:
        return
    _LAST_SWEEP[0] = clock
    wall = time.time() if now is None else now
    jobs = host_jobs()
    _expire_leases(jobs, clock)
    for job in jobs:
        if job.id is None or job.status not in _TERMINAL or job.finished_at is None:
            continue
        finished = job.finished_at
        if finished.tzinfo is None:
            finished = finished.replace(tzinfo=UTC)
        if wall - finished.timestamp() > TTL_SECONDS:
            _drop_outputs(job.id)
    live = live_uploads()
    stale = set()
    for path in files_dir().iterdir():
        with contextlib.suppress(OSError):
            if wall - path.stat().st_mtime <= TTL_SECONDS:
                continue
            if path.name.startswith("."):
                path.unlink()
            else:
                stale.add(path.name.split(".", 1)[0])
    drop_uploads(stale, keep=live)
    from ..training import hosted

    hosted.sweep(wall, TTL_SECONDS)
