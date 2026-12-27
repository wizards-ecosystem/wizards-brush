"""Read and purge archived session-host training data."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import db
from ..models import Job, JobStatus, TrainingRun
from ..problems import RequestError
from ..redaction import redact_text
from . import runs, storage

KEY = re.compile(r"[0-9a-f]{16,32}")
KIND = "adapter_train"
_LIVE = frozenset({JobStatus.queued.value, JobStatus.running.value})
_SHA: dict[tuple[str, int, int], str] = {}
_LOCK = threading.Lock()
_SHARED_METRICS = ("cache", "train", "loss_curve", "scan_parity")


def _key_of(params: Mapping[str, Any]) -> str | None:
    plan = params.get("training")
    key = plan.get("key") if isinstance(plan, Mapping) else None
    return key if isinstance(key, str) and KEY.fullmatch(key) else None


def row_for(key: str) -> TrainingRun | None:
    return runs.by_request(runs.HOSTED_PREFIX + key)


def _jobs_for(key: str) -> list[Job]:
    from ..remote import host

    return [j for j in host.host_jobs() if j.kind == KIND and _key_of(j.params) == key]


def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        known = _SHA.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    with _LOCK:
        _SHA[key] = digest.hexdigest()
    return digest.hexdigest()


def adapter_file(key: str) -> Path | None:
    """The chosen checkpoint of a finished host run, if there is one."""
    row = row_for(key) if KEY.fullmatch(key) else None
    if row is None or row.status != "done" or row.chosen_step is None:
        return None
    path = storage.checkpoint_file(row.token, row.chosen_step)
    return path if path.is_file() else None


def state(job: Job) -> dict[str, Any] | None:
    """The host run behind a training job, as the client mirrors it."""
    key = _key_of(job.params)
    if key is None:
        return None
    row = row_for(key)
    out: dict[str, Any] = {"key": key, "state": job.params.get("training_state")}
    if row is None:
        return {**out, "released": True}
    manifest = row.manifest
    out.update({
        "phase": row.status, "checkpoints": row.checkpoints, "evaluation": row.evaluation,
        "chosen_step": row.chosen_step, "adapter_scale": row.adapter_scale,
        "metrics": {k: v for k, v in row.metrics.items() if k in _SHARED_METRICS},
        "class_word": manifest.get("class_word", ""),
        "captions": {str(i["asset_id"]): {"caption": i["caption"],
                                          "removed": i.get("removed", [])}
                     for i in manifest.get("items", []) if i.get("caption")},
        "error": redact_text(row.error) if row.error else "",
    })
    if (path := adapter_file(key)) is not None:
        out["adapter"] = {"sha256": _sha256(path), "size": path.stat().st_size}
    return out


# ---- cleanup ----------------------------------------------------------------------------
def release(key: str) -> dict[str, Any]:
    if not KEY.fullmatch(key):
        raise RequestError(400, "not a run key", code="invalid_request", field="key")
    row = row_for(key)
    if row is None:
        return {"released": True, "found": False}
    live = [j.id for j in _jobs_for(key) if j.id is not None and j.status in _LIVE]
    if live:
        raise RequestError(409, "Use Brush v0.5.0 to settle this legacy training job first.",
                           code="legacy_training_active", state={"job_ids": live})
    _delete(row)
    return {"released": True, "found": True}


def _delete(row: TrainingRun) -> None:
    from ..remote import host

    key = str(row.request_id or "").removeprefix(runs.HOSTED_PREFIX)
    jobs = _jobs_for(key)
    names: set[str] = set()
    for job in jobs:
        names |= host.upload_names(job.params)
    storage.remove_run_files(row.token)
    with db.session() as s:
        for job in jobs:
            found = s.get(Job, job.id)
            if found is not None:
                found.params_json = json.dumps({"training": {"key": key}, "released": True})
                s.add(found)
        stored = s.get(TrainingRun, row.id)
        if stored is not None:
            s.delete(stored)
        s.commit()
    host.drop_uploads(names, keep=host.live_uploads())
