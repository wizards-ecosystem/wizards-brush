"""Running a training run on the connected session host.

The run row here stays the run the user sees. The `adapter_train` job of a run
sent with `device: "remote"` checks the planned images, uploads them by
content, and submits the frozen plan to the host (`hosted` there), which runs
the ordinary phases on its GPU. While it works, every poll mirrors the host
run's phase, checkpoints, evaluation, captions and measured metrics into the
run row, and the job's progress is the host's. When the host is done, the
chosen checkpoint is downloaded to where a local run keeps it, the host is
told to release the run, and the run is attached here exactly as a local one.

Nothing scored travels: the host makes its own face embeddings from the images.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from .. import log
from . import job, runs, storage

logger = log.get("training")

KIND = "adapter_train"
MAX_ADAPTER_BYTES = 2 * 1024 ** 3
_SENT_ITEM = ("asset_id", "content_hash", "role", "framing", "crop", "bucket", "upscale",
              "caption", "removed")
_MIRRORED_METRICS = ("cache", "train", "loss_curve", "scan_parity")
_MIRRORED_PHASES = ("preparing", "caching", "training", "evaluating")


def payload(row: Any, paths: Mapping[int, Path]) -> dict[str, Any]:
    """The params a host training job is sent: the plan's decisions, and one file
    per item in the same order."""
    manifest = row.manifest
    items = [{k: item[k] for k in _SENT_ITEM if item.get(k) not in (None, "", [])}
             for item in manifest.get("items", []) if item.get("role") in ("train", "holdout")]
    ids = [int(item["asset_id"]) for item in items]
    return {
        "training": {"key": row.token, "family": row.family, "base_model": row.base_model,
                     "base_revision": row.base_revision, "target_model": row.target_model,
                     "target_revision": row.target_revision, "settings": row.settings,
                     "trigger": manifest.get("trigger", ""),
                     "class_word": manifest.get("class_word", ""), "items": items},
        "reference_paths": [str(paths[i]) for i in ids],
    }


class Mirror:
    """Keeps the run row in step with the host run behind one job."""

    def __init__(self, run_id: int, token: str) -> None:
        self.run_id = run_id
        self.token = token
        self.first = True
        self.last: str = ""

    def observe(self, state: Mapping[str, Any]) -> None:
        import json

        training = state.get("training")
        if not isinstance(training, Mapping) or training.get("released"):
            return
        if self.first:
            self.first = False
            lost = ("the session host had no state for this run (a new host, or its state "
                    "expired), so training started again from step 0; the plan and captions "
                    "were kept") if training.get("state") == "new" else ""
            job.move_state(self.run_id, "remote", lost=lost)
        seen = json.dumps(training, sort_keys=True, default=str)
        if seen == self.last:
            return
        self.last = seen
        row = runs.require(self.run_id)
        manifest = row.manifest
        captions = training.get("captions") or {}
        for item in manifest.get("items", []):
            told = captions.get(str(item.get("asset_id")))
            if isinstance(told, Mapping) and item.get("role") == "train":
                item["caption"] = str(told.get("caption") or "")
                item["removed"] = list(told.get("removed") or [])
        manifest["class_word"] = (manifest.get("class_word")
                                  or str(training.get("class_word") or ""))
        metrics = {**row.metrics, **{k: v for k, v in (training.get("metrics") or {}).items()
                                     if k in _MIRRORED_METRICS}}
        runs.update(self.run_id, manifest_json=manifest, metrics_json=metrics,
                    checkpoints_json=list(training.get("checkpoints") or []),
                    evaluation_json=dict(training.get("evaluation") or {}),
                    chosen_step=training.get("chosen_step"),
                    adapter_scale=training.get("adapter_scale"))
        phase = str(training.get("phase") or "")
        phase = "evaluating" if phase == "done" else phase
        if (phase in _MIRRORED_PHASES and row.status in runs.PHASES
                and runs.PHASES.index(phase) > runs.PHASES.index(row.status)):
            runs.advance(self.run_id, phase)

    def finish(self, http: httpx.Client, state: Mapping[str, Any]) -> dict[str, Any]:
        from ..remote import client

        training = state.get("training")
        if not isinstance(training, Mapping) or training.get("phase") != "done":
            raise RuntimeError("the session host finished the job without finishing the run")
        step = training.get("chosen_step")
        if step is not None:
            adapter = training.get("adapter")
            if not isinstance(adapter, Mapping):
                raise RuntimeError("the session host chose a checkpoint but has no file for it")
            client.fetch_to(http, f"/api/host/training/{self.token}/adapter",
                            storage.checkpoint_file(self.token, int(step)),
                            limit=MAX_ADAPTER_BYTES, sha256=str(adapter.get("sha256")))
        client.post(f"/api/host/training/{self.token}/release", http=http)
        return {"run_id": self.run_id}


def run_on_host(job_id: int, params: dict[str, Any], progress_cb: Any) -> dict[str, Any]:
    """The `adapter_train` job of a run sent to the session host."""
    from ..queue import CancelledJob
    from ..remote import client

    run_id = int(params["run_id"])
    row = runs.require(run_id)
    if row.status == "done":
        return {"run_id": run_id, "resource": row.resource_id}
    if row.metrics.get("state_on") == "remote" and job.evaluated(row):
        release_on_host(row.token)
        return job.attach_only(job_id, run_id, progress_cb)
    if row.metrics.get("files_removed"):
        raise RuntimeError(f"this run's files were removed ({row.metrics['files_removed']}); "
                           "plan a new run")
    started = time.monotonic()
    runs.update(run_id, job_id=job_id, error="")
    runs.advance(run_id, "preparing")
    try:
        progress_cb(0.0, "checking references")
        paths = job.check_assets(row.manifest)
        mirror = Mirror(run_id, row.token)
        exchange = client.Exchange(sent=payload(row, paths),
                                   inputs={str(p): p for p in paths.values()},
                                   model=row.target_model, observe=mirror.observe,
                                   finish=mirror.finish)
        client.run(job_id, KIND, params, progress_cb, exchange)
        return job.attach_and_finish(run_id, started, progress_cb)
    except CancelledJob:
        job.stop(run_id, "canceled", "", started)
        raise
    except BaseException as error:
        job.stop(run_id, "failed", str(error), started)
        raise


def release_on_host(token: str) -> None:
    """Ask the connected host to delete what it holds of a run, without waiting:
    best effort, its TTL reclaims the rest."""
    from ..remote import client

    threading.Thread(target=client.post, args=(f"/api/host/training/{token}/release",),
                     daemon=True, name="training-release").start()
