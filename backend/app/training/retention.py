"""How long a run's files live.

Crops, caches, optimizer state, probe renders and checkpoints are personal
data kept only while a run can still be resumed. A finished run keeps only its
attached adapter in the LoRA library. Deleting a run removes its files and its
adapter, refusing while the adapter is attached to a character unless asked to
detach it. Purging a reference photo removes the working files of every run
planned from it; an adapter stays only while a character still uses it.
"""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterable
from typing import Any

from .. import db, log, references
from ..models import TrainingRun
from ..problems import RequestError
from ..resources import catalogue, store
from . import runs, storage

logger = log.get("training")


def _release_on_host(token: str) -> None:
    from ..remote import client

    threading.Thread(target=client.post, args=(f"/api/host/training/{token}/release",),
                     daemon=True, name="training-release").start()


def _attached(row: TrainingRun) -> dict[str, Any] | None:
    """The character whose current profile uses this run's adapter, if any."""
    if not row.resource_id:
        return None
    with contextlib.suppress(RequestError):
        head = references.get(row.set_id)
        adapters = (head["definition"].get("profile") or {}).get("adapters") or []
        if any(a.get("resource") == row.resource_id for a in adapters):
            return head
    return None


def _remove_adapter(row: TrainingRun) -> None:
    if not row.resource_id:
        return
    path = catalogue.local_file(row.resource_id)
    if path is None or path.parent.resolve() != storage.trained_dir().resolve():
        return
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)
    store.mark_installs([i.id for i in store.installs(row.resource_id, target="local")
                         if i.id is not None], state="missing")


def _detach(row: TrainingRun, head: dict[str, Any]) -> None:
    for _ in range(3):
        definition = head["definition"]
        profile = dict(definition.get("profile") or {})
        profile["adapters"] = [a for a in profile.get("adapters") or []
                               if a.get("resource") != row.resource_id]
        try:
            references.update(row.set_id, {**definition, "profile": profile},
                              base_revision=int(head["revision"]))
            return
        except RequestError as error:
            if error.code != "revision_conflict":
                raise
        head = references.get(row.set_id)
    raise RequestError(409, f"reference set {row.set_id} kept changing; try again",
                       code="revision_conflict", field="run_id", retryable=True)


def delete(run_id: int, *, detach: bool = False) -> dict[str, Any]:
    """Remove a run, its files and its adapter."""
    row = runs.require(run_id)
    if runs.effective_status(row) in runs.ACTIVE:
        raise RequestError(409, f"training run {run_id} is queued or running; cancel its job "
                                "first", code="busy", field="run_id",
                           state={"job_id": row.job_id})
    head = _attached(row)
    if head is not None:
        if not detach:
            raise RequestError(
                409, f"the adapter of training run {run_id} is attached to the character "
                     f"{head['name']!r}", code="attached", field="detach",
                state={"reference_set": head["id"]},
                suggestions=["Send detach=true to remove it from the character as a new "
                             "revision and delete it."])
        _detach(row, head)
    _remove_adapter(row)
    storage.remove_run_files(row.token)
    with db.session() as s:
        found = s.get(TrainingRun, run_id)
        if found is not None:
            s.delete(found)
            s.commit()
    if row.metrics.get("state_on") == "remote":
        _release_on_host(row.token)
    return {"deleted": run_id, "detached": head is not None}


def on_assets_purged(asset_ids: Iterable[int]) -> list[int]:
    """Forget the working files of every run planned from a purged photo. Returns
    the run ids touched."""
    gone = {int(i) for i in asset_ids}
    touched: list[int] = []
    if not gone:
        return touched
    for row in runs.listing():
        used = {int(i["asset_id"]) for i in row.manifest.get("items", [])}
        if not used & gone or row.metrics.get("files_removed"):
            continue
        storage.remove_run_files(row.token)
        if row.metrics.get("state_on") == "remote":
            _release_on_host(row.token)
        if _attached(row) is None:
            _remove_adapter(row)
        runs.merge_metrics(int(row.id or 0), files_removed="a reference photo was purged")
        touched.append(int(row.id or 0))
    if touched:
        logger.info("removed training files of runs %s after a purge", touched)
    return touched
