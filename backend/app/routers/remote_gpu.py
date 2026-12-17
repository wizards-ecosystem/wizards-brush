from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from ..problems import RequestError
from .common import error_responses

router = APIRouter(prefix="/remote-gpu", tags=["remote gpu"])
_RECOVERY = (
    "Check your RunPod or Colab account for a running or billable session. "
    "Use Brush v0.5.0 with its original configuration to reconcile the record before upgrading."
)


def legacy_session_problem(path: Path) -> str | None:
    try:
        runtime = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return "Brush could not verify its previous rental state. " + _RECOVERY
    if not isinstance(runtime, dict):
        return "Brush could not verify its previous rental state. " + _RECOVERY
    if "remote_gpu_session" in runtime:
        return "Brush found a saved cloud rental record and did not start. " + _RECOVERY
    return None


@router.get("/session")
async def get_session() -> dict[str, Any]:
    return {"provisioner": "manual", "label": "Self-hosted", "can_provision": False,
            "running": False, "state": "off"}


@router.post("/session", responses=error_responses(410))
@router.delete("/session", responses=error_responses(410))
@router.post("/session/forget", responses=error_responses(410))
async def provisioning_removed() -> None:
    raise RequestError(
        410, "Built-in cloud rental provisioning has been retired.",
        code="provisioning_removed", retryable=False,
        suggestions=["Configure a manually operated session host for remote execution.", _RECOVERY],
    )
