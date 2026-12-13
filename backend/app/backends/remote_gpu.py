"""The remote session (a session host) as a backend.

Health, catalogue and features come from the last observed
`/api/host/health`. Jobs do not pass through here: `remote.client.run` owns
upload, submit, poll and ack as one unit.
"""
from __future__ import annotations

from typing import Any

from .. import remote_gpu_client
from ..config import settings
from ..engine.identify import family_key
from ..modelprobe import short_name
from .base import Backend, BackendKind, Health, ModelInfo


class RemoteGPUBackend(Backend):
    id = "remote_gpu"
    label = "Remote GPU"
    kind = BackendKind.remote

    def health(self) -> Health:
        """Read the last observed health. Never performs I/O.

        `remote_gpu_client.remote_gpu_health()` is async and refreshes the cache; this is
        the synchronous view of it, because the registry is built during a
        request and cannot await. A stale answer is correct behaviour here: the
        alternative is a blocking network call on every page render.
        """
        raw = remote_gpu_client.last_health()
        connected = bool(raw.get("connected"))
        reported = raw.get("device")
        device: dict[str, Any] = reported if isinstance(reported, dict) else {}
        total = _maybe_float(device.get("vram_total_gb"))
        free = _maybe_float(device.get("vram_free_gb"))
        return Health(
            connected=connected,
            reason=str(raw.get("reason") or ""),
            device=str(device.get("name") or ("Remote GPU" if connected else "")),
            build=str(raw.get("build") or ""),
            build_stale=bool(raw.get("build_stale")),
            queue_depth=int(raw.get("queue_depth") or 0),
            disk_free_gb=_maybe_float(raw.get("disk_free_gb")),
            vram_gb=total,
            vram_used_gb=round(total - free, 1) if total is not None and free is not None
            else None,
            features=frozenset(raw.get("features") or ()),
            models_loaded=tuple(str(m) for m in raw.get("resident_models") or ()),
        )

    def catalog(self) -> list[ModelInfo]:
        """Models the live session reports, falling back to what is configured.

        The fallback matters: before the first successful health call we know
        nothing, and showing an empty model list would read as "this backend has
        nothing" rather than "we have not asked yet".
        """
        raw = remote_gpu_client.last_health()
        reported = raw.get("models")
        loaded = {str(m) for m in raw.get("resident_models") or ()}
        if isinstance(reported, dict) and reported:
            return [_model_info(str(repo), loaded, family_key)
                    for repo in dict.fromkeys(reported.values())]
        configured = [
            (settings.a100_image_model, "image"),
            (settings.a100_image_model_hidream, "image"),
            (settings.a100_image_model_alt, "image"),
            (settings.qwen_edit_model, "image-edit"),
            (settings.video_model, "video"),
            (settings.hunyuan_video_model, "video"),
            (settings.ltx_video_model, "video"),
        ]
        return [
            ModelInfo(id=mid, label=short_name(mid), kind=kind,
                      ready=mid in loaded, status="ready" if mid in loaded else "unknown",
                      family=family_key(mid))
            for mid, kind in configured if mid
        ]

    def features(self) -> frozenset[str]:
        return frozenset(remote_gpu_client.last_features())


def _model_info(raw: Any, loaded: set[str], family_of) -> ModelInfo:
    if isinstance(raw, str):
        ready = raw in loaded
        return ModelInfo(id=raw, label=short_name(raw), ready=ready,
                         status="ready" if ready else "unknown",
                         family=family_of(raw))
    mid = str(raw.get("id") or "")
    return ModelInfo(
        id=mid, label=str(raw.get("label") or short_name(mid)),
        kind=str(raw.get("kind") or "image"),
        ready=bool(raw.get("ready", mid in loaded)),
        status=str(raw.get("status") or
                   ("ready" if bool(raw.get("ready", mid in loaded)) else "unknown")),
        size_gb=_maybe_float(raw.get("size_gb")), family=family_of(mid),
    )


def _maybe_float(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None
