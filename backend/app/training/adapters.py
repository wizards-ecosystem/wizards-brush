"""Resolve existing saved profile adapters for generation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import references
from ..modelprobe import compatible
from ..resources import catalogue


def attached(set_id: int, revision: int | None = None) -> list[dict[str, Any]]:
    """Every adapter on the character's profile: resource, family, scale and trigger,
    its LoRA-library `path` (None when the file is no longer installed), a `name`
    to show, and the model `variants` its sidecar pins it to (empty: any)."""
    from ..config import settings
    from ..loras import pinned_variants

    found = references.get(set_id, revision)
    out = []
    for adapter in (found["definition"].get("profile") or {}).get("adapters") or []:
        resource = str(adapter["resource"])
        path = catalogue.library_path(resource)
        out.append({"resource": resource, "family": str(adapter.get("family", "")),
                    "scale": float(adapter.get("scale", 1.0)),
                    "trigger": str(adapter.get("trigger", "")), "path": path,
                    "name": Path(path).stem if path else resource.rsplit(":", 1)[-1][:12],
                    "variants": (pinned_variants(settings.loras_dir / path) if path else [])})
    return out


def fits(adapter: dict[str, Any], variant: str, model_family: str) -> bool:
    """Whether an adapter from `attached` applies to the model `variant` of `model_family`."""
    pins = adapter.get("variants") or []
    return compatible(adapter["family"], model_family) and (not pins or variant in pins)


def usable_variants(adapter: dict[str, Any], lane: str = "local") -> list[str]:
    """The configured model variants on `lane` that would apply the adapter."""
    from ..engine.identify import family_key
    from ..generators import variants

    return [v.name for v in variants.available(lane)
            if fits(adapter, v.name, family_key(variants.repo_of(v)))]


def for_profile(set_id: int, family: str, revision: int | None = None) -> list[dict[str, Any]]:
    """The character's adapters that apply to a model of `family` and are installed
    here, as `loras` job entries plus the resource id and trigger."""
    return [{"path": a["path"], "weight": a["scale"], "resource": a["resource"],
             "trigger": a["trigger"]}
            for a in attached(set_id, revision)
            if a["path"] is not None and compatible(a["family"], family)]
