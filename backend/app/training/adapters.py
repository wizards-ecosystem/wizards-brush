"""A trained adapter as a library resource on its character's profile, and the
adapters a profile offers to a model family.

Attaching copies the chosen checkpoint into the library's `trained/` folder
with a sidecar naming the model variant it was measured on and the measured
scale, registers it as a resource by content hash, and appends an `AdapterRef`
to the character as a new reference-set revision. Nothing is attached unless
the chosen adapter beat the model without one on fresh confirmation probes.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from .. import references
from ..modelprobe import compatible
from ..problems import RequestError
from ..resources import catalogue
from . import families, runs, selection, storage


class NotAttached(RuntimeError):
    pass


def _file_stem(name: str, token: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "character"
    return f"{slug}-{token[:8]}"


def attach(run_id: int) -> dict[str, Any]:
    row = runs.require(run_id)
    if row.resource_id and row.attached_revision:
        return {"resource": row.resource_id, "scale": row.adapter_scale,
                "attached_revision": row.attached_revision}
    family = families.get(row.family)
    evaluation = row.evaluation
    if family is None or row.chosen_step is None or row.adapter_scale is None:
        raise NotAttached("no checkpoint passed the probe checks, so no adapter was attached; "
                          "see the run's evaluation")
    confirmation = evaluation.get("confirmation") or {}
    if not confirmation.get("passes"):
        raise NotAttached(
            "on fresh probe seeds the chosen adapter did not raise held-out face likeness "
            f"enough over the model without it (mean gain {confirmation.get('gain')}, "
            f"needs {selection.MIN_GAIN}; paired t {confirmation.get('t')}, needs "
            f"{selection.MIN_T}), so it was not attached")
    source = storage.checkpoint_file(row.token, row.chosen_step)
    found = references.get(row.set_id)
    stem = _file_stem(found["name"], row.token)
    target_dir = storage.trained_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{stem}.safetensors"
    shutil.copyfile(source, target)
    target.with_suffix(".json").write_text(json.dumps({
        "variants": [family.target_variant],
        "recommended_weight": row.adapter_scale,
        "why": (f"Trained here for a character profile on {family.base_repo}; step "
                f"{row.chosen_step} and scale {row.adapter_scale:g} chosen by held-out face "
                "likeness (automated estimate)."),
    }, indent=2))
    digest = catalogue.sha256_file(target)
    if digest is None:
        raise NotAttached("the adapter file could not be read back after copying")
    resource = catalogue.register_file(target, digest,
                                       location=catalogue.location_for("loras", target),
                                       stat=target.stat(), original_name=target.name,
                                       label=found["name"])
    rid = str(resource.id)
    revision = _append(row.set_id, {"resource": rid, "family": family.id,
                                    "scale": row.adapter_scale,
                                    "trigger": row.manifest.get("trigger", "")})
    runs.update(run_id, resource_id=rid, attached_revision=revision)
    return {"resource": rid, "scale": row.adapter_scale, "attached_revision": revision}


def _append(set_id: int, adapter: dict[str, Any], attempts: int = 3) -> int:
    """Add `adapter` to the character's profile as a new revision of its head."""
    for _ in range(attempts):
        head = references.get(set_id)
        definition = head["definition"]
        profile = dict(definition.get("profile") or {})
        existing = [a for a in profile.get("adapters", []) if a.get("resource") != adapter["resource"]]
        if len(existing) >= references.MAX_PROFILE_ADAPTERS:
            raise NotAttached(f"the profile already has {references.MAX_PROFILE_ADAPTERS} "
                              "adapters; remove one and resume the run")
        profile["adapters"] = [*existing, adapter]
        try:
            updated = references.update(set_id, {**definition, "profile": profile},
                                        base_revision=int(head["revision"]))
        except RequestError as error:
            if error.code == "revision_conflict":
                continue
            raise
        return int(updated["revision"])
    raise NotAttached(f"reference set {set_id} kept changing while the adapter was attached")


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
