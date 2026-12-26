"""MCP tools over sessions, the gallery, evaluations, characters, presets and
Variant Sets, through the SDK's in-process client.

The tools call the services the HTTP routes call, so the checks here are that
they agree with HTTP, refuse with problem objects, and never overstate an
outcome. Faces are injected and no job runs.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import uuid
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client
from mcp.types import ImageContent
from PIL import Image

from backend.app import db, evaluations, identity_eval, profiles, queue, references
from backend.app.agent import core, mcp_server
from backend.app.config import ROOT, settings
from backend.app.resources.catalogue import model_resource_id
from backend.app.routers import common
from backend.app.validators import Result, technical
from tests.archived_variants import seed_variant_set

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "studio" / "presets.json").read_text())


def _call(name: str, args: dict[str, Any]):
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool(name, args)

    return anyio.run(run)


def _ok(name: str, args: dict[str, Any]) -> dict[str, Any]:
    result = _call(name, args)
    assert result.is_error is False, result.content
    return result.structured_content


def _problem(result) -> dict:
    assert result.is_error is True, result.content
    body = result.structured_content
    assert isinstance(body["detail"], str) and isinstance(body["code"], str)
    return body


def _definition(case: str = "no_lora") -> dict:
    doc = copy.deepcopy(FIXTURES[case])
    doc.pop("id", None)
    doc.pop("revision", None)
    doc["name"] = f"{doc['name']} {uuid.uuid4().hex[:6]}"
    doc["model"] = {"resource": model_resource_id(settings.local_image_model)}
    return doc


@pytest.fixture()
def enqueued(monkeypatch):
    calls: list[int] = []

    async def record(kind, job_id, handler):
        calls.append(job_id)

    monkeypatch.setattr(common, "enqueue", record)
    return calls


@pytest.fixture()
def local_ready(monkeypatch):
    from backend.app.backends import local

    monkeypatch.setattr(local, "unavailable_reason", lambda: "")


def _png(size=(32, 24), mode="L", color: Any = 255) -> str:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _image(colour=(120, 130, 140), size=(64, 48), job_id: int | None = None) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"mcp-{uuid.uuid4().hex}.png"
    Image.new("RGB", size, colour).save(path)
    return int(db.add_asset("image", path, width=size[0], height=size[1], job_id=job_id,
                            generator="import").id or 0)


def _set(kind: str, role: str, ids: list[int], prompt: str) -> dict:
    return references.create(f"{kind} {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": role, "entries": [{"asset_id": i} for i in ids]}],
        "profile": {"prompt": prompt}}, kind=kind)


# ---- the owner's scenario ------------------------------------------------------------------
def test_a_character_and_outfit_then_six_more_in_two_calls(client, no_queue):
    faces = [_image((30 + n, 7, 9)) for n in range(3)]
    coat = [_image((200, 40, 40)), _image((40, 200, 40))]
    character = _set("character", "identity", faces, "tall, short dark hair, round glasses")
    outfit = _set("outfit", "outfit", coat, "a long green wool coat")
    found = _ok("capabilities", {})
    assert character["id"] in [c["id"] for c in found["characters"]]
    assert outfit["id"] in [o["id"] for o in found["outfits"]]

    prompt = "A woman reading in a sunlit cafe, film photograph"
    first = _ok("turn", {"wait": False, "full": True, "body": {"text": prompt, "intent": {
        "operation": "generate", "references": {
            "identity": {"reference_set": character["id"]},
            "outfit": {"reference_set": outfit["id"]}}}}})
    pinned = {"identity": {"reference_set": character["id"], "revision": 1},
              "outfit": {"reference_set": outfit["id"], "revision": 1}}
    assert first["compiled"]["jobs"] == [{
        "kind": "image_edit_local", "inputs": {"references": pinned}, "params": {"prompt": prompt}}]
    assert first["settled"] is False and [j["kind"] for j in first["jobs"]] == ["image_edit_local"]
    session = _ok("session", {"action": "get", "session_id": first["session_id"]})
    assert session["title"] == prompt and session["client"] == "mcp"

    photo = _image((5, 5, 5), job_id=first["jobs"][0]["id"])
    second = _ok("turn", {"session_id": first["session_id"], "wait": False, "full": True,
                          "body": {
        "parent_id": first["id"], "text": "Six more, same character and outfit",
        "intent": {"operation": "variations", "target": photo, "count": 6,
                   "keep": ["identity", "outfit"]}}})
    assert second["compiled"]["jobs"] == [{
        "kind": "image_edit_local", "inputs": {"references": pinned},
        "params": {"prompt": prompt, "batch": 6}}]
    [six] = second["jobs"]
    stored = db.get_job(six["id"])
    assert stored.params["batch"] == 6 and stored.client == "mcp"
    read = _ok("session", {"action": "read_turn", "session_id": first["session_id"],
                           "turn_id": second["id"]})
    assert read["compiled"] == {k: v for k, v in second["compiled"].items()
                                if k not in {"jobs", "execution"}}
    assert read["jobs"][0]["id"] == six["id"]
    implied = _ok("turn", {"wait": False, "body": {"parent_id": first["id"], "text": "x",
                                                   "intent": {"operation": "generate"}}})
    assert implied["session_id"] == first["session_id"]


def test_a_turn_dry_run_stores_and_queues_nothing(client, no_queue):
    sid = _ok("session", {"action": "start", "body": {"title": "Dry"}})["id"]
    jobs = len(db.list_jobs(limit=100_000))
    preview = _ok("turn", {"session_id": sid, "body": {
        "dry_run": True, "text": "a lighthouse", "intent": {"operation": "generate",
                                                             "count": 2}}})
    assert preview["dry_run"] is True and preview["session_id"] == sid
    assert preview["compiled"]["jobs"][0]["params"]["batch"] == 2
    assert len(db.list_jobs(limit=100_000)) == jobs
    assert _ok("session", {"action": "get", "session_id": sid})["head_turn_id"] is None
    listed = _ok("session", {"action": "list"})["sessions"]
    assert sid in [row["id"] for row in listed]


def test_hosted_base_edit_previews_the_target_framing_and_leaves_scene_size_unused(
        client, enqueued):
    from backend.app.generators.base import dims_for_ratio

    target = _image(size=(704, 1056))
    settings = {"backend": "remote", "model_variant": "klein", "seed": 17,
                "aspect": "Custom", "width": 1024, "height": 1024}
    body = {"text": "change the jacket", "intent": {"operation": "edit", "target": target},
            "state": {"settings": settings}}
    preview = _ok("turn", {"body": {**body, "dry_run": True}, "full": True})["compiled"]
    [execution] = preview["execution"]
    params = execution["params"]
    assert params["aspect"] == "Match input"
    assert (params["width"], params["height"]) == dims_for_ratio(704, 1056, family="flux2")
    assert {u["field"] for u in preview["unused"]} == {
        "state.settings.aspect", "state.settings.width", "state.settings.height"}
    assert enqueued == []
    made = _ok("turn", {"body": body, "wait": False, "full": True})
    assert made["compiled"]["execution"] == [execution]
    assert enqueued == [made["jobs"][0]["id"]]


def test_hosted_image_limits_follow_the_session_for_turns_and_jobs(client, enqueued, monkeypatch):
    from backend.app.remote import client as remote

    monkeypatch.setattr(settings, "hardware_profile", "cpu")
    device: dict[str, Any] = {"vram_total_gb": 22.0}
    cached: dict[str, Any] = {}

    async def refresh():
        cached.update(role="session_host", kinds=["image_edit_local"], device=dict(device))
        return cached

    monkeypatch.setattr(remote, "last_host", lambda: cached or None)
    monkeypatch.setattr(remote, "status", refresh)
    faces = [_image(size=(640, 640)), _image(size=(640, 1280))]
    character = _set("character", "identity", faces, "silver hair")
    target = _image(size=(896, 1344))
    request = {"kind": "image_edit_local", "dry_run": True,
               "params": {"device": "remote", "prompt": "on a bench", "model_variant": "klein",
                          "aspect": "Custom", "width": 1024, "height": 1536, "batch": 2},
               "inputs": {"references": {"identity": {"reference_set": character["id"]},
                                         "pose": [target]}}}
    params = _ok("run", {"request": request, "full": True})["params"]
    assert (params["width"], params["height"], params["batch"]) == (1024, 1536, 2)

    body = {"text": "change the coat", "dry_run": True,
            "intent": {"operation": "edit", "target": target},
            "state": {"settings": {"backend": "remote", "model_variant": "klein",
                                    "quality": "High"}}}
    [child] = _ok("turn", {"body": body, "full": True})["compiled"]["execution"]
    assert (child["params"]["width"], child["params"]["height"]) == (928, 1392)

    monkeypatch.setattr(settings, "hardware_profile", "24gb")
    device["profile"] = "8gb"
    error = _problem(_call("run", {"request": request}))
    assert error["code"] == "out_of_range"
    assert enqueued == []


def test_remote_character_turn_runs_the_requested_edit_variant_on_the_host(client, enqueued):
    faces = [_image((30 + n, 7, 9)) for n in range(4)]
    character = _set("character", "identity", faces, "dark curly hair")
    body = {"text": "in a green coat", "dry_run": True,
            "intent": {"operation": "generate", "count": 2, "references": {
                "identity": {"reference_set": character["id"], "asset_ids": faces[::-1]}}},
            "state": {"settings": {"backend": "remote", "model_variant": "klein",
                                    "character_adapters": False, "seed": 17}}}
    preview = _ok("turn", {"body": body, "full": True})["compiled"]
    [execution] = preview["execution"]
    assert execution["model"] == settings.local_image_model_klein
    assert execution["device"] == "remote" and execution["kind"] == "image_edit_local"
    assert execution["params"]["batch"] == 2
    assert execution["params"]["steps"] == 4 and execution["params"]["guidance"] == 1
    assert [e["asset_id"] for e in preview["reference_plan"]] == faces[::-1]
    assert preview["unused"] == []
    assert any(d["code"] == "device_remote" and "klein" in d["message"]
               for d in preview["decisions"])
    assert enqueued == []
    made = _ok("turn", {"body": {**body, "dry_run": False}, "wait": False, "full": True})
    assert made["compiled"]["execution"] == [execution]
    child = {"parent_id": made["id"], "text": "at the station", "dry_run": True,
             "intent": {"operation": "generate"}}
    inherited = _ok("turn", {"body": child, "full": True})["compiled"]
    assert inherited["execution"][0]["model"] == settings.local_image_model_klein
    cleared = _ok("turn", {"body": {**child, "state": {"settings": {"model_variant": None}}},
                           "full": True})["compiled"]
    assert cleared["execution"][0]["model"] == settings.qwen_edit_model
    assert enqueued == [made["jobs"][0]["id"]]


@pytest.mark.parametrize("variant, only_qwen", [("klein", True), ("unconfigured", False)])
def test_remote_edit_lists_unavailable_variant_as_unused(client, no_queue, monkeypatch,
                                                         variant, only_qwen):
    if only_qwen:
        from backend.app.remote import client as remote

        async def status():
            return {"role": "session_host", "kinds": ["image_edit"]}

        monkeypatch.setattr(remote, "status", status)
    body = {"text": "change the jacket", "dry_run": True,
            "intent": {"operation": "edit", "target": _image()},
            "state": {"settings": {"backend": "remote", "model_variant": variant}}}
    compiled = _ok("turn", {"body": body, "full": True})["compiled"]
    [execution] = compiled["execution"]
    assert execution["device"] == "remote" and execution["model"] == settings.qwen_edit_model
    assert [u["field"] for u in compiled["unused"]] == ["state.settings.model_variant"]


def test_character_turn_previews_effective_execution_and_preserves_it_on_replay(
        client, enqueued, monkeypatch):
    from backend.app.redaction import redact

    faces = [_image((30 + n, 7, 9)) for n in range(4)]
    character = _set("character", "identity", faces, "dark curly hair")
    sid = _ok("session", {"action": "start", "body": {"title": "Preview"}})["id"]
    body = {"text": "walking through a bookshop", "compile": True, "dry_run": True,
            "intent": {"operation": "generate", "references": {
                "identity": {"reference_set": character["id"], "revision": 1}}},
            "state": {"settings": {"backend": "local", "seed": 123,
                                    "width": 768, "height": 1152, "finish": "none"}}}
    before = len(db.list_jobs(limit=100_000))
    preview = _ok("turn", {"session_id": sid, "body": body, "full": True})
    [execution] = preview["compiled"]["execution"]
    assert execution["kind"] == "image_edit_local" and execution["device"] == "local"
    assert execution["model"] == settings.local_image_model_klein
    params = execution["params"]
    assert (params["width"], params["height"], params["steps"], params["guidance"]) == (
        768, 1152, 4, 1.0)
    assert params["seed"] == 123 and params["model_variant"] == "klein"
    assert params["loras"] == []
    assert not any(params[k] for k in ("post_detail", "post_face", "post_upscale"))
    assert [e["asset_id"] for e in params["reference_plan"]] == faces
    assert params["model_prompt"] == preview["compiled"]["model_prompt"]
    assert params["identity_ref"] == {"reference_set": character["id"], "revision": 1}
    assert str(ROOT) not in json.dumps(execution)
    assert all(not Path(path).is_absolute() for path in params["image_paths"])
    assert "steps" not in preview["compiled"]["jobs"][0]["params"]
    http = client.post(f"/api/sessions/{sid}/turns", json=body)
    assert http.status_code == 200, http.text
    assert http.json()["compiled"] == preview["compiled"]
    assert len(db.list_jobs(limit=100_000)) == before and enqueued == []
    assert _ok("session", {"action": "get", "session_id": sid})["head_turn_id"] is None

    request = {**body, "dry_run": False, "request_id": f"preview-{uuid.uuid4().hex}"}
    made = _ok("turn", {"session_id": sid, "body": request, "wait": False, "full": True})
    [job] = made["jobs"]
    stored = db.get_job(job["id"])
    assert stored is not None
    assert made["compiled"]["execution"] == [execution]
    assert execution["params"] == redact({k: v for k, v in stored.params.items()
                                           if k not in {"request_id", "_v"}})
    monkeypatch.setattr(settings, "local_image_model_klein", "different/model")
    read = _ok("session", {"action": "read_turn", "session_id": sid,
                           "turn_id": made["id"], "full": True})
    again = _ok("turn", {"session_id": sid, "body": request, "wait": False, "full": True})
    assert read["compiled"] == again["compiled"] == made["compiled"]
    assert again["duplicate"] is True and enqueued == [job["id"]]


def test_mcp_turn_rejects_stale_outfit_after_preview_and_allows_review(client, enqueued):
    face, old_coat, new_coat = (_image((n, 40, 60)) for n in (30, 90, 170))
    character = _set("character", "identity", [face], "dark curly hair")
    outfit = _set("outfit", "outfit", [old_coat], "green wool coat")
    sid = _ok("session", {"action": "start", "body": {"title": "Character re-entry"}})["id"]
    parent = _ok("turn", {"session_id": sid, "wait": False, "body": {
        "text": "standing at a cafe",
        "intent": {"operation": "generate", "references": {
            "identity": {"reference_set": character["id"]}}}}})
    body = {"parent_id": parent["id"], "text": "seated reading at the same cafe",
            "intent": {"operation": "generate", "references": {
                "outfit": {"reference_set": outfit["id"]}}},
            "request_id": f"review-{uuid.uuid4().hex}"}
    preview = _ok("turn", {"body": {**body, "dry_run": True}})["compiled"]
    assert [entry["asset_id"] for entry in preview["reference_plan"]] == [face, old_coat]
    assert "green wool coat" in preview["model_prompt"]

    references.update(outfit["id"], {
        "roles": [{"role": "outfit", "entries": [{"asset_id": new_coat}]}],
        "profile": {"prompt": "gray linen jacket"},
    }, base_revision=1)
    guarded = {**body, "expected_plan_hash": preview["execution_plan_hash"]}
    http = client.post(f"/api/sessions/{sid}/turns", json={**guarded, "compile": True})
    assert http.status_code == 409, http.text
    stale = _problem(_call("turn", {"body": guarded, "wait": False}))
    assert stale["code"] == "plan_stale" and stale["retryable"] is False
    assert stale["field"] == "expected_plan_hash"
    assert len(enqueued) == 1
    assert _ok("session", {"action": "get", "session_id": sid})["head_turn_id"] == parent["id"]

    fresh = stale["state"]["compiled"]
    assert fresh["execution_plan_hash"] != preview["execution_plan_hash"]
    assert [entry["asset_id"] for entry in fresh["reference_plan"]] == [face, new_coat]
    assert "gray linen jacket" in fresh["model_prompt"]
    rechecked = {**guarded, "expected_plan_hash": fresh["execution_plan_hash"]}
    made = _ok("turn", {"body": rechecked, "wait": False, "full": True})
    [job] = made["jobs"]
    assert made["compiled"]["execution_plan_hash"] == fresh["execution_plan_hash"]
    stored = db.get_job(job["id"])
    assert stored is not None and stored.params["reference_plan"] == fresh["reference_plan"]
    assert stored.params["model_prompt"] == fresh["model_prompt"]
    again = _ok("turn", {"body": guarded, "wait": False, "full": True})
    assert again["duplicate"] and again["id"] == made["id"] and len(enqueued) == 2


def test_dry_turn_estimates_each_prepared_fanout_child(client, no_queue, monkeypatch):
    estimated = []

    def estimate(kind, params):
        estimated.append((kind, params))
        return {"estimate": {"seconds": 7, "confidence": "estimated"}}

    monkeypatch.setattr(core, "estimate", estimate)
    preview = _ok("turn", {"body": {"dry_run": True, "text": "a {red|blue} cup",
        "intent": {"operation": "generate"}, "state": {"settings": {
            "backend": "remote", "combinatorial": True, "seed": 42}}}})
    execution = preview["compiled"]["execution"]
    assert len(preview["compiled"]["jobs"]) == 1
    assert len(execution) == preview["compiled"]["job_count"] == 2
    assert preview["estimate"]["seconds"] == 14
    assert estimated == [(job["kind"], job["params"]) for job in execution]
    assert {params["prompt"] for _kind, params in estimated} == {"a red cup", "a blue cup"}
    assert all(params["width"] > 0 and params["steps"] > 0 for _kind, params in estimated)


def test_dry_turn_execution_shows_unwritten_mask_as_shape(client, no_queue):
    target = _image(size=(64, 64))
    shape = {"box": [0.1, 0.2, 0.8, 0.9]}
    preview = _ok("turn", {"body": {"dry_run": True, "text": "a red scarf",
        "intent": {"operation": "inpaint", "target": target, "mask": shape}}})
    [execution] = preview["compiled"]["execution"]
    assert "mask_path" not in execution["params"]
    assert execution["mask_shape"] == {**shape, "feather": 0.01, "invert": False}
    assert preview["compiled"]["jobs"][0]["inputs"]["mask"] == execution["mask_shape"]


def test_a_first_turn_that_is_refused_or_previewed_leaves_no_session(client, no_queue):
    def sessions_now() -> list[int]:
        return [row["id"] for row in _ok("session", {"action": "list"})["sessions"]]

    before = sessions_now()
    preview = _ok("turn", {"body": {"dry_run": True, "text": "a lighthouse",
                                    "intent": {"operation": "generate"}}})
    assert preview["dry_run"] is True and preview["session_id"] is None
    refused = _problem(_call("turn", {"body": {"text": "edit nothing",
                                               "intent": {"operation": "edit"}}}))
    assert refused["code"]
    assert sessions_now() == before


# ---- assets --------------------------------------------------------------------------------
def test_import_then_annotate_and_trash(client):
    imported = _ok("import_asset", {"data_url": _png(mode="RGB", color=(9, 9, 9)),
                                    "tags": ["mcp"], "collection": "MCP inbox"})
    asset_id = imported["id"]
    assert imported["file_url"] == f"/api/assets/{asset_id}/file"
    assert str(ROOT) not in json.dumps(imported)
    noted = _ok("annotate_assets", {"asset_ids": [asset_id], "rating": 4, "favorite": True,
                                    "add_tags": ["hero"], "collection_add": ["Keepers"]})
    [view] = noted["assets"]
    assert view["rating"] == 4 and view["favorite"] is True and view["tags"] == ["mcp", "hero"]
    keepers = next(c for c, _n in db.list_collections() if c.name == "Keepers")
    found = _ok("search_assets", {"collection": keepers.id})["items"]
    assert [a["id"] for a in found] == [asset_id]
    assert _ok("search_assets", {"collection": "Keepers"})["items"] == found
    listed = _ok("capabilities", {})["collections"]
    assert {"id": keepers.id, "name": "Keepers", "assets": 1} in listed
    unknown = _problem(_call("search_assets", {"collection": "Nope"}))
    assert unknown["code"] == "not_found" and "Keepers" in unknown["valid_options"]
    trashed = _ok("annotate_assets", {"asset_ids": [asset_id], "trash": True})
    assert trashed["assets"][0]["trashed"] is True
    edit = _problem(_call("annotate_assets", {"asset_ids": [asset_id], "rating": 1}))
    assert edit["code"] == "conflict"
    assert asset_id in [a["id"] for a in _ok("search_assets", {"trashed": True})["items"]]
    restored = _ok("annotate_assets", {"asset_ids": [asset_id], "trash": False, "rating": 5})
    assert restored["assets"][0]["rating"] == 5 and "trashed" not in restored["assets"][0]


def test_search_filters_by_findings_and_a_check_that_could_not_run_is_not_a_flag(client):
    from backend.app import evaluations
    from backend.app.validators import Result

    collection = db.create_collection(f"findings {uuid.uuid4().hex[:6]}")
    flagged, clean = _image((1, 2, 3)), _image((4, 5, 6))
    db.add_to_collection(collection.id, [flagged, clean])
    evaluations.record(flagged, None, [Result("exposure", "warn", "clipped")], source="request")
    evaluations.record(clean, None, [Result("exposure", "pass", "ok"),
                                     Result("faces", "warn", "no detector", available=False)],
                       source="request")
    found = _ok("search_assets", {"collection": collection.id, "has_findings": True})["items"]
    assert [a["id"] for a in found] == [flagged]
    every = {a["id"]: a for a in _ok("search_assets", {"collection": collection.id})["items"]}
    assert every[clean]["evaluation"]["worst"] == "pass"
    assert every[clean]["evaluation"]["counts"] == {"pass": 1, "unavailable": 1}
    assert every[flagged]["evaluation"]["worst"] == "warn"
    read = _ok("evaluate", {"asset_id": clean})
    assert read["summary"]["worst"] == "pass"


def test_a_mask_is_stored_only_when_it_fits_its_source(client):
    source = _image(size=(32, 24))
    wrong = _call("import_asset", {"data_url": _png(size=(10, 10)), "role": "mask",
                                   "source_asset_id": source})
    assert _problem(wrong)["code"] == "invalid_mask"
    stored = _ok("import_asset", {"data_url": _png(), "role": "mask", "source_asset_id": source})
    assert (stored["width"], stored["height"]) == (32, 24)
    assert _ok("fetch_asset", {"asset_id": stored["id"]})["asset"]["generator"] == "mask"


def test_a_mask_over_the_size_cap_is_refused(client, monkeypatch):
    monkeypatch.setattr(core, "MASK_MAX_BYTES", 10)
    result = _call("import_asset", {"data_url": _png(), "role": "mask"})
    assert _problem(result)["code"] == "invalid_mask"


def test_fetch_asset_returns_full_resolution_bytes_within_a_cap(client, monkeypatch):
    source = _image(size=(40, 30))
    result = _call("fetch_asset", {"asset_id": source})
    assert result.is_error is False
    image = next(c for c in result.content if isinstance(c, ImageContent))
    data = base64.b64decode(image.data)
    with Image.open(io.BytesIO(data)) as opened:
        assert opened.size == (40, 30)
    assert result.structured_content["bytes"] == len(data)
    assert result.structured_content["asset"]["mime_type"] == "image/png"
    assert "evaluation" not in result.structured_content["asset"]
    assert json.loads(result.content[0].text) == result.structured_content
    monkeypatch.setattr(core, "FETCH_MAX_BYTES", 8)
    capped = _problem(_call("fetch_asset", {"asset_id": source}))
    assert capped["code"] == "too_large" and "export" in capped["suggestions"][0]


# ---- evaluations ---------------------------------------------------------------------------
def _soft_face_asset() -> int:
    asset_id = _image(size=(512, 512))
    evaluations.record(asset_id, None, [
        Result("sharpness", "warn", "soft face", {
            "faces": [{"box": [100, 100, 200, 200], "variance": 1.2}],
            "soft_faces": [{"box": [100, 100, 200, 200], "variance": 1.2}]},
            score=300.0, threshold=5.0, region=(100, 100, 200, 200),
            method=technical.SHARPNESS_METHOD),
        Result("identity", "warn", "below", {}, score=0.1, threshold=0.363,
               method="opencv.sface"),
    ], source="request")
    return asset_id


def test_an_evaluation_reads_and_a_correction_is_proposed_and_run(client, no_queue):
    asset_id = _soft_face_asset()
    read = _ok("evaluate", {"asset_id": asset_id})
    assert read["evaluated"] is True
    checks = {c["check"]: c["status"] for c in read["checks"]}
    assert checks["sharpness"] == "warn" and "hands" in read["not_assessed"]
    http = client.get(f"/api/assets/{asset_id}/evaluations").json()
    assert _ok("evaluate", {"asset_id": asset_id, "full": True}) == http
    proposed = _ok("evaluate", {"asset_id": asset_id, "action": "corrections"})
    [proposal] = proposed["proposals"]
    assert proposal["finding"] == "sharpness:soft_face@100,100,200,200"
    assert proposal["tool"] == "detail"
    assert "identity" in [p["finding"].split(":")[0] for p in proposed["not_proposed"]]
    ran = _ok("evaluate", {"asset_id": asset_id, "action": "correct",
                           "finding": proposal["finding"]})
    job = db.get_job(ran["job_id"])
    assert job.kind == "detail" and job.client == "mcp" and ran["attempts_left"] == 1
    estimate = _call("evaluate", {"asset_id": asset_id, "action": "correct",
                                  "finding": "identity:warn@image"})
    assert _problem(estimate)["code"] == "not_correctable"
    unknown = _call("evaluate", {"asset_id": asset_id, "action": "run", "checks": ["vibes"]})
    assert "vibes" in _problem(unknown)["detail"]


# ---- characters ----------------------------------------------------------------------------
class _Faces:
    """Each test image's colour names the scan it gets."""

    def __init__(self) -> None:
        self.by_colour: dict[tuple[int, int, int], identity_eval.FaceScan] = {}

    def image(self, vector: list[float] | None) -> int:
        colour = (len(self.by_colour) + 101, 7, 9)
        self.by_colour[colour] = identity_eval.FaceScan(
            "", "ok", face_count=1, face_px=120.0, confidence=0.93,
            box=(4.0, 4.0, 120.0, 120.0), embedding=identity_eval.unit(vector)
        ) if vector is not None else identity_eval.FaceScan("", "no_face")
        return _image(colour)

    def __call__(self, image: Image.Image) -> identity_eval.FaceScan:
        found = self.by_colour[image.convert("RGB").getpixel((0, 0))]
        return identity_eval.FaceScan(found.label, found.status, found.face_count,
                                      found.face_px, found.confidence, found.box,
                                      found.embedding)


def _vector(i: int, wobble: int = 0, amount: float = 0.0) -> list[float]:
    v = [0.0] * 8
    v[i] += 1.0
    v[wobble] += amount
    return v


def test_a_character_is_saved_summarised_and_scored(client, monkeypatch):
    faces = _Faces()
    monkeypatch.setattr(profiles, "_scan", faces)
    ids = [faces.image(_vector(0, n, 0.1)) for n in range(1, 5)]
    saved = _ok("references", {"action": "save", "body": {
        "name": f"Courier {uuid.uuid4().hex[:6]}", "kind": "character",
        "definition": {"roles": [{"role": "identity",
                                  "entries": [{"asset_id": i} for i in ids]}],
                       "profile": {"identity_min": 0.8}}}})
    assert saved["kind"] == "character" and saved["client"] == "mcp"
    summary = _ok("references", {"action": "identity", "reference_set": saved["id"]})
    assert summary["usable"] == 4 and summary["outliers"] == []
    same, other = faces.image(_vector(0, 5, 0.1)), faces.image(_vector(6))
    scored = _ok("references", {"action": "score", "reference_set": saved["id"],
                                "body": {"asset_ids": [same, other]}})
    rows = {r["asset_id"]: r for r in scored["scores"]}
    assert rows[same]["passes"] is True and rows[other]["passes"] is False
    assert '"embedding":' not in json.dumps([summary, scored])
    listed = _ok("references", {"kind": "character"})["reference_sets"]
    assert saved["id"] in [r["id"] for r in listed]
    outfit = references.create(f"coat {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": "outfit", "entries": [{"asset_id": _image()}]}]}, kind="outfit")
    refused = _call("references", {"action": "identity", "reference_set": outfit["id"]})
    assert _problem(refused)["code"] == "not_a_character"


def test_a_character_saves_from_the_short_form_and_reports_unusable_faces(client, monkeypatch):
    faces = _Faces()
    monkeypatch.setattr(profiles, "_scan", faces)
    good = faces.image(_vector(0, 1, 0.1))
    blank = faces.image(None)
    fresh = _image((7, 8, 9))
    profiles.scans([good, blank])
    saved = _ok("references", {"action": "save", "body": {
        "name": f"Mara {uuid.uuid4().hex[:6]}", "kind": "character",
        "description": "short silver hair", "images": [good, blank, fresh]}})
    assert saved["definition"]["roles"][0]["role"] == "identity"
    assert saved["definition"]["description"] == "short silver hair"
    status = {r["asset_id"]: r["status"] for r in saved["identity_check"]}
    assert status == {good: "ok", blank: "no_face", fresh: "not_scanned"}
    assert str(blank) in saved["note"]
    outfit = _ok("references", {"action": "save", "body": {
        "name": f"Coat {uuid.uuid4().hex[:6]}", "kind": "outfit", "images": [fresh]}})
    assert outfit["definition"]["roles"][0]["role"] == "outfit" and "identity_check" not in outfit

    for wrong in ({"name": "Mara", "kind": "character", "roles": {"identity": [good]}},
                  {"name": "Mara", "kind": "character",
                   "definition": {"roles": [{"role": "face", "entries": [{"asset_id": good}]}]}}):
        problem = _problem(_call("references", {"action": "save", "body": wrong}))
        assert '"images": [12, 13]' in problem["suggestions"][0]
        assert "'identity' role" in problem["suggestions"][1]


@pytest.mark.parametrize("requested, expected", [
    ({}, [672, 1536]),
    ({"width": 768, "height": 1152}, [768, 1152]),
])
def test_qwen_geometry_mcp_and_http_preview_agree_without_queueing(client, enqueued,
                                                                  requested, expected):
    portrait, body = _image(size=(1254, 1254)), _image(size=(836, 1881))
    request = {"kind": "image_edit", "params": {"prompt": "a new outfit", "seed": 17, **requested},
               "inputs": {"references": {"identity": [portrait, body]}}, "dry_run": True}
    response = client.post("/api/jobs", json=request)
    assert response.status_code == 200, response.text
    mcp = _ok("run", {"request": request, "full": True})
    assert mcp["params"] == response.json()["params"]
    assert mcp["params"]["output_size"] == expected
    assert [mcp["params"]["width"], mcp["params"]["height"]] == expected
    assert [entry["asset_id"] for entry in mcp["params"]["reference_plan"]] == [portrait, body]
    assert str(settings.images_dir) not in json.dumps(mcp)
    assert enqueued == []


def test_reference_sets_match_http_and_conflicts_lose_nothing(client):
    ids = [_image((n * 90, 40, 40)) for n in range(2)]
    definition = {"roles": [{"role": "product", "entries": [{"asset_id": i} for i in ids]}]}
    saved = _ok("references", {"action": "save", "body": {
        "name": f"Mug {uuid.uuid4().hex[:6]}", "definition": definition}})
    assert saved["revision"] == 1
    assert client.get(f"/api/reference-sets/{saved['id']}").json()["digest"] == saved["digest"]
    reordered = {"roles": [{"role": "product", "entries": [{"asset_id": i} for i in ids[::-1]]}]}
    ok = _ok("references", {"action": "save", "reference_set": saved["id"],
                            "body": {"definition": reordered, "base_revision": 1}})
    assert ok["revision"] == 2
    stale = _call("references", {"action": "save", "reference_set": saved["id"],
                                 "body": {"definition": definition, "base_revision": 1}})
    assert _problem(stale)["code"] == "revision_conflict"
    first = _ok("references", {"action": "get", "reference_set": saved["id"], "revision": 1})
    assert [e["asset_id"] for e in first["definition"]["roles"][0]["entries"]] == ids
    _ok("references", {"action": "archive", "reference_set": saved["id"]})
    listed = _ok("references", {})["reference_sets"]
    assert saved["id"] not in [s["id"] for s in listed]


@pytest.mark.parametrize("form", ["kind", "preset"])
def test_mcp_character_subset_direct_preview_retains_canonical_profile(client, enqueued, form):
    faces = [_image((20 + n, 30, 40)) for n in range(4)]
    character = _set("character", "identity", faces, "dark curly hair")
    selected = [faces[2], faces[0]]
    inputs = {"references": {"identity": {"reference_set": character["id"],
                                          "revision": 1, "asset_ids": selected}}}
    request = ({"kind": "image_edit_local", "params": {"prompt": "a new coat", "seed": 7}}
               if form == "kind" else {"operation": "edit", "prompt": "a new coat", "seed": 7,
                    "model": model_resource_id(settings.local_image_model_klein)})
    before = len(db.list_jobs(limit=100_000))
    response = client.post("/api/jobs", json={**request, "inputs": inputs, "dry_run": True})
    assert response.status_code == 200, response.text
    preview = _ok("run", {"request": {**request, "inputs": inputs, "dry_run": True}, "full": True})
    params = (preview["params"] if form == "kind" else preview["plan"]["effective_params"])
    assert [entry["asset_id"] for entry in params["reference_plan"]] == selected
    assert params["identity_ref"] == {"reference_set": character["id"], "revision": 1}
    assert params["reference_prompts"] == {"identity": "dark curly hair"}
    assert "dark curly hair" in params["model_prompt"]
    assert len(db.list_jobs(limit=100_000)) == before and enqueued == []


def test_mcp_character_subset_turn_pins_inherits_and_replays(client, enqueued, monkeypatch):
    from backend.app import sessions

    faces = [_image((30 + n, 7, 9)) for n in range(4)]
    character = _set("character", "identity", faces, "dark curly hair")
    selected = [faces[2], faces[0]]
    looked_up = []

    def character_lookup(set_id, revision):
        looked_up.append((set_id, revision))

    monkeypatch.setattr(sessions, "_character_adapters", character_lookup)
    sid = _ok("session", {"action": "start", "body": {"title": "Subset"}})["id"]
    body = {"text": "a new coat", "compile": True, "dry_run": True,
            "intent": {"operation": "generate", "references": {"identity": {
                "reference_set": character["id"], "asset_ids": selected}}},
            "state": {"settings": {"backend": "local", "seed": 7, "finish": "none"}}}
    before = len(db.list_jobs(limit=100_000))
    preview = _ok("turn", {"session_id": sid, "body": body, "full": True})
    binding = {"reference_set": character["id"], "revision": 1, "asset_ids": selected}
    assert preview["state"]["references"]["identity"] == binding
    assert preview["compiled"]["jobs"][0]["inputs"]["references"]["identity"] == binding
    params = preview["compiled"]["execution"][0]["params"]
    assert [e["asset_id"] for e in params["reference_plan"]] == selected
    assert looked_up and set(looked_up) == {(character["id"], 1)}
    assert len(db.list_jobs(limit=100_000)) == before and enqueued == []
    http = client.post(f"/api/sessions/{sid}/turns", json=body)
    assert http.status_code == 200 and http.json()["compiled"] == preview["compiled"]
    request = {**body, "dry_run": False, "request_id": f"subset-{uuid.uuid4().hex}"}
    made = _ok("turn", {"session_id": sid, "body": request, "wait": False, "full": True})
    newer = {"roles": [{"role": "identity", "entries": [{"asset_id": faces[1]}]}],
             "profile": {"prompt": "new description"}}
    references.update(character["id"], newer, base_revision=1)
    replay = _ok("turn", {"session_id": sid, "body": request, "wait": False, "full": True})
    assert replay["duplicate"] and replay["compiled"] == made["compiled"]
    inherited = _ok("turn", {"session_id": sid, "body": {
        "parent_id": made["id"], "text": "another coat", "dry_run": True,
        "intent": {"operation": "generate", "keep": ["identity"]}}, "full": True})
    assert inherited["state"]["references"]["identity"] == binding
    assert inherited["compiled"]["execution"][0]["params"]["identity_ref"] == {
        "reference_set": character["id"], "revision": 1}
    assert len(enqueued) == 1


@pytest.mark.parametrize("case", [
    "empty", "duplicate", "nonmember", "wrong_role", "later_revision", "ambiguous"])
@pytest.mark.parametrize("tool", ["run", "preset", "turn"])
def test_mcp_character_subset_refuses_invalid_selection_before_writes(client, enqueued, case, tool):
    first, other, newer = _image(), _image(), _image()
    entries: list[dict[str, Any]] = [{"asset_id": first}]
    if case == "ambiguous":
        entries.append({"asset_id": first, "note": "second use", "mask_id": other})
    character = references.create(f"Subset {uuid.uuid4().hex}", {"roles": [
        {"role": "identity", "entries": entries},
        {"role": "outfit", "entries": [{"asset_id": other}]}]})
    references.update(character["id"], {"roles": [
        {"role": "identity", "entries": [{"asset_id": first}, {"asset_id": newer}]},
        {"role": "outfit", "entries": [{"asset_id": other}]}]}, base_revision=1)
    selected = {"empty": [], "duplicate": [first, first], "nonmember": [99999999],
                "wrong_role": [other], "later_revision": [newer], "ambiguous": [first]}[case]
    binding = {"reference_set": character["id"], "revision": 1, "asset_ids": selected}
    before_jobs = len(db.list_jobs(limit=100_000))
    before_sessions = [s["id"] for s in _ok("session", {"action": "list"})["sessions"]]
    args = ({"request": {"kind": "image_edit_local", "params": {"prompt": "a coat"},
                         "inputs": {"references": {"identity": binding}}}, "wait": False}
            if tool == "run" else {"body": {"text": "a coat", "intent": {
                "operation": "generate", "references": {"identity": binding}}}, "wait": False})
    if tool == "preset":
        args = {"request": {"operation": "edit", "prompt": "a coat",
            "model": model_resource_id(settings.local_image_model_klein),
            "inputs": {"references": {"identity": binding}}}, "wait": False}
    problem = _problem(_call("run" if tool == "preset" else tool, args))
    origin = "intent" if tool == "turn" else "inputs"
    assert f"{origin}.references.identity" in problem["field"]
    if case != "empty":
        assert problem["field"].startswith(f"{origin}.references.identity.asset_ids")
    if case == "ambiguous":
        assert problem["field"].endswith("asset_ids[0]")
        assert "more than once" in problem["detail"]
    assert len(db.list_jobs(limit=100_000)) == before_jobs and enqueued == []
    assert [s["id"] for s in _ok("session", {"action": "list"})["sessions"]] == before_sessions


@pytest.mark.parametrize("source", ["intent", "state"])
def test_character_subset_role_errors_name_the_binding(client, source):
    face = _image()
    character = _set("character", "identity", [face], "")
    body = {"text": "a coat", "intent": {"operation": "generate"}, "state": {}, "dry_run": True}
    body[source]["references"] = {"outfit": {"reference_set": character["id"], "asset_ids": [face]}}
    problem = _problem(_call("turn", {"body": body}))
    assert problem["code"] == "role_mismatch"
    assert problem["field"] == f"{source}.references.outfit"


def test_character_subset_discovery_and_legacy_repeated_entries(client):
    assert "asset_ids" in _ok("capabilities", {})["intent"]["turn"]
    face, other = _image(), _image()
    character = _set("character", "identity", [face, face, other], "")
    binding = {"reference_set": character["id"]}
    request = {"kind": "image_edit_local", "params": {"prompt": "a new coat"},
               "inputs": {"references": {"identity": binding}}, "dry_run": True}
    legacy = _ok("run", {"request": request, "full": True})
    assert [e["asset_id"] for e in legacy["params"]["reference_plan"]] == [face, face, other]
    binding["asset_ids"] = [other]
    selected = _ok("run", {"request": request, "full": True})
    assert [e["asset_id"] for e in selected["params"]["reference_plan"]] == [other]


# ---- presets and plans ---------------------------------------------------------------------
def test_an_ai_saved_preset_is_custom_with_its_author_and_conflicts_lose_nothing(client):
    saved = _ok("presets", {"action": "save", "body": _definition()})
    assert saved["origin"] == "custom" and saved["client"] == "mcp"
    curated = _call("presets", {"action": "save", "body": {**_definition(),
                                                           "origin": "curated"}})
    assert _problem(curated)["code"] == "curated_reserved"
    first = copy.deepcopy(saved["definition"])
    first["settings"]["aspect"] = "16:9"
    second = copy.deepcopy(saved["definition"])
    second["settings"]["aspect"] = "9:16"
    ok = _ok("presets", {"action": "update", "preset": saved["id"],
                         "body": {"definition": first, "base_revision": 1}})
    assert ok["revision"] == 2
    stale = _call("presets", {"action": "update", "preset": saved["id"],
                              "body": {"definition": second, "base_revision": 1}})
    assert _problem(stale)["code"] == "revision_conflict"
    kept = _ok("presets", {"action": "update", "preset": saved["id"], "body": {
        "definition": second, "base_revision": 1, "on_conflict": "copy"}})
    assert kept["cloned_from"] == {"id": saved["id"], "revision": 1}
    revisions = _ok("presets", {"action": "revisions", "preset": saved["id"]})
    assert [r["revision"] for r in revisions["revisions"]] == [1, 2]
    assert _ok("presets", {"action": "archive", "preset": saved["id"]})["archived"] is True
    assert _ok("presets", {"action": "get", "preset": saved["id"], "revision": 1})


def test_a_preset_run_resolves_to_the_http_hashes_and_is_durable(client, enqueued, local_ready):
    preset = client.post("/api/studio/presets", json=_definition("style_template")).json()
    request = {"preset_id": preset["id"], "prompt": "a lantern festival", "seed": 5,
               "styles": ["warm"], "settings": {"aspect": "16:9"}}
    http = client.post("/api/jobs", json={**request, "dry_run": True}).json()
    plan = _ok("run", {"request": {**request, "dry_run": True}})
    assert plan["hashes"] == http["plan"]["hashes"]
    rid = f"mcp-run-{uuid.uuid4().hex}"
    ran = _ok("run", {"wait": False, "request": {
        **request, "request_id": rid,
        "expected_plan_hash": plan["hashes"]["execution_plan_hash"]}})
    job_id = ran["job_id"]
    assert enqueued == [job_id]
    stored = db.get_job(job_id)
    assert stored.client == "mcp" and stored.plan_id is not None
    detail = _ok("job", {"job_id": job_id, "full": True})
    assert detail["plan"]["plan"]["hashes"] == plan["hashes"]
    again = _ok("run", {"wait": False, "request": {**request, "request_id": rid}})
    assert again["duplicate"] is True
    conflict = _call("run", {"wait": False, "request": {**request, "prompt": "a wolf",
                                                        "request_id": rid}})
    assert _problem(conflict)["code"] == "request_conflict"


def test_replay_of_a_legacy_job_is_refused_honestly(client, enqueued, local_ready):
    legacy = client.post("/api/jobs", json={"kind": "image_local", "params": {"prompt": "x"},
                                            "request_id": f"legacy-{uuid.uuid4().hex}"})
    result = _call("job", {"job_id": legacy.json()["job_id"], "action": "replay"})
    assert _problem(result)["code"] == "legacy_unverified"


def test_retry_makes_a_new_job_from_the_old_one(client, enqueued, local_ready):
    old = client.post("/api/jobs", json={"kind": "image_local",
                                         "params": {"prompt": "x", "seed": 4}}).json()["job_id"]
    db.mark_running(old)
    db.mark_done(old, {"asset_ids": []})
    again = _ok("job", {"job_id": old, "action": "retry", "reseed": True})
    assert again["job_id"] != old and db.get_job(again["job_id"]).params["prompt"] == "x"


def test_cancel_distinguishes_queued_running_and_settled(client, enqueued, local_ready):
    def new_job() -> int:
        return client.post("/api/jobs", json={
            "kind": "image_local", "params": {"prompt": "x"},
            "request_id": f"cancel-{uuid.uuid4().hex}"}).json()["job_id"]

    queued = new_job()
    removed = _ok("job", {"job_id": queued, "action": "cancel"})
    assert removed["state"] == "removed_from_queue" and removed["settled"] is True

    running = new_job()
    db.mark_running(running)
    lane = queue.LANES["local"]
    lane._inflight.add(running)
    try:
        asked = _ok("job", {"job_id": running, "action": "cancel"})
        assert asked["state"] == "cancellation_requested" and asked["settled"] is False
        assert db.get_job(running).status == "running"
        assert "not canceled until" in asked["note"]
    finally:
        lane._inflight.discard(running)
        queue._CANCELLED.discard(running)
        db.mark_canceled(running, "test cleanup", {})

    settled = _ok("job", {"job_id": queued, "action": "cancel"})
    assert settled["state"] == "already_settled" and settled["changed"] is False
    missing = _call("job", {"job_id": 10**9, "action": "cancel"})
    assert _problem(missing)["code"] == "not_found"


# ---- variant sets --------------------------------------------------------------------------
def test_variant_retirement_matches_http_and_keeps_existing_cancel(client):
    from backend.app.models import VariantItem, VariantSet

    for action, path in (("preview", "/api/variant-sets/preview"), ("create", "/api/variant-sets")):
        reply = client.post(path, json={"recipe": {"stages": []}})
        assert reply.status_code == 410
        refusal = _problem(_call("variant_set", {"action": action, "body": {"recipe": {"stages": []}}}))
        assert reply.json()["code"] == refusal["code"] == "variant_authoring_retired"

    with db.session() as session:
        row = VariantSet(name="Existing batch", group_id="vset-mcp-retirement")
        session.add(row)
        session.flush()
        sid = row.id
        session.add(VariantItem(set_id=sid, state="pending", parent_item_id=987654))
        session.commit()
    status = _ok("variant_set", {"action": "status", "variant_set": sid, "items": True})
    assert not status["settled"] and status["set"]["items"][0]["state"] == "pending"
    assert _ok("variant_set", {"action": "cancel", "variant_set": sid})["canceled"] == 1
    assert _ok("variant_set", {"action": "status", "variant_set": sid})["settled"]


def test_a_wait_that_is_not_a_number_of_seconds_is_refused(client, no_queue):
    job_id = _ok("run", {"wait": False, "request": {
        "kind": "image_local", "params": {"prompt": "a cup"}}})["job_id"]
    for name, args in (
        ("job", {"job_id": job_id, "action": "wait", "timeout": "nan"}),
        ("job", {"job_id": job_id, "action": "wait", "timeout": 600}),
        ("session", {"action": "read_turn", "session_id": 1, "turn_id": 1, "wait": "inf"}),
        ("variant_set", {"action": "status", "variant_set": 1, "timeout": "nan"}),
    ):
        assert _problem(_call(name, args))["code"], (name, args)


def test_a_first_turn_sent_again_returns_the_turn_it_made(client, no_queue):
    body = {"text": "a lighthouse at dusk", "request_id": f"first-{uuid.uuid4().hex}",
            "intent": {"operation": "generate"}}
    first = _ok("turn", {"wait": False, "body": body})
    jobs = len(db.list_jobs(limit=100_000))
    sessions_before = [row["id"] for row in _ok("session", {"action": "list"})["sessions"]]
    again = _ok("turn", {"wait": False, "body": body})
    assert (again["id"], again["session_id"]) == (first["id"], first["session_id"])
    assert len(db.list_jobs(limit=100_000)) == jobs
    assert [row["id"] for row in _ok("session", {"action": "list"})["sessions"]] \
        == sessions_before


def test_list_options_of_the_wrong_type_are_a_problem_object(client):
    for body in ({"limit": "abc"}, {"offset": -1}, {"page": 2}):
        refused = _problem(_call("session", {"action": "list", "body": body}))
        assert refused["code"], body


def test_a_refused_import_or_annotation_makes_no_collection(client):
    def names() -> list[str]:
        return [c.name for c, _n in db.list_collections()]

    before = names()
    _problem(_call("import_asset", {"data_url": "data:image/png;base64,AAAA",
                                    "collection": "never made by import"}))
    _problem(_call("annotate_assets", {"asset_ids": [10_000_000],
                                       "collection_add": ["never made by annotate"]}))
    assert names() == before


# ---- annotations ---------------------------------------------------------------------------
_EFFECTS: dict[str, dict[str | None, str]] = {
    "capabilities": {None: "read"},
    "turn": {None: "additive"},
    "session": {"start": "additive", "list": "read", "get": "read", "update": "additive",
                "read_turn": "read", "select": "additive"},
    "run": {None: "additive"},
    "job": {"get": "read", "wait": "read", "cancel": "destructive", "retry": "additive",
            "replay": "additive"},
    "search_assets": {None: "read"},
    "view_assets": {None: "read"},
    "transform_asset": {None: "additive"},
    "fetch_asset": {None: "read"},
    "import_asset": {None: "additive"},
    "annotate_assets": {None: "destructive"},
    "evaluate": {"read": "read", "run": "additive", "corrections": "read",
                 "correct": "additive"},
    "references": {"list": "read", "get": "read", "save": "additive", "archive": "additive",
                   "unarchive": "additive", "identity": "read", "score": "read"},
    "presets": {"list": "read", "get": "read", "revisions": "read", "save": "additive",
                "update": "additive", "clone": "additive", "archive": "additive",
                "unarchive": "additive"},
    "recipes": {"list": "read", "get": "read", "save": "destructive"},
    "variant_set": {"preview": "read", "create": "additive", "status": "read",
                    "cancel": "destructive", "retry": "additive", "rerun_item": "additive"},
    "export": {"files": "additive", "sprites_preview": "read", "sprites": "additive", "artifact": "read",
               "fetch": "read"},
    "canvas": {"list": "read", "get": "read", "create": "additive", "save": "additive",
               "flatten": "additive", "add_layer": "additive"},
    "training": {"plan": "read", "start": "additive", "list": "read", "get": "read",
                 "cancel": "destructive", "resume": "additive", "delete": "destructive"},
}


def _listed_tools():
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return (await mcp.list_tools()).tools

    return anyio.run(run)


def test_each_tools_annotations_follow_its_most_consequential_action():
    tools = _listed_tools()
    assert {tool.name for tool in tools} == set(_EFFECTS)
    for tool in tools:
        action = tool.input_schema["properties"].get("action")
        actions = set(action["enum"]) if action else {None}
        assert actions == set(_EFFECTS[tool.name]), f"classify every action of {tool.name}"
        effects = set(_EFFECTS[tool.name].values())
        hints = tool.annotations
        assert hints is not None and hints.title, tool.name
        assert hints.open_world_hint is False, tool.name
        assert bool(hints.read_only_hint) == (effects == {"read"}), tool.name
        if effects != {"read"}:
            assert (hints.destructive_hint is False) == ("destructive" not in effects), tool.name


_DERIVED_CACHES = {"faceembedding"}


def _database() -> dict[str, list[tuple]]:
    """Every row of every table except caches recomputable from the files."""
    from sqlalchemy import text

    with db.session() as s:
        connection = s.connection()
        tables = [row[0] for row in connection.execute(text(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"))
            if row[0] not in _DERIVED_CACHES]
        return {table: [tuple(row) for row in connection.execute(text(
            f'SELECT * FROM "{table}" ORDER BY rowid'))] for table in tables}


def _library(monkeypatch) -> dict[str, Any]:
    """One of everything the tools read, made through the tools."""
    from backend.app.routers import images

    monkeypatch.setattr(images, "require_local_gpu", lambda: None)
    monkeypatch.setattr(images, "require_model_access", lambda params: None)
    faces = _Faces()
    monkeypatch.setattr(profiles, "_scan", faces)
    portraits = [faces.image(_vector(0, n, 0.1)) for n in range(1, 4)]
    character = _ok("references", {"action": "save", "body": {
        "name": f"Reader {uuid.uuid4().hex[:6]}", "kind": "character",
        "definition": {"roles": [{"role": "identity",
                                  "entries": [{"asset_id": i} for i in portraits]}]}}})
    preset = _ok("presets", {"action": "save", "body": _definition()})
    batch = {"recipe": {"stages": [{"operation": "image_local", "prompt": "a {{animal}}",
                                    "axes": [{"name": "animal", "values": ["fox"]}]}]}}
    asset = _soft_face_asset()
    document = {"schema_version": 1, "width": 8, "height": 8, "color_space": "srgb",
                "background": "transparent",
                "layers": [{"id": "a", "name": "a", "asset_id": asset}]}
    turn = _ok("turn", {"wait": False, "body": {"text": "a quiet harbour",
                                                "intent": {"operation": "generate"}}})
    return {
        "portraits": portraits, "character": character, "asset": asset, "turn": turn,
        "job_id": turn["jobs"][0]["id"], "preset": preset, "batch": batch,
        "recipe": _ok("recipes", {"action": "save", "body": {
            "name": f"Read cup {uuid.uuid4().hex[:6]}", "kind": "image_local",
            "params": {"prompt": "a cup"}, "expose": ["prompt"]}}),
        "variant_set": {"id": seed_variant_set(batch["recipe"], name="read set").id},
        "canvas": _ok("canvas", {"action": "create", "body": {"name": "read poster",
                                                              "document": document}}),
    }


def test_a_read_action_writes_nothing(client, enqueued, local_ready, monkeypatch):
    seeded = _library(monkeypatch)
    portraits, character, asset = seeded["portraits"], seeded["character"], seeded["asset"]
    turn, job_id, preset, batch = (seeded["turn"], seeded["job_id"], seeded["preset"],
                                   seeded["batch"])
    recipe, made, poster = seeded["recipe"], seeded["variant_set"], seeded["canvas"]
    reads: dict[str, dict[str | None, dict[str, Any]]] = {
        "capabilities": {None: {}},
        "session": {"list": {}, "get": {"session_id": turn["session_id"]},
                    "read_turn": {"session_id": turn["session_id"], "turn_id": turn["id"]}},
        "job": {"get": {"job_id": job_id, "full": True},
                "wait": {"job_id": job_id, "timeout": 0}},
        "search_assets": {None: {"q": "harbour"}},
        "view_assets": {None: {"asset_ids": [asset, *portraits]}},
        "fetch_asset": {None: {"asset_id": asset}},
        "evaluate": {"read": {"asset_id": asset}, "corrections": {"asset_id": asset}},
        "references": {"list": {}, "get": {"reference_set": character["id"]},
                       "identity": {"reference_set": character["id"]},
                       "score": {"reference_set": character["id"],
                                 "body": {"asset_ids": [portraits[0]]}}},
        "presets": {"list": {}, "get": {"preset": preset["id"]},
                    "revisions": {"preset": preset["id"]}},
        "recipes": {"list": {}, "get": {"recipe": recipe["slug"]}},
        "variant_set": {"preview": {"body": batch},
                        "status": {"variant_set": made["id"], "items": True}},
        "export": {"sprites_preview": {"variant_set": made["id"],
                                       "profile": {"mode": "grid", "columns": 2}},
                   "artifact": {"artifact": 10**9}, "fetch": {"artifact": 10**9}},
        "canvas": {"list": {}, "get": {"canvas": poster["id"]}},
        "training": {"plan": {"character": character["id"]}, "list": {},
                     "get": {"run_id": 10**9}},
    }
    expected = {(name, action) for name, actions in _EFFECTS.items()
                for action, effect in actions.items() if effect == "read"}
    assert {(name, action) for name, actions in reads.items() for action in actions} == expected
    for name, actions in reads.items():
        for action, args in actions.items():
            before = _database()
            result = _call(name, {**args, **({"action": action} if action else {})})
            assert _database() == before, (name, action, result.structured_content)


# ---- pages ---------------------------------------------------------------------------------
def test_every_list_is_bounded_and_names_its_next_page(client, enqueued, local_ready,
                                                       monkeypatch):
    from backend.app.routers import images

    monkeypatch.setattr(images, "require_local_gpu", lambda: None)
    monkeypatch.setattr(images, "require_model_access", lambda params: None)
    for _ in range(2):
        _ok("session", {"action": "start", "body": {"title": "paged"}})
        _ok("references", {"action": "save", "body": {
            "name": f"Paged {uuid.uuid4().hex[:6]}",
            "definition": {"roles": [{"role": "product", "entries": [{"asset_id": _image()}]}]}}})
        _ok("presets", {"action": "save", "body": _definition()})
        _ok("recipes", {"action": "save", "body": {
            "name": f"Paged {uuid.uuid4().hex[:6]}", "kind": "image_local",
            "params": {"prompt": "a cup"}, "expose": ["prompt"]}})
        _ok("canvas", {"action": "create", "body": {"name": "paged", "document": {
            "schema_version": 1, "width": 8, "height": 8, "color_space": "srgb",
            "background": "transparent", "layers": []}}})
    made = seed_variant_set({"stages": [{"operation": "image_local",
                                        "prompt": "a {{animal}}",
                                        "axes": [{"name": "animal", "values": ["fox", "owl"]}]}]})

    def rows(answer: dict[str, Any], key: str) -> list[Any]:
        return answer["set"]["items"] if key == "items" else answer[key]

    lists: list[tuple[str, dict[str, Any], str]] = [
        ("session", {"action": "list"}, "sessions"),
        ("references", {"action": "list"}, "reference_sets"),
        ("presets", {"action": "list"}, "presets"),
        ("recipes", {"action": "list"}, "recipes"),
        ("canvas", {"action": "list"}, "canvases"),
        ("variant_set", {"action": "status", "variant_set": made.id, "items": True}, "items"),
    ]
    for name, args, key in lists:
        first = _ok(name, {**args, "body": {"limit": 1}})
        assert len(rows(first, key)) == 1 and first["next_offset"] == 1, name
        second = _ok(name, {**args, "body": {"limit": 1, "offset": 1}})
        assert rows(second, key) != rows(first, key), name
        offset: int | None = 0
        while offset is not None:
            page = _ok(name, {**args, "body": {"limit": 200, "offset": offset}})
            assert len(rows(page, key)) <= 200, name
            assert page["next_offset"] in (None, offset + 200), name
            offset = page["next_offset"]
        past = _ok(name, {**args, "body": {"offset": 10**6}})
        assert rows(past, key) == [] and past["next_offset"] is None, name
        assert _problem(_call(name, {**args, "body": {"limit": 201}}))["field"] == "body.limit"
    page = _ok("search_assets", {"limit": 1})
    assert len(page["items"]) == 1 and page["next_cursor"]
    nxt = _ok("search_assets", {"limit": 1, "cursor": page["next_cursor"]})
    assert nxt["items"][0]["id"] != page["items"][0]["id"]
    assert len(_ok("search_assets", {"limit": 500})["items"]) <= 50
