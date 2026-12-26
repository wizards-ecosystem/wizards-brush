"""P08: capability reports, the routing policy, and deterministic routing.

Routing never substitutes a model, never sends inputs to a remote worker
without permission, never rents hardware, and reports unknown hardware as
unknown. The policy is the user's and is visible over HTTP.
"""
from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

import pytest

from backend.app import db
from backend.app.config import settings
from backend.app.resources.catalogue import model_resource_id
from backend.app.routers import common
from backend.app.studio import resolver, targets
from backend.app.studio.resolver import ResolveRequest

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "studio" / "presets.json").read_text())


@pytest.fixture(autouse=True)
def _default_policy():
    data = settings.load_overrides()
    data.pop(targets.POLICY_KEY, None)
    settings.save_overrides(data)
    yield
    data = settings.load_overrides()
    data.pop(targets.POLICY_KEY, None)
    settings.save_overrides(data)


@pytest.fixture()
def enqueued(monkeypatch):
    calls: list[int] = []

    async def record(kind, job_id, handler):
        calls.append(job_id)

    monkeypatch.setattr(common, "enqueue", record)
    return calls


@pytest.fixture()
def ctx(tmp_path):
    """A live context with the remote worker connected and the hardware measured."""
    from PIL import Image

    from backend.app import remote_gpu_client

    path = tmp_path / "ref.png"
    Image.new("RGB", (64, 64)).save(path)
    asset = db.add_asset("image", path, width=64, height=64, generator="import", meta={})
    context = resolver.live()
    context.remote_state = lambda: {**remote_gpu_client.last_health(), "connected": True}
    context.hardware = lambda: {"vram_gb": 16.0}
    context.extra["asset"] = asset.id
    return context


def _resolve(ctx, **fields):
    fields.setdefault("seed", 1)
    return resolver.resolve(ResolveRequest(**fields), ctx)


# ---- reports and policy over HTTP ----------------------------------------------------------
def test_targets_report_both_places_and_the_policy(client):
    body = client.get("/api/targets").json()
    assert body["local"]["target"] == "local" and body["remote"]["target"] == "remote"
    assert body["policy"] == targets.DEFAULT_POLICY
    assert len(body["capability_revision"]) == 16
    assert "text_to_image" in body["local"]["operations"]
    assert body["local"]["confidence"] in {"measured", "unknown"}
    assert any(m["variant"] == "turbo" for m in body["local"]["models"]) or body["local"]["models"]
    assert client.get("/api/system").json()["capability_revision"] == body["capability_revision"]


def test_local_studio_uses_the_advertised_model_adapter_contract(client, ctx, enqueued):
    report = client.get("/api/targets").json()["local"]
    turbo = next(m for m in report["models"] if m["repo"] == settings.local_image_model)
    klein = next(m for m in report["models"] if m["repo"] == settings.local_image_model_klein)
    assert "text_to_image" in turbo["operations"] and "edit" not in turbo["operations"]
    assert {"text_to_image", "edit"} <= set(klein["operations"])

    base = {"target": "local", "allow_remote": False, "prompt": "a green vase on a desk", "seed": 3}
    for model, operation, kind in ((turbo, "text_to_image", "image_local"),
                                   (klein, "edit", "image_edit_local")):
        form = {**base, "model": model["resource"], "operation": operation}
        if operation == "edit":
            form["inputs"] = {"images": [ctx.extra["asset"]]}
        preview = client.post("/api/jobs", json={**form, "dry_run": True})
        assert preview.status_code == 200, preview.text
        plan = preview.json()["plan"]
        assert plan["kind"] == kind and plan["target"]["resolved"] == "local"
        assert plan["model"]["resource"] == model["resource"]
        received = client.post("/api/jobs", json={
            **form, "expected_plan_hash": plan["hashes"]["execution_plan_hash"],
        })
        assert received.status_code == 200, received.text
        job = db.get_job(received.json()["job_id"])
        assert job is not None and job.kind == kind and job.model_key == model["repo"]
        assert job.params.get("device", "local") == "local"
    assert len(enqueued) == 2

    unsupported = client.post("/api/jobs", json={
        **base, "model": turbo["resource"], "operation": "edit",
        "inputs": {"images": [ctx.extra["asset"]]}, "dry_run": True,
    })
    assert unsupported.status_code == 200, unsupported.text
    assert not unsupported.json()["plan"]["readiness"]["submittable"]
    assert len(enqueued) == 2


def test_local_clip_advertises_only_supported_configured_slot(client, ctx, enqueued, monkeypatch):
    from backend.app.config import WAN_SHORT_CLIP_MODEL

    monkeypatch.setattr(settings, "video_model", WAN_SHORT_CLIP_MODEL)
    monkeypatch.setattr(settings, "enable_local_video", False)
    before = client.get("/api/targets").json()["local"]
    assert "text_to_video" not in before["operations"]
    assert all(model["role"] != "video" for model in before["models"])

    monkeypatch.setattr(settings, "enable_local_video", True)
    enabled = client.get("/api/targets").json()["local"]
    wan = next(model for model in enabled["models"] if model["role"] == "video")
    assert set(wan["operations"]) == {"text_to_video", "image_to_video"}
    assert wan["installed"] is False
    assert "long_video" not in enabled["operations"]
    ctx.hardware = lambda: {"vram_gb": None}
    plan = _resolve(ctx, operation="text_to_video", model=wan["resource"], target="local", prompt="x")
    assert not plan["readiness"]["submittable"]
    assert enqueued == []

    monkeypatch.setattr(settings, "video_model", "org/unknown-motion")
    assert "text_to_video" not in client.get("/api/targets").json()["local"]["operations"]
    plan = _resolve(ctx, operation="text_to_video", model=wan["resource"], target="local", prompt="x")
    assert not plan["readiness"]["submittable"] and enqueued == []


@pytest.mark.parametrize("kind,operation", [("t2v", "text_to_video"), ("i2v", "image_to_video")])
def test_local_clip_plan_runs_in_the_local_lane_and_saves_mp4(
        client, ctx, enqueued, monkeypatch, kind, operation):
    from backend.app import operations
    from backend.app.backends import local
    from backend.app.config import WAN_SHORT_CLIP_MODEL
    from backend.app.generators import pipelines
    from backend.app.studio import submission
    from backend.app.utils import io as io_utils

    monkeypatch.setattr(settings, "video_model", WAN_SHORT_CLIP_MODEL)
    monkeypatch.setattr(settings, "enable_local_video", True)
    monkeypatch.setattr(local, "_DEVICE", ("test CUDA device", 24.0))
    fixture = Path(__file__).parent / "fixtures" / "studio" / "solid-clip.mp4"
    monkeypatch.setattr(io_utils, "video_thumb", lambda *_: (None, 64, 64))

    def render(mode, **kwargs):
        assert mode == kind and kwargs["engine"] == "wan"
        assert kwargs["prompt"] == "a lantern slowly spins"
        assert kwargs["num_frames"] == 25 and kwargs["resolution"] == "480p"
        if kind == "i2v":
            assert kwargs["image"].size == (64, 64)
        else:
            assert kwargs["image"] is None
        kwargs["out"].write_bytes(fixture.read_bytes())
        return kwargs["out"]

    monkeypatch.setattr(pipelines, "generate_video", render)
    model = model_resource_id(settings.video_model)
    form = {"operation": operation, "model": model, "target": "local", "allow_remote": False,
            "prompt": "a lantern slowly spins", "seed": 41,
            "settings": {"resolution": "480p", "num_frames": 25, "fps": 24}}
    if kind == "i2v":
        form["inputs"] = {"images": [ctx.extra["asset"]]}
    dry = client.post("/api/jobs", json={**form, "dry_run": True})
    assert dry.status_code == 200, dry.text
    plan = dry.json()["plan"]
    assert plan["model"]["resource"] == model and plan["target"]["resolved"] == "local"
    assert plan["readiness"]["submittable"] and enqueued == []
    result = client.post("/api/jobs", json={
        **form, "expected_plan_hash": plan["hashes"]["execution_plan_hash"],
    })
    assert result.status_code == 200, result.text
    assert enqueued == [result.json()["job_id"]]
    job = db.get_job(enqueued[0])
    assert job.kind == kind and operations.device(job.kind, job.params) == "local"
    assert not operations.on_host(job.kind, job.params)
    assert db.mark_running(job.id)
    submission.admit_at_dispatch(job)
    handler = operations.handler(kind)
    assert handler is not None
    output = handler(job.id, job.params, lambda *a, **kw: None)
    assert db.mark_done(job.id, output)
    status = client.get(f"/api/jobs/{job.id}/wait", params={"timeout": 0}).json()
    assert status["settled"] and len(status["assets"]) == 1
    clip = status["assets"][0]
    assert clip["kind"] == "video" and (clip["width"], clip["height"]) == (64, 64)
    assert clip["meta"]["model"] == WAN_SHORT_CLIP_MODEL and clip["meta"]["seed"] == 41
    assert client.get(clip["url"]).content == fixture.read_bytes()

    monkeypatch.setattr(settings, "video_model", "org/different-motion")
    with pytest.raises(submission.PlanStale):
        submission.admit_at_dispatch(job)


def test_local_clip_partial_pin_is_not_reported_installed(client, monkeypatch, tmp_path):
    from backend.app import model_sources
    from backend.app.config import WAN_SHORT_CLIP_MODEL

    monkeypatch.setattr(settings, "video_model", WAN_SHORT_CLIP_MODEL)
    monkeypatch.setattr(settings, "enable_local_video", True)
    monkeypatch.setattr(type(settings), "hf_hub_path", property(lambda self: tmp_path))
    original = model_sources.revision_for
    monkeypatch.setattr(model_sources, "revision_for", lambda repo:
                        "synthetic-clip-pin" if repo == WAN_SHORT_CLIP_MODEL else original(repo))
    snapshots = settings.hf_hub_path / "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers" / "snapshots"
    for revision in ("different-revision", "synthetic-clip-pin"):
        root = snapshots / revision
        component = root / "transformer"
        component.mkdir(parents=True, exist_ok=True)
        (root / "model_index.json").write_text('{"transformer": ["diffusers", "Wan"]}')
        (component / "config.json").write_text("{}")
        (component / "weights.safetensors.index.json").write_text(
            '{"weight_map": {"x": "one.safetensors", "y": "two.safetensors"}}')
        (component / "one.safetensors").write_bytes(b"synthetic")
        if revision != "synthetic-clip-pin":
            (component / "two.safetensors").write_bytes(b"synthetic")

    def report():
        return next(model for model in client.get("/api/targets").json()["local"]["models"]
                    if model["role"] == "video")

    assert report()["installed"] is False and report()["install_state"] == "partial"
    (snapshots / "synthetic-clip-pin" / "transformer" / "two.safetensors").write_bytes(b"synthetic")
    assert report()["installed"] is True


def test_a_reviewed_cached_clip_will_not_start_an_unreviewed_download(client, enqueued, monkeypatch):
    from backend.app.backends import local
    from backend.app.config import WAN_SHORT_CLIP_MODEL
    from backend.app.studio import submission

    monkeypatch.setattr(settings, "video_model", WAN_SHORT_CLIP_MODEL)
    monkeypatch.setattr(settings, "enable_local_video", True)
    monkeypatch.setattr(local, "_DEVICE", ("test CUDA device", 24.0))
    complete = True
    original = local._cache_status

    def status(repo):
        return ("ready" if complete else "partial", 0.1) if repo == WAN_SHORT_CLIP_MODEL else original(repo)

    monkeypatch.setattr(local, "_cache_status", status)
    form = {"operation": "text_to_video", "model": model_resource_id(settings.video_model),
            "target": "local", "prompt": "a sunset", "seed": 1}
    review = client.post("/api/jobs", json={**form, "dry_run": True}).json()["plan"]
    assert review["effective_params"]["cached_only"] is True
    approved = {**form, "expected_plan_hash": review["hashes"]["execution_plan_hash"]}
    complete = False
    stale = client.post("/api/jobs", json=approved)
    assert stale.status_code == 409 and stale.json()["code"] == "plan_stale"
    assert enqueued == []

    complete = True
    response = client.post("/api/jobs", json=approved)
    assert response.status_code == 200
    job = db.get_job(response.json()["job_id"])
    assert job.params["cached_only"] is True
    complete = False
    with pytest.raises(submission.PlanStale, match="cached model became incomplete"):
        submission.admit_at_dispatch(job)


def test_the_policy_is_validated_saved_and_changes_the_revision(client):
    before = client.get("/api/targets").json()["capability_revision"]
    bad = client.put("/api/targets/policy", json={"rent_freely": True})
    assert bad.status_code == 422 or bad.json().get("code") == "unknown_setting"
    saved = client.put("/api/targets/policy", json={"auto_may_use_remote": True}).json()
    assert saved["auto_may_use_remote"] is True and saved["remote_enabled"] is True
    assert client.get("/api/targets").json()["capability_revision"] != before


def test_a_worker_with_different_capabilities_changes_the_revision(monkeypatch):
    from backend.app import remote_gpu_client

    first = targets.reports(connected=True)["capability_revision"]
    monkeypatch.setitem(remote_gpu_client._LAST_HEALTH, "features", ["image_alt", "flf2v"])
    monkeypatch.setitem(remote_gpu_client._LAST_HEALTH, "build", "abc123")
    assert targets.reports(connected=True)["capability_revision"] != first


# ---- routing -------------------------------------------------------------------------------
def test_auto_routes_remote_only_with_permission(ctx):
    remote_model = model_resource_id(settings.a100_image_model)
    plain = _resolve(ctx, operation="text_to_image", model=remote_model, prompt="x")
    assert plain["target"]["resolved"] == "remote"
    assert {b["code"] for b in plain["readiness"]["blockers"]} == {"remote_not_allowed"}
    ctx.policy = lambda: {**targets.DEFAULT_POLICY, "auto_may_use_remote": True}
    allowed = _resolve(ctx, operation="text_to_image", model=remote_model, prompt="x")
    assert allowed["readiness"]["submittable"] is True
    assert "remote use is allowed" in allowed["target"]["reason"]


def test_turning_remote_off_blocks_even_an_explicit_choice(ctx):
    ctx.policy = lambda: {**targets.DEFAULT_POLICY, "remote_enabled": False}
    remote_model = model_resource_id(settings.a100_image_model)
    plan = _resolve(ctx, operation="text_to_image", model=remote_model, prompt="x",
                    target="remote", allow_remote=True)
    assert "remote_disabled" in {b["code"] for b in plan["readiness"]["blockers"]}


def test_inputs_never_go_to_a_remote_worker_without_permission(ctx):
    edit_model = model_resource_id(settings.qwen_edit_model)
    images = {"images": [ctx.extra["asset"]]}
    refused = _resolve(ctx, operation="edit", model=edit_model, prompt="x", target="remote",
                       inputs=images)
    assert "input_transfer_not_allowed" in {b["code"] for b in refused["readiness"]["blockers"]}
    for_this_request = _resolve(ctx, operation="edit", model=edit_model, prompt="x",
                                target="remote", inputs=images, allow_remote=True)
    assert for_this_request["readiness"]["submittable"] is True
    ctx.policy = lambda: {**targets.DEFAULT_POLICY, "send_inputs_to_remote": True}
    by_policy = _resolve(ctx, operation="edit", model=edit_model, prompt="x", target="remote",
                         inputs=images)
    assert by_policy["readiness"]["submittable"] is True


def test_routing_never_substitutes_a_model(ctx):
    plan = _resolve(ctx, operation="text_to_image", prompt="x",
                    model="hf:example/not-configured@0123abcd")
    assert plan["kind"] is None and plan["effective_params"] == {}
    assert plan["readiness"]["state"] == "blocked"


def test_unknown_hardware_is_needs_check_not_ready(ctx):
    ctx.hardware = lambda: {"vram_gb": None}
    ctx.local_model_status = lambda repo: "ready"
    plan = _resolve(ctx, operation="text_to_image", prompt="x",
                    model=model_resource_id(settings.local_image_model))
    assert plan["readiness"]["state"] == "needs_check"
    assert plan["readiness"]["ready"] is False and plan["readiness"]["submittable"] is True
    ctx.hardware = lambda: {"vram_gb": 16.0}
    measured = _resolve(ctx, operation="text_to_image", prompt="x",
                        model=model_resource_id(settings.local_image_model))
    assert measured["readiness"]["state"] in {"ready", "needs_check"}
    assert not any(w["code"] == "needs_check" and w.get("field") == "target"
                   for w in measured["warnings"])


def test_a_memory_estimate_warns_and_never_shrinks_the_request(ctx):
    ctx.local_model_status = lambda repo: "ready"
    ctx.memory_shortfall = lambda repo: (20 * 1024 ** 3, 4 * 1024 ** 3)
    plan = _resolve(ctx, operation="text_to_image", prompt="x",
                    model=model_resource_id(settings.local_image_model),
                    settings={"quality": "High", "aspect": "16:9"})
    warning = next(w for w in plan["warnings"] if w["code"] == "insufficient_memory")
    assert "20.0 GB" in warning["message"] and warning["blocking"] is False
    assert plan["settings"]["quality"] == "High" and plan["readiness"]["submittable"] is True
    ctx.resident = lambda: settings.local_image_model
    loaded = _resolve(ctx, operation="text_to_image", prompt="x",
                      model=model_resource_id(settings.local_image_model))
    assert not any(w["code"] == "insufficient_memory" for w in loaded["warnings"])


# ---- affinity and lanes --------------------------------------------------------------------
def test_planned_jobs_use_their_runtime_identity_for_affinity_and_lane(
        client, enqueued, monkeypatch):
    from backend.app.backends import local
    from backend.app.queue import lane_for

    monkeypatch.setattr(local, "unavailable_reason", lambda: "")
    doc = copy.deepcopy(FIXTURES["no_lora"])
    doc.pop("id")
    doc["name"] = f"Affinity {uuid.uuid4().hex[:6]}"
    doc["model"] = {"resource": model_resource_id(settings.local_image_model)}
    preset = client.post("/api/studio/presets", json=doc).json()
    job_id = client.post("/api/jobs", json={"preset_id": preset["id"], "prompt": "x", "seed": 2,
                                            "request_id": f"aff-{uuid.uuid4().hex}"}).json()["job_id"]
    job = db.get_job(job_id)
    assert job.model_key == settings.local_image_model and job.backend_id == "local"
    assert lane_for(job.kind) == "local"
