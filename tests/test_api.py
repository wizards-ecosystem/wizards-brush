"""API-level tests over TestClient with the queue stubbed: the builders' sanitizing,
jobs CRUD/rerun, assets/gallery, registry/presets payloads."""
from __future__ import annotations

import io
import zipfile

import pytest
from PIL import Image

from backend.app import db
from backend.app.models import JobStatus


def _png_bytes(size=(8, 8), color=(255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _source(name: str, size=(8, 8), color=(255, 0, 0), mode="RGB") -> int:
    from backend.app.config import settings

    path = settings.images_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new(mode, size, color).save(path)
    a = db.add_asset("image", path, width=size[0], height=size[1], generator="import")
    assert a.id is not None
    return a.id


def _job(client, kind: str, inputs: dict | None = None, **params):
    return client.post("/api/jobs", json={"kind": kind, "params": params, "inputs": inputs or {}})


def _local(client, **params):
    return _job(client, "image_local", **params)


def test_image_builder_still_clamps_what_stored_jobs_replay():
    """Stored jobs replay through common_params, so it keeps bounding them. New
    requests never reach it out of range: the job API refuses them first."""
    from backend.app.routers.images import common_params

    p = common_params({"prompt": "x" * 3000, "batch": 99, "quality": "Custom", "steps": 250,
                       "aspect": "Custom", "width": 4000, "height": 2000, "seed": 5},
                      "image_local")
    assert len(p["prompt"]) == 2000
    assert 1 <= p["batch"] <= 8
    assert p["steps"] == 100
    assert p["width"] <= 1280 and p["height"] <= 1280
    assert abs(p["width"] / p["height"] - 2.0) < 0.15  # ~2:1 preserved
    stale = common_params({"prompt": "p", "aspect": "1:1", "width": 4000, "height": 1000},
                          "image_local")
    assert stale["width"] == stale["height"]  # square wins over stale custom W/H


def test_upload_dimensions_are_checked_before_full_decode(monkeypatch):
    from backend.app.routers import common

    monkeypatch.setattr(common, "MAX_UPLOAD_SIDE", 16)
    with pytest.raises(ValueError, match="dimensions exceed"):
        common.load_uploaded_image(_png_bytes((32, 8)))


def test_input_aspect_is_resolved_from_the_source_image(client, no_queue):
    wide = _source("t_api_wide.png", (320, 160))
    r = _job(client, "img2img", {"images": [wide]}, prompt="p", aspect="Match input")
    assert r.status_code == 200, r.text
    params = db.get_job(r.json()["job_id"]).params
    assert params["aspect"] == "Match input"
    assert abs(params["width"] / params["height"] - 2.0) < 0.05


def test_new_inpaint_records_non_destructive_region_defaults(client, no_queue):
    image = _source("t_api_inpaint.png", (320, 160))
    mask = _source("t_api_inpaint_mask.png", (320, 160), 255, mode="L")
    r = _job(client, "inpaint", {"images": [image], "mask": mask}, prompt="replace")
    assert r.status_code == 200, r.text
    params = db.get_job(r.json()["job_id"]).params
    assert params["aspect"] == "Match input"
    assert params["inpaint_area"] == "masked area"
    assert (params["mask_grow"], params["mask_padding"], params["mask_blur"]) == (4, 64, 4)
    assert abs(params["width"] / params["height"] - 2.0) < 0.05


def test_jobs_listing_detail_and_404(client, no_queue):
    r = _local(client, prompt="listed")
    jid = r.json()["job_id"]
    jobs = client.get("/api/jobs").json()
    assert any(j["id"] == jid for j in jobs)
    assert client.get(f"/api/jobs/{jid}").json()["params"]["prompt"] == "listed"
    assert client.get("/api/jobs/999999").status_code == 404


def test_job_rerun(client, no_queue):
    r = _local(client, prompt="again", seed=42)
    jid = r.json()["job_id"]
    db.mark_error(jid, "test failure")
    r2 = client.post(f"/api/jobs/{jid}/rerun?reseed=false")
    assert r2.status_code == 200
    new = db.get_job(r2.json()["job_id"])
    assert new.params["prompt"] == "again" and new.params["seed"] == 42
    assert r2.json()["replaced_job_id"] == jid
    assert db.get_job(jid).status == JobStatus.canceled.value

    # Generate more is a branch, not a replacement: retain the failure row.
    r = _local(client, prompt="again", seed=42)
    failed_id = r.json()["job_id"]
    db.mark_error(failed_id, "test failure")
    r3 = client.post(f"/api/jobs/{failed_id}/rerun?reseed=true")
    assert r3.status_code == 200
    assert db.get_job(failed_id).status == JobStatus.error.value
    assert db.get_job(r3.json()["job_id"]).params["seed"] != 42


def test_rerun_warns_when_the_saved_model_slot_now_resolves_differently(client, no_queue):
    r = _local(client, prompt="again", seed=42)
    jid = r.json()["job_id"]
    db.update_job(jid, model_key="org/the-original-model")
    rerun = client.post(f"/api/jobs/{jid}/rerun?reseed=false")
    assert rerun.status_code == 200
    warning = rerun.json()["model_warning"]
    assert "org/the-original-model" in warning
    assert "follows the saved slot name" in warning


def test_cold_gated_model_is_rejected_before_queueing(client, no_queue, monkeypatch):
    from backend.app.backends import local
    from backend.app.config import settings

    monkeypatch.setattr(settings, "local_image_model_flux", "black-forest-labs/FLUX.1-dev")
    monkeypatch.setattr(settings, "hf_token", "")
    monkeypatch.setattr(local, "_cache_status", lambda _model: ("absent", None))
    r = _local(client, prompt="gated", model_variant="flux")
    assert r.status_code == 409
    assert "HF_TOKEN" in r.json()["detail"]


def test_video_builder_still_snaps_what_stored_jobs_replay():
    from backend.app.routers.videos import build_params

    for requested, expected in ((50, 49), (24, 25), (999, 121)):
        assert build_params("t2v", {"prompt": "v", "num_frames": requested})["num_frames"] == expected
    p = build_params("t2v", {"prompt": "v", "fps": 99, "quality": "Draft"})
    assert p["fps"] == 30 and p["steps"] == 25  # clamped; Draft tier for video
    assert build_params("t2v", {"prompt": "v", "quality": "Custom", "steps": 33})["steps"] == 33


def _seed_asset(name: str, **meta) -> int:
    from backend.app.config import settings

    p = settings.images_dir / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(_png_bytes())
    a = db.add_asset("image", p, width=8, height=8, generator="local_image:txt2img",
                     meta={"prompt": "api test asset", **meta})
    assert a.id is not None
    return a.id


def test_assets_filters_and_actions(client):
    aid = _seed_asset("t_api_1.png", seed=11)
    assert client.post(f"/api/assets/{aid}/favorite", json={"favorite": True}).json()["ok"]
    assert client.post(f"/api/assets/{aid}/rating", json={"rating": 9}).json()["ok"]
    assert db.get_asset(aid).rating == 5  # clamped
    r = client.post(f"/api/assets/{aid}/tags", json={"tags": [" beach ", "", "x" ] + ["t"] * 30})
    assert len(r.json()["tags"]) <= 20 and "beach" in r.json()["tags"]

    items = client.get("/api/assets", params={"q": "api test asset", "favorite": True,
                                              "min_rating": 5, "kind": "image"}).json()["items"]
    assert any(i["id"] == aid for i in items)

    detail = client.get(f"/api/assets/{aid}").json()
    assert detail["url"].startswith("/files/images/")


def test_structured_human_grade_updates_the_quick_score_and_preserves_the_rubric(client):
    aid = _seed_asset("t_api_grade.png")
    r = client.post(f"/api/assets/{aid}/grade", json={
        "prompt_fidelity": 5,
        "visual_quality": 4,
        "notes": "hands need a retry",
    })
    body = r.json()
    assert r.status_code == 200 and body["ok"]
    # 5*.40 + 4*.60 = 4.4 -> the gallery's rounded quick score.
    assert body["rating"] == 4
    detail = client.get(f"/api/assets/{aid}").json()
    assert detail["grade"]["overall"] == pytest.approx(4.4, abs=1e-3)
    assert detail["grade"]["notes"] == "hands need a retry"

    invalid = client.post(f"/api/assets/{aid}/grade", json={
        "prompt_fidelity": 0, "visual_quality": 5,
    })
    assert invalid.status_code == 422


def test_assets_export_and_delete(client):
    aid = _seed_asset("t_api_2.png")
    r = client.post("/api/assets/export", json={"ids": [aid]})
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    assert "t_api_2.png" in zf.namelist()

    assert client.post("/api/assets/bulk-delete", json={"ids": [aid]}).json()["deleted"] == 1
    assert client.get(f"/api/assets/{aid}").status_code == 404


def test_models_and_presets_payloads(client):
    from backend.app.generators.registry import registry

    assert client.get("/api/models").json() == registry()
    p = client.get("/api/presets").json()
    for key in ("negative", "prompt", "style_profiles", "aspects", "quality_tiers", "hints", "user"):
        assert key in p
    assert "styles" not in p  # legacy flat list removed


def test_retried_generation_request_returns_the_original_job(client, no_queue):
    request_id = "request_retry_1234567890"
    body = {"kind": "image_local", "params": {"prompt": "only once"}, "request_id": request_id}
    first = client.post("/api/jobs", json=body)
    second = client.post("/api/jobs", json=body)
    assert first.status_code == second.status_code == 200
    assert first.json()["job_id"] == second.json()["job_id"]
    assert second.json()["duplicate"] is True
    job = db.job_for_request(request_id)
    assert job is not None and job.id == first.json()["job_id"]


def test_system_payload_shape(client):
    s = client.get("/api/system").json()
    assert "local_gpu" in s and "remote_gpu" in s and "models" in s
    assert s["remote_gpu"]["connected"] is False  # REMOTE_GPU_BASE_URL blanked in tests


def test_backend_diagnosis_payload_is_explicit_about_readiness(client):
    report = client.get("/api/backends")
    assert report.status_code == 200
    body = report.json()
    assert {item["id"] for item in body["backends"]} == {"local", "remote_gpu"}
    assert body["hardware"]["profile"]
    assert isinstance(body["credentials"]["hf_token_set"], bool)
    for backend in body["backends"]:
        for model in backend["models"]:
            assert model["status"] in {"ready", "partial", "absent", "unknown"}


def test_settings_model_inventory_comes_from_the_complete_catalogue(client):
    from backend.app.generators import variants

    models = client.get("/api/settings").json()["models"]
    ids = {item["id"] for item in models}
    assert {variants.repo_of(v) for v in variants.available("local")} <= ids
    assert {variants.repo_of(v) for v in variants.available("colab")} <= ids
    assert {model["lane"] for model in models} <= {"local", "remote_gpu"}
    assert all({"label", "id", "lane", "kind"} <= set(item) for item in models)


def test_local_generation_refuses_a_completed_cpu_only_probe(client, monkeypatch):
    from backend.app.backends import local

    monkeypatch.setattr(local, "_DEVICE", ("CPU only", 0.0))
    response = _local(client, prompt="hello")
    assert response.status_code == 503
    assert "CUDA GPU" in response.json()["detail"]


def test_image_edit_takes_several_sources(client, no_queue):
    first, second = _source("t_api_edit_a.png"), _source("t_api_edit_b.png", color=(0, 255, 0))
    r = _job(client, "image_edit", {"images": [first, second]}, prompt="merge them")
    assert r.status_code == 200, r.text
    assert len(db.get_job(r.json()["job_id"]).params["image_paths"]) == 2


def test_i2v_builder_keeps_a_last_frame():
    from backend.app.routers.videos import build_params

    p = build_params("i2v", {"prompt": "pan"}, ["/first.png"], "/last.png")
    assert p["image_path"] == "/first.png" and p["last_image_path"] == "/last.png"


def test_video_speed_mode_coupling():
    from backend.app.routers.videos import build_params

    p = build_params("t2v", {"prompt": "v", "speed_mode": True})
    assert p["steps"] <= 8 and p["guidance"] == 1.0 and p["negative_prompt"] == ""


def test_hunyuan_engine_relaxes_frame_rule():
    from backend.app.routers.videos import build_params

    p = build_params("t2v", {"prompt": "v", "engine": "hunyuan", "num_frames": 50})
    assert p["engine"] == "hunyuan" and p["num_frames"] == 50
    assert p["negative_prompt"] == ""  # Wan negative not applied to other engines


def test_local_quality_variant_steps():
    from backend.app.routers.images import common_params

    p = common_params({"prompt": "q", "model_variant": "quality"}, "image_local")
    assert p["steps"] == 28 and p["guidance"] == 4.0  # local_hq Standard tier
    assert common_params({"prompt": "q"}, "image_local")["steps"] == 9  # turbo default


def test_unknown_engine_normalized_before_frame_clamp():
    from backend.app.routers.videos import build_params

    # engine "foo" is coerced to wan, so it must get Wan's 4k+1 clamp too.
    p = build_params("t2v", {"prompt": "v", "engine": "foo", "num_frames": 50})
    assert p["engine"] == "wan" and p["num_frames"] == 49


def test_non_numeric_params_fall_back():
    from backend.app.routers.images import common_params

    p = common_params({"prompt": "p", "guidance": "abc", "strength": "zzz", "batch": "x",
                       "post_scale": 500}, "image_local")
    # The default local variant is Z-Image-Turbo, whose documented CFG is 0.
    assert p["guidance"] == 0.0 and p["strength"] == 0.6 and p["batch"] == 1
    assert p["post_scale"] in (2, 4)


def test_user_preset_validation(client):
    assert client.post("/api/presets/user", json={"name": "  ", "type": "prompt"}).status_code == 400
    assert client.post("/api/presets/user", json={"name": "x", "type": "bogus"}).status_code == 400
    r = client.post("/api/presets/user", json={"name": "x", "type": "prompt",
                                               "payload": {"text": "hello"}})
    assert r.status_code == 200 and r.json()["name"] == "x"


def test_loras_are_sanitized_before_they_are_persisted(client, no_queue, tmp_path, monkeypatch):
    """Job params are replayed verbatim on rerun, so a traversal path accepted
    here would be replayed too. Validation belongs at the router, not the handler."""
    from backend.app.config import settings

    d = tmp_path / "loras"
    d.mkdir()
    (d / "real.safetensors").write_bytes(b"x")
    monkeypatch.setattr(type(settings), "loras_dir", property(lambda self: d))

    from backend.app.routers.images import _common_params

    p = _common_params({
        "prompt": "x",
        "loras": [{"path": "real.safetensors", "weight": 0.5},
                  {"path": "../../etc/passwd", "weight": 1.0},
                  {"path": "missing.safetensors"}],
    }, "image_local")
    assert p["loras"] == [{"path": "real.safetensors", "weight": 0.5}]


def test_colab_jobs_never_carry_loras(client, no_queue):
    """The remote lane manages its own adapter; a picker value arriving from a
    stale draft must not be persisted as if it applied."""
    from backend.app.routers.images import _common_params

    p = _common_params({"prompt": "x", "loras": [{"path": "whatever.safetensors"}]}, "image_colab")
    assert p["loras"] == []


# --- outpainting -----------------------------------------------------------
def test_outpaint_builder_bounds_its_own_params():
    """direction and expand_pct reach the geometry directly, so a stored junk
    value is bounded by the builder; the job API refuses one before that."""
    from backend.app.routers.images import outpaint_extras

    params = outpaint_extras({}, {"direction": "sideways", "expand_pct": 9999})
    assert params["direction"] == "all"
    assert params["expand_pct"] == 100


def test_outpaint_requires_a_source_image(client, no_queue):
    r = _job(client, "outpaint", prompt="x")
    assert r.status_code == 400 and r.json()["field"] == "inputs.images"


# --- rerun of jobs stored by the removed multipart routes ------------------
def test_jobs_stored_by_the_removed_form_routes_still_rerun(client, no_queue, monkeypatch):
    """The params below are what POST /api/generate/image/inpaint and
    /api/generate/video/i2v stored before those routes were removed (captured
    from them, paths aside). Rerun replays them through the kind's handler."""
    from backend.app import operations
    from backend.app.config import settings
    from backend.app.routers import common

    queued: list[tuple[str, int, object]] = []

    async def record(kind, job_id, handler):
        queued.append((kind, job_id, handler))

    monkeypatch.setattr(common, "enqueue", record)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    upload = {}
    for name in ("up_a_0001.png", "up_m_0002.png", "up_a_0003.png", "up_b_0004.png"):
        upload[name] = settings.uploads_dir / name
        Image.new("RGB", (64, 48), "white").save(upload[name])
    stored = {
        "inpaint": {
            "_v": 1, "aspect": "Match input", "batch": 1, "combinatorial": False,
            "detail_prompt": "", "finish": "custom", "guidance": 0.0, "height": 672,
            "image_path": str(upload["up_a_0001.png"]), "inpaint_area": "masked area",
            "loras": [], "mask_blur": 4, "mask_grow": 4, "mask_padding": 64,
            "mask_path": str(upload["up_m_0002.png"]), "model_variant": "turbo",
            "negative_prompt": "", "post_detail": False, "post_face": False, "post_scale": 4,
            "post_upscale": False, "prompt": "replace the sky", "prompt_syntax": "literal",
            "quality": "Standard", "raw_prompt": "replace the sky", "sampler": "default",
            "seed": 5, "seed_mode": "increment", "speed_mode": False, "steps": 9,
            "strength": 0.6, "style_ids": [], "width": 896,
        },
        "i2v": {
            "_v": 1, "camera": "none", "engine": "wan", "fps": 20, "guidance": 5.0,
            "image_path": str(upload["up_a_0003.png"]),
            "last_image_path": str(upload["up_b_0004.png"]), "negative_prompt": "",
            "num_frames": 49, "orientation": "portrait", "post_interpolate": False,
            "prompt": "pan", "prompt_syntax": "literal", "quality": "Standard",
            "resolution": "720p", "seed": 9, "speed_mode": False, "steps": 40,
        },
    }
    for kind, params in stored.items():
        old = db.create_job(kind, params)
        db.mark_error(old.id, "test failure")
        r = client.post(f"/api/jobs/{old.id}/rerun?reseed=false")
        assert r.status_code == 200, r.text
        new = db.get_job(r.json()["job_id"])
        assert new.kind == kind and new.params == params
        assert queued[-1] == (kind, new.id, operations.handler(kind))


# --- trash -----------------------------------------------------------------
def test_delete_moves_to_trash_and_restore_brings_it_back(client, no_queue, tmp_path):
    """Deletion used to unlink immediately — one misclick on a multi-select and
    the files were gone. It is a state change now, reversible until purged."""
    from backend.app import db

    f = tmp_path / "t_trash.png"
    Image.new("RGB", (8, 8)).save(f)
    a = db.add_asset("image", f, generator="local_image:txt2img")

    assert client.delete(f"/api/assets/{a.id}").json()["ok"] is True
    assert client.get(f"/api/assets/{a.id}").status_code == 404      # gone from the gallery
    assert f.exists(), "soft delete must not touch the file"

    trash = client.get("/api/assets/trash").json()
    assert any(i["id"] == a.id for i in trash["items"])

    assert client.post("/api/assets/restore", json={"ids": [a.id]}).json()["restored"] == 1
    assert client.get(f"/api/assets/{a.id}").status_code == 200


def test_trashed_assets_disappear_from_search_and_stats(client, no_queue, tmp_path):
    from backend.app import db

    f = tmp_path / "t_hidden.png"
    Image.new("RGB", (8, 8)).save(f)
    a = db.add_asset("image", f, generator="local_image:txt2img")

    before = client.get("/api/assets").json()["total"]
    stats_before = client.get("/api/stats").json()
    client.delete(f"/api/assets/{a.id}")
    assert client.get("/api/assets").json()["total"] == before - 1
    stats_after = client.get("/api/stats").json()
    assert stats_after["images"] == stats_before["images"] - 1
    assert stats_after["today"] == stats_before["today"] - 1


def test_remote_gpu_url_validation_rejects_secret_exfiltration_targets():
    from fastapi import HTTPException

    from backend.app.routers.settings import _validated_remote_gpu_url

    assert _validated_remote_gpu_url("https://example.trycloudflare.com/") == \
        "https://example.trycloudflare.com"
    for bad in (
        "http://example.com", "https://localhost:8000", "https://127.0.0.1",
        "https://169.254.169.254/latest", "https://user:pass@example.com",
        "https://example.com?redirect=bad",
    ):
        with pytest.raises(HTTPException):
            _validated_remote_gpu_url(bad)


def test_remote_gpu_host_change_requires_a_fresh_secret(client, monkeypatch):
    from backend.app.config import settings
    from backend.app.routers import settings as settings_router

    saved: dict = {}
    monkeypatch.setattr(
        type(settings), "load_overrides",
        lambda _self: {
            "remote_gpu_base_url": "https://old.example",
            "remote_gpu_shared_secret": "existing-strong-secret",
        },
    )
    monkeypatch.setattr(
        type(settings), "effective_remote_gpu_url",
        property(lambda _self: "https://old.example"),
    )
    monkeypatch.setattr(
        type(settings), "save_overrides", lambda _self, value: saved.update(value)
    )

    async def healthy():
        return {"ok": True}

    monkeypatch.setattr(settings_router, "remote_gpu_health", healthy)
    rejected = client.post(
        "/api/settings", json={"remote_gpu_base_url": "https://new.example"}
    )
    assert rejected.status_code == 400
    accepted = client.post(
        "/api/settings",
        json={
            "remote_gpu_base_url": "https://new.example",
            "remote_gpu_shared_secret": "fresh-strong-secret",
        },
    )
    assert accepted.status_code == 200
    assert saved["remote_gpu_shared_secret"] == "fresh-strong-secret"


def test_metadata_reader_endpoint_is_prefill_only(client):
    from PIL.PngImagePlugin import PngInfo

    from backend.app.metadata import NATIVE_CHUNK, native_metadata_text

    info = PngInfo()
    info.add_text(NATIVE_CHUNK, native_metadata_text(
        {"prompt": "recover me", "seed": 77, "steps": 9}, "image_local"))
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "PNG", pnginfo=info)
    r = client.post("/api/metadata/read", files={"image": ("source.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert r.json()["params"]["prompt"] == "recover me"
    assert r.json()["params"]["seed"] == 77


def test_purge_is_the_only_thing_that_touches_the_filesystem(client, no_queue, tmp_path):
    from backend.app import db

    f = tmp_path / "t_purge.png"
    Image.new("RGB", (8, 8)).save(f)
    a = db.add_asset("image", f, generator="local_image:txt2img")

    client.delete(f"/api/assets/{a.id}")
    assert f.exists()
    assert client.post("/api/assets/trash/purge", json={"ids": [a.id]}).json()["purged"] == 1
    assert not f.exists()
    assert db.get_asset(a.id, include_deleted=True) is None


def test_purge_cannot_take_a_live_asset(client, no_queue, tmp_path):
    """It filters on deleted_at, so a wrong id is a no-op rather than data loss."""
    from backend.app import db

    f = tmp_path / "t_live.png"
    Image.new("RGB", (8, 8)).save(f)
    a = db.add_asset("image", f, generator="local_image:txt2img")

    assert client.post("/api/assets/trash/purge", json={"ids": [a.id]}).json()["purged"] == 0
    assert f.exists()
    assert db.get_asset(a.id) is not None


# --- saved searches --------------------------------------------------------
def test_a_gallery_search_can_be_saved_and_recalled(client, no_queue):
    """Reuses UserPreset rather than a new table — a saved search is a named
    payload that has to survive `clear_all()`, which is what UserPreset is."""
    payload = {"q": "lighthouse", "kind": "image", "min_rating": 4, "sort": "rating"}
    r = client.post("/api/presets/user",
                    json={"type": "search", "name": "Best lighthouses", "payload": payload})
    assert r.status_code == 200

    saved = client.get("/api/presets/user?type=search").json()
    mine = next(p for p in saved if p["name"] == "Best lighthouses")
    assert mine["payload"] == payload

    assert client.delete(f"/api/presets/user/{mine['id']}").json()["ok"] is True


def test_saved_searches_survive_clearing_the_gallery(client, no_queue, tmp_path):
    from backend.app import db

    client.post("/api/presets/user",
                json={"type": "search", "name": "Keeper", "payload": {"q": "x"}})
    f = tmp_path / "wipe.png"
    Image.new("RGB", (8, 8)).save(f)
    db.add_asset("image", f, generator="local_image:txt2img")

    db.clear_all()
    names = [p["name"] for p in client.get("/api/presets/user?type=search").json()]
    assert "Keeper" in names


def test_an_unknown_preset_type_is_still_rejected(client, no_queue):
    r = client.post("/api/presets/user", json={"type": "nonsense", "name": "n", "payload": {}})
    assert r.status_code == 400


# --- camera moves ----------------------------------------------------------
def test_camera_move_is_baked_into_the_stored_prompt(client, no_queue):
    """Applied at sanitisation time, not at send time: what is stored in the job
    is exactly what the model saw, so a rerun cannot drift and the gallery's
    "reuse prompt" carries the move with it."""
    from backend.app.routers.videos import _video_params

    p = _video_params({"prompt": "waves on rocks", "camera": "push_in", "seed": 1}, "t2v")
    assert p["camera"] == "push_in"
    assert p["prompt"].startswith("waves on rocks")
    assert "dolly push in" in p["prompt"]


def test_no_camera_move_leaves_the_prompt_alone(client, no_queue):
    from backend.app.routers.videos import _video_params

    for value in ("none", None, "not_a_move"):
        p = _video_params({"prompt": "waves on rocks", "camera": value, "seed": 1}, "t2v")
        assert p["prompt"] == "waves on rocks"
        assert p["camera"] == "none"


def test_camera_text_is_appended_cleanly():
    from backend.app.presets import apply_camera

    assert apply_camera("a lighthouse,", "orbit").count(",,") == 0
    assert apply_camera("", "orbit") == "camera orbits slowly around the subject"
    assert apply_camera("x", "none") == "x"


def test_every_camera_option_has_wording():
    """A move that resolved to empty text would be a control that does nothing."""
    from backend.app.presets import CAMERA_MOVES

    for key, text in CAMERA_MOVES.items():
        if key == "none":
            assert text == ""
        else:
            assert text and len(text) > 10, f"{key} has no usable wording"


# ---- media cache policy ---------------------------------------------------
def test_generated_media_is_cached_as_immutable(client):
    """Filenames carry a millisecond stamp and a counter, so a URL always means
    the same bytes. Without a policy the browser revalidates every thumbnail on
    every gallery scroll."""
    from backend.app.config import settings

    settings.thumbs_dir.mkdir(parents=True, exist_ok=True)
    f = settings.thumbs_dir / "cache_probe.jpg"
    f.write_bytes(b"\xff\xd8\xff\xe0jpeg-ish")
    try:
        r = client.get("/files/thumbs/cache_probe.jpg")
        assert r.status_code == 200
        cache = r.headers.get("cache-control", "")
        assert "immutable" in cache and "max-age=86400" in cache
    finally:
        f.unlink(missing_ok=True)


def test_a_missing_file_is_also_cached_briefly(client):
    """A thumbnail that does not exist will not exist a second later either."""
    r = client.get("/files/thumbs/definitely_not_here.jpg")
    assert r.status_code == 404
    assert "max-age=300" in r.headers.get("cache-control", "")


def test_api_responses_are_not_given_a_cache_policy(client):
    """Only /files is immutable. Job state must never be cached."""
    r = client.get("/api/jobs")
    assert "immutable" not in r.headers.get("cache-control", "")
