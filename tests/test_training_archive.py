import json
import struct
import uuid
from datetime import UTC, datetime
from pathlib import Path

import anyio
import pytest
from mcp import Client
from PIL import Image

from backend.app import db, queue, references
from backend.app.agent import mcp_server
from backend.app.backends import local
from backend.app.config import settings
from backend.app.models import JobStatus, TrainingRun
from backend.app.remote import host
from backend.app.resources import catalogue
from backend.app.training import KIND, adapters, hosted, storage


def _old_run(job_id, token, **fields):
    with db.session() as session:
        row = TrainingRun(token=token, set_id=1, set_revision=1, family="flux2",
                          base_model="legacy/base", target_model="legacy/target",
                          job_id=job_id, **fields)
        session.add(row)
        session.commit()
        session.refresh(row)
        return int(row.id or 0)


def _training_message(action, **fields):
    return _tool("training", {"action": action, **fields})


def test_old_jobs_neither_resume_nor_reconcile(client):
    queued = db.create_job(KIND, {"run_id": 1})
    running = db.create_job(KIND, {"run_id": 2, "device": "remote"})
    db.set_job_status(int(running.id or 0), JobStatus.running)
    db.update_job(int(running.id or 0), remote_client_id="old-training")
    run_id = _old_run(queued.id, "a" * 24)
    db.reconcile_orphans()
    anyio.run(queue.resume_queued)
    assert all(row[0] != running.id for row in db.remote_orphans())
    assert db.get_job(queued.id).status == JobStatus.queued.value
    assert db.get_job(running.id).status == JobStatus.running.value
    assert client.get(f"/api/training-runs/{run_id}").json()["job"]["id"] == queued.id
    assert _training_message("get", run_id=run_id).structured_content["job_id"] == queued.id
    for path in ("/api/reference-sets/1/training/plan", "/api/reference-sets/1/training",
                 f"/api/training-runs/{run_id}/resume", f"/api/jobs/{queued.id}/rerun",
                 f"/api/jobs/{queued.id}/replay", f"/api/jobs/{queued.id}/cancel"):
        response = client.post(path, json={})
        assert response.status_code == 410
        assert response.json()["code"] == "training_retired"
    for action in ("plan", "start", "resume", "cancel"):
        answer = _training_message(action, run_id=run_id, character=1)
        assert answer.is_error and answer.structured_content["code"] == "training_retired"
    assert all(entry["kind"] != KIND for entry in client.get("/api/jobs/kinds").json())
    assert KIND not in host.runnable_kinds()


def test_privacy_purge_still_removes_legacy_run_files(client):
    source = settings.uploads_dir / "privacy-training.png"
    source.write_bytes(b"not read during purge")
    asset = db.add_asset("image", source, width=2, height=2)
    token = "b" * 24
    run_id = _old_run(None, token, status="done",
                      manifest_json=json.dumps({"items": [{"asset_id": asset.id, "role": "train"}]}))
    sensitive = storage.run_dir(token) / "dataset"
    sensitive.mkdir(parents=True)
    (sensitive / "copied.png").write_bytes(b"private reference")
    checkpoints = storage.checkpoint_dir(token)
    checkpoints.mkdir(parents=True)
    (checkpoints / "step-000001.safetensors").write_bytes(b"fixture")
    db.delete_assets([asset.id])
    assert db.purge_deleted([asset.id]) == 1
    assert not sensitive.exists() and not checkpoints.exists()
    response = client.get(f"/api/training-runs/{run_id}")
    assert response.status_code == 200 and response.json()["metrics"]["files_removed"]


def test_legacy_host_adapter_can_be_read_and_explicitly_released(client):
    key, token = "c" * 24, "d" * 24
    job = db.create_job(KIND, {"training": {"key": key}}, request_id=host.request_id_for(key))
    job_id = int(job.id or 0)
    db.set_job_status(job_id, JobStatus.done)
    _old_run(job_id, token, request_id="client-run:" + key, status="done", chosen_step=1)
    path = storage.checkpoint_file(token, 1)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"saved checkpoint")
    host.sweep(now=datetime.now(UTC).timestamp() + host.TTL_SECONDS * 2, force=True)
    assert host.view(db.get_job(job_id), 0)["training"]["adapter"]["size"] == path.stat().st_size
    assert hosted.adapter_file(key).read_bytes() == b"saved checkpoint"
    assert hosted.release(key) == {"released": True, "found": True}
    assert hosted.adapter_file(key) is None and not path.exists()


def _safetensors(path: Path, keys: list[str]) -> None:
    header: dict = {"__metadata__": {"modelspec.architecture": "flux2/lora", "fixture": path.stem}}
    for n, key in enumerate(keys):
        header[key] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [4 * n, 4 * n + 4]}
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4 * len(keys))


FLUX2_KEYS = ["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight",
              "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_B.weight",
              "transformer.transformer_blocks.0.attn.to_q.lora_A.weight"]


def _tool(name: str, args: dict):
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool(name, args)

    return anyio.run(run)


def _tool_ok(name: str, args: dict) -> dict:
    result = _tool(name, args)
    assert result.is_error is False, result.content
    return result.structured_content


@pytest.fixture()
def trained(client, monkeypatch):
    monkeypatch.setattr(local, "unavailable_reason", lambda: "")
    token = uuid.uuid4().hex[:12]
    path = storage.trained_dir() / f"archive-{token}.safetensors"
    _safetensors(path, FLUX2_KEYS)
    path.with_suffix(".json").write_text(json.dumps({"variants": ["klein"]}))
    digest = catalogue.sha256_file(path)
    assert digest is not None
    resource = catalogue.register_file(
        path, digest, location=catalogue.location_for("loras", path),
        stat=path.stat(), original_name=path.name,
    )
    ref = settings.images_dir / f"archive-{token}.png"
    Image.new("RGB", (32, 32)).save(ref)
    asset = db.add_asset("image", ref, width=32, height=32)
    found = references.create(f"Archive {token}", {
        "roles": [{"role": "identity", "entries": [{"asset_id": asset.id}]}],
        "profile": {"adapters": [
            {"resource": resource.id, "family": "flux2", "scale": 1.25, "trigger": "zqarchive"},
        ]},
    }, kind="character")
    [usable] = adapters.for_profile(found["id"], "flux2")
    yield {"set_id": found["id"], "trigger": usable["trigger"], "path": usable["path"],
           "name": path.stem, "character": found["name"]}
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def _turn(set_id: int, **settings) -> dict:
    body: dict = {"dry_run": True, "text": "walking on a pier at dusk",
                  "intent": {"operation": "generate",
                             "references": {"identity": {"reference_set": set_id}}}}
    if settings:
        body["state"] = {"settings": settings}
    return _tool_ok("turn", {"body": body})["compiled"]


def _decision(compiled: dict, code: str) -> str:
    [found] = [d["message"] for d in compiled["decisions"] if d["code"] == code]
    return found


def test_a_turn_with_the_character_applies_its_adapter_and_trigger(trained):
    compiled = _turn(trained["set_id"])
    [job_body] = compiled["jobs"]
    assert job_body["kind"] == "image_edit_local"
    assert job_body["inputs"]["references"]["identity"]["reference_set"] == trained["set_id"]
    assert job_body["params"]["loras"] == [{"path": trained["path"], "weight": 1.25}]
    prompt = f"{trained['trigger']} walking on a pier at dusk"
    assert job_body["params"]["prompt"] == prompt and compiled["prompt"]["text"] == prompt
    assert _decision(compiled, "adapter_applied") == (
        f"Applied adapter {trained['name']} at 1.25 for {trained['character']}; its trigger "
        f"{trained['trigger']} was added to the front of the prompt.")


def test_a_turn_sent_to_the_remote_device_keeps_the_kind_the_adapter_fits(trained):
    """Both edit kinds run on a session host. The one whose model takes the
    character's adapter is used, with the adapter; switching the adapters off
    returns the choice to the device's own kind."""
    compiled = _turn(trained["set_id"], backend="remote")
    [job_body] = compiled["jobs"]
    assert job_body["kind"] == "image_edit_local" and job_body["params"]["device"] == "remote"
    assert job_body["params"]["loras"] == [{"path": trained["path"], "weight": 1.25}]
    assert _decision(compiled, "device_remote") == (
        f"image_edit_local runs the model {trained['character']}'s adapter is for, and "
        "image_edit does not, so image_edit_local runs on the connected session host with "
        "device remote.")
    assert "Applied adapter" in _decision(compiled, "adapter_applied")
    plain = _turn(trained["set_id"], backend="remote", character_adapters=False)
    assert plain["jobs"][0]["kind"] == "image_edit"


def test_the_off_switch_leaves_the_adapter_out_but_keeps_the_references(trained):
    compiled = _turn(trained["set_id"], character_adapters=False)
    [job_body] = compiled["jobs"]
    assert "loras" not in job_body["params"]
    assert job_body["params"]["prompt"] == "walking on a pier at dusk"
    assert job_body["inputs"]["references"]["identity"]["reference_set"] == trained["set_id"]
    assert "character_adapters is false" in _decision(compiled, "adapter_off")
    assert not [u for u in compiled["unused"] if "character_adapters" in u["field"]]
    bad = _tool("turn", {"body": {"dry_run": True, "text": "x", "state": {
        "settings": {"character_adapters": "no"}}, "intent": {
        "operation": "generate", "references": {"identity": {"reference_set": trained["set_id"]}}}}})
    assert bad.is_error and bad.structured_content["code"] == "invalid_type"
    assert bad.structured_content["field"] == "state.settings.character_adapters"


def test_another_model_family_leaves_the_adapter_out_and_names_the_setting(trained, monkeypatch):
    from backend.app import sessions

    monkeypatch.setattr(sessions, "_local_model", lambda kind, params: {
        "variant": "other", "family": "qwenimage",
        "options": [{"variant": "other", "family": "qwenimage"},
                    {"variant": "klein", "family": "flux2"}]})
    compiled = _turn(trained["set_id"])
    assert "loras" not in compiled["jobs"][0]["params"]
    message = _decision(compiled, "adapter_not_applied")
    assert "runs the other model (qwenimage)" in message
    assert "not changed to fit an adapter" in message
    assert "Set state.settings.model_variant to klein to use it." in message


def test_an_adapter_file_that_is_gone_is_left_out_with_the_reason(trained):
    path = settings.loras_dir / trained["path"]
    path.unlink()
    compiled = _turn(trained["set_id"])
    assert "loras" not in compiled["jobs"][0]["params"]
    assert "no longer installed" in _decision(compiled, "adapter_not_applied")


def test_the_stored_job_and_its_rerun_carry_the_adapter(trained, no_queue):
    sent = _tool_ok("turn", {"wait": False, "body": {
        "text": "walking on a pier at dusk", "intent": {
            "operation": "generate", "references": {"identity": {"reference_set": trained["set_id"]}}}}})
    [first] = sent["jobs"]
    stored = db.get_job(first["id"])
    entry = {"path": trained["path"], "weight": 1.25}
    assert stored.params["loras"] == [entry]
    assert stored.params["prompt"].startswith(trained["trigger"] + " ")
    again = _tool_ok("job", {"job_id": first["id"], "action": "retry"})
    rerun = db.get_job(int(again["job_id"]))
    assert rerun.id != stored.id and rerun.params["loras"] == [entry]
    assert rerun.params["prompt"] == stored.params["prompt"]


def test_a_turn_with_the_characters_adapter_details_its_small_faces(trained, no_queue):
    compiled = _turn(trained["set_id"])
    params = compiled["jobs"][0]["params"]
    assert (params["finish"], params["post_detail"], params["detail_faces"]) == (
        "custom", True, "small")
    assert (params["post_face"], params["post_upscale"]) == (False, False)
    message = _decision(compiled, "face_detail_on")
    assert "adapter and identity references" in message
    assert "state.settings.face_detail to false" in message

    sent = _tool_ok("turn", {"wait": False, "body": {
        "text": "walking on a pier at dusk", "intent": {
            "operation": "generate", "references": {"identity": {"reference_set": trained["set_id"]}}}}})
    stored = db.get_job(sent["jobs"][0]["id"])
    assert (stored.params["post_detail"], stored.params["detail_faces"]) == (True, "small")
    again = _tool_ok("job", {"job_id": stored.id, "action": "retry"})
    rerun = db.get_job(int(again["job_id"]))
    assert (rerun.params["post_detail"], rerun.params["detail_faces"]) == (True, "small")


def test_face_detail_keeps_an_upscale_and_has_an_off_switch(trained):
    params = _turn(trained["set_id"], finish="upscale")["jobs"][0]["params"]
    assert (params["finish"], params["post_detail"], params["post_upscale"]) == (
        "custom", True, True)

    compiled = _turn(trained["set_id"], face_detail=False)
    assert "post_detail" not in compiled["jobs"][0]["params"]
    assert "face_detail is false" in _decision(compiled, "face_detail_off")
    assert not [u for u in compiled["unused"] if "face_detail" in u["field"]]

    photoreal = _turn(trained["set_id"], finish="photoreal")
    assert "post_detail" not in photoreal["jobs"][0]["params"]
    assert "finish is photoreal" in _decision(photoreal, "face_detail_not_applied")

    bad = _tool("turn", {"body": {"dry_run": True, "text": "x", "state": {
        "settings": {"face_detail": "no"}}, "intent": {
        "operation": "generate", "references": {"identity": {"reference_set": trained["set_id"]}}}}})
    assert bad.is_error and bad.structured_content["field"] == "state.settings.face_detail"


def test_no_adapter_means_no_automatic_face_detail(trained):
    compiled = _turn(trained["set_id"], character_adapters=False)
    assert "post_detail" not in compiled["jobs"][0]["params"]
    assert not [d for d in compiled["decisions"] if d["code"].startswith("face_detail")]
