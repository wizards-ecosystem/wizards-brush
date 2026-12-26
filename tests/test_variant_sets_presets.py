"""Archived Variant Sets retain the preset revision they ran."""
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
from backend.app.variant_sets import store
from tests.archived_variants import seed_variant_set

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "studio" / "presets.json").read_text())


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
    from backend.app.routers import images

    monkeypatch.setattr(local, "unavailable_reason", lambda: "")
    monkeypatch.setattr(images, "require_local_gpu", lambda: None)
    monkeypatch.setattr(images, "require_model_access", lambda params: None)


def _preset(client, case="no_lora", **changes) -> dict:
    doc = copy.deepcopy(FIXTURES[case])
    doc.pop("id", None)
    doc.pop("revision", None)
    doc["name"] = f"{doc['name']} {uuid.uuid4().hex[:6]}"
    if case == "no_lora":
        doc["model"] = {"resource": model_resource_id(settings.local_image_model)}
    doc["prompt"] = {"template": "{{prompt}}, watercolor", "negative": "blurry"}
    doc["settings"] = {"quality": "High", "aspect": "1:1"}
    doc.update(changes)
    response = client.post("/api/studio/presets", json=doc)
    assert response.status_code == 200, response.text
    return response.json()


def _recipe(preset_id, revision=None, **stage):
    return {"stages": [{
        "preset": {"id": preset_id, **({"revision": revision} if revision else {})},
        "prompt": "a {{pose}} fox", "axes": [{"name": "pose", "values": ["sitting", "running"]}],
        **stage}], "seed": {"mode": "per_variant", "value": 5}}


def test_archived_set_keeps_its_pinned_revision_after_a_preset_changes(client, enqueued, local_ready):
    preset = _preset(client)
    frozen = _recipe(preset["id"], revision=preset["revision"], operation="image_local",
                     negative_prompt=preset["definition"]["prompt"]["negative"],
                     params=preset["definition"]["settings"])
    stage = frozen["stages"][0]
    stage["prompt"] = preset["definition"]["prompt"]["template"].replace("{{prompt}}", stage["prompt"])
    stage["preset"]["definition_hash"] = preset["definition_hash"]
    row = seed_variant_set(frozen, name="foxes")
    assert len(enqueued) == 2
    first = db.get_job(enqueued[0])
    assert first.kind == "image_local" and first.params["prompt"].endswith(", watercolor")
    assert first.params["quality"] == "High"
    before = client.get(f"/api/variant-sets/{row.id}").json()["recipe"]
    revision = before["stages"][0]["preset"]
    assert revision["revision"] == 1 and revision["definition_hash"] == preset["definition_hash"]

    edited = copy.deepcopy(preset["definition"])
    edited["prompt"]["template"] = "{{prompt}}, oil paint"
    response = client.put(f"/api/studio/presets/{preset['id']}",
                          json={"definition": edited, "base_revision": 1})
    assert response.status_code == 200, response.text
    snapshot = client.get(f"/api/variant-sets/{row.id}").json()["recipe"]
    assert snapshot == before
    assert snapshot["stages"][0]["prompt"] == "a {{pose}} fox, watercolor"


def test_archived_saved_recipe_preserves_an_unpinned_preset(client, local_ready):
    preset = _preset(client)
    recipe = _recipe(preset["id"])
    saved = store.save_recipe("Archived foxes", "", recipe)
    response = client.get(f"/api/variant-recipes/{saved.id}")
    assert response.status_code == 200, response.text
    assert response.json()["recipe"] == recipe
