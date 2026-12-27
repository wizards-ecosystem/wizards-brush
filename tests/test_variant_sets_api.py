"""Variant Set archives, read-only recipes, and ordinary-job compatibility."""
from __future__ import annotations

import json
import re

import pytest
from PIL import Image

from backend.app import db
from backend.app.config import settings
from backend.app.models import JobStatus, VariantItem, VariantSet
from backend.app.routers import common
from backend.app.variant_sets import operations, store
from backend.app.variant_sets.recipe import RecipeError, RecipeSpec, compile_recipe, materialize
from tests.archived_variants import seed_variant_set


@pytest.fixture()
def enqueued(monkeypatch):
    calls: list[int] = []

    async def record(kind, job_id, handler):
        calls.append(job_id)

    monkeypatch.setattr(common, "enqueue", record)
    return calls


@pytest.fixture()
def source(client):
    settings.ensure_dirs()
    path = settings.images_dir / "variant-api-source.png"
    Image.new("RGB", (64, 64), (120, 130, 140)).save(path)
    return db.add_asset("image", path, width=64, height=64, generator="local_image:txt2img",
                        meta={"prompt": "src"})


def _edit(source_id, **stage):
    return {"sources": [source_id], "stages": [{
        "operation": "image_edit", "prompt": "Make it {{a}}",
        "axes": [{"name": "a", "values": ["x", "y"]}], **stage}]}


@pytest.mark.parametrize("stage, fragment", [
    ({"operation": "teleport"}, "not available here"),
    ({"prompt": "Make it {{colour}}"}, "unknown placeholder {{colour}}"),
    ({"prompt": "Make it {{a"}, "malformed placeholder"),
    ({"axes": [{"name": "a", "values": ["x", "X"]}]}, "both reduce to the identifier"),
    ({"axes": [{"name": "a", "values": ["x"]}, {"name": "A", "values": ["y"]}]}, "used twice"),
    ({"params": {"sampler": "euler"}}, "'sampler' is not a setting of this operation"),
    ({"params": {"seed": 5}}, "the set supplies it"),
    ({"params": {"quality": "Ludicrous"}}, "quality must be one of"),
    ({"params": {"guidance": "loud"}}, "guidance must be a number"),
    ({"params": {"guidance": 99}}, "between"),
    ({"naming": {"template": "{{a}}/../x"}}, "empty folder or file name"),
    ({"naming": {"prefix": "{{a}}"}}, "unknown placeholder"),
    ({"mask": "nothing"}, "does not use a mask"),
    ({"finishing": [{"processor": "sparkle"}]}, "unknown finishing processor"),
    ({"value_params": {"a": {"z": {"quality": "High"}}}}, "has no value 'z'"),
    ({"value_params": {"b": {"x": {"quality": "High"}}}}, "not an axis known at this stage"),
])
def test_archived_recipe_parser_rejects_invalid_stage(source, stage, fragment):
    with pytest.raises(RecipeError, match=re.escape(fragment)):
        compiled = compile_recipe(RecipeSpec.model_validate(_edit(source.id, **stage)),
                                  specs=operations.registry_specs())
        materialize(compiled, base_seed=0)


def test_legacy_recipe_compiler_enforces_cap(source, monkeypatch):
    monkeypatch.setattr(settings, "variant_max_combinations", 10)
    recipe = _edit(source.id, axes=[{"name": "a", "values": ["1", "2", "3"]},
                                    {"name": "b", "values": ["1", "2", "3", "4"]}],
                   prompt="{{a}} {{b}}")
    with pytest.raises(RecipeError, match="12 combinations; the limit is 10"):
        compile_recipe(RecipeSpec.model_validate(recipe), specs=operations.registry_specs())


def test_legacy_output_names_detect_collisions(source):
    recipe = _edit(source.id, axes=[{"name": "a", "values": ["x", "y"]},
                                    {"name": "b", "values": ["1", "2"]}],
                   prompt="{{a}} {{b}}", naming={"template": "{{a}}"})
    compiled = compile_recipe(RecipeSpec.model_validate(recipe), specs=operations.registry_specs())
    _, collisions = materialize(compiled, base_seed=0)
    assert set(collisions[0]) == {"x.png", "y.png"}


def test_capabilities_come_from_the_live_registry(client):
    caps = client.get("/api/variant-sets/capabilities").json()
    kinds = {op["kind"] for op in caps["operations"]}
    assert {"image_edit", "img2img", "inpaint", "image_local", "image_colab"} <= kinds
    assert "control_local" not in kinds          # ENABLE_CONTROLNET is off
    edit = next(op for op in caps["operations"] if op["kind"] == "image_edit")
    assert edit["max_sources"] == 3 and edit["lane"] == "remote"
    assert {p["name"] for p in caps["finishing"]} >= {"background_removal", "resize"}
    assert caps["cap"] == settings.variant_max_combinations
    assert "prompt" in caps["set_controlled"]


# ---- recipes ----------------------------------------------------------------------------------
def test_recipes_are_definitions_and_sets_keep_their_own_snapshot(client, enqueued, source):
    definition = {"sources": [], "stages": [{
        "operation": "image_edit", "prompt": "Make it {{a}}",
        "axes": [{"name": "a", "values": ["x", "y"]}]}]}
    saved = store.save_recipe("Two looks", "", definition)
    row = seed_variant_set({**definition, "sources": [source.id]}, recipe_id=saved.id)
    original = client.get(f"/api/variant-recipes/{saved.id}").json()["recipe"]
    assert original == definition
    edit = client.put(f"/api/variant-recipes/{saved.id}",
                      json={"name": "Two looks", "recipe": {"stages": []}})
    assert edit.status_code == 410
    snapshot = client.get(f"/api/variant-sets/{row.id}").json()["recipe"]
    assert snapshot["stages"][0]["prompt"] == "Make it {{a}}"
    assert snapshot["sources"] == [source.id]
    assert isinstance(snapshot["seed"]["value"], int) and snapshot["seed"]["value"] >= 0
    assert client.get(f"/api/variant-recipes/{saved.id}").json()["recipe"] == original


# ---- backward compatibility ---------------------------------------------------------------------
def test_job_status_keeps_exactly_five_values():
    assert [s.value for s in JobStatus] == ["queued", "running", "done", "error", "canceled"]


def test_ordinary_jobs_are_unchanged(client, no_queue):
    r = client.post("/api/jobs", json={"kind": "image_local", "params": {"prompt": "cat"}})
    params = db.get_job(r.json()["job_id"]).params
    assert "variant" not in params and "finish_steps" not in params
    assert db.get_job(r.json()["job_id"]).group_id is None


def test_ordinary_asset_metadata_has_no_variant_key():
    meta = common.image_meta({"prompt": "p"}, Image.new("RGB", (8, 8)), prompt="p", seed=1)
    assert "variant" not in meta


def test_combinatorial_prompts_still_fan_out_as_before(client, no_queue):
    combo = client.post("/api/jobs", json={"kind": "image_local", "params": {
        "prompt": "a {red|blue} car", "combinatorial": True}}).json()
    assert len(combo["job_ids"]) == 2


def test_clear_all_removes_runs_but_keeps_recipes(client, enqueued, source):
    store.save_recipe("Keep me", "", _edit(source.id))
    made = seed_variant_set(_edit(source.id))
    db.clear_all()
    assert store.get_set(made.id) is None
    assert store.items_for_set(made.id) == []
    assert any(r.name == "Keep me" for r in store.list_recipes())


def test_history_pruning_keeps_jobs_a_set_points_at(client, enqueued, source):
    made = seed_variant_set(_edit(source.id))
    item = store.items_for_set(made.id)[0]
    db.set_job_status(item.job_id, JobStatus.error)
    db.prune_job_history(keep=0)
    assert db.get_job(item.job_id) is not None


def test_tables_are_separate_from_jobs():
    """No column was added to job; child identity lives on the item."""
    assert "variant" not in " ".join(c.name for c in db.Job.__table__.columns)
    assert {"set_id", "job_id", "key"} <= {c.name for c in VariantItem.__table__.columns}
    assert "group_id" in {c.name for c in VariantSet.__table__.columns}


# ---- the API as a client meets it ---------------------------------------------------------
def test_detail_carries_the_recipe_snapshot_and_items_page(client, enqueued, source):
    set_id = seed_variant_set(
        _edit(source.id, axes=[{"name": "a", "values": ["x", "y", "z"]}])).id
    detail = client.get(f"/api/variant-sets/{set_id}").json()
    assert detail["recipe"]["stages"][0]["prompt"] == "Make it {{a}}"
    assert detail["recipe"]["seed"]["value"] >= 0, "the snapshot records the seed that ran"
    assert "created" not in detail
    summary = client.get(f"/api/variant-sets/{set_id}", params={"items": False}).json()
    assert "items" not in summary and summary["recipe"] == detail["recipe"]
    page = client.get(f"/api/variant-sets/{set_id}/items",
                      params={"limit": 2, "offset": 1}).json()
    assert [i["key"] for i in page] == ["a=y", "a=z"]
    assert "params" not in page[0], "params are for single-item reads"
    listed = next(s for s in client.get("/api/variant-sets").json() if s["id"] == set_id)
    assert "recipe" not in listed and "items" not in listed and "created" not in listed


def test_wait_returns_when_the_set_settles(client, enqueued, source):
    set_id = seed_variant_set(_edit(source.id)).id
    running = client.get(f"/api/variant-sets/{set_id}/wait", params={"timeout": 0}).json()
    assert running["settled"] is False and running["set"]["status"] == "active"
    assert "items" not in running["set"]
    client.post(f"/api/variant-sets/{set_id}/cancel")
    settled = client.get(f"/api/variant-sets/{set_id}/wait",
                         params={"timeout": 5, "items": True}).json()
    assert settled["settled"] is True and settled["set"]["status"] == "canceled"
    assert len(settled["set"]["items"]) == 2
    assert client.get("/api/variant-sets/999999/wait").status_code == 404


# ---- the Remote GPU's live state ------------------------------------------------------------
def test_item_params_do_not_reveal_where_the_app_lives(client, enqueued, source):
    from backend.app.config import ROOT

    set_id = seed_variant_set(_edit(source.id)).id
    item = client.get(f"/api/variant-sets/{set_id}").json()["items"][0]
    detail = client.get(f"/api/variant-sets/{set_id}/items/{item['id']}").json()
    paths = detail["params"]["image_paths"]
    assert paths and not any(p.startswith("/") for p in paths)
    assert str(ROOT) not in json.dumps(detail)
