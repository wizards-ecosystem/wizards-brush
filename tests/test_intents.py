"""The intent compiler: a turn's intent and state made into jobs, with every choice said.

The rules are driven through `intents.compile` with a fake context and no
database; the owner's scenario (a character and an outfit, a picture, then
"six more of the same person in the same clothes") runs end to end through
the sessions API with the queue stubbed.
"""
from __future__ import annotations

import typing
import uuid
from collections.abc import Collection

import pytest
from PIL import Image
from sqlmodel import select

from backend.app import db, intents, operations, references, sessions
from backend.app.config import settings
from backend.app.intents import Context
from backend.app.models import Turn
from backend.app.problems import RequestError
from backend.app.sessions import Intent, State, StateChange

CONTROLS = {
    "image_local": {"prompt", "batch", "aspect", "seed", "steps", "combinatorial"},
    "image_colab": {"prompt", "batch", "aspect", "seed", "steps", "combinatorial"},
    "image_edit_local": {"prompt", "batch", "aspect", "seed"},
    "image_edit": {"prompt", "seed", "input_fidelity"},
    "inpaint": {"prompt", "batch", "strength", "seed"},
    "inpaint_remote": {"prompt", "strength", "seed"},
    "outpaint": {"prompt", "batch", "direction", "seed"},
    "upscale": {"scale"},
    "matte": {"mode"},
}
CHARACTER = {"reference_set": 7, "revision": 2}
OUTFIT = {"reference_set": 9, "revision": 1}


REMOTE_DEFAULT = frozenset(kind for kind in CONTROLS
                           if operations.executor(kind).backend == "remote")


def _context(down: dict[str, str] | None = None, *, target_prompt: str | None = None,
             ancestor: str | None = None,
             hosted: Collection[str] = REMOTE_DEFAULT) -> Context:
    """`down` says why a kind cannot run on this machine; `hosted` is what the
    session host runs (by default the kinds that default to it)."""
    return Context(unavailable=lambda kind: (down or {}).get(kind),
                   controls=lambda kind: CONTROLS[kind],
                   target_prompt=lambda asset: target_prompt, ancestor_prompt=ancestor,
                   host_runs=lambda kind: kind in hosted)


def _compile(intent: dict, state: dict | None = None, *, change: dict | None = None,
             text: str = "", context: Context | None = None) -> intents.Compiled:
    return intents.compile(Intent.model_validate(intent), State.model_validate(state or {}),
                           context or _context(), text=text,
                           change=StateChange.model_validate(change or {}))


def _refused(intent: dict, state: dict | None = None, **kwargs) -> RequestError:
    with pytest.raises(RequestError) as excinfo:
        _compile(intent, state, **kwargs)
    return excinfo.value


def _codes(compiled: intents.Compiled) -> list[str]:
    return [d["code"] for d in compiled.decisions]


def _unused(compiled: intents.Compiled) -> dict[str, str]:
    return {u["field"]: u["reason"] for u in compiled.unused}


# ---- operations -------------------------------------------------------------------------------
def test_generate_without_references_is_text_to_image_with_count_as_batch():
    compiled = _compile({"operation": "generate", "count": 4}, text="a lighthouse at dusk")
    assert compiled.jobs == [{"kind": "image_local", "inputs": {},
                              "params": {"prompt": "a lighthouse at dusk", "batch": 4}}]
    assert compiled.backend == "local"
    assert compiled.backend_reason == ("No backend was asked for, and the local GPU can run "
                                       "image_local.")
    assert (compiled.prompt, compiled.prompt_source) == ("a lighthouse at dusk", "text")
    assert _codes(compiled) == ["prompt_from_text"]
    assert compiled.unused == []


def test_intent_prompt_beats_text_and_is_not_a_decision():
    compiled = _compile({"operation": "generate", "prompt": "a red door"}, text="hmm, a door")
    assert compiled.jobs[0]["params"] == {"prompt": "a red door"}
    assert compiled.prompt_source == "intent.prompt" and compiled.decisions == []


def test_generate_with_bound_roles_is_a_reference_edit_without_a_base():
    compiled = _compile({"operation": "generate", "count": 2},
                        {"references": {"identity": CHARACTER, "outfit": [51, 52]}},
                        text="she reads in a cafe")
    [job] = compiled.jobs
    assert job["kind"] == "image_edit_local"
    assert job["inputs"] == {"references": {"identity": CHARACTER, "outfit": [51, 52]}}
    assert job["params"] == {"prompt": "she reads in a cafe", "batch": 2}
    assert "generate_with_references" in _codes(compiled)


def test_edit_sends_the_target_as_base_with_the_bound_references():
    compiled = _compile({"operation": "edit", "target": 40},
                        {"references": {"identity": CHARACTER}}, text="make the jacket red")
    [job] = compiled.jobs
    assert job["kind"] == "image_edit_local"
    assert job["inputs"] == {"images": [40], "references": {"identity": CHARACTER}}
    assert "references_from_state" in _codes(compiled)
    plain = _compile({"operation": "edit", "target": 40}, text="make the jacket red")
    assert plain.jobs[0]["inputs"] == {"images": [40]}


def test_variations_keep_bound_roles_and_never_send_the_target_as_base():
    compiled = _compile(
        {"operation": "variations", "target": 88, "count": 6, "keep": ["identity", "outfit"]},
        {"references": {"identity": CHARACTER, "outfit": OUTFIT}},
        text="Keep the same character and outfit. Give me six more photographs",
        context=_context(target_prompt="she reads in a cafe"))
    [job] = compiled.jobs
    assert job == {"kind": "image_edit_local",
                   "inputs": {"references": {"identity": CHARACTER, "outfit": OUTFIT}},
                   "params": {"prompt": "she reads in a cafe", "batch": 6}}
    assert compiled.prompt_source == "target"
    assert _codes(compiled) == ["target_not_base", "prompt_from_target"]


def test_a_kept_role_with_no_binding_comes_from_the_target_and_unkept_roles_are_dropped():
    compiled = _compile(
        {"operation": "variations", "target": 88, "count": 3, "keep": ["identity"],
         "references": {"scene": [70]}},
        {"references": {"pose": [60], "scene": [70]}},
        context=_context(target_prompt="a knight"))
    assert compiled.jobs[0]["inputs"] == {"references": {"identity": [88], "scene": [70]}}
    assert _codes(compiled) == ["identity_from_target", "roles_not_kept", "target_not_base",
                                "prompt_from_target"]
    assert compiled.decisions[0]["message"] == (
        "No identity is bound, so the target image is used as the identity reference.")
    assert "Pose is bound but not kept" in compiled.decisions[1]["message"]
    assert compiled.field_for("inputs.references.identity") == "intent.target"
    assert compiled.field_for("inputs.references.scene") == "intent.references.scene"


def test_variations_that_keep_nothing_are_text_to_image_from_the_targets_prompt():
    compiled = _compile({"operation": "variations", "target": 88, "count": 2},
                        context=_context(target_prompt="a knight"))
    assert compiled.jobs == [{"kind": "image_local", "inputs": {},
                              "params": {"prompt": "a knight", "batch": 2}}]
    assert "nothing_kept" in _codes(compiled)


def test_a_variation_prompt_comes_from_the_intent_then_the_target_then_an_ancestor():
    base = {"operation": "variations", "target": 88, "keep": ["identity"]}
    given = _compile({**base, "prompt": "at night"}, text="more",
                     context=_context(target_prompt="a knight"))
    assert (given.prompt, given.prompt_source) == ("at night", "intent.prompt")
    earlier = _compile(base, text="more", context=_context(ancestor="a knight, earlier"))
    assert (earlier.prompt, earlier.prompt_source) == ("a knight, earlier", "ancestor")
    assert "prompt_from_ancestor" in _codes(earlier)
    error = _refused(base, text="more")
    assert (error.code, error.field) == ("missing_input", "intent.prompt")


@pytest.mark.parametrize("operation,kind", [("upscale", "upscale"),
                                            ("remove_background", "matte"),
                                            ("outpaint", "outpaint")])
def test_tools_and_outpaint_take_the_target_and_list_what_they_cannot_use(operation, kind):
    compiled = _compile({"operation": operation, "target": 40, "keep": ["identity"]},
                        {"references": {"identity": CHARACTER}, "settings": {"aspect": "3:4"}})
    [job] = compiled.jobs
    assert job["kind"] == kind and job["inputs"] == {"images": [40]}
    unused = _unused(compiled)
    assert "takes no references" in unused["state.references.identity"]
    assert "intent.keep" in unused
    if kind != "outpaint":
        assert unused["state.settings.aspect"] == f"{kind} has no aspect setting."


def test_a_tool_lists_a_prompt_it_cannot_take_and_refuses_a_count():
    compiled = _compile({"operation": "upscale", "target": 40, "prompt": "sharper"})
    assert _unused(compiled) == {"intent.prompt": "upscale takes no prompt."}
    assert "prompt" not in compiled.jobs[0]["params"]
    error = _refused({"operation": "upscale", "target": 40, "count": 2})
    assert (error.code, error.field) == ("invalid_request", "intent.count")


def test_inpaint_needs_a_mask_and_sends_it():
    error = _refused({"operation": "inpaint", "target": 40}, text="remove the cup")
    assert (error.code, error.field) == ("missing_input", "intent.mask")
    assert "box" in error.suggestions[0] and "region_mask" in error.suggestions[1]
    compiled = _compile({"operation": "inpaint", "target": 40, "mask": 41},
                        text="remove the cup")
    assert compiled.jobs[0] == {"kind": "inpaint", "inputs": {"images": [40], "mask": 41},
                                "params": {"prompt": "remove the cup"}}
    assert compiled.field_for("inputs.mask") == "intent.mask"
    elsewhere = _compile({"operation": "generate", "mask": 41}, text="x")
    assert "intent.mask" in _unused(elsewhere)


@pytest.mark.parametrize("intent,code,field", [
    ({"operation": "other"}, "not_compilable", "intent.operation"),
    ({"operation": "edit"}, "missing_input", "intent.target"),
    ({"operation": "variations"}, "missing_input", "intent.target"),
    ({"operation": "upscale"}, "missing_input", "intent.target"),
    ({"operation": "generate"}, "missing_input", "intent.prompt"),
])
def test_refusals_name_the_intent_field(intent, code, field):
    error = _refused(intent)
    assert (error.status_code, error.code, error.field) == (400, code, field)


def test_roles_no_edit_model_takes_are_unused_not_invented():
    compiled = _compile({"operation": "generate", "keep": ["lighting"]},
                        {"references": {"lighting": [3], "composition": [4], "base": [5]}},
                        text="a portrait")
    assert compiled.jobs[0]["kind"] == "image_local"
    unused = _unused(compiled)
    assert set(unused) == {"state.references.lighting", "state.references.composition",
                           "state.references.base", "intent.keep"}
    assert "No edit model takes a lighting image" in unused["state.references.lighting"]


def test_an_unbound_kept_role_is_unused_for_generate_and_carried_by_an_edits_base():
    generated = _compile({"operation": "generate", "keep": ["outfit"]}, text="x")
    assert "Nothing is bound to outfit" in _unused(generated)["intent.keep"]
    edited = _compile({"operation": "edit", "target": 40, "keep": ["outfit"]}, text="x")
    assert "outfit_in_target" in _codes(edited) and edited.unused == []


# ---- settings and backend ---------------------------------------------------------------------
def test_settings_pass_when_they_are_controls_and_are_listed_otherwise():
    compiled = _compile({"operation": "generate"},
                        {"settings": {"aspect": "3:4", "steps": 12, "backend": "local",
                                      "strength": 0.4, "prompt": "x", "batch": 3}},
                        text="a fox")
    assert compiled.jobs[0]["params"] == {"aspect": "3:4", "steps": 12, "prompt": "a fox"}
    assert _unused(compiled) == {
        "state.settings.strength": "image_local has no strength setting.",
        "state.settings.prompt": intents.RESERVED["prompt"],
        "state.settings.batch": intents.RESERVED["batch"],
    }
    assert compiled.field_for("params.steps") == "state.settings.steps"


def test_auto_backend_falls_back_to_the_remote_gpu_and_says_why():
    compiled = _compile({"operation": "generate"}, text="a fox",
                        context=_context({"image_local": "no CUDA device"}))
    assert compiled.backend == "remote" and compiled.jobs[0]["kind"] == "image_colab"
    assert "device" not in compiled.jobs[0]["params"]
    assert compiled.backend_reason == (
        "No backend was asked for, and the local GPU cannot run this (no CUDA device), so the "
        "Remote GPU runs image_colab.")
    error = _refused({"operation": "generate"}, text="a fox", context=_context(
        {"image_local": "no CUDA device", "image_colab": "no CUDA device"}, hosted=()))
    assert (error.status_code, error.code, error.field) == (503, "unavailable",
                                                            "intent.operation")
    assert "no CUDA device" in error.detail and "no connected session host" in error.detail


def test_auto_backend_runs_a_kind_on_its_other_device_when_its_own_is_unavailable():
    here = _compile({"operation": "edit", "target": 40}, text="red jacket",
                    context=_context({"image_edit_local": "no edit model"}, hosted=()))
    assert here.jobs[0]["kind"] == "image_edit" and here.backend == "local"
    assert here.jobs[0]["params"]["device"] == "local"
    assert "device_local" in _codes(here)
    there = _compile({"operation": "upscale", "target": 40},
                     context=_context({"upscale": "no CUDA device"}, hosted=("upscale",)))
    assert there.jobs[0]["params"] == {"device": "remote"} and there.backend == "remote"


def test_an_asked_backend_is_used_or_refused_never_swapped():
    compiled = _compile({"operation": "edit", "target": 40},
                        {"settings": {"backend": "remote"}}, text="red jacket")
    assert compiled.jobs[0]["kind"] == "image_edit"
    assert "device" not in compiled.jobs[0]["params"]
    assert compiled.backend_reason == "state.settings.backend asks for the Remote GPU."
    offline = _refused({"operation": "edit", "target": 40}, {"settings": {"backend": "remote"}},
                       text="x", context=_context(hosted=()))
    assert (offline.status_code, offline.code, offline.field) == (
        503, "remote_offline", "state.settings.backend")
    assert "no connected session host runs it" in offline.detail
    wrong = _refused({"operation": "generate"}, {"settings": {"backend": "cloud"}}, text="x")
    assert (wrong.code, wrong.field) == ("invalid_option", "state.settings.backend")


def test_local_for_an_operation_only_the_remote_gpu_has_runs_that_kind_here():
    remote_only = next(row for row in operations.EXECUTORS
                       if row.backend == "remote" and row.category == "video"
                       and intents.executor(row.operation, "local") is None)
    assert intents.executor(remote_only.operation, "remote") is remote_only
    build = intents._Build(Intent.model_validate({"operation": "generate"}),
                           State.model_validate({"settings": {"backend": "local"}}),
                           StateChange(), _context(), "a fox")
    row, backend, reason = build.backend(remote_only.operation, {})
    assert (row.kind, backend) == (remote_only.kind, "local")
    assert reason == (f"state.settings.backend asks for the local GPU; {remote_only.kind} "
                      "runs there with device local.")
    assert build.decisions[-1] == {
        "code": "device_local",
        "message": f"The local GPU has no executor of its own for generate, so "
                   f"{remote_only.kind} runs on this machine with device local."}
    image = _compile({"operation": "generate", "count": 2},
                     {"references": {"identity": CHARACTER}, "settings": {"backend": "local"}},
                     text="x", context=_context({"image_edit_local": "no edit model"}))
    assert {j["kind"] for j in image.jobs} == {"image_edit"}
    assert all(j["params"]["device"] == "local" for j in image.jobs)
    refused = _refused({"operation": "generate"}, {"settings": {"backend": "local"}}, text="x",
                       context=_context({"image_local": "no CUDA", "image_colab": "no CUDA"}))
    assert (refused.status_code, refused.code) == (503, "unavailable")


def test_remote_without_a_remote_executor_uses_the_session_host():
    hosting = _context(hosted=("upscale", "image_edit_local"))
    compiled = _compile({"operation": "upscale", "target": 40},
                        {"settings": {"backend": "remote"}}, context=hosting)
    assert compiled.backend == "remote"
    assert compiled.jobs == [{"kind": "upscale", "inputs": {"images": [40]},
                              "params": {"device": "remote"}}]
    assert compiled.decisions[-1] == {
        "code": "device_remote",
        "message": "The Remote GPU has no executor of its own for upscale, so upscale runs on the "
                   "connected session host with device remote."}
    edited = _compile({"operation": "edit", "target": 40}, {"settings": {"backend": "remote"}},
                      text="red jacket", context=hosting)
    assert edited.jobs[0]["kind"] == "image_edit_local"
    assert edited.jobs[0]["params"]["device"] == "remote"
    moved = next(d for d in edited.decisions if d["code"] == "device_remote")
    assert moved["message"].startswith(
        "image_edit cannot run on the Remote GPU now (no connected session host runs it)")
    local = _compile({"operation": "upscale", "target": 40}, context=hosting)
    assert "device" not in local.jobs[0]["params"] and "device_remote" not in _codes(local)


def test_a_kind_without_batch_makes_one_job_per_image():
    state = {"references": {"identity": CHARACTER}, "settings": {"backend": "remote"}}
    random_seeds = _compile({"operation": "generate", "count": 3}, state, text="x")
    assert [j["kind"] for j in random_seeds.jobs] == ["image_edit"] * 3
    assert all("seed" not in j["params"] for j in random_seeds.jobs)
    fixed = _compile({"operation": "generate", "count": 3},
                     {**state, "settings": {"backend": "remote", "seed": 5}}, text="x")
    assert [j["params"]["seed"] for j in fixed.jobs] == [5, 6, 7]
    assert fixed.decisions[-1] == {
        "code": "one_job_per_image",
        "message": "image_edit has no batch setting, so 3 jobs are made, one image each, with "
                   "seeds 5 to 7."}


def test_a_combinatorial_prompt_makes_its_combinations_and_leaves_the_count_unused():
    state = {"settings": {"combinatorial": True}}
    fanned = _compile({"operation": "generate", "count": 4}, state, text="a {red|blue} cup")
    assert fanned.jobs == [{"kind": "image_local", "inputs": {},
                            "params": {"combinatorial": True, "prompt": "a {red|blue} cup"}}]
    assert "intent.count" in _unused(fanned)
    plain = _compile({"operation": "generate", "count": 4}, state, text="a red cup")
    assert plain.jobs[0]["params"]["batch"] == 4 and plain.unused == []


def test_the_schema_covers_every_role_and_operation():
    document = intents.schema()
    assert {r["role"] for r in document["roles"]} == set(typing.get_args(sessions.ReferenceRole))
    assert {o["operation"] for o in document["operations"]} == set(
        typing.get_args(sessions.Operation))
    assert "mask" in document["intent"]["properties"]


# ---- through the API --------------------------------------------------------------------------
def _image(colour=(120, 130, 140), size=(64, 48), job_id: int | None = None) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"intent-{uuid.uuid4().hex}.png"
    Image.new("RGB", size, colour).save(path)
    return int(db.add_asset("image", path, width=size[0], height=size[1], job_id=job_id,
                            generator="import").id or 0)


def _set(kind: str, role: str, ids: list[int], prompt: str) -> dict:
    return references.create(f"{kind} {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": role, "entries": [{"asset_id": i} for i in ids]}],
        "profile": {"prompt": prompt}}, kind=kind)


@pytest.fixture()
def cast(client):
    faces = [_image((30 + n, 7, 9)) for n in range(3)]
    coat = [_image((200, 40, 40)), _image((40, 200, 40))]
    return (_set("character", "identity", faces, "tall, short dark hair, round glasses"),
            _set("outfit", "outfit", coat, "a long green wool coat"), faces, coat)


def _session(client) -> int:
    return int(client.post("/api/sessions", json={"title": "Courier"}).json()["id"])


def _post(client, sid: int, **body):
    return client.post(f"/api/sessions/{sid}/turns", json=body)


def _ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def _turns() -> int:
    with db.session() as s:
        return len(list(s.exec(select(Turn))))


def test_the_owners_scenario_end_to_end(client, no_queue, cast):
    character, outfit, faces, coat = cast
    sid = _session(client)
    first = _ok(_post(client, sid, compile=True,
                      text="A woman reading in a sunlit cafe, film photograph",
                      intent={"operation": "generate", "references": {
                          "identity": {"reference_set": character["id"]},
                          "outfit": {"reference_set": outfit["id"]}}}))
    pinned = {"identity": {"reference_set": character["id"], "revision": 1},
              "outfit": {"reference_set": outfit["id"], "revision": 1}}
    assert first["state"]["references"] == pinned
    assert first["compiled"]["jobs"] == [{
        "kind": "image_edit_local", "inputs": {"references": pinned},
        "params": {"prompt": "A woman reading in a sunlit cafe, film photograph"}}]
    assert [(e["role"], e["asset_id"]) for e in first["compiled"]["reference_plan"]] == [
        ("identity", faces[0]), ("identity", faces[1]), ("identity", faces[2]),
        ("outfit", coat[0])]
    assert first["compiled"]["model_prompt"].startswith(
        "A woman reading in a sunlit cafe, film photograph. Use the person from images 1, 2 "
        "and 3 and the clothing from image 4.")
    [job] = first["jobs"]
    assert job["kind"] == "image_edit_local"
    stored = db.get_job(job["id"])
    assert stored.group_id == first["group_id"]
    assert stored.params["identity_ref"] == {"reference_set": character["id"], "revision": 1}

    photo = _image((5, 5, 5), job_id=job["id"])
    rid = f"intent-test-{uuid.uuid4().hex}"
    body = {"parent_id": first["id"], "compile": True, "request_id": rid,
            "text": "Keep the same character and outfit. Give me six more photographs",
            "intent": {"operation": "variations", "target": photo, "count": 6,
                       "keep": ["identity", "outfit"]},
            "state": {"settings": {"aspect": "3:4"}}}
    second = _ok(_post(client, sid, **body))
    compiled = second["compiled"]
    assert compiled["jobs"] == [{
        "kind": "image_edit_local", "inputs": {"references": pinned},
        "params": {"aspect": "3:4", "prompt": "A woman reading in a sunlit cafe, film "
                                              "photograph", "batch": 6}}]
    assert compiled["prompt"] == {"text": "A woman reading in a sunlit cafe, film photograph",
                                  "source": "target"}
    assert [d["code"] for d in compiled["decisions"]] == ["target_not_base",
                                                         "prompt_from_target"]
    assert compiled["unused"] == [] and compiled["backend"] == "local"
    assert "base" not in {e["role"] for e in compiled["reference_plan"]}
    [six] = second["jobs"]
    assert db.get_job(six["id"]).params["batch"] == 6

    assert _ok(client.get(f"/api/sessions/{sid}/turns/{second['id']}"))["compiled"] == compiled
    again = _ok(_post(client, sid, **body))
    assert again["duplicate"] is True and again["id"] == second["id"]
    assert again["compiled"] == compiled and [j["id"] for j in again["jobs"]] == [six["id"]]

    branch = _ok(_post(client, sid, parent_id=first["id"], compile=True, dry_run=True,
                       text="now on a rainy street", intent={"operation": "generate"}))
    assert branch["state"] == {"references": pinned, "settings": {}}
    assert branch["compiled"]["jobs"][0]["params"] == {"prompt": "now on a rainy street"}


def test_a_dry_run_stores_and_queues_nothing(client, no_queue, cast):
    character = cast[0]
    sid = _session(client)
    turns, jobs = _turns(), len(db.list_jobs(limit=10_000))
    preview = _ok(_post(client, sid, compile=True, dry_run=True, text="a portrait",
                        intent={"operation": "generate", "count": 2, "references": {
                            "identity": {"reference_set": character["id"]}}}))
    assert preview["dry_run"] is True and set(preview) == {"dry_run", "state", "compiled"}
    assert preview["compiled"]["jobs"][0]["params"]["batch"] == 2
    assert len(preview["compiled"]["reference_plan"]) == 3
    assert (_turns(), len(db.list_jobs(limit=10_000))) == (turns, jobs)
    assert _ok(client.get(f"/api/sessions/{sid}"))["head_turn_id"] is None


def test_reviewed_inpaint_hash_uses_the_shape_not_a_temporary_asset(client, no_queue):
    sid = _session(client)
    target = _image()
    body = {"compile": True, "text": "make the jacket green",
            "intent": {"operation": "inpaint", "target": target, "mask": {
                "box": [0.1, 0.2, 0.8, 0.9]}}}
    preview = _ok(_post(client, sid, **body, dry_run=True))["compiled"]
    previous = preview["execution_plan_hash"]
    masks = db.search_assets(generator="mask")[1]
    changed = {**body, "intent": {"operation": "inpaint", "target": target,
                                  "mask": {"box": [0.2, 0.3, 0.7, 0.8]}}}
    refused = _post(client, sid, **changed, expected_plan_hash=previous)
    assert refused.status_code == 409 and refused.json()["code"] == "plan_stale"
    assert refused.json()["state"]["compiled"]["mask_shape"]["asset_id"] is None
    assert db.search_assets(generator="mask")[1] == masks
    assert _ok(client.get(f"/api/sessions/{sid}"))["head_turn_id"] is None

    accepted = _ok(_post(client, sid, **body, expected_plan_hash=previous))
    assert accepted["compiled"]["execution_plan_hash"] == previous
    mask = db.get_asset(accepted["compiled"]["mask_shape"]["asset_id"])
    assert mask is not None and mask.generator == "mask"
    job = db.get_job(accepted["jobs"][0]["id"])
    assert job is not None and job.params["mask_path"] == mask.path


def test_reviewed_turn_distinguishes_seed_or_composed_prompt_settings(client, no_queue):
    sid = _session(client)
    body = {"compile": True, "text": "a red jacket", "intent": {"operation": "generate"},
            "state": {"settings": {"seed": 0}}}
    before = _ok(_post(client, sid, **body, dry_run=True))["compiled"]["execution_plan_hash"]
    changed = {**body, "state": {"settings": {"seed": 1}}}
    assert _post(client, sid, **changed, expected_plan_hash=before).status_code == 409
    revised = {**body, "text": "a blue jacket"}
    assert _post(client, sid, **revised, expected_plan_hash=before).status_code == 409
    assert _ok(client.get(f"/api/sessions/{sid}"))["head_turn_id"] is None
    made = _ok(_post(client, sid, **body, expected_plan_hash=before))
    assert made["compiled"]["execution_plan_hash"] == before


def test_the_compiled_turn_counts_the_images_its_jobs_make(client, no_queue):
    sid = _session(client)
    turn = _ok(_post(client, sid, compile=True, text="a {red|blue} cup",
                     intent={"operation": "generate", "count": 4},
                     state={"settings": {"backend": "remote", "combinatorial": True}}))
    made = [db.get_job(j["id"]) for j in turn["jobs"]]
    batches = [int(j.params.get("batch") or 1) for j in made if j is not None]
    assert len(batches) == 2 and sum(batches) == 2
    assert (turn["compiled"]["images"], turn["compiled"]["job_count"]) == (2, 2)
    assert "intent.count" in {u["field"] for u in turn["compiled"]["unused"]}
    batch = _ok(_post(client, sid, compile=True, dry_run=True, text="a cup",
                      intent={"operation": "generate", "count": 3}))
    assert (batch["compiled"]["images"], batch["compiled"]["job_count"]) == (3, 1)


def test_a_retried_request_returns_the_stored_compilation(client, no_queue, monkeypatch):
    sid = _session(client)
    rid = f"intent-test-{uuid.uuid4().hex}"
    body = {"compile": True, "request_id": rid, "text": "a lighthouse",
            "intent": {"operation": "generate"}}
    made = _ok(_post(client, sid, **body))

    def never(*args, **kwargs):
        raise AssertionError("a retried request must not compile again")

    monkeypatch.setattr(intents, "compile", never)
    again = _ok(_post(client, sid, **body))
    assert again["duplicate"] is True and again["compiled"] == made["compiled"]


def test_api_refusals_name_the_intent_or_state_field(client, no_queue, cast):
    character, outfit, faces, _coat = cast
    sid = _session(client)
    target = _image()
    both = _post(client, sid, compile=True, intent={"operation": "generate", "prompt": "x"},
                 jobs=[{"kind": "upscale", "inputs": {"images": [target]}}])
    assert both.status_code == 400 and both.json()["code"] == "ambiguous_request"
    assert both.json()["field"] == "compile"
    loose = _post(client, sid, dry_run=True, intent={"operation": "generate"})
    assert loose.status_code == 400 and loose.json()["field"] == "dry_run"
    steps = _post(client, sid, compile=True, text="x", intent={"operation": "generate"},
                  state={"settings": {"steps": 999}})
    assert steps.status_code == 400 and steps.json()["field"] == "state.settings.steps"
    assert steps.json()["detail"].startswith("state.settings.steps: ")
    crowded = _post(client, sid, compile=True, text="x",
                    intent={"operation": "edit", "target": target, "references": {
                        "identity": {"reference_set": character["id"]},
                        "outfit": {"reference_set": outfit["id"]},
                        "pose": [faces[0]], "scene": [faces[1]]}})
    assert crowded.status_code == 400 and crowded.json()["code"] == "over_capacity"
    assert crowded.json()["field"] == "intent.references"
    four = {"identity": {"reference_set": character["id"]},
            "outfit": {"reference_set": outfit["id"]}, "pose": [faces[0]], "scene": [faces[1]]}
    parent = _ok(_post(client, sid, text="bind them", intent={"operation": "upscale",
                                                             "target": target},
                       jobs=[{"kind": "upscale", "inputs": {"images": [target]}}],
                       state={"references": four}))
    inherited = _post(client, sid, parent_id=parent["id"], compile=True, text="x",
                      intent={"operation": "edit", "target": target})
    assert inherited.status_code == 400 and inherited.json()["code"] == "over_capacity"
    assert inherited.json()["field"] == "state.references"
    mask = _post(client, sid, compile=True, text="x",
                 intent={"operation": "inpaint", "target": target, "mask": _image(size=(8, 8))})
    assert mask.status_code == 400 and mask.json()["field"] == "intent.mask"
    gone = _post(client, sid, compile=True, intent={"operation": "inpaint", "target": target,
                                                    "mask": 987654})
    assert gone.status_code == 404 and gone.json()["field"] == "intent.mask"
    other = _post(client, sid, compile=True, intent={"operation": "other"})
    assert other.status_code == 400 and other.json()["code"] == "not_compilable"
    assert [t["id"] for t in _ok(client.get(f"/api/sessions/{sid}"))["turns"]] == [parent["id"]]


def test_the_intent_schema_route(client):
    document = _ok(client.get("/api/sessions/intent-schema"))
    assert document["intent"]["properties"]["operation"]["enum"][0] == "generate"
    assert {r["role"] for r in document["roles"] if r["sent_to_models"]} == set(
        references.ROLES)
    assert document["settings"]["reserved"] == intents.RESERVED
    assert "not_compilable" in document["refusals"]
