"""Edits with references by role: allocation, the composed prompt, both handlers
and the identity record, GPU-free.

The pipeline is faked as in test_reference_edit, the Remote GPU as in
test_variant_sets, and faces as in test_character_profiles: each test image's
colour names the scan it gets, so no weights are fetched.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
import sys
import uuid
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from backend.app import (
    db,
    edit_prompt,
    edit_references,
    identity_eval,
    profiles,
    references,
)
from backend.app import operations as op_registry
from backend.app import queue as qmod
from backend.app.backends import local as local_backend
from backend.app.config import settings
from backend.app.edit_references import RoleGroup, allocate, bind
from backend.app.engine.residency import Placement
from backend.app.generators import components, identity, local_image, pipelines
from backend.app.models import Job, JobStatus
from backend.app.problems import RequestError
from backend.app.references import ROLES
from backend.app.routers import common

KLEIN = "black-forest-labs/FLUX.2-klein-4B"
DIM = 8


def _axis(i: int) -> list[float]:
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def _near(i: int, wobble: int, amount: float = 0.1) -> list[float]:
    v = _axis(i)
    v[wobble] += amount
    return v


# ---- allocation ---------------------------------------------------------------------------------
def _groups(sizes: dict[str, int]) -> list[RoleGroup]:
    return [RoleGroup(role, tuple(range(100 * (n + 1), 100 * (n + 1) + size)))
            for n, (role, size) in enumerate(sizes.items())]


def _check(plan: list[dict], groups: list[RoleGroup], capacity: int, base: int | None) -> None:
    assert [e["index"] for e in plan] == list(range(1, len(plan) + 1))
    assert len(plan) <= capacity
    roles = [e["role"] for e in plan]
    if base is not None:
        assert plan[0] == {"index": 1, "role": "base", "asset_id": base}
        roles = roles[1:]
    assert "base" not in roles
    rank = {role: n for n, role in enumerate(ROLES)}
    assert roles == sorted(roles, key=rank.__getitem__), "roles follow ROLES order"
    needed = (base is not None) + len(groups)
    spare = capacity - needed
    for group in groups:
        sent = [e["asset_id"] for e in plan if e["role"] == group.role]
        expected = (1 + min(spare, len(group.asset_ids) - 1) if group.role == "identity"
                    else 1)
        assert sent == list(group.asset_ids[:expected]), group.role


def test_allocation_holds_its_rule_for_every_combination():
    """Every subset of the roles, with and without a base image, every identity
    size and every capacity a family has: either a plan that keeps the rule or
    a refusal that names the capacity."""
    checked = refused = 0
    for count in range(len(ROLES) + 1):
        for roles in itertools.combinations(ROLES, count):
            for identity_size, base, capacity in itertools.product(
                    (1, 2, 3, 5), (None, 9), range(1, 6)):
                sizes = {role: (identity_size if role == "identity" else 2) for role in roles}
                groups = _groups(sizes)
                needed = (base is not None) + len(groups)
                if needed == 0:
                    with pytest.raises(RequestError) as excinfo:
                        allocate(groups, capacity, base=base)
                    assert excinfo.value.code == "missing_input"
                    continue
                if needed > capacity:
                    with pytest.raises(RequestError) as excinfo:
                        allocate(groups, capacity, base=base, model="Model X")
                    error = excinfo.value
                    assert error.code == "over_capacity" and error.status_code == 400
                    assert error.state == {"capacity": capacity, "needed": needed}
                    assert f"Model X takes at most {capacity} images" in str(error.detail)
                    assert "none is dropped automatically" in str(error.detail)
                    refused += 1
                    continue
                _check(allocate(list(reversed(groups)), capacity, base=base), groups,
                       capacity, base)
                checked += 1
    assert checked > 100 and refused > 100


def test_spare_slots_go_to_identity_and_sets_travel_with_their_entries():
    character = RoleGroup("identity", (41, 42, 43), reference_set=7, revision=2,
                          kind="character")
    outfit = RoleGroup("outfit", (51, 52), reference_set=9, revision=1, kind="outfit")
    assert allocate([outfit, character], 4) == [
        {"index": 1, "role": "identity", "asset_id": 41, "reference_set": 7, "revision": 2},
        {"index": 2, "role": "identity", "asset_id": 42, "reference_set": 7, "revision": 2},
        {"index": 3, "role": "identity", "asset_id": 43, "reference_set": 7, "revision": 2},
        {"index": 4, "role": "outfit", "asset_id": 51, "reference_set": 9, "revision": 1},
    ]
    assert [e["asset_id"] for e in allocate([outfit, character], 3, base=5)] == [5, 41, 51]


def test_a_preset_role_sends_every_entry_after_the_semantic_ones():
    groups = [RoleGroup("character", (11, 13)), RoleGroup("pose", (12,))]
    assert [(e["role"], e["asset_id"]) for e in allocate(groups, 3)] == [
        ("pose", 12), ("character", 11), ("character", 13)]
    with pytest.raises(RequestError) as excinfo:
        allocate(groups, 3, base=1)
    assert excinfo.value.code == "over_capacity" and "2 for 'character'" in excinfo.value.detail


def test_a_role_named_twice_is_refused():
    with pytest.raises(RequestError, match="named twice"):
        allocate([RoleGroup("identity", (1,)), RoleGroup("identity", (2,))], 4)


def test_capacity_comes_from_the_family_or_the_executor():
    assert edit_references.capacity("image_edit_local", KLEIN) == (4, "FLUX.2 klein")
    assert edit_references.capacity("image_edit", "Qwen/Qwen-Image-Edit-2511")[0] == 3


# ---- binding ------------------------------------------------------------------------------------
def _reader(found: dict):
    def read(set_id, revision, role):
        if set_id != found["id"]:
            raise RequestError(404, "no such set", code="not_found", field="reference_set")
        return {**found, "revision": revision or found["revision"]}
    return read


def test_bind_reads_sets_at_a_revision_and_names_the_role_on_errors():
    read = _reader({"id": 7, "revision": 3, "kind": "character", "prompt": "round glasses",
                    "entries": [{"asset_id": 41}, {"asset_id": 42}]})
    groups = bind({"outfit": [51], "identity": {"reference_set": 7, "revision": 2}}, read)
    assert groups == [RoleGroup("identity", (41, 42), 7, 2, "character", "round glasses"),
                      RoleGroup("outfit", (51,))]
    with pytest.raises(RequestError) as excinfo:
        bind({"identity": {"reference_set": 8}}, read)
    assert excinfo.value.status_code == 404 and excinfo.value.field == "inputs.references.identity"


@pytest.mark.parametrize("given, code, field", [
    ({"character": [1]}, "invalid_role", "inputs.references.character"),
    ({"base": [1]}, "invalid_role", "inputs.references.base"),
    ({"pose": []}, "missing_input", "inputs.references.pose"),
    ({"pose": [1, 1]}, "invalid_request", "inputs.references.pose"),
])
def test_bind_refuses_what_it_cannot_mean(given, code, field):
    with pytest.raises(RequestError) as excinfo:
        bind(given, _reader({"id": 1, "revision": 1, "entries": []}))
    assert excinfo.value.code == code and excinfo.value.field == field


# ---- the composed prompt ------------------------------------------------------------------------
_PLAN = [{"index": 1, "role": "base", "asset_id": 5},
         {"index": 2, "role": "identity", "asset_id": 41},
         {"index": 3, "role": "identity", "asset_id": 42},
         {"index": 4, "role": "outfit", "asset_id": 51}]
_DESCRIBED = {"identity": "tall, short dark hair, round glasses",
              "outfit": "a long green wool coat"}


def test_flux2_names_images_by_number():
    assert edit_prompt.compose("put her in the coat", _PLAN, _DESCRIBED, "flux2") == (
        "Edit image 1: put her in the coat. Use the person from images 2 and 3 and the "
        "clothing from image 4. The person: tall, short dark hair, round glasses. "
        "The clothing: a long green wool coat.")


def test_qwen_names_images_as_its_text_encoder_does():
    plan = [e for e in _PLAN if e["role"] != "base"]
    plan = [{**e, "index": n} for n, e in enumerate(plan, 1)]
    assert edit_prompt.compose("She reads in a cafe!", plan, {}, "qwen") == (
        "She reads in a cafe! Use the person from Pictures 1 and 2 and the clothing "
        "from Picture 3.")


def test_every_role_has_words_and_a_plain_edit_is_untouched():
    plan = [{"index": n, "role": role, "asset_id": n} for n, role in enumerate(ROLES, 1)]
    plan.append({"index": 6, "role": "front_view", "asset_id": 6})
    assert edit_prompt.compose("a portrait", plan, {"style": "ink wash"}, "unknown") == (
        "a portrait. Use the person from image 1, the clothing from image 2, the pose from "
        "image 3, the background from image 4, the style of image 5 and the front view "
        "reference in image 6. The style: ink wash.")
    assert edit_prompt.compose("make it red", _PLAN[:1], _DESCRIBED, "flux2") == "make it red"
    assert edit_prompt.compose("", _PLAN[:2], {}, "flux2") == (
        "Edit image 1. Use the person from image 2.")


# ---- faces and pictures -------------------------------------------------------------------------
class Faces:
    """A face scan per image colour; an unknown colour has no face."""

    def __init__(self) -> None:
        self.by_colour: dict[tuple[int, int, int], identity_eval.FaceScan] = {}

    def scan(self, vector: list[float] | None) -> identity_eval.FaceScan:
        return identity_eval.FaceScan(
            "", "ok" if vector else "no_face", face_count=1 if vector else 0, face_px=120.0,
            confidence=0.93, box=(4.0, 4.0, 120.0, 120.0),
            embedding=identity_eval.unit(vector) if vector else None)

    def colour(self, vector: list[float] | None) -> tuple[int, int, int]:
        colour = (len(self.by_colour) + 20, 7, 9)
        self.by_colour[colour] = self.scan(vector)
        return colour

    def __call__(self, image: Image.Image) -> identity_eval.FaceScan:
        found = self.by_colour.get(image.convert("RGB").getpixel((0, 0)))
        return found if found is not None else self.scan(None)


@pytest.fixture()
def faces(monkeypatch) -> Faces:
    stub = Faces()
    monkeypatch.setattr(profiles, "_scan", stub)
    return stub


def _image(colour=(120, 130, 140), size=(64, 48)) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"role-{uuid.uuid4().hex[:8]}.png"
    Image.new("RGB", size, colour).save(path)
    return int(db.add_asset("image", path, width=size[0], height=size[1],
                            generator="local_image:txt2img").id or 0)


def _set(kind: str, role: str, ids: list[int], prompt: str = "", **profile) -> dict:
    definition: dict = {"roles": [{"role": role, "entries": [{"asset_id": i} for i in ids]}]}
    if prompt or profile:
        definition["profile"] = {**({"prompt": prompt} if prompt else {}), **profile}
    return references.create(f"{kind} {uuid.uuid4().hex[:6]}", definition, kind=kind)


@pytest.fixture()
def cast(client, faces):
    """A three-face character and an outfit, as saved sets."""
    faces_ = [_image(faces.colour(_near(0, w))) for w in (1, 2, 3)]
    character = _set("character", "identity", faces_, "tall, short dark hair, round glasses",
                     identity_min=0.8)
    coat = [_image((200, 40, 40)), _image((40, 200, 40))]
    outfit = _set("outfit", "outfit", coat, "a long green wool coat")
    return SimpleNamespace(faces=faces_, character=character, coat=coat, outfit=outfit)


@pytest.fixture()
def enqueued(monkeypatch):
    calls: list[int] = []

    async def record(kind, job_id, handler):
        calls.append(job_id)

    monkeypatch.setattr(common, "enqueue", record)
    yield calls
    for job_id in calls:
        job = db.get_job(job_id)
        if job is not None and job.status == JobStatus.queued:
            db.set_job_status(job_id, JobStatus.canceled, message="canceled: test teardown")


@pytest.fixture()
def klein_slot(monkeypatch):
    monkeypatch.setattr(settings, "local_image_model_klein", KLEIN)


def _job(client, **body):
    return client.post("/api/jobs", json=body)


def _run(job_id: int) -> Job:
    job = db.get_job(job_id)
    assert job is not None
    asyncio.run(qmod.JobQueue("test")._execute(job_id, op_registry.handler(job.kind), job.kind))
    done = db.get_job(job_id)
    assert done is not None
    return done


def _character_and_outfit(cast) -> dict:
    return {"identity": {"reference_set": cast.character["id"]},
            "outfit": {"reference_set": cast.outfit["id"]}}


# ---- the job API --------------------------------------------------------------------------------
def test_a_local_edit_binds_a_character_and_an_outfit(client, enqueued, cast, klein_slot):
    r = _job(client, kind="image_edit_local", params={"prompt": "she reads in a cafe", "seed": 7},
             inputs={"references": _character_and_outfit(cast)}, dry_run=True)
    assert r.status_code == 200, r.text
    params = r.json()["params"]
    set_id, outfit_id = cast.character["id"], cast.outfit["id"]
    assert params["reference_plan"] == [
        *({"index": n, "role": "identity", "asset_id": a, "reference_set": set_id, "revision": 1}
          for n, a in enumerate(cast.faces, 1)),
        {"index": 4, "role": "outfit", "asset_id": cast.coat[0], "reference_set": outfit_id,
         "revision": 1}]
    assert params["prompt"] == "she reads in a cafe"
    assert params["model_prompt"] == (
        "she reads in a cafe. Use the person from images 1, 2 and 3 and the clothing from "
        "image 4. The person: tall, short dark hair, round glasses. The clothing: a long "
        "green wool coat.")
    assert params["identity_ref"] == {"reference_set": set_id, "revision": 1}
    assert params["model_variant"] == "klein"
    assert "image_path" not in params
    assert str(settings.images_dir) not in str(params), "views never show paths"


def test_the_kind_catalogue_lists_the_roles_for_edit_kinds_only(client, klein_slot):
    kinds = {k["kind"]: k for k in client.get("/api/jobs/kinds").json()}
    assert kinds["image_edit_local"]["inputs"]["references"] == list(ROLES)
    assert kinds["image_edit"]["inputs"]["references"] == list(ROLES)
    assert kinds["img2img"]["inputs"].get("references") in (None, [])


@pytest.mark.parametrize("body, status, code, field", [
    ({"kind": "img2img", "params": {"prompt": "x"}, "inputs": {"references": {"identity": [0]}}},
     400, None, "inputs.references"),
    ({"kind": "image_edit", "params": {"prompt": "x", "input_fidelity": "high"},
      "inputs": {"references": {"identity": [0]}}}, 400, "invalid_request", "input_fidelity"),
    ({"kind": "image_edit", "params": {"prompt": "x"},
      "inputs": {"images": [0], "references": {"identity": [0], "outfit": [0], "pose": [0]}}},
     400, "over_capacity", "inputs.references"),
    ({"kind": "image_edit_local", "params": {"prompt": "x"},
      "inputs": {"images": [0, 0], "references": {"identity": [0]}}}, 400, None, None),
    ({"kind": "image_edit_local", "params": {"prompt": "x"},
      "inputs": {"references": {"identity": [987654]}}}, 404, None,
     "inputs.references.identity[0]"),
])
def test_edit_references_are_refused_with_a_reason(client, enqueued, klein_slot, body, status,
                                                   code, field):
    a, b, c, d = (_image() for _ in range(4))
    ids = iter((a, b, c, d))
    inputs = body["inputs"]
    if "images" in inputs:
        inputs["images"] = [next(ids) if i == 0 else i for i in inputs["images"]]
    inputs["references"] = {role: [next(ids) if i == 0 else i for i in v]
                            for role, v in inputs["references"].items()}
    r = _job(client, **body)
    assert r.status_code == status, r.text
    answer = r.json()
    if code:
        assert answer["code"] == code
    if field:
        assert answer.get("field") == field
    if body["kind"] == "img2img":
        assert "edit operation" in answer["detail"]
    assert not enqueued


def test_a_set_bound_to_another_role_is_refused(client, enqueued, cast, klein_slot):
    r = _job(client, kind="image_edit_local", params={"prompt": "x"},
             inputs={"references": {"outfit": {"reference_set": cast.character["id"]}}})
    assert r.status_code == 400 and r.json()["code"] == "role_mismatch"
    assert r.json()["field"] == "inputs.references.outfit"


def test_a_plain_edit_records_no_plan(client, enqueued):
    src = _image()
    r = _job(client, kind="image_edit", params={"prompt": "make it red"},
             inputs={"images": [src]}, dry_run=True)
    params = r.json()["params"]
    assert not {"reference_plan", "model_prompt", "identity_ref"} & set(params)


# ---- the local handler --------------------------------------------------------------------------
@pytest.fixture
def klein(monkeypatch, klein_slot):
    """A resident klein whose pipeline records every call; its outputs have the
    colour `klein.output_colour` so the face stub can recognise them."""
    calls: list[dict] = []
    transformer = object()
    state = SimpleNamespace(calls=calls, output_colour=(0, 0, 0))

    class Flux2KleinPipeline:
        vae_scale_factor = 8

        def __init__(self, transformer=None, is_distilled=False):
            self.transformer = transformer
            self.config = SimpleNamespace(is_distilled=is_distilled)

        def __call__(self, image=None, **kwargs):
            kwargs["image"] = image
            calls.append(kwargs)
            out = Image.new("RGB", (kwargs["width"], kwargs["height"]), state.output_colour)
            ImageDraw.Draw(out).ellipse((8, 8, 40, 40), fill=(200, 180, 160))
            return SimpleNamespace(images=[out])

    @contextlib.contextmanager
    def locked(model, rep, **kwargs):
        yield {"transformer": transformer}, (Flux2KleinPipeline, None, None)

    class Generator:
        def __init__(self, device="cpu"):
            pass

        def manual_seed(self, seed):
            return self

    @contextlib.contextmanager
    def running():
        """A torch stand-in only while the handler runs: request handling probes
        installed packages, and the stand-in is not one."""
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", SimpleNamespace(
                Generator=Generator, cuda=SimpleNamespace(is_available=lambda: False)))
            yield

    monkeypatch.setattr(local_backend, "_DEVICE", ("test GPU", 16.0))
    monkeypatch.setattr(local_image, "_model_locked", locked)
    store = components.Store()
    store.assemblies[KLEIN] = components.Assembly(
        model=KLEIN, keys={}, aux={}, classes=(), init_config={"is_distilled": True},
        placement=Placement.GPU)
    monkeypatch.setattr(local_image, "_STORE", store)
    state.running = running
    return state


def _colour_of(path_or_image) -> tuple[int, int, int]:
    image = (path_or_image if isinstance(path_or_image, Image.Image)
             else Image.open(path_or_image))
    pixel = image.convert("RGB").getpixel((0, 0))
    assert isinstance(pixel, tuple)
    return (int(pixel[0]), int(pixel[1]), int(pixel[2]))


def test_the_local_handler_sends_the_plan_and_records_the_identity(
        client, enqueued, cast, faces, klein):
    klein.output_colour = faces.colour(_near(0, 4))
    r = _job(client, kind="image_edit_local",
             params={"prompt": "she reads in a cafe", "seed": 7, "batch": 2, "aspect": "3:4"},
             inputs={"references": _character_and_outfit(cast)})
    assert r.status_code == 200, r.text
    with klein.running():
        job = _run(r.json()["job_id"])
    assert job.status == JobStatus.done, job.error
    stored = job.params
    assert len(klein.calls) == 2
    sent = klein.calls[0]
    expected = [_colour_of(db.get_asset(e["asset_id"]).path) for e in stored["reference_plan"]]
    assert [_colour_of(i) for i in sent["image"]] == expected
    assert sent["prompt"] == stored["model_prompt"]
    assert sent["width"] * 4 == sent["height"] * 3, "no base image: the aspect sizes it"
    for asset_id in job.result["asset_ids"]:
        asset = db.get_asset(asset_id)
        assert asset.generator == "local_image:reference_edit"
        meta = asset.meta
        assert meta["prompt"] == "she reads in a cafe"
        assert meta["model_prompt"] == stored["model_prompt"]
        assert meta["reference_plan"] == stored["reference_plan"]
        check = meta["identity"]
        assert check["reference_set"] == cast.character["id"] and check["revision"] == 1
        assert check["passes"] is True and check["threshold"] == 0.8
        assert check["threshold_source"] == "profile"
        assert not meta.get("warnings")
        assert str(settings.images_dir) not in str(meta)


def test_a_failed_identity_check_is_a_warning_not_an_error(client, enqueued, cast, faces, klein):
    klein.output_colour = faces.colour(_axis(5))
    r = _job(client, kind="image_edit_local", params={"prompt": "a stranger", "seed": 3},
             inputs={"references": {"identity": {"reference_set": cast.character["id"]}}})
    with klein.running():
        job = _run(r.json()["job_id"])
    assert job.status == JobStatus.done
    meta = db.get_asset(job.result["asset_ids"][0]).meta
    assert meta["identity"]["passes"] is False
    assert any(w.startswith("Identity check: similarity") for w in meta["warnings"])


def test_raw_identity_assets_are_compared_with_the_first(client, enqueued, klein, monkeypatch):
    seen: list[tuple] = []

    def compare(source, output):
        seen.append((_colour_of(source), _colour_of(output)))
        return 0.2

    monkeypatch.setattr(identity, "_COMPARE", compare)
    base, first, second = _image((1, 2, 3)), _image((4, 5, 6)), _image((7, 8, 9))
    r = _job(client, kind="image_edit_local", params={"prompt": "same person, new pose"},
             inputs={"images": [base], "references": {"identity": [first, second]}})
    with klein.running():
        job = _run(r.json()["job_id"])
    assert job.params["identity_ref"] == {"asset_ids": [first, second]}
    assert job.params["model_prompt"] == (
        "Edit image 1: same person, new pose. Use the person from images 2 and 3.")
    [call] = klein.calls
    assert [_colour_of(i) for i in call["image"]] == [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    assert seen == [((4, 5, 6), (0, 0, 0))]
    meta = db.get_asset(job.result["asset_ids"][0]).meta
    assert meta["identity"] == {"asset_id": first, "similarity": 0.2, "threshold": 0.363,
                                "threshold_source": "general", "passes": False}
    assert meta["aspect"] == job.params["aspect"] == "Match input"
    assert (meta["width"], meta["height"]) == (call["width"], call["height"])
    assert not {"aspect", "width", "height"}.intersection(meta.get("ignored_params", []))


def test_base_edit_keeps_the_preview_size_across_devices_and_legacy_jobs_still_match(
        client, enqueued, klein, monkeypatch):
    inputs = {"images": [_image(size=(320, 480))]}
    params = {"prompt": "a red jacket", "seed": 3}
    r = _job(client, kind="image_edit_local", params=params, inputs=inputs, dry_run=True)
    assert r.status_code == 200, r.text
    preview = r.json()["params"]
    assert preview["aspect"] == "Match input" and preview["width"] < preview["height"]
    r = _job(client, kind="image_edit_local", params=params, inputs=inputs)
    monkeypatch.setattr(local_image, "dims_for_ratio", lambda *a, **kw: (320, 480))
    with klein.running():
        job = _run(r.json()["job_id"])
    assert job.status == JobStatus.done, job.error
    [call] = klein.calls
    assert (call["width"], call["height"]) == (preview["width"], preview["height"])
    legacy = db.create_job("image_edit_local", {
        **job.params, "aspect": "1:1", "width": 768, "height": 768})
    with klein.running():
        replay = _run(legacy.id)
    assert replay.status == JobStatus.done, replay.error
    assert (klein.calls[-1]["width"], klein.calls[-1]["height"]) == (320, 480)

    conflict = _job(client, kind="image_edit_local", inputs=inputs, dry_run=True,
                    params={**params, "width": 1024, "height": 1024})
    assert conflict.status_code == 400
    assert conflict.json()["field"] == "width"
    assert "framing" in conflict.json()["detail"]


def test_rerun_replays_the_same_plan(client, enqueued, cast, faces, klein_slot):
    r = _job(client, kind="image_edit_local", params={"prompt": "she reads", "seed": 11},
             inputs={"references": _character_and_outfit(cast)})
    first = db.get_job(r.json()["job_id"])
    again = client.post(f"/api/jobs/{first.id}/rerun")
    assert again.status_code == 200, again.text
    second = db.get_job(again.json()["job_id"])
    for key in ("reference_plan", "image_paths", "model_prompt", "identity_ref", "prompt",
                "reference_prompts", "seed"):
        assert second.params[key] == first.params[key], key


# ---- the remote handler -------------------------------------------------------------------------
@pytest.fixture()
def remote(monkeypatch, host_runs_here):
    calls: list[dict] = []

    def edit_image(images, *, prompt, **_kw):
        calls.append({"images": images, "prompt": prompt, **_kw})
        return Image.new("RGB", (64, 48), (0, 0, 0))

    monkeypatch.setattr(pipelines, "edit_image", edit_image)
    return calls


@pytest.mark.parametrize("references_by_role", [False, True])
def test_remote_edit_match_input_follows_last_allocated_reference(client, no_queue, references_by_role):
    portrait, body = _image(size=(1254, 1254)), _image(size=(836, 1881))
    inputs = ({"references": {"identity": [portrait, body]}} if references_by_role
              else {"images": [portrait, body]})
    response = _job(client, kind="image_edit", params={"prompt": "a new outfit", "seed": 7},
                    inputs=inputs, dry_run=True)
    assert response.status_code == 200, response.text
    params = response.json()["params"]
    assert params["aspect"] == "Match input"
    assert (params["width"], params["height"]) == (672, 1536)
    assert params["output_size"] == [672, 1536]


def test_remote_edit_checks_every_reference_even_with_explicit_canvas(client, no_queue):
    response = _job(client, kind="image_edit", params={"prompt": "a coat", "aspect": "1:1"},
                    inputs={"images": [_image(size=(1, 600)), _image()]}, dry_run=True)
    assert response.status_code == 400 and response.json()["field"] == "inputs"
    assert "Image 1" in response.text


@pytest.mark.parametrize("params, expected", [
    ({"width": 768, "height": 1152}, (768, 1152)),
    ({"aspect": "1:1"}, (1024, 1024)),
])
def test_remote_edit_explicit_geometry_reaches_handler_and_rerun(client, enqueued, remote,
                                                                 params, expected):
    response = _job(client, kind="image_edit", params={"prompt": "a new outfit", **params},
                    inputs={"images": [_image(size=(836, 1881))]})
    assert response.status_code == 200, response.text
    done = _run(response.json()["job_id"])
    assert done.status == JobStatus.done, done.error
    assert (remote[0]["width"], remote[0]["height"]) == expected
    meta = db.get_asset(done.result["asset_ids"][0]).meta
    assert meta["aspect"] == params.get("aspect", "Custom")
    assert not {"aspect", "width", "height"}.intersection(meta.get("ignored_params", []))
    replay = client.post(f"/api/jobs/{done.id}/rerun")
    assert replay.status_code == 200, replay.text
    assert db.get_job(replay.json()["job_id"]).params["output_size"] == list(expected)


def test_remote_edit_legacy_plan_replay_keeps_implicit_geometry(client, remote):
    from backend.app.studio.submission import job_params

    plan = {"kind": "image_edit", "inputs": {"images": [{"asset_id": _image(size=(836, 1881))}],
                                            "references": {}},
            "effective_params": {"aspect": "1:1", "width": 1024, "height": 1024, "seed": 4,
                                 "prompt": "a new outfit", "input_fidelity": "standard"}}
    legacy = job_params(plan)
    assert "output_size" not in legacy
    done = _run(db.create_job("image_edit", legacy).id)
    assert done.status == JobStatus.done, done.error
    assert "width" not in remote[0] and "height" not in remote[0]


def test_remote_edit_refuses_adjusted_custom_size_and_high_fidelity_geometry(client, no_queue):
    inputs = {"images": [_image(size=(836, 1881)), _image(size=(1254, 1254))]}
    response = _job(client, kind="image_edit", params={"prompt": "x", "width": 769,
                    "height": 1152}, inputs=inputs, dry_run=True)
    assert response.status_code == 400 and response.json()["field"] == "width"
    for params in ({"aspect": "1:1"}, {"width": 768, "height": 1152}):
        response = _job(client, kind="image_edit", params={"prompt": "x", "input_fidelity": "high",
                        **params}, inputs=inputs, dry_run=True)
        assert response.status_code == 400 and response.json()["field"] == "aspect"
    response = _job(client, kind="image_edit", params={"prompt": "x", "input_fidelity": "high",
                    "aspect": "Match input"}, inputs=inputs, dry_run=True)
    assert response.status_code == 200, response.text
    assert (response.json()["params"]["width"], response.json()["params"]["height"]) == (836, 1881)
    assert "output_size" not in response.json()["params"]


def test_remote_edit_geometry_uses_edit_model_family(client, no_queue, monkeypatch):
    from backend.app.engine.identify import family_key
    from backend.app.generators.base import dims_for

    monkeypatch.setattr(settings, "a100_image_model", "stabilityai/stable-diffusion-xl-base-1.0")
    response = _job(client, kind="image_edit", params={"prompt": "x", "aspect": "9:16",
                    "quality": "High"}, inputs={"images": [_image()]}, dry_run=True)
    assert response.status_code == 200, response.text
    params = response.json()["params"]
    assert (params["width"], params["height"]) == dims_for(
        aspect="9:16", tier="High", device="a100", family=family_key(settings.qwen_edit_model))
    assert params["guidance"] == 4.0


def test_the_remote_handler_sends_images_in_plan_order_with_the_composed_prompt(
        client, enqueued, cast, faces, remote):
    base = _image((1, 2, 3))
    r = _job(client, kind="image_edit", params={"prompt": "put her in the coat", "seed": 5},
             inputs={"images": [base], "references": _character_and_outfit(cast)})
    assert r.status_code == 200, r.text
    job = _run(r.json()["job_id"])
    assert job.status == JobStatus.done, job.error
    plan = job.params["reference_plan"]
    assert [(e["role"], e["asset_id"]) for e in plan] == [
        ("base", base), ("identity", cast.faces[0]), ("outfit", cast.coat[0])]
    [call] = remote
    sent = [_colour_of(img) for img in call["images"]]
    assert sent == [_colour_of(db.get_asset(e["asset_id"]).path) for e in plan]
    assert call["prompt"] == (
        "Edit Picture 1: put her in the coat. Use the person from Picture 2 and the clothing "
        "from Picture 3. The person: tall, short dark hair, round glasses. The clothing: a "
        "long green wool coat.")
    meta = db.get_asset(job.result["asset_ids"][0]).meta
    assert meta["prompt"] == "put her in the coat"
    assert meta["identity"]["status"] == "no_face"
    assert any(w.startswith("Identity was not checked") for w in meta["warnings"])


def test_character_subset_keeps_selected_order_profile_and_canonical_identity(client, enqueued, cast, remote):
    selected = [cast.faces[2], cast.faces[0]]
    binding = {"reference_set": cast.character["id"], "revision": 1, "asset_ids": selected}
    response = _job(client, kind="image_edit", params={"prompt": "a new coat"},
                    inputs={"references": {"identity": binding}})
    assert response.status_code == 200, response.text
    done = _run(response.json()["job_id"])
    assert done.status == JobStatus.done, done.error
    assert [entry["asset_id"] for entry in done.params["reference_plan"]] == selected
    assert all(entry["reference_set"] == cast.character["id"] and entry["revision"] == 1
               for entry in done.params["reference_plan"])
    assert done.params["reference_prompts"]["identity"] == "tall, short dark hair, round glasses"
    assert done.params["identity_ref"] == {"reference_set": cast.character["id"], "revision": 1}
    assert [_colour_of(img) for img in remote[0]["images"]] == [
        _colour_of(db.get_asset(i).path) for i in selected]
    assert db.get_asset(done.result["asset_ids"][0]).meta["identity"]["reference_set"] == cast.character["id"]


def test_unusable_set_entries_are_skipped_and_reported(client, enqueued, cast, faces, remote):
    base = _image((1, 2, 3))
    body = {"kind": "image_edit", "params": {"prompt": "put her in the coat", "seed": 5},
            "inputs": {"images": [base], "references": _character_and_outfit(cast)}}
    db.delete_assets([cast.faces[2], cast.coat[0]])
    try:
        r = _job(client, **body)
        assert r.status_code == 200, r.text
        job = db.get_job(r.json()["job_id"])
        assert [(e["role"], e["asset_id"]) for e in job.params["reference_plan"]] == [
            ("base", base), ("identity", cast.faces[0]), ("outfit", cast.coat[1])]
        assert [(e["role"], e["asset_id"], e["reference_set"])
                for e in job.params["reference_skipped"]] == [
            ("identity", cast.faces[2], cast.character["id"]),
            ("outfit", cast.coat[0], cast.outfit["id"])]
        done = _run(job.id)
        assert done.status == JobStatus.done, done.error
        warnings = db.get_asset(done.result["asset_ids"][0]).meta["warnings"]
        assert any(f"identity #{cast.faces[2]}" in w and f"outfit #{cast.coat[0]}" in w
                   for w in warnings), warnings

        db.delete_assets(cast.coat)
        r = _job(client, **body)
        assert r.status_code == 409, r.text
        assert r.json()["field"] == "inputs.references.outfit"

        r = _job(client, kind="image_edit", params={"prompt": "x"},
                 inputs={"images": [base], "references": {"identity": [cast.faces[2]]}})
        assert r.status_code == 404 and r.json()["field"] == "inputs.references.identity[0]"
    finally:
        db.restore_assets([*cast.faces, *cast.coat])


def test_a_composed_prompt_longer_than_the_remote_worker_takes_is_refused(
        client, enqueued, cast):
    limit = op_registry.executor("image_edit").prompt_chars
    assert limit == 2000
    base = _image((1, 2, 3))

    def submit(prompt: str):
        return _job(client, kind="image_edit", params={"prompt": prompt},
                    inputs={"images": [base], "references": _character_and_outfit(cast)},
                    dry_run=True)

    r = submit("x" * limit)
    assert r.status_code == 400, r.text
    answer = r.json()
    assert answer["field"] == "prompt" and answer["code"] == "invalid_request"
    allowed = int(answer["detail"].split("at most ")[1].split(" ")[0])
    assert 0 < allowed < limit
    fits = submit("x" * allowed)
    assert fits.status_code == 200, fits.text
    assert len(fits.json()["params"]["model_prompt"]) == limit
    assert submit("x" * (allowed + 1)).status_code == 400
    assert not enqueued


# ---- registry -----------------------------------------------------------------------------------
def _entry(client) -> dict:
    return next(g for g in client.get("/api/models").json()
                if g["id"] == "image_edit_local")


def test_the_local_edit_is_offered_only_with_a_model_that_can_reference_edit(
        client, monkeypatch):
    monkeypatch.setattr(settings, "local_image_model_klein", "")
    unavailable = _entry(client)
    assert "LOCAL_IMAGE_MODEL_KLEIN" in unavailable["unavailable_reason"]
    assert "model_variant" not in {c["name"] for c in unavailable["controls"]}
    monkeypatch.setattr(settings, "local_image_model_klein", KLEIN)
    offered = _entry(client)
    assert not offered.get("unavailable_reason")
    [model] = [c for c in offered["controls"] if c["name"] == "model_variant"]
    assert [o["value"] if isinstance(o, dict) else o for o in model["options"]] == ["klein"]


# ---- sessions -----------------------------------------------------------------------------------
def test_a_session_turn_that_binds_a_character_records_the_plan(client, enqueued, cast):
    sid = client.post("/api/sessions", json={"title": "Courier"}).json()["id"]
    target = _image((1, 2, 3))
    turn = client.post(f"/api/sessions/{sid}/turns", json={
        "intent": {"operation": "edit", "target": target,
                   "references": {"identity": {"reference_set": cast.character["id"]}}},
        "jobs": [{"kind": "image_edit", "params": {"prompt": "same person, at night"},
                  "inputs": {"images": [target], "references": {
                      "identity": {"reference_set": cast.character["id"]}}}}]})
    assert turn.status_code == 200, turn.text
    job = db.get_job(turn.json()["jobs"][0]["id"])
    assert [(e["role"], e["asset_id"]) for e in job.params["reference_plan"]] == [
        ("base", target), ("identity", cast.faces[0]), ("identity", cast.faces[1])]
    assert job.params["identity_ref"] == {"reference_set": cast.character["id"], "revision": 1}
    assert job.group_id == turn.json()["group_id"]
