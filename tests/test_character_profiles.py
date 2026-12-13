"""Profile kinds on reference sets, the face embedding cache and identity scores.

Everything is synthetic: images are flat colours and embeddings are made up by
an injected scanner, so no weights are fetched and no photograph is read.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
import uuid

import pytest
from PIL import Image
from sqlalchemy import event
from sqlmodel import select

from backend.app import db, identity_eval, profiles, references, validators
from backend.app.config import settings
from backend.app.generators import identity
from backend.app.models import FaceEmbedding
from backend.app.studio.contracts import digest
from backend.app.variant_sets import service
from backend.app.variant_sets.recipe import RecipeSpec

DIM = 8


def _axis(i: int, lean: float = 0.0) -> list[float]:
    v = [lean] * DIM
    v[i] += 1.0
    return v


def _near(i: int, wobble: int, amount: float) -> list[float]:
    v = _axis(i)
    v[wobble] += amount
    return v


class Faces:
    """Stands in for detection and embedding: each test image's colour names
    the scan it gets, and every call is counted."""

    def __init__(self) -> None:
        self.by_colour: dict[tuple[int, int, int], identity_eval.FaceScan] = {}
        self.calls = 0

    def add(self, vector: list[float] | None, status: str = "ok") -> tuple[int, int, int]:
        colour = (len(self.by_colour) + 1, 7, 9)
        self.by_colour[colour] = identity_eval.FaceScan(
            "", status, face_count=0 if status == "no_face" else 1,
            face_px=120.0, confidence=0.93, box=(4.0, 4.0, 120.0, 120.0),
            embedding=identity_eval.unit(vector) if vector is not None else None)
        return colour

    def __call__(self, image: Image.Image) -> identity_eval.FaceScan:
        self.calls += 1
        found = self.by_colour[image.convert("RGB").getpixel((0, 0))]
        return identity_eval.FaceScan(found.label, found.status, found.face_count, found.face_px,
                                      found.confidence, found.box, found.embedding)


@pytest.fixture()
def faces(monkeypatch) -> Faces:
    stub = Faces()
    monkeypatch.setattr(profiles, "_scan", stub)
    return stub


def _image(colour=(120, 130, 140), size=(64, 48)) -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"prof-{uuid.uuid4().hex[:8]}.png"
    Image.new("RGB", size, colour).save(path)
    return int(db.add_asset("image", path, width=size[0], height=size[1],
                            generator="local_image:txt2img").id or 0)


def _face(faces: Faces, vector: list[float] | None, status: str = "ok") -> int:
    return _image(faces.add(vector, status))


def _roles(**roles: list[int]) -> list[dict]:
    return [{"role": name, "entries": [{"asset_id": i} for i in ids]}
            for name, ids in roles.items()]


def _create(client, kind: str, roles: list[dict], profile: dict | None = None,
            status: int = 200) -> dict:
    definition: dict = {"roles": roles}
    if profile is not None:
        definition["profile"] = profile
    response = client.post("/api/reference-sets", json={
        "name": f"{kind} {uuid.uuid4().hex[:6]}", "kind": kind, "definition": definition})
    assert response.status_code == status, response.text
    return response.json()


def _character(client, faces: Faces, vectors: list[list[float] | None],
               profile: dict | None = None) -> tuple[dict, list[int]]:
    ids = [_face(faces, v) if v is not None else _face(faces, None, "no_face") for v in vectors]
    return _create(client, "character", _roles(identity=ids), profile), ids


def _numeric_lists(value, found: list) -> list:
    if isinstance(value, list):
        if len(value) > 4 and all(isinstance(v, float | int) for v in value):
            found.append(value)
        for v in value:
            _numeric_lists(v, found)
    elif isinstance(value, dict):
        for v in value.values():
            _numeric_lists(v, found)
    return found


# ---- kinds and roles ----------------------------------------------------------------------------
def test_a_generic_set_stores_and_digests_exactly_what_it_did_before(client):
    asset = _image()
    raw = {"notes": "red scarf", "roles": [{"role": "character", "entries": [{"asset_id": asset}]}]}
    made = client.post("/api/reference-sets", json={"name": f"G {uuid.uuid4().hex[:6]}",
                                                    "definition": raw}).json()
    assert made["kind"] == "generic" and made["adapters"] == []
    assert "profile" not in made["definition"]
    before = references.Definition.model_validate(raw).model_dump()
    before.pop("profile")
    assert made["digest"] == digest(before, domain="reference-set")
    bound = references.role_entries(made["id"], None, "character")
    assert [e["asset_id"] for e in bound["entries"]] == [asset]
    refused = client.post("/api/reference-sets", json={
        "name": "with profile", "definition": {**raw, "profile": {"prompt": "x"}}})
    assert refused.status_code == 400 and refused.json()["field"] == "definition.profile"


@pytest.mark.parametrize(("kind", "roles", "code"), [
    ("character", {"pose": 1}, "missing_role"),
    ("character", {"identity": 1, "outfit": 1}, "invalid_role"),
    ("character", {"identity": 1, "hero": 1}, "invalid_role"),
    ("outfit", {"pose": 1}, "missing_role"),
    ("outfit", {"outfit": 1, "identity": 1}, "invalid_role"),
    ("style", {"scene": 1}, "missing_role"),
    ("scene", {"style": 1}, "missing_role"),
])
def test_a_profile_kind_takes_its_roles_only(client, kind, roles, code):
    body = _roles(**{name: [_image()] for name in roles})
    refused = _create(client, kind, body, status=400)
    assert refused["code"] == code


def test_each_kind_saves_with_its_own_role_and_listing_filters_by_kind(client):
    made = {kind: _create(client, kind, _roles(**{role: [_image()], "pose": [_image()]}))
            for kind, role in references.REQUIRED_ROLE.items()}
    assert {m["kind"] for m in made.values()} == set(references.REQUIRED_ROLE)
    listed = client.get("/api/reference-sets?kind=outfit").json()
    assert made["outfit"]["id"] in [s["id"] for s in listed]
    assert {s["kind"] for s in listed} == {"outfit"}
    assert client.get("/api/reference-sets?kind=person").status_code == 422


def test_the_kind_never_changes_and_rules_hold_on_update(client):
    made = _create(client, "character", _roles(identity=[_image()]))
    retyped = client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": _roles(identity=[_image()])}, "base_revision": 1,
        "kind": "outfit"})
    assert retyped.status_code == 422
    lost = client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": _roles(pose=[_image()])}, "base_revision": 1})
    assert lost.status_code == 400 and lost.json()["code"] == "missing_role"
    kept = client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": _roles(identity=[_image()], pose=[_image()])},
        "base_revision": 1})
    assert kept.status_code == 200 and kept.json()["kind"] == "character"


# ---- profiles -----------------------------------------------------------------------------------
@pytest.mark.parametrize("resource", [
    "../loras/face.safetensors", "loras/face.safetensors", "/home/x/face.safetensors",
    "local:/home/x/face.safetensors", "local:sha256:../../x",
])
def test_an_adapter_is_a_resource_id_never_a_path(client, resource):
    refused = _create(client, "character", _roles(identity=[_image()]),
                      {"adapters": [{"resource": resource, "family": "flux"}]}, status=400)
    assert refused["code"] == "invalid_identifier"
    assert refused["field"].startswith("definition.profile.adapters.0")


def test_an_adapter_that_does_not_resolve_is_reported_not_fatal(client):
    rid = "local:sha256:" + "ab" * 32
    made = _create(client, "character", _roles(identity=[_image()]), {
        "prompt": "tall, short dark hair, round glasses",
        "adapters": [{"resource": rid, "family": "flux", "scale": 0.8, "trigger": "ohwx"}]})
    assert made["adapters"] == [{"resource": rid, "status": "missing"}]
    again = client.get(f"/api/reference-sets/{made['id']}")
    assert again.status_code == 200
    assert again.json()["definition"]["profile"]["adapters"][0]["scale"] == 0.8


@pytest.mark.parametrize(("kind", "role", "profile", "field"), [
    ("character", "identity", {"prompt": "x" * 601}, "definition.profile.prompt"),
    ("outfit", "outfit", {"identity_min": 0.5}, "definition.profile.identity_min"),
    ("character", "identity", {"character": 1}, "definition.profile.character"),
    ("character", "identity", {"identity_min": 1.5}, "definition.profile.identity_min"),
    ("character", "identity", {"unknown": 1}, "definition.profile.unknown"),
])
def test_profile_fields_are_strict(client, kind, role, profile, field):
    refused = _create(client, kind, _roles(**{role: [_image()]}), profile, status=400)
    assert refused["field"] == field


def test_an_outfit_belongs_only_to_a_live_character(client):
    person = _create(client, "character", _roles(identity=[_image()]))
    plain = client.post("/api/reference-sets", json={
        "name": f"g {uuid.uuid4().hex[:6]}",
        "definition": {"roles": _roles(identity=[_image()])}}).json()
    refused = _create(client, "outfit", _roles(outfit=[_image()]),
                      {"character": plain["id"]}, status=400)
    assert refused["field"] == "definition.profile.character"
    worn = _create(client, "outfit", _roles(outfit=[_image()]),
                   {"character": person["id"], "prompt": "green raincoat, yellow boots"})
    assert worn["definition"]["profile"]["character"] == person["id"]
    client.post(f"/api/reference-sets/{person['id']}/archive")
    _create(client, "outfit", _roles(outfit=[_image()]), {"character": person["id"]},
            status=400)


def test_the_digest_follows_the_profile(client):
    roles = _roles(identity=[_image()])
    made = _create(client, "character", roles, {"prompt": "freckles"})
    same = client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": roles, "profile": {"prompt": "freckles"}},
        "base_revision": 1}).json()
    changed = client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": roles, "profile": {"prompt": "freckles, grey eyes"}},
        "base_revision": 2}).json()
    assert same["digest"] == made["digest"] != changed["digest"]


# ---- the cache ----------------------------------------------------------------------------------
def _rows(asset_id: int) -> list[FaceEmbedding]:
    with db.session() as s:
        return list(s.exec(select(FaceEmbedding).where(FaceEmbedding.asset_id == asset_id)))


def test_the_cache_scans_once_per_asset_and_model(faces, monkeypatch):
    asset = _face(faces, _axis(0))
    first = profiles.scans([asset])[asset]
    assert faces.calls == 1 and first.status == "ok"
    assert profiles.scans([asset, asset])[asset].embedding == pytest.approx(first.embedding)
    assert faces.calls == 1
    [row] = _rows(asset)
    assert row.model == profiles.MODEL_ID and len(row.vector or b"") == DIM * 4
    original = profiles.MODEL_ID
    monkeypatch.setattr(profiles, "MODEL_ID", "other-model@1")
    profiles.scans([asset])
    assert faces.calls == 2 and {r.model for r in _rows(asset)} == {"other-model@1", original}


def test_trash_keeps_the_row_and_purge_drops_it(faces):
    asset = _face(faces, _axis(0))
    profiles.scans([asset])
    db.delete_assets([asset])
    assert _rows(asset)
    assert profiles.scans([asset])[asset].status == "unreadable" and faces.calls == 1
    db.purge_deleted([asset])
    assert _rows(asset) == []


# ---- identity summary and score ----------------------------------------------------------------
def test_a_summary_reports_entries_agreement_and_outliers(client, faces):
    vectors: list[list[float] | None] = [_near(0, i, 0.05 * i) for i in range(1, 6)]
    vectors += [_axis(7), None]
    made, ids = _character(client, faces, vectors)
    response = client.get(f"/api/reference-sets/{made['id']}/identity")
    assert response.status_code == 200, response.text
    out = response.json()
    assert [e["asset_id"] for e in out["entries"]] == ids
    assert out["entries"][-1]["status"] == "no_face" and out["usable"] == 6
    assert out["outliers"] == [ids[5]]
    assert out["agreement"]["pairwise_distribution"]["n"] == 15
    assert out["threshold"] == {"value": identity.SAME_PERSON_MIN, "source": "general"}
    assert _numeric_lists(out, []) == [] and "centroid" not in json.dumps(out)


def test_a_summary_with_one_usable_reference_compares_nothing(client, faces):
    made, _ = _character(client, faces, [_axis(0), None])
    out = client.get(f"/api/reference-sets/{made['id']}/identity").json()
    assert out["usable"] == 1 and out["agreement"] is None and "note" in out


def test_scores_use_the_profile_bound_and_carry_no_vectors(client, faces):
    made, ids = _character(client, faces, [_near(0, i, 0.1) for i in range(1, 5)],
                           {"identity_min": 0.8})
    same = _face(faces, _near(0, 5, 0.1))
    other = _face(faces, _axis(6, lean=0.2))
    copy = _face(faces, _near(0, 2, 0.1))
    crowd = _face(faces, _near(0, 6, 0.1), "multiple_faces")
    blank = _face(faces, None, "no_face")
    response = client.post(f"/api/reference-sets/{made['id']}/identity/score",
                           json={"asset_ids": [same, other, copy, crowd, blank]})
    assert response.status_code == 200, response.text
    out = response.json()
    assert out["threshold"] == {"value": 0.8, "source": "profile"}
    rows = {r["asset_id"]: r for r in out["scores"]}
    assert rows[same]["passes"] is True and rows[other]["passes"] is False
    assert rows[copy]["nearest_reference"] == ids[1] and rows[copy]["near_copy"] is True
    assert rows[crowd]["status"] == "multiple_faces" and rows[crowd]["passes"] is True
    assert rows[blank]["similarity"] is None and rows[blank]["passes"] is None
    assert _numeric_lists(out, []) == []


def test_identity_routes_refuse_a_set_that_is_not_a_character(client, faces):
    outfit = _create(client, "outfit", _roles(outfit=[_image()]))
    summary = client.get(f"/api/reference-sets/{outfit['id']}/identity")
    assert summary.status_code == 400 and summary.json()["code"] == "not_a_character"
    scored = client.post(f"/api/reference-sets/{outfit['id']}/identity/score",
                         json={"asset_ids": [_image()]})
    assert scored.status_code == 400 and scored.json()["code"] == "not_a_character"
    assert client.get("/api/reference-sets/999999/identity").status_code == 404
    empty, _ = _character(client, faces, [None])
    refused = client.post(f"/api/reference-sets/{empty['id']}/identity/score",
                          json={"asset_ids": [_image()]})
    assert refused.status_code == 400 and refused.json()["code"] == "no_usable_references"


# ---- list summaries ----------------------------------------------------------------------------
def _listed(client, **query) -> dict[int, dict]:
    response = client.get("/api/reference-sets", params={"include_archived": True, **query})
    assert response.status_code == 200, response.text
    return {s["id"]: s for s in response.json()}


def test_the_list_carries_portraits_owners_counts_and_a_cached_only_health(client, faces):
    near = [_near(0, i, 0.05 * i) for i in range(1, 6)]
    steady, steady_ids = _character(client, faces, near)
    odd, _ = _character(client, faces, [*near, _axis(7), None])
    blank, _ = _character(client, faces, [None])
    fresh, fresh_ids = _character(client, faces, near[:3])
    outfit_ids = [_image(), _image()]
    outfit = _create(client, "outfit", _roles(outfit=outfit_ids), {"character": steady["id"]})
    quiet = _create(client, "outfit", _roles(outfit=[_image()]), {"character": steady["id"]})
    loose = _create(client, "outfit", _roles(outfit=[_image()]))
    look = _create(client, "style", _roles(style=[_image()]))
    plain_id = _image()
    plain = client.post("/api/reference-sets", json={
        "name": f"G {uuid.uuid4().hex[:6]}",
        "definition": {"roles": [{"role": "any", "entries": [{"asset_id": plain_id}]},
                                 {"role": "other", "entries": [{"asset_id": _image()}]}]}}).json()
    client.post(f"/api/reference-sets/{quiet['id']}/archive")

    for made in (steady, odd, blank):
        assert client.get(f"/api/reference-sets/{made['id']}/identity").status_code == 200
    calls = faces.calls
    listed = _listed(client)
    assert faces.calls == calls

    assert listed[steady["id"]]["portrait_asset_id"] == steady_ids[0]
    assert listed[steady["id"]]["character"] is None
    assert listed[steady["id"]]["counts"] == {"references": 5, "outfits": 1}
    assert listed[steady["id"]]["health"] == {"state": "ok", "usable": 5, "total": 5, "outliers": 0}
    assert listed[odd["id"]]["health"] == {"state": "review", "usable": 6, "total": 7,
                                           "outliers": 1}
    assert listed[blank["id"]]["health"] == {"state": "no_face", "usable": 0, "total": 1,
                                             "outliers": 0}
    assert listed[fresh["id"]]["health"] == {"state": "unknown", "usable": 0, "total": 3,
                                             "outliers": 0}
    assert listed[fresh["id"]]["portrait_asset_id"] == fresh_ids[0]
    assert faces.calls == calls

    assert listed[outfit["id"]]["portrait_asset_id"] == outfit_ids[0]
    assert listed[outfit["id"]]["counts"] == {"references": 2}
    assert listed[outfit["id"]]["character"] == {"id": steady["id"], "name": steady["name"],
                                                 "archived": False}
    assert listed[loose["id"]]["character"] is None and "health" not in listed[loose["id"]]
    assert listed[look["id"]]["counts"] == {"references": 1}
    assert listed[plain["id"]]["portrait_asset_id"] == plain_id
    assert listed[plain["id"]]["counts"] == {"references": 1}

    client.post(f"/api/reference-sets/{steady['id']}/archive")
    only_outfits = _listed(client, kind="outfit", include_archived=False)
    assert only_outfits[outfit["id"]]["character"] == {"id": steady["id"], "name": steady["name"],
                                                       "archived": True}
    assert quiet["id"] not in only_outfits
    assert _listed(client)[steady["id"]]["counts"]["outfits"] == 1

    client.get(f"/api/reference-sets/{fresh['id']}/identity")
    assert _listed(client)[fresh["id"]]["health"]["state"] == "ok"

    db.delete_assets([steady_ids[0]])
    trashed = _listed(client)[steady["id"]]
    assert trashed["portrait_asset_id"] is None
    assert trashed["health"]["usable"] == 4 and trashed["health"]["state"] == "review"
    assert _numeric_lists(trashed, []) == [] and "vector" not in json.dumps(trashed)


def test_the_list_costs_the_same_queries_for_any_number_of_sets(client, faces):
    def add(count: int) -> None:
        owner, _ = _character(client, faces, [_axis(0), _near(0, 1, 0.1), _near(0, 2, 0.1)])
        client.get(f"/api/reference-sets/{owner['id']}/identity")
        retired, _ = _character(client, faces, [_axis(1)])
        for _ in range(count):
            _create(client, "outfit", _roles(outfit=[_image()]), {"character": owner["id"]})
        _create(client, "outfit", _roles(outfit=[_image()]), {"character": retired["id"]})
        client.post(f"/api/reference-sets/{retired['id']}/archive")

    def cost() -> tuple[int, int]:
        statements: list[str] = []

        def count(_conn, _cursor, statement, *_args):
            statements.append(statement)

        event.listen(db._engine, "before_cursor_execute", count)
        try:
            response = client.get("/api/reference-sets")
        finally:
            event.remove(db._engine, "before_cursor_execute", count)
        return len(statements), len(response.json())

    add(2)
    small, small_sets = cost()
    for _ in range(3):
        add(4)
    large, large_sets = cost()
    assert large_sets >= small_sets + 3 * 6
    assert small == large and small <= 8


# ---- validation against a character ------------------------------------------------------------
def _output(faces: Faces, vector: list[float]):
    colour = faces.add(vector)
    path = settings.images_dir / f"out-{uuid.uuid4().hex[:8]}.png"
    Image.new("RGB", (64, 48), colour).save(path)
    return path


def test_face_identity_can_judge_against_a_character(client, faces):
    made, _ = _character(client, faces, [_near(0, i, 0.1) for i in range(1, 4)],
                         {"identity_min": 0.8})
    spec = {"face_identity_character": {"id": made["id"]}}
    verdict, results = validators.run(_output(faces, _near(0, 4, 0.1)), spec)
    [check] = [r for r in results if r.validator == "face_identity"]
    assert verdict == "passed" and check.details["minimum_source"] == "profile"
    assert check.details["reference_set"] == made["id"] and check.details["revision"] == 1
    verdict, _ = validators.run(_output(faces, _axis(5)), spec)
    assert verdict == "failed"
    looser = {**spec, "face_identity_min": 0.0}
    verdict, results = validators.run(_output(faces, _axis(5)), looser)
    assert verdict == "passed"
    assert next(r for r in results if r.validator == "face_identity").details[
        "minimum_source"] == "spec"
    outfit = _create(client, "outfit", _roles(outfit=[_image()]))
    _verdict, results = validators.run(
        _output(faces, _axis(0)), {"face_identity_character": {"id": outfit["id"]},
                                   "required": ["face_identity"]})
    unavailable = next(r for r in results if r.validator == "face_identity")
    assert unavailable.status == "fail" and not unavailable.available


def test_a_spec_names_a_character_strictly_and_a_set_pins_it(client, faces):
    with pytest.raises(ValueError):
        validators.ValidationSpec.model_validate(
            {"face_identity_character": {"id": 1, "path": "/x"}})
    made, _ = _character(client, faces, [_axis(0)])
    client.put(f"/api/reference-sets/{made['id']}", json={
        "definition": {"roles": _roles(identity=[_image()])}, "base_revision": 1})
    spec = RecipeSpec.model_validate({"stages": [
        {"operation": "image_edit", "validation": {"face_identity_character": {"id": made["id"]}}},
        {"operation": "image_edit"}]})
    pinned = service.pin_characters(spec)
    assert pinned.stages[0].validation.face_identity_character.revision == 2
    assert pinned.stages[1].validation.face_identity_character is None
    plain = client.post("/api/reference-sets", json={
        "name": f"g {uuid.uuid4().hex[:6]}",
        "definition": {"roles": _roles(identity=[_image()])}}).json()
    with pytest.raises(service.VariantSetError) as refused:
        service.pin_characters(RecipeSpec.model_validate({"stages": [
            {"operation": "image_edit",
             "validation": {"face_identity_character": {"id": plain["id"]}}}]}))
    assert refused.value.status == 400


def test_the_source_face_check_is_unchanged_without_a_character(monkeypatch, tmp_path):
    monkeypatch.setattr(identity, "_COMPARE", lambda source, output: 0.5)
    source = tmp_path / "source.png"
    Image.new("RGB", (32, 32)).save(source)
    verdict, results = validators.run(source, {"face_identity_min": 0.4},
                                      meta={"source_path": str(source)})
    check = next(r for r in results if r.validator == "face_identity")
    assert verdict == "passed" and check.details == {"score": 0.5, "minimum": 0.4}


# ---- the real scan path, numerically, in a child process ---------------------------------------
def test_a_scan_keeps_a_unit_vector_and_the_blob_round_trips():
    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numeric embedding check needs the optional imaging environment")
    code = textwrap.dedent('''
        import numpy as np
        from PIL import Image
        from backend.app import profiles
        from backend.app.generators import identity

        marks = ((40.0, 50.0), (72.0, 50.0), (56.0, 68.0), (43.0, 88.0), (69.0, 88.0))
        strong = identity.Face(box=(10.0, 12.0, 100.0, 100.0), landmarks=marks, score=0.95)
        weak = identity.Face(box=(300.0, 12.0, 90.0, 90.0), landmarks=marks, score=0.90)
        embedded = []

        def embed(img, face):
            embedded.append(face)
            return np.arange(1, 129, dtype=np.float32) * 3.0

        identity.unavailable_reason = lambda: None
        identity.embed = embed
        image = Image.new("RGB", (420, 140))
        identity.detect = lambda img: [strong]
        one = profiles._scan(image)
        assert one.status == "ok" and isinstance(one.embedding, tuple)
        assert abs(sum(v * v for v in one.embedding) - 1.0) < 1e-9
        back = profiles._unpack(profiles._pack(one.embedding))
        assert np.allclose(back, one.embedding, atol=1e-7)
        identity.detect = lambda img: [strong, weak]
        two = profiles._scan(image)
        assert two.status == "multiple_faces" and two.embedding is not None
        assert embedded[-1] == strong and two.face_count == 2
    ''')
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
