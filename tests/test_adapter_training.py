"""Character adapter training without a GPU.

Images are synthetic patterns and faces come from an injected scanner, as in
test_character_profiles. Encoding, training and probe rendering are replaced by
fakes that write what the real ones would (checkpoint files, probe images), so
the planning, the run's phases, resume, checkpoint choice, attaching and the
API are the real code.
"""
from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from sqlmodel import select

from backend.app import db, identity_eval, modelprobe, profiles, references
from backend.app import migrations as mig
from backend.app.config import ROOT as APP_ROOT
from backend.app.config import settings
from backend.app.models import JobKind, JobStatus, TrainingRun
from backend.app.queue import CancelledJob
from backend.app.training import (
    adapters,
    bootstrap,
    captions,
    dataset,
    families,
    job,
    probes,
    runs,
    selection,
    service,
    storage,
    trainer,
)

DIM = 32
ROOT = Path(__file__).resolve().parents[1]


def _vector(i: int, wobble: float = 0.4) -> tuple[float, ...]:
    """One person's face: cosine about 0.86 between different `i`."""
    v = [0.0] * DIM
    v[0] = 1.0
    v[1 + i % (DIM - 2)] = wobble
    return identity_eval.unit(v)


def _other() -> tuple[float, ...]:
    v = [0.0] * DIM
    v[DIM - 1] = 1.0
    return identity_eval.unit(v)


# ---- pure planning ------------------------------------------------------------------------------
def _ref(asset_id: int, *, size=(1024, 1024), face=(400.0, 200.0, 240.0, 240.0),
         vector=None, status="ok", dhash=None, content=None) -> dataset.Reference:
    return dataset.Reference(
        asset_id, size[0], size[1], content_hash=content or f"h{asset_id}",
        dhash=dhash if dhash is not None else random.Random(asset_id).getrandbits(64),
        face_status=status, face_box=face,
        embedding=vector if vector is not None else _vector(asset_id))


def test_plan_rejects_unreadable_faceless_duplicate_and_outlier_references():
    refs = [_ref(i) for i in range(1, 13)]
    refs.append(_ref(20, status="no_face", vector=None))
    refs[-1].embedding = None
    refs.append(_ref(21, status="multiple_faces"))
    refs.append(_ref(22, content="h3"))
    refs.append(_ref(23, dhash=refs[4].dhash ^ 0b101))
    refs.append(_ref(24, vector=_other()))
    unreadable = _ref(25)
    unreadable.readable = False
    refs.append(unreadable)
    planned = dataset.plan(refs, resolution=768, seed=0)
    reasons = {i.asset_id: i.reason for i in planned.rejected}
    assert set(reasons) == {20, 21, 22, 23, 24, 25}
    assert "no face" in reasons[20] and "more than one face" in reasons[21]
    assert reasons[22] == "a near duplicate of asset 3"
    assert reasons[23] == "a near duplicate of asset 5"
    assert "disagrees with the rest of the set" in reasons[24]
    assert "could not be read" in reasons[25]
    assert not planned.problems
    assert len(planned.holdout) == 2 and len(planned.train) == 10


def test_the_split_is_deterministic_seeded_and_covers_every_framing():
    faces = [(400.0, 100.0, 300.0, 300.0), (450.0, 150.0, 120.0, 120.0), (480.0, 80.0, 60.0, 60.0)]
    refs = [_ref(i, face=faces[i % 3]) for i in range(1, 16)]
    first = dataset.plan(refs, resolution=768, seed=7)
    again = dataset.plan(list(reversed(refs)), resolution=768, seed=7)
    held = {i.asset_id for i in first.holdout}
    assert held == {i.asset_id for i in again.holdout}
    assert {i.framing for i in first.holdout} == {"close_up", "half_body", "full_body"}
    others = {frozenset(i.asset_id for i in dataset.plan(refs, resolution=768, seed=s).holdout)
              for s in range(8)}
    assert len(others) > 1
    for item in first.holdout:
        assert item.crop is None and item.bucket is None


def test_one_photograph_never_lands_on_both_sides_of_the_split():
    photo = _pattern((1, 2, 3), 1, size=(1024, 1024))
    crop = photo.crop((100, 60, 924, 884)).resize((1024, 1024))
    assert dataset.hamming(dataset.dhash(photo), dataset.dhash(crop)) > \
        dataset.NEAR_DUPLICATE_BITS, "the crop is not caught as a near duplicate"
    same_face = identity_eval.unit([*_vector(30)[:-1], 0.05])
    refs = [_ref(i) for i in range(1, 11)]
    refs.append(_ref(50, dhash=dataset.dhash(photo), vector=_vector(30), content="orig"))
    refs.append(_ref(51, dhash=dataset.dhash(crop), vector=same_face, content="crop"))
    assert sorted(len(g) for g in dataset.same_photo_groups(refs)) == [1] * 10 + [2]
    together = 0
    for seed in range(64):
        roles = {i.asset_id: i.role for i in dataset.plan(refs, resolution=768, seed=seed).items}
        assert roles[50] == roles[51] != "rejected"
        together += roles[50] == "holdout"
    assert together, "the pair is still held out, as a pair, for some seeds"


def test_crops_fit_a_bucket_and_small_images_are_reported_not_hidden():
    refs = [_ref(i) for i in range(1, 12)]
    refs.append(_ref(30, size=(500, 500), face=(200.0, 100.0, 120.0, 120.0)))
    refs.append(_ref(31, size=(300, 300), face=(100.0, 60.0, 80.0, 80.0)))
    planned = dataset.plan(refs, resolution=768, seed=1)
    by_id = {i.asset_id: i for i in planned.items}
    for item in planned.train:
        assert item.crop is not None and item.bucket is not None
        x, y, _, _ = item.crop
        assert item.bucket[0] % 16 == 0 and item.bucket[1] % 16 == 0
        assert x >= 0 and y >= 0
    if by_id[30].role == "train":
        assert by_id[30].upscale == pytest.approx(768 / 500, abs=0.01)
    assert by_id[31].role in ("rejected", "holdout")
    if by_id[31].role == "rejected":
        assert "enlarged 2.56x" in by_id[31].reason
    view = planned.view()
    assert view["counts"]["upscaled"] == sum(1 for i in planned.train if i.upscale)


def test_the_crop_keeps_the_face_in_frame():
    box = dataset.crop_box(2000, 1000, (768, 768), (1500.0, 100.0, 200.0, 200.0))
    x, _, w, h = box
    assert (w, h) == (1000, 1000)
    assert x <= 1500 and x + w >= 1700


def test_too_few_usable_references_is_a_problem_naming_the_minimum():
    planned = dataset.plan([_ref(i) for i in range(1, 7)], resolution=768, seed=0)
    assert planned.problems and "at least 8 to train" in planned.problems[0]
    assert not planned.holdout


# ---- captions -----------------------------------------------------------------------------------
@pytest.mark.parametrize(("raw", "kept", "gone"), [
    ("A woman with long red hair and green eyes sits in a cafe wearing a blue coat.",
     "zqmira woman sits in a cafe wearing a blue coat.", ["red hair", "green eyes"]),
    ("The image shows a young man with a beard on a street. He has short brown hair.",
     "zqmira man on a street.", ["beard", "young", "brown hair"]),
    ("A smiling woman in a red dress by a window. Her long hair falls loose.",
     "Smiling zqmira woman in a red dress by a window.", ["long hair"]),
    ("In this photo, a beautiful blonde woman laughs.",
     "In this photo, zqmira woman laughs.", ["blonde", "beautiful"]),
    ("A woman reads. She has dark brown hair and is wearing a green sweater.",
     "zqmira woman reads. She is wearing a green sweater.", ["dark brown hair"]),
    ("A woman sits. She has a white cup in her hands and has green eyes.",
     "zqmira woman sits. She has a white cup in her hands.", []),
])
def test_captions_keep_what_can_change_and_drop_identity_traits(raw, kept, gone):
    shaped = captions.shape(raw, "zqmira")
    assert shaped.text == kept
    removed = " ".join(shaped.removed)
    for trait in gone:
        assert trait in removed and trait not in shaped.text


def test_a_caption_without_a_named_person_gets_the_trigger_in_front():
    shaped = captions.shape("A close-up in front of a brick wall.", "zqmira", "woman")
    assert shaped.text.startswith("A photo of zqmira woman.")


# ---- selection ----------------------------------------------------------------------------------
def _probe(framing: str, seed: int, likeness: float, share: float, bits: int) -> dict:
    return {"framing": framing, "seed": seed, "likeness": likeness, "train_similarity": 0.5,
            "face_share": share, "dhash": bits}


def _summary(likeness: float, *, ordered: bool = True, distinct: bool = True) -> dict:
    shares = (0.3, 0.12, 0.05) if ordered else (0.1, 0.1, 0.1)
    hashes = (0, 2 ** 40 - 1, 2 ** 64 - 1) if distinct else (0, 0, 1)
    results = [_probe(f, seed, likeness, shares[i], hashes[i])
               for seed in (11, 22) for i, f in enumerate(selection.ORDER)]
    return selection.summarize(results, 0.363)


def test_a_run_fetches_the_base_and_the_target_files_its_cache_phase_loads(monkeypatch):
    """The cache phase loads the target model's VAE and text encoder with
    local_files_only. A session host that never rendered with that model has
    neither, so the run fetches them with the base."""
    import huggingface_hub

    family = families.FAMILIES[0]
    fetched: list[tuple[str, str | None, str]] = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, revision=None, **_kw: fetched.append(
                            (repo, revision, name)))
    job._ensure_weights(family, "maker/target", "abc123", lambda fraction, message: None)
    assert fetched == (
        [(family.base_repo, family.base_revision, name) for name in family.base_files]
        + [("maker/target", "abc123", name) for name in family.target_files])
    assert any(name.startswith("vae/") for name in family.target_files)
    assert any(name.startswith("text_encoder/") for name in family.target_files)
    assert "tokenizer/chat_template.jinja" in family.target_files, (
        "the prompt encoder applies the chat template, which lives in its own file")


def test_the_best_held_out_likeness_wins_and_collapse_is_never_chosen():
    baseline = _summary(0.1)
    candidates = {250: _summary(0.40), 500: _summary(0.55, distinct=False),
                  750: _summary(0.45), 1000: _summary(0.45)}
    step, reasons = selection.choose(candidates, baseline)
    assert step == 750, "500 collapsed; 750 and 1000 tie and the earlier wins"
    assert reasons[500] and "too alike" in reasons[500][0]
    assert not reasons[750]
    assert selection.choose({1: _summary(0.6, ordered=False)}, baseline)[0] is None


def test_a_summary_counts_passing_probes_and_the_copy_gap():
    s = _summary(0.4)
    assert s["passing"] == 6 and s["framing_order"] == 1.0
    assert s["copy_gap"] == pytest.approx(0.1)


def test_a_checkpoint_that_reproduces_training_photos_is_not_chosen():
    baseline = {**_summary(0.1), "copy_gap": 0.05}
    copying = [{**p, "train_similarity": 0.8}
               for p in [_probe(f, seed, 0.45, s, b) for seed in (11, 22) for f, s, b in
                         zip(selection.ORDER, (0.3, 0.12, 0.05), (0, 2 ** 40 - 1, 2 ** 64 - 1),
                             strict=True)]]
    step, reasons = selection.choose({250: selection.summarize(copying, 0.363),
                                      500: _summary(0.40)}, baseline)
    assert step == 500 and "resemble one training photo" in reasons[250][0]


def _null_trial(rng: random.Random, sd: float) -> bool:
    """One run of an adapter that changes nothing: every probe likeness is noise."""
    shares = {"close_up": 0.3, "half_body": 0.12, "full_body": 0.05}
    bits = {"close_up": 0, "half_body": 2 ** 40 - 1, "full_body": 2 ** 64 - 1}

    def draw(seeds):
        return [{"framing": f, "seed": s, "likeness": rng.gauss(0.5, sd), "train_similarity": 0.5,
                 "face_share": shares[f], "dhash": bits[f]} for f in shares for s in seeds]

    base = selection.summarize(draw(families.PROBE_SEEDS), 0.363)
    steps = {step: selection.summarize(draw(families.PROBE_SEEDS), 0.363)
             for step in (250, 500, 750, 1000)}
    chosen, _ = selection.choose(steps, base)
    if chosen is None:
        return False
    scales = {1.0: steps[chosen], 0.75: selection.summarize(draw(families.PROBE_SEEDS), 0.363),
              1.25: selection.summarize(draw(families.PROBE_SEEDS), 0.363)}
    if selection.choose_scale(scales, base) is None:
        return False
    return bool(selection.confirm(draw(families.CONFIRM_SEEDS),
                                  draw(families.CONFIRM_SEEDS))["passes"])


@pytest.mark.parametrize("sd", [0.05, 0.1, 0.2])
def test_the_attach_gate_rarely_passes_an_adapter_that_changes_nothing(sd):
    rng = random.Random(0)
    trials = 2000
    rate = sum(_null_trial(rng, sd) for _ in range(trials)) / trials
    assert rate < 0.05, rate


def test_scale_ties_go_to_the_scale_nearest_one():
    baseline = _summary(0.1)
    assert selection.choose_scale({0.75: _summary(0.5), 1.0: _summary(0.5),
                                   1.25: _summary(0.49)}, baseline) == 1.0
    assert selection.choose_scale({0.75: _summary(0.3), 1.25: _summary(0.6, distinct=False)},
                                  baseline) == 0.75


# ---- the run's phases ---------------------------------------------------------------------------
@pytest.mark.parametrize(("current", "to", "ok"), [
    ("queued", "preparing", True), ("preparing", "caching", True),
    ("training", "evaluating", True), ("training", "caching", False),
    ("canceled", "preparing", True), ("failed", "training", False),
    ("evaluating", "canceled", True), ("done", "preparing", False),
])
def test_runs_move_forward_and_restart_only_from_preparing(current, to, ok):
    if ok:
        runs.check_transition(current, to)
    else:
        with pytest.raises(runs.TransitionError):
            runs.check_transition(current, to)


def test_estimates_interpolate_measured_rows_and_refuse_with_a_setting_that_fits():
    family = families.TrainFamily(
        **{**families.FAMILIES[0].__dict__,
           "measured": (families.Measured(512, 32, 8.0, 1.0),
                        families.Measured(1024, 32, 14.0, 4.0))})
    mid = family.estimate(768, 32)
    assert mid is not None and 8.0 < mid.peak_vram_gb < 14.0 and 1.0 < mid.seconds_per_step < 4.0
    assert family.estimate(768, 8) is None
    refused = families.fit(family, families.Settings(resolution=1024), card_gb=12.0)
    assert not refused["fits"]
    assert {"resolution": 768, "rank": 32} in refused["would_fit"]
    assert families.fit(family, families.Settings(resolution=512), card_gb=12.0)["fits"]


# ---- a character in the library -----------------------------------------------------------------
class Faces:
    """Each image's top-left pixel names the scan the stub returns for it."""

    def __init__(self) -> None:
        self.by_colour: dict[tuple[int, int, int], identity_eval.FaceScan] = {}

    def add(self, vector, status: str = "ok") -> tuple[int, int, int]:
        colour = (len(self.by_colour) % 250 + 1, len(self.by_colour) // 250 + 3, 211)
        self.by_colour[colour] = identity_eval.FaceScan(
            "", status, face_count=0 if status == "no_face" else 1, face_px=200.0,
            confidence=0.9, box=(150.0, 60.0, 200.0, 200.0),
            embedding=identity_eval.unit(vector) if vector is not None else None)
        return colour

    def __call__(self, image: Image.Image) -> identity_eval.FaceScan:
        return self.by_colour[image.convert("RGB").getpixel((0, 0))]


@pytest.fixture()
def faces(monkeypatch) -> Faces:
    stub = Faces()
    monkeypatch.setattr(profiles, "_scan", stub)
    return stub


def _pattern(colour: tuple[int, int, int], seed: int, size=(512, 640)) -> Image.Image:
    rng = random.Random(seed)
    image = Image.new("RGB", size, (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle((x, y, x + rng.randrange(40, 200), y + rng.randrange(40, 200)),
                       fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    image.putpixel((0, 0), colour)
    return image


def _asset(faces: Faces, vector, seed: int, status: str = "ok") -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"train-{uuid.uuid4().hex[:8]}.png"
    image = _pattern(faces.add(vector, status), seed)
    image.save(path)
    return int(db.add_asset("image", path, width=image.width, height=image.height,
                            generator="local_image:txt2img").id or 0)


def _character(faces: Faces, count: int = 12, extra: list[int] | None = None) -> tuple[int, list]:
    base = random.randrange(10 ** 6)
    ids = [_asset(faces, _vector(i), base + i) for i in range(count)] + (extra or [])
    found = references.create(f"Mira {uuid.uuid4().hex[:6]}", {
        "roles": [{"role": "identity", "entries": [{"asset_id": i} for i in ids]}]},
        kind="character")
    return int(found["id"]), ids


@pytest.fixture()
def offline(monkeypatch):
    """No GPU, no Hub: the target model is configured and the card has 16 GB."""
    monkeypatch.setattr(service, "target_model", lambda family: ("acme/klein-4b", "r1"))
    monkeypatch.setattr(service, "_card_gb", lambda: 16.0)
    monkeypatch.setattr(service, "_base_cached", lambda family: True)
    monkeypatch.setattr(service, "_target_cached", lambda family, repo, revision: True)


def _captions(ids: list[int]) -> dict[int, str]:
    return {i: f"A woman with dark hair standing in room {i}." for i in ids}


def _no_runs() -> bool:
    with db.session() as s:
        return not s.exec(select(TrainingRun)).all()


def test_the_plan_route_is_a_dry_run(client, faces, offline):
    with db.session() as s:
        before = len(s.exec(select(TrainingRun)).all())
    blank = _asset(faces, None, 1, status="no_face")
    set_id, _ = _character(faces, extra=[blank])
    response = client.post(f"/api/reference-sets/{set_id}/training/plan", json={})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dataset"]["counts"] == {"references": 13, "train": 10, "holdout": 2,
                                         "rejected": 1, "upscaled": 10}
    assert body["ready"] and body["trigger"].startswith("zqmira")
    assert body["base_model"]["id"] == "black-forest-labs/FLUX.2-klein-base-4B"
    rejected = [i for i in body["dataset"]["items"] if i["role"] == "rejected"]
    assert rejected == [{"asset_id": blank, "content_hash": rejected[0]["content_hash"],
                         "role": "rejected", "reason": "no face was found"}]
    with db.session() as s:
        assert len(s.exec(select(TrainingRun)).all()) == before
    assert str(settings.images_dir) not in response.text


def test_a_set_that_cannot_train_is_refused_with_the_reason(client, faces, offline):
    set_id, _ = _character(faces, count=5)
    response = client.post(f"/api/reference-sets/{set_id}/training",
                           json={"settings": {"steps": 100}})
    assert response.status_code == 400
    assert response.json()["code"] == "not_trainable"
    assert "at least 8 to train" in response.json()["detail"]


def test_settings_are_strict(client, faces, offline):
    set_id, _ = _character(faces)
    for bad in ({"rank": 12}, {"resolution": 900}, {"steps": 10}, {"optimizer": "prodigy"}):
        response = client.post(f"/api/reference-sets/{set_id}/training/plan",
                               json={"settings": bad})
        assert response.status_code in (400, 422), bad


def test_creating_a_run_queues_one_job_and_is_idempotent(client, faces, offline, no_queue):
    set_id, ids = _character(faces)
    body = {"settings": {"steps": 100, "checkpoint_every": 50},
            "captions": {str(i): t for i, t in _captions(ids).items()},
            "request_id": uuid.uuid4().hex}
    first = client.post(f"/api/reference-sets/{set_id}/training", json=body)
    assert first.status_code == 200, first.text
    run = first.json()
    assert run["status"] == "queued" and run["job"]["status"] == "queued"
    assert db.get_job(run["job"]["id"]).kind == JobKind.adapter_train.value
    assert db.get_job(run["job"]["id"]).params["run_id"] == run["id"]
    again = client.post(f"/api/reference-sets/{set_id}/training", json=body)
    assert again.json()["id"] == run["id"] and again.json()["duplicate"] is True
    busy = client.post(f"/api/reference-sets/{set_id}/training",
                       json={**body, "request_id": uuid.uuid4().hex})
    assert busy.status_code == 409 and busy.json()["code"] == "busy"
    assert client.post(f"/api/training-runs/{run['id']}/resume").status_code == 409
    listed = client.get("/api/training-runs", params={"reference_set": set_id}).json()
    assert [r["id"] for r in listed] == [run["id"]]
    captioned = [i for i in run["dataset"]["items"] if i["role"] == "train"]
    assert all(i["caption"].startswith(f"{run['trigger']} woman standing") for i in captioned)
    assert all("hair" not in i["caption"] for i in captioned)


def test_the_job_api_does_not_take_training_jobs(client):
    response = client.post("/api/jobs", json={"kind": "adapter_train", "params": {"run_id": 1}})
    assert response.status_code in (400, 404)
    kinds = client.get("/api/jobs/kinds").json()
    assert "adapter_train" not in json.dumps(kinds)


# ---- running a run with fakes -------------------------------------------------------------------
def _safetensors(path: Path, keys: list[str]) -> None:
    header: dict = {"__metadata__": {"modelspec.architecture": "flux2/lora"}}
    for n, key in enumerate(keys):
        header[key] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [4 * n, 4 * n + 4]}
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4 * len(keys))


FLUX2_KEYS = ["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight",
              "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_B.weight",
              "transformer.transformer_blocks.0.attn.to_q.lora_A.weight"]


class Fakes:
    """Stand-ins for the GPU phases that write what the real ones write."""

    def __init__(self, likeness: dict) -> None:
        self.likeness = likeness
        self.cancel_at: tuple[str, int] | None = None
        self.renders: dict[str, int] = {}
        self.trained_from: list[int] = []
        self.freed: list[bool] = []

    def cache(self, family, repo, revision, samples, path, progress):
        assert samples and all(s.caption.startswith("zq") for s in samples)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cache")
        return {"seconds": 1.0, "peak_vram_gb": 3.0}

    def train(self, family, run_settings, *, token, cache_path, count, metadata, progress,
              on_checkpoint):
        done = [s for s in run_settings.checkpoints() if storage.checkpoint_file(token, s).is_file()]
        start = done[-1] if done else 0
        self.trained_from.append(start)
        for step in run_settings.checkpoints():
            if step <= start:
                continue
            if self.cancel_at == ("train", step):
                self.cancel_at = None
                raise CancelledJob()
            _safetensors(storage.checkpoint_file(token, step), FLUX2_KEYS)
            on_checkpoint(step, 0.1)
            progress(step / run_settings.steps, f"step {step}")
        return trainer.Outcome(run_settings.steps, [0.2, 0.1],
                               {"seconds_per_step": 1.0, "peak_vram_gb": 9.0, "peak_rss_gb": 6.0})

    def render(self, prompt, seed, adapter, scale):
        key = f"{adapter}@{scale}" + ("/confirm" if seed in families.CONFIRM_SEEDS else "")
        self.renders[key] = self.renders.get(key, 0) + 1
        if self.cancel_at == ("probe", sum(self.renders.values())):
            self.cancel_at = None
            raise CancelledJob()
        framing = next(f for f, p in families.probe_prompts("", "") if p.split(" of ")[0]
                       in prompt)
        image = Image.new("RGB", (64, 96), (9, 9, 9))
        image.info.update({"framing": framing, "adapter": adapter or "", "scale": scale})
        return image

    def measure(self, image, holdout, train):
        framing, adapter, scale = (image.info["framing"], image.info["adapter"],
                                   image.info["scale"])
        step = int(adapter.rsplit("-", 1)[1].split(".")[0]) if adapter else None
        shares = {"close_up": 0.3, "half_body": 0.12, "full_body": 0.05}
        bits = {"close_up": 0, "half_body": 2 ** 40 - 1, "full_body": 2 ** 64 - 1}
        return {"face": "ok", "likeness": self.likeness.get((step, scale), 0.1),
                "train_similarity": 0.5, "face_share": shares[framing], "dhash": bits[framing]}


@pytest.fixture()
def fakes(monkeypatch, offline):
    from backend.app.generators import local_image

    made = Fakes({(50, 1.0): 0.42, (100, 1.0): 0.47, (100, 0.75): 0.44, (100, 1.25): 0.48})
    monkeypatch.setattr(job, "_ensure_weights", lambda family, target, revision, progress: None)
    monkeypatch.setattr(local_image, "_free", lambda: made.freed.append(True))
    monkeypatch.setattr(trainer, "cache", made.cache)
    monkeypatch.setattr(trainer, "train", made.train)
    monkeypatch.setattr(probes, "render_with", lambda target: made.render)
    monkeypatch.setattr(probes, "measure", made.measure)
    yield made
    for path in (storage.trained_dir(), settings.loras_dir / ".training", settings.training_path):
        shutil.rmtree(path, ignore_errors=True)


def _run(set_id: int, ids: list[int], steps: int = 100) -> TrainingRun:
    return service.create(set_id, families.Settings(steps=steps, checkpoint_every=50),
                          caption_overrides=_captions(ids))


def _call(row: TrainingRun) -> dict:
    job_row = db.create_job("adapter_train", {"run_id": row.id})
    return job.run_training(int(job_row.id), {"run_id": row.id}, lambda *a, **k: None)


def test_a_canceled_run_resumes_where_it_stopped_and_attaches(client, faces, fakes):
    set_id, ids = _character(faces)
    before = references.get(set_id)
    row = _run(set_id, ids)

    fakes.cancel_at = ("train", 100)
    with pytest.raises(CancelledJob):
        _call(row)
    stopped = runs.require(int(row.id))
    assert stopped.status == "canceled" and [c["step"] for c in stopped.checkpoints] == [50]

    fakes.cancel_at = ("probe", 8)
    with pytest.raises(CancelledJob):
        _call(row)
    assert fakes.trained_from == [0, 50]
    assert len(runs.require(int(row.id)).evaluation["results"]["baseline"]) == 6

    result = _call(row)
    assert fakes.trained_from == [0, 50, 100]
    assert fakes.renders["None@0.0"] == 6, "the baseline is not rendered again on resume"
    assert fakes.renders["None@0.0/confirm"] == 12
    assert fakes.renders[f"{storage.checkpoint_library_path(row.token, 100)}@1.25/confirm"] == 12
    assert fakes.freed, "the real free_all ran before training"
    done = runs.require(int(row.id))
    assert done.status == "done" and done.chosen_step == 100 and done.adapter_scale == 1.25
    assert result["attached_revision"] == before["revision"] + 1
    confirmation = done.evaluation["confirmation"]
    assert confirmation["passes"] and confirmation["pairs"] == 12
    assert confirmation["gain"] == pytest.approx(0.38)
    assert not storage.run_dir(row.token).exists(), "a done run keeps no working files"
    assert not storage.checkpoint_dir(row.token).exists()

    head = references.get(set_id)
    assert head["revision"] == before["revision"] + 1
    assert head["definition"]["roles"] == before["definition"]["roles"]
    adapter = head["definition"]["profile"]["adapters"][0]
    assert adapter == {"resource": done.resource_id, "family": "flux2", "scale": 1.25,
                       "trigger": done.manifest["trigger"]}

    usable = adapters.for_profile(set_id, "flux2")
    assert usable == [{"path": usable[0]["path"], "weight": 1.25,
                       "resource": done.resource_id, "trigger": done.manifest["trigger"]}]
    path = settings.loras_dir / usable[0]["path"]
    assert path.parent == storage.trained_dir()
    assert modelprobe.probe_file(path).family == "flux2"
    assert json.loads(path.with_suffix(".json").read_text())["recommended_weight"] == 1.25
    assert adapters.for_profile(set_id, "zimage") == []
    assert adapters.for_profile(set_id, "flux2", before["revision"]) == []

    from backend.app import loras
    listed = [Path(e["path"]) for e in loras.list_loras()]
    assert Path(usable[0]["path"]) in listed
    assert not any(p.parts[0] == ".training" for p in listed)

    view = client.get(f"/api/training-runs/{row.id}").json()
    assert view["status"] == "done" and view["evaluation"]["label"] == "automated estimate"
    assert view["evaluation"]["baseline"]["likeness"] == 0.1
    assert [c["step"] for c in view["evaluation"]["checkpoints"]] == [50, 100]
    text = json.dumps(view)
    assert str(APP_ROOT) not in text and str(Path.home()) not in text

    assert _call(row)["run_id"] == row.id, "a finished run's job is a no-op"


def test_an_adapter_no_better_than_the_baseline_is_not_attached(client, faces, fakes):
    fakes.likeness = {}
    set_id, ids = _character(faces)
    before = references.get(set_id)["revision"]
    row = _run(set_id, ids)
    with pytest.raises(adapters.NotAttached):
        _call(row)
    failed = runs.require(int(row.id))
    assert failed.status == "failed" and "did not raise held-out face likeness" in failed.error
    assert failed.resource_id is None
    assert references.get(set_id)["revision"] == before
    assert storage.checkpoint_dir(row.token).is_dir(), "an unfinished run keeps what resume needs"


def test_free_all_is_called_with_a_reason_the_real_function_takes():
    import inspect

    from backend.app.generators import local_image

    assert "reason" in inspect.signature(local_image.free_all).parameters


def test_deleting_a_run_refuses_an_attached_adapter_unless_detached(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    _call(row)
    done = runs.require(int(row.id))
    trained = settings.loras_dir / str(adapters.for_profile(set_id, "flux2")[0]["path"])
    refused = client.delete(f"/api/training-runs/{row.id}")
    assert refused.status_code == 409 and refused.json()["code"] == "attached"
    assert "Mira" in refused.json()["detail"] and trained.is_file()
    head = references.get(set_id)["revision"]
    response = client.delete(f"/api/training-runs/{row.id}", params={"detach": "true"})
    assert response.status_code == 200, response.text
    assert response.json() == {"deleted": row.id, "detached": True}
    after = references.get(set_id)
    assert after["revision"] == head + 1
    assert not (after["definition"].get("profile") or {}).get("adapters")
    assert not trained.exists() and not trained.with_suffix(".json").exists()
    assert runs.get(int(row.id)) is None
    assert client.get(f"/api/training-runs/{done.id}").status_code == 404


def test_deleting_an_unfinished_run_removes_its_files(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    fakes.cancel_at = ("train", 100)
    with pytest.raises(CancelledJob):
        _call(row)
    assert storage.run_dir(row.token).is_dir() and storage.checkpoint_dir(row.token).is_dir()
    assert client.delete(f"/api/training-runs/{row.id}").status_code == 200
    assert not storage.run_dir(row.token).exists()
    assert not storage.checkpoint_dir(row.token).exists()


def test_purging_a_reference_photo_removes_the_runs_files(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    fakes.cancel_at = ("train", 100)
    with pytest.raises(CancelledJob):
        _call(row)
    held = next(i["asset_id"] for i in row.manifest["items"] if i["role"] == "holdout")
    db.delete_assets([held])
    assert storage.run_dir(row.token).is_dir(), "trash alone keeps the files"
    db.purge_deleted([held])
    assert not storage.run_dir(row.token).exists()
    assert not storage.checkpoint_dir(row.token).exists()
    gone = runs.require(int(row.id))
    assert gone.metrics["files_removed"] == "a reference photo was purged"
    response = client.post(f"/api/training-runs/{row.id}/resume")
    assert response.status_code == 409 and response.json()["code"] == "files_removed"


def test_a_crop_interrupted_mid_write_is_not_reused(client, faces, fakes, monkeypatch):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    real_save = Image.Image.save

    def dies(self, fp, *args, **kwargs):
        Path(fp).write_bytes(b"\x89PNG truncated")
        raise OSError("killed")

    monkeypatch.setattr(Image.Image, "save", dies)
    with pytest.raises(OSError):
        _call(row)
    assert not list(storage.dataset_dir(row.token).glob("*.png"))
    monkeypatch.setattr(Image.Image, "save", real_save)
    _call(row)
    assert runs.require(int(row.id)).status == "done"


def test_caching_stops_within_one_item_of_a_cancel():
    seen: list[str] = []

    class Module:
        def encode_images(self, repo, revision, images, tick):
            for done in range(1, len(images) + 1):
                seen.append(f"image {done}")
                tick(done)
            return list(images)

        def encode_prompts(self, repo, revision, prompts, tick):
            seen.append("prompts")
            return list(prompts)

    def progress(frac, message):
        if message == "encoded image 2/5":
            raise CancelledJob()

    released: list[bool] = []
    samples = [trainer.Sample(str(i), "c", lambda: Image.new("RGB", (8, 8))) for i in range(5)]
    with pytest.raises(CancelledJob):
        trainer.encode(Module(), "repo", None, samples, progress, lambda: released.append(True))
    assert seen == ["image 1", "image 2"] and released == [True]


def test_a_target_model_that_is_not_downloaded_is_refused_before_the_gpu(
        client, faces, offline, monkeypatch):
    monkeypatch.setattr(service, "_target_cached", lambda family, repo, revision: False)
    set_id, _ = _character(faces)
    body = client.post(f"/api/reference-sets/{set_id}/training/plan", json={}).json()
    assert not body["ready"]
    assert any("is not downloaded here" in p for p in body["problems"])


def test_the_pack_script_refuses_the_apps_own_library(tmp_path):
    import sys

    found = subprocess.run([sys.executable, str(ROOT / "scripts" / "character_pack.py"),
                            "--library", str(ROOT / "output"), "--source", str(tmp_path / "x.png"),
                            "--report", str(tmp_path / "r.json")],
                           capture_output=True, text=True, cwd=ROOT)
    assert found.returncode == 2 and "Refusing" in found.stderr
    missing = subprocess.run([sys.executable, str(ROOT / "scripts" / "character_pack.py"),
                              "--source", "x.png", "--report", "r.json"],
                             capture_output=True, text=True, cwd=ROOT)
    assert missing.returncode == 2 and "--library" in missing.stderr
    assert not any("woman" in s.prompt or " her " in s.prompt
                   for s in (*bootstrap.SHOTS, *bootstrap.EDITS))


def test_a_changed_reference_fails_the_run_before_any_gpu_work(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    train_id = next(i["asset_id"] for i in row.manifest["items"] if i["role"] == "train")
    Path(db.get_asset(train_id).path).write_bytes(b"different")
    with pytest.raises(RuntimeError, match="changed since this run was planned"):
        _call(row)
    assert fakes.trained_from == []
    assert runs.require(int(row.id)).status == "failed"


def test_an_unfinished_run_without_a_live_job_reads_as_interrupted(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    job_row = db.create_job("adapter_train", {"run_id": row.id})
    runs.update(int(row.id), job_id=job_row.id)
    runs.advance(int(row.id), "preparing")
    runs.advance(int(row.id), "training")
    assert db.set_job_status(int(job_row.id), JobStatus.canceled)
    assert runs.effective_status(runs.require(int(row.id))) == "interrupted"


# ---- storage, migration, fingerprints, bootstrap ------------------------------------------------
@pytest.mark.parametrize("relative", [
    "models/training/abcdef0123456789/cache/cache.safetensors",
    "models/training/abcdef0123456789/dataset/1.png",
    "models/loras/trained/mira-abcdef01.safetensors",
    "models/loras/.training/abcdef0123456789/step-000250.safetensors",
])
def test_trained_files_and_datasets_are_ignored_by_git(relative):
    found = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", relative],
                           capture_output=True)
    assert found.returncode == 0, f"{relative} is not ignored by git"


def test_training_storage_stays_inside_the_project():
    token = "0123456789abcdef0123"
    for path in (storage.run_dir(token), storage.checkpoint_dir(token), storage.trained_dir()):
        assert path.resolve().is_relative_to(APP_ROOT)
    with pytest.raises(ValueError):
        storage.run_dir("../escape")


def test_the_runs_table_arrives_on_a_database_at_0021(tmp_path, monkeypatch):
    from sqlalchemy import create_engine, text
    from sqlmodel import Session

    eng = create_engine(f"sqlite:///{tmp_path / 'at21.db'}")
    upto = [m for m in mig.MIGRATIONS if m[0] <= "0021~"]
    assert upto[-1][0].startswith("0021")
    monkeypatch.setattr(mig, "MIGRATIONS", upto)
    db._migrate(engine=eng)
    with eng.begin() as conn:
        assert not conn.execute(text(
            "SELECT name FROM sqlite_master WHERE name = 'trainingrun'")).first()
    monkeypatch.undo()
    db._migrate(engine=eng)
    with eng.begin() as conn:
        columns = {r[1] for r in conn.execute(text("PRAGMA table_info(trainingrun)"))}
    assert columns == set(TrainingRun.model_fields)
    with Session(eng) as s:
        s.add(TrainingRun(token="ab" * 12, set_id=1, set_revision=1, set_digest="d",
                          family="flux2", base_model="b", base_revision="r", target_model="t",
                          settings_json='{"steps": 50}'))
        s.commit()
        row = s.exec(select(TrainingRun)).one()
        assert row.settings == {"steps": 50} and row.status == "queued"


def test_a_diffusers_flux2_adapter_is_typed_flux2_and_flux1_stays_flux(tmp_path):
    flux2 = tmp_path / "klein.safetensors"
    _safetensors(flux2, FLUX2_KEYS)
    assert modelprobe.probe_file(flux2).family == "flux2"
    flux1 = tmp_path / "dev.safetensors"
    _safetensors(flux1, ["transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight",
                         "transformer.transformer_blocks.0.ff.net.0.proj.lora_A.weight"])
    assert modelprobe.probe_file(flux1).family == "flux"


def test_the_bootstrap_keeps_passing_renders_and_varies_them_up_to_the_limit():
    source = Image.new("RGB", (8, 8), (1, 1, 1))
    calls: list[tuple[str, int]] = []

    def render(refs, shot, seed):
        calls.append((shot.label, len(refs)))
        image = Image.new("RGB", (8, 8), (2, 2, 2))
        image.info["score"] = 0.2 if shot.label.startswith("full") else 0.5 + 0.001 * len(calls)
        return image

    def similarity(a, b):
        assert a is source, "every render is judged against the source"
        return b.info["score"]

    pack = bootstrap.reference_pack(source, render, similarity, limit=15)
    first = len(bootstrap.SHOTS)
    passed = [s for s in bootstrap.SHOTS if not s.label.startswith("full")]
    assert len(pack.kept) == 15
    assert len(calls) == first + 15 - len(passed)
    varied = pack.renders[first:]
    assert all(n == 1 for _, n in calls[first:]), "a variation edits one kept render"
    best = max((r for r in pack.renders[:first] if r.kept), key=lambda r: r.similarity or 0.0)
    assert varied[0].shot.label == f"{best.shot.label}+{bootstrap.EDITS[0].label}"
    assert varied[0].shot.framing == best.shot.framing
    assert all(r.reason.startswith("face similarity 0.2") for r in pack.rejected)
    assert pack.summary()["by_framing"]["full_body"] == 0


# ---- the MCP tool -------------------------------------------------------------------------------
def _mcp(args: dict):
    import anyio
    from mcp import Client

    from backend.app.agent import mcp_server

    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool("training", args)

    return anyio.run(run)


def _mcp_ok(args: dict) -> dict:
    result = _mcp(args)
    assert result.is_error is False, result.content
    return result.structured_content


def _mcp_problem(args: dict) -> dict:
    result = _mcp(args)
    assert result.is_error is True, result.content
    body = result.structured_content
    assert body == json.loads(result.content[0].text)
    assert isinstance(body["detail"], str) and isinstance(body["code"], str)
    return body


def _private(text: str) -> None:
    assert str(APP_ROOT) not in text and str(Path.home()) not in text
    assert "embedding" not in text and "content_hash" not in text and "crop" not in text


def test_the_mcp_plan_matches_the_route_and_queues_nothing(client, faces, offline):
    from backend.app.models import Job

    set_id, ids = _character(faces)
    with db.session() as s:
        jobs_before = len(s.exec(select(Job)).all())
        runs_before = len(s.exec(select(TrainingRun)).all())
    planned = _mcp_ok({"action": "plan", "character": set_id,
                       "body": {"settings": {"steps": 400}}})
    route = client.post(f"/api/reference-sets/{set_id}/training/plan",
                        json={"settings": {"steps": 400}}).json()
    assert planned["ready"] is True and planned["problems"] == []
    assert planned["references"] == route["dataset"]["counts"]
    assert sorted(planned["train"] + planned["holdout"]) == sorted(ids)
    assert len(planned["holdout"]) == route["dataset"]["counts"]["holdout"]
    assert planned["settings"]["steps"] == 400
    assert planned["estimate_minutes"] == route["estimate_minutes"] > 0
    assert planned["peak_vram_gb"] == route["fit"]["peak_vram_gb"] and planned["fits"]
    with db.session() as s:
        assert len(s.exec(select(Job)).all()) == jobs_before
        assert len(s.exec(select(TrainingRun)).all()) == runs_before
    _private(json.dumps(planned))


def test_the_mcp_plan_lists_every_refusal(client, faces, offline, monkeypatch):
    monkeypatch.setattr(service, "_card_gb", lambda: 8.0)
    set_id, _ = _character(faces, count=5)
    planned = _mcp_ok({"action": "plan", "character": set_id,
                       "body": {"settings": {"resolution": 1024}}})
    assert planned["ready"] is False and planned["fits"] is False
    assert any("at least 8 to train" in p for p in planned["problems"])
    assert any("more than this card has" in p for p in planned["problems"])
    refused = _mcp_problem({"action": "start", "character": set_id,
                            "body": {"settings": {"resolution": 1024}}})
    assert refused["code"] == "not_trainable" and "at least 8 to train" in refused["detail"]


def test_mcp_arguments_are_refused_as_problem_objects(client, faces, offline):
    assert _mcp_problem({"action": "plan"})["code"] == "missing_input"
    assert _mcp_problem({"action": "get"})["field"] == "run_id"
    assert _mcp_problem({"action": "train", "character": 1})["code"] == "invalid_request"
    assert _mcp_problem({"action": "get", "run_id": 10 ** 9})["code"] == "not_found"
    set_id, _ = _character(faces)
    bad = _mcp_problem({"action": "plan", "character": set_id,
                        "body": {"settings": {"rank": 12}}})
    assert bad["code"] == "invalid_request" and bad["field"].startswith("body.settings.rank")
    unknown = _mcp_problem({"action": "plan", "character": set_id, "body": {"optimizer": "x"}})
    assert unknown["field"] == "body.optimizer"
    assert _mcp_problem({"action": "start", "character": set_id,
                         "request_id": "short"})["code"]
    assert _mcp_problem({"action": "delete", "run_id": 1,
                         "body": {"detach": "maybe"}})["field"] == "body.detach"


def test_mcp_start_is_idempotent_then_cancel_and_list(client, faces, offline, no_queue):
    set_id, ids = _character(faces)
    request_id = uuid.uuid4().hex
    args = {"action": "start", "character": set_id, "request_id": request_id,
            "body": {"settings": {"steps": 100, "checkpoint_every": 50},
                     "captions": {str(i): t for i, t in _captions(ids).items()}}}
    started = _mcp_ok(args)
    assert started["duplicate"] is False and started["status"] == "queued"
    assert started["character"] == set_id and started["attached"] is False
    assert db.get_job(started["job_id"]).kind == JobKind.adapter_train.value
    assert runs.require(started["id"]).request_id == request_id
    again = _mcp_ok(args)
    assert again["id"] == started["id"] and again["duplicate"] is True
    busy = _mcp_problem({**args, "request_id": uuid.uuid4().hex})
    assert busy["code"] == "busy"

    listed = _mcp_ok({"action": "list", "character": set_id})["runs"]
    assert [r["id"] for r in listed] == [started["id"]]
    route = client.get("/api/training-runs", params={"reference_set": set_id}).json()
    assert [r["id"] for r in route] == [started["id"]]

    canceled = _mcp_ok({"action": "cancel", "run_id": started["id"]})
    assert canceled["run_id"] == started["id"] and canceled["state"] == "removed_from_queue"
    assert db.get_job(started["job_id"]).status == JobStatus.canceled.value
    got = _mcp_ok({"action": "get", "run_id": started["id"]})
    assert got["status"] == "interrupted" and "estimates" not in got
    _private(json.dumps(got))


def test_mcp_reports_a_finished_run_and_deletes_it_like_http(client, faces, fakes):
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    _call(row)
    got = _mcp_ok({"action": "get", "run_id": row.id})
    assert got["status"] == "done" and got["attached"] is True
    assert got["chosen"] == {"step": 100, "scale": 1.25}
    estimates = got["estimates"]
    assert estimates["label"].startswith("automated estimate")
    assert estimates["baseline_likeness"] == 0.1
    assert [c["step"] for c in estimates["checkpoints"]] == [50, 100]
    assert estimates["confirmation"]["passes"] is True
    assert estimates["confirmation"]["pairs"] == 12
    assert got["adapter"]["resource"] == runs.require(int(row.id)).resource_id
    _private(json.dumps(got))

    import anyio

    from backend.app.agent import core
    caps = anyio.run(core.capabilities)
    mine = next(c for c in caps["characters"] if c["id"] == set_id)
    assert mine["adapters"] == [{"resource": got["adapter"]["resource"], "family": "flux2",
                                 "scale": 1.25, "trigger": got["trigger"], "installed": True,
                                 "variants": ["klein"]}]
    _private(json.dumps(caps))

    refused = _mcp_problem({"action": "delete", "run_id": row.id})
    assert refused["code"] == "attached" and "Mira" in refused["detail"]
    assert _mcp_ok({"action": "delete", "run_id": row.id, "body": {"detach": True}}) == {
        "deleted": row.id, "detached": True}
    assert runs.get(int(row.id)) is None


def test_the_mcp_tool_says_a_run_is_long_and_holds_the_gpu():
    import anyio
    from mcp import Client

    from backend.app.agent import mcp_server

    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return next(t for t in (await mcp.list_tools()).tools if t.name == "training")

    tool = anyio.run(run)
    assert "tens of minutes" in tool.description and "holds the GPU" in tool.description
    assert "device: local|remote" in tool.description
    assert set(tool.input_schema["properties"]) == {"action", "character", "run_id", "body",
                                                    "request_id"}
    assert tool.input_schema["properties"]["action"]["enum"] == [
        "plan", "start", "list", "get", "cancel", "resume", "delete"]


# ---- a character's adapter in a turn ------------------------------------------------------------
def _tool(name: str, args: dict):
    import anyio
    from mcp import Client

    from backend.app.agent import mcp_server

    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool(name, args)

    return anyio.run(run)


def _tool_ok(name: str, args: dict) -> dict:
    result = _tool(name, args)
    assert result.is_error is False, result.content
    return result.structured_content


@pytest.fixture()
def trained(client, faces, fakes, monkeypatch):
    """A character with an attached adapter, and a local lane that can run."""
    from backend.app.backends import local

    monkeypatch.setattr(local, "unavailable_reason", lambda: "")
    set_id, ids = _character(faces)
    row = _run(set_id, ids)
    _call(row)
    done = runs.require(int(row.id))
    [usable] = adapters.for_profile(set_id, "flux2")
    return {"set_id": set_id, "trigger": done.manifest["trigger"], "path": usable["path"],
            "name": Path(usable["path"]).stem, "character": references.get(set_id)["name"]}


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


def test_mcp_resume_queues_an_interrupted_run_again(client, faces, offline, no_queue):
    set_id, ids = _character(faces)
    started = _mcp_ok({"action": "start", "character": set_id,
                       "body": {"settings": {"steps": 100, "checkpoint_every": 50},
                                "captions": {str(i): t for i, t in _captions(ids).items()}}})
    _mcp_ok({"action": "cancel", "run_id": started["id"]})
    resumed = _mcp_ok({"action": "resume", "run_id": started["id"]})
    assert resumed["id"] == started["id"] and resumed["status"] == "queued"
    assert resumed["job_id"] != started["job_id"]
    assert _mcp_problem({"action": "resume", "run_id": started["id"]})["code"] == "busy"
