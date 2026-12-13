"""Evaluations and bounded corrections.

Every image is synthesised with Pillow and every face detection is injected:
no weights are fetched, no photograph is read and OpenCV is never imported.
"""
from __future__ import annotations

import random
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from sqlalchemy import event

from backend.app import corrections, db, enrichment, evaluations, profiles, validators
from backend.app.config import settings
from backend.app.generators import identity
from backend.app.models import JobStatus
from backend.app.validators import Result, technical

LANDMARKS = ((40.0, 50.0), (72.0, 50.0), (56.0, 68.0), (43.0, 88.0), (69.0, 88.0))


def _face(x: float, y: float, size: float) -> identity.Face:
    return identity.Face(box=(x, y, size, size), landmarks=LANDMARKS, score=0.95)


@pytest.fixture(autouse=True)
def detections(monkeypatch):
    """Faces the detector 'finds'; empty unless a test sets them."""
    found: list[identity.Face] = []
    monkeypatch.setattr(identity, "unavailable_reason", lambda: None)
    monkeypatch.setattr(identity, "detect", lambda img: list(found))
    return found


def _scene(seed: int, size: tuple[int, int] = (512, 512)) -> Image.Image:
    rnd = random.Random(seed)
    img = Image.new("RGB", size, tuple(rnd.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(img)
    for _ in range(40):
        x, y, s = rnd.randrange(size[0]), rnd.randrange(size[1]), rnd.randrange(20, 160)
        draw.ellipse((x, y, x + s, y + s), fill=tuple(rnd.randrange(256) for _ in range(3)))
    return img


def _textured(size: tuple[int, int] = (512, 512)) -> Image.Image:
    return Image.effect_noise(size, 40).convert("RGB")


def _save(img: Image.Image, name: str) -> Path:
    settings.ensure_dirs()
    path = settings.images_dir / f"eval-{name}.png"
    img.save(path)
    return path


def _job(params: dict | None = None, group_id: str | None = None) -> int:
    job = db.create_job("image_local", params or {"prompt": "x"}, group_id=group_id)
    assert job.id is not None
    db.set_job_status(job.id, JobStatus.running)
    db.set_job_status(job.id, JobStatus.done, result={})
    return int(job.id)


def _asset(img: Image.Image, name: str, *, job_id: int | None = None,
           generator: str = "local_image:txt2img") -> int:
    path = _save(img, name)
    asset = db.add_asset("image", path, width=img.width, height=img.height, job_id=job_id,
                         generator=generator, meta={"prompt": "x"})
    assert asset.id is not None
    return int(asset.id)


def _check(path: Path, name: str, **kw) -> Result:
    results = validators.evaluate(path, checks=[name], **kw)
    found = [r for r in results if r.validator == name]
    assert found, [r.as_dict() for r in results]
    return found[0]


# ---- the checks ---------------------------------------------------------------------------
def test_faces_reports_count_size_and_box_and_passes_clean_faces(detections):
    path = _save(_scene(1), "faces-clean")
    detections.append(_face(150, 120, 180))
    result = _check(path, "faces")
    assert result.status == "pass" and result.score == 1.0
    assert result.details["faces"][0]["box"] == [150, 120, 180, 180]
    assert result.details["faces"][0]["issues"] == []
    assert validators.describe("faces").tier == "objective"


def test_faces_warns_on_a_cropped_head_and_a_small_face_with_the_region(detections):
    path = _save(_scene(2), "faces-flagged")
    detections.extend([_face(-20, 100, 150), _face(300, 300, 40)])
    result = _check(path, "faces")
    assert result.status == "warn" and result.region == (0, 100, 130, 150)
    issues = [face["issues"] for face in result.details["faces"]]
    assert issues == [["cropped"], ["small"]]
    assert result.threshold == technical.SMALL_FACE_PX
    assert "heuristic" in result.details["note"]


def test_faces_without_a_detector_is_unavailable_not_a_pass(monkeypatch):
    monkeypatch.setattr(identity, "unavailable_reason", lambda: "no OpenCV here")
    result = _check(_save(_scene(3), "faces-none"), "faces")
    assert result.available is False and "no OpenCV" in result.message


def test_sharpness_scores_a_blurred_copy_lower_and_flags_only_the_extreme():
    sharp = ImageChops.add(_scene(4), _textured(), 2)
    soft = sharp.filter(ImageFilter.GaussianBlur(3))
    a = _check(_save(sharp, "sharp"), "sharpness")
    b = _check(_save(soft, "soft"), "sharpness")
    assert a.score is not None and b.score is not None and b.score < a.score
    assert a.status == "pass"
    assert b.status == "warn" and b.details["whole_image"] is True and b.region is None
    assert "relative, not calibrated" in a.details["scale"]


def test_laplacian_variance_matches_its_definition():
    img = Image.new("L", (5, 5), 0)
    img.putpixel((2, 2), 10)
    # The 3x3 interior holds one -40 and four 10s: mean 0, mean square 2000/9.
    assert technical.laplacian_variance(img) == pytest.approx(2000 / 9, rel=1e-6)
    assert technical.laplacian_variance(Image.new("L", (64, 64), 128)) == 0.0


def test_sharpness_flags_a_soft_face_region_with_its_box(detections):
    img = _textured()
    box = (100, 100, 300, 300)
    img.paste(img.crop(box).filter(ImageFilter.GaussianBlur(4)), box[:2])
    detections.append(_face(100, 100, 200))
    result = _check(_save(img, "soft-face"), "sharpness")
    assert result.status == "warn" and result.region == (100, 100, 200, 200)
    assert result.details["soft_faces"][0]["variance"] < technical.SOFT_LAPLACIAN_VAR
    assert result.score is not None and result.score > technical.SOFT_LAPLACIAN_VAR


def test_exposure_warns_beyond_the_clipped_fraction_and_ignores_transparency():
    img = Image.new("RGB", (200, 200), (120, 120, 120))
    ImageDraw.Draw(img).rectangle((100, 0, 199, 199), fill=(255, 255, 255))
    result = _check(_save(img, "clipped"), "exposure")
    assert result.status == "warn" and result.details["white_fraction"] == 0.5
    assert result.threshold == technical.CLIPPED_FRACTION

    cutout = Image.new("RGBA", (200, 200), (255, 255, 255, 0))
    ImageDraw.Draw(cutout).ellipse((50, 50, 150, 150), fill=(120, 110, 100, 255))
    clean = _check(_save(cutout, "cutout"), "exposure")
    assert clean.status == "pass" and clean.details["white_fraction"] == 0.0


def test_near_duplicate_names_the_sibling_it_duplicates(client):
    job = _job()
    first = _asset(_scene(5), "dup-a", job_id=job)
    noisy = ImageChops.add(_scene(5), Image.effect_noise((512, 512), 6).convert("RGB"), 1, -128)
    second = _asset(noisy, "dup-b", job_id=job)
    other_job = _job()
    lone = _asset(_scene(6), "dup-c", job_id=other_job)

    rows = evaluations.evaluate_asset(second, source="request", checks=["near_duplicate"])
    found = next(r for r in rows if r.check == "near_duplicate")
    assert found.status == "warn" and f"asset {first}" in found.details["message"]
    assert found.details["duplicates"][0]["asset_id"] == first
    assert found.threshold == technical.DUPLICATE_BITS

    alone = next(r for r in evaluations.evaluate_asset(lone, source="request",
                                                       checks=["near_duplicate"])
                 if r.check == "near_duplicate")
    assert alone.status == "pass" and alone.details["compared"] == 0


def test_near_duplicate_compares_across_a_group_and_passes_different_images(client):
    a = _asset(_scene(7), "group-a", job_id=_job(group_id="grp-eval-1"))
    b = _asset(_scene(8), "group-b", job_id=_job(group_id="grp-eval-1"))
    row = next(r for r in evaluations.evaluate_asset(b, source="request",
                                                     checks=["near_duplicate"])
               if r.check == "near_duplicate")
    assert row.status == "pass" and row.details["compared"] == 1
    assert row.score is not None and row.score > technical.DUPLICATE_BITS
    assert a != b


def test_identity_against_assets_warns_below_the_general_bound(client, monkeypatch):
    reference = _asset(_scene(9), "id-ref")
    job = _job({"prompt": "x", "identity_ref": {"asset_ids": [reference]}})
    out = _asset(_scene(10), "id-out", job_id=job)
    monkeypatch.setattr(identity, "_COMPARE", lambda a, b: 0.2)
    row = next(r for r in evaluations.evaluate_asset(out, source="request", checks=["identity"])
               if r.check == "identity")
    assert row.status == "warn" and row.tier == "estimate"
    assert row.threshold == identity.SAME_PERSON_MIN
    assert row.details["threshold_source"] == "general"
    monkeypatch.setattr(identity, "_COMPARE", lambda a, b: 0.8)
    again = next(r for r in evaluations.evaluate_asset(out, source="request", checks=["identity"])
                 if r.check == "identity")
    assert again.status == "pass" and again.score == pytest.approx(0.8)


def test_identity_against_a_reference_set_uses_the_profile_judgement(client, monkeypatch):
    job = _job({"prompt": "x", "identity_ref": {"reference_set": 4, "revision": 2}})
    out = _asset(_scene(11), "id-set", job_id=job)
    seen: dict[str, object] = {}

    def score_image(set_id, revision, image):
        seen.update(set_id=set_id, revision=revision)
        return {"id": set_id, "name": "Ada", "revision": revision,
                "threshold": {"value": 0.5, "source": "profile"},
                "status": "ok", "similarity": 0.41, "near_copy": None}

    monkeypatch.setattr(profiles, "score_image", score_image)
    row = next(r for r in evaluations.evaluate_asset(out, source="request", checks=["identity"])
               if r.check == "identity")
    assert seen == {"set_id": 4, "revision": 2}
    assert row.status == "warn" and row.threshold == 0.5
    assert row.details["threshold_source"] == "profile" and row.measured_by == profiles.MODEL_ID


def test_identity_is_not_run_without_an_identity_ref(client):
    out = _asset(_scene(12), "id-none", job_id=_job())
    rows = evaluations.evaluate_asset(out, source="request", checks=["identity"])
    assert [r.check for r in rows] == ["file"]


# ---- the runner ---------------------------------------------------------------------------
def test_spec_runs_are_unchanged_unless_the_spec_names_a_default_check(tmp_path):
    path = tmp_path / "plain.png"
    Image.new("RGB", (32, 32), (90, 90, 90)).save(path)
    _verdict, results = validators.run(path, {"width": 32})
    assert [r.validator for r in results] == ["file", "dimensions"]
    _verdict, named = validators.run(path, {"optional": ["exposure"]})
    assert [r.validator for r in named] == ["file", "exposure"]


def test_post_save_pass_records_rows_off_the_generation_path(client, monkeypatch, detections):
    from backend.app.routers.common import persist_image

    monkeypatch.setattr(settings, "evaluate_outputs", True)
    detections.append(_face(150, 120, 180))
    job = _job()
    asset_id = persist_image(_scene(13), job_id=job, generator="local_image:txt2img",
                             meta={"prompt": "x"}, tag="evaltest")
    mask_id = persist_image(Image.new("L", (64, 64), 255), job_id=job, generator="mask",
                            meta={}, tag="evalmask")
    enrichment._Q.join()
    rows = evaluations.rows_for(asset_id)
    assert {r.check for r in rows} == {"file", "faces", "sharpness", "exposure",
                                       "near_duplicate"}
    assert {r.details["source"] for r in rows} == {"post_save"}
    assert all(r.job_id == job for r in rows)
    assert evaluations.rows_for(mask_id) == []


def test_variant_set_results_are_recorded_and_the_verdict_is_unchanged(client):
    from types import SimpleNamespace

    from backend.app.validators import ValidationSpec
    from backend.app.variant_sets import service

    asset_id = _asset(Image.new("RGB", (40, 30), (50, 60, 70)), "vset")
    stage = SimpleNamespace(validation=ValidationSpec(width=64, optional=["dimensions"]),
                            finishing=[])
    item = SimpleNamespace(stage=0, source_asset_ids=[], params={}, job_id=None)
    state, _reason, verdict, rows = service._judge(SimpleNamespace(stages=[stage]), item,
                                                   [asset_id])
    assert (state, verdict) == ("succeeded", "warned")
    assert [r["validator"] for r in rows] == ["file", "dimensions"]
    assert "score" not in rows[1] and "tier" not in rows[1]
    recorded = {r.check: r for r in evaluations.rows_for(asset_id)}
    assert set(recorded) == {"file", "dimensions"}
    assert recorded["dimensions"].status == "warn"
    assert recorded["dimensions"].details["source"] == "variant_set"
    assert recorded["dimensions"].details["original_status"] == "fail"


def test_a_changed_method_is_kept_apart_and_the_newest_row_summarises(client):
    asset_id = _asset(_scene(14), "methods")
    evaluations.record(asset_id, None, [Result("sharpness", "pass", "old", score=40.0,
                                               method="pillow.laplacian-variance/0")],
                       source="request")
    evaluations.record(asset_id, None, [Result("sharpness", "warn", "new", score=3.0,
                                               method="pillow.laplacian-variance/1")],
                       source="request")
    evaluations.record(asset_id, None, [Result("sharpness", "warn", "new again", score=2.0,
                                               method="pillow.laplacian-variance/1")],
                       source="request")
    body = client.get(f"/api/assets/{asset_id}/evaluations").json()
    (group,) = body["checks"]
    assert [r["measured_by"] for r in group["results"]] == [
        "pillow.laplacian-variance/1", "pillow.laplacian-variance/0"]
    assert [r["score"] for r in group["results"]] == [2.0, 40.0]
    assert body["summary"] == {"counts": {"warn": 1}, "worst": "warn", "findings": [
        {"check": "sharpness", "issue": "warn", "tier": "objective", "status": "warn",
         "count": 1}]}
    assert [a["aspect"] for a in body["not_assessed"]] == [
        "hands", "anatomy", "skin texture", "text legibility"]


def test_post_runs_checks_now_and_rejects_unknown_ones(client, detections):
    asset_id = _asset(_scene(15), "post-now")
    body = client.post(f"/api/assets/{asset_id}/evaluations", json={}).json()
    assert {c["check"] for c in body["checks"]} >= {"file", "faces", "sharpness", "exposure"}
    assert all("/" not in str(r["details"].get("path", "")) for c in body["checks"]
               for r in c["results"])
    bad = client.post(f"/api/assets/{asset_id}/evaluations", json={"checks": ["hands"]})
    assert bad.status_code == 400 and "hands" in bad.json()["detail"]
    assert client.get("/api/assets/999999/evaluations").status_code == 404


def test_rows_survive_the_trash_and_go_with_a_purge(client):
    asset_id = _asset(_scene(16), "purge")
    evaluations.record(asset_id, None, [Result("exposure", "pass", "ok")], source="request")
    db.delete_assets([asset_id])
    assert len(evaluations.rows_for(asset_id)) == 1
    db.purge_deleted([asset_id])
    assert evaluations.rows_for(asset_id) == []


def test_the_gallery_summary_costs_the_same_queries_for_any_page_size(client):
    def page(prefix: str, n: int) -> tuple[int, list[dict]]:
        for i in range(n):
            aid = _asset(_scene(100 + i), f"{prefix}-{i}", generator=prefix)
            evaluations.record(aid, None, [Result("exposure", "warn", "w"),
                                           Result("faces", "pass", "p")], source="request")
        statements: list[str] = []

        def count(_conn, _cursor, statement, *_args):
            statements.append(statement)

        event.listen(db._engine, "before_cursor_execute", count)
        try:
            items = client.get(f"/api/assets?generator={prefix}&limit=50").json()["items"]
        finally:
            event.remove(db._engine, "before_cursor_execute", count)
        return len(statements), items

    small, two = page("evalq-small", 2)
    large, eight = page("evalq-large", 8)
    assert len(two) == 2 and len(eight) == 8
    assert small == large
    assert eight[0]["evaluation"] == {
        "counts": {"pass": 1, "warn": 1}, "worst": "warn",
        "findings": [{"check": "exposure", "issue": "clipped", "tier": "objective",
                      "status": "warn", "count": 1}]}


def test_the_summary_names_each_finding_and_its_tier(client):
    asset_id = _soft_face_asset("summary-findings")
    evaluations.record(asset_id, None, [Result("sharpness", "warn", "two soft faces", {
        "soft_faces": [{"box": [100, 100, 200, 200], "variance": 1.2},
                       {"box": [320, 100, 120, 120], "variance": 2.0}]},
        method=technical.SHARPNESS_METHOD)], source="request")
    summary = client.get(f"/api/assets/{asset_id}").json()["evaluation"]
    assert summary["worst"] == "warn"
    assert {(f["check"], f["issue"], f["tier"], f["count"]) for f in summary["findings"]} == {
        ("sharpness", "soft_face", "objective", 2), ("faces", "small_face", "objective", 1),
        ("identity", "warn", "estimate", 1)}
    clean = _asset(_scene(31), "summary-clean")
    evaluations.record(clean, None, [Result("exposure", "pass", "ok"),
                                     Result("faces", "warn", "no detector", available=False)],
                       source="request")
    summary = client.get(f"/api/assets/{clean}").json()["evaluation"]
    assert summary == {"counts": {"pass": 1, "unavailable": 1}, "worst": "unavailable",
                       "findings": []}


def test_the_library_lists_only_assets_whose_latest_result_is_a_finding(client):
    prefix = "hasfind"
    flagged = _asset(_scene(40), f"{prefix}-flagged", generator=prefix)
    evaluations.record(flagged, None, [Result("exposure", "warn", "clipped")], source="request")
    fixed = _asset(_scene(41), f"{prefix}-fixed", generator=prefix)
    evaluations.record(fixed, None, [Result("exposure", "warn", "clipped")], source="request")
    evaluations.record(fixed, None, [Result("exposure", "pass", "ok")], source="request")
    estimate = _asset(_scene(42), f"{prefix}-estimate", generator=prefix)
    evaluations.record(estimate, None, [Result("identity", "warn", "below", score=0.1,
                                               threshold=0.363)], source="request")
    unavailable = _asset(_scene(43), f"{prefix}-unavailable", generator=prefix)
    evaluations.record(unavailable, None, [Result("faces", "warn", "x", available=False)],
                       source="request")
    _asset(_scene(44), f"{prefix}-unevaluated", generator=prefix)
    page = client.get(f"/api/assets?generator={prefix}&has_findings=true&limit=1").json()
    assert page["total"] == 2
    ids = [a["id"] for a in page["items"]]
    following = client.get(f"/api/assets?generator={prefix}&has_findings=true&limit=5"
                           f"&cursor={page['next_cursor']}").json()
    ids += [a["id"] for a in following["items"]]
    assert ids == [estimate, flagged]
    assert client.get(f"/api/assets?generator={prefix}").json()["total"] == 5


# ---- corrections --------------------------------------------------------------------------
def _soft_face_asset(name: str, job_id: int | None = None) -> int:
    asset_id = _asset(_scene(20), name, job_id=job_id)
    evaluations.record(asset_id, job_id, [
        Result("sharpness", "warn", "soft face", {
            "faces": [{"box": [100, 100, 200, 200], "variance": 1.2}],
            "soft_faces": [{"box": [100, 100, 200, 200], "variance": 1.2}]},
            score=300.0, threshold=5.0, region=(100, 100, 200, 200),
            method=technical.SHARPNESS_METHOD),
        Result("faces", "warn", "small", {"faces": [
            {"box": [300, 300, 40, 40], "size_px": 40.0, "issues": ["small"]}]},
            region=(300, 300, 40, 40), method=technical.FACES_METHOD),
        Result("identity", "warn", "below", {}, score=0.1, threshold=0.363,
               method="opencv.sface"),
    ], source="request")
    return asset_id


def test_proposals_cover_only_objective_findings_with_a_tool(client):
    asset_id = _soft_face_asset("propose")
    body = client.get(f"/api/assets/{asset_id}/corrections").json()
    (proposal,) = body["proposals"]
    assert proposal["finding"] == "sharpness:soft_face@100,100,200,200"
    assert proposal["tool"] == "detail" and proposal["attempts_left"] == 2
    refused = {p["check"]: p["reason"] for p in body["not_proposed"]}
    assert "estimate" in refused["identity"]
    assert "size" in refused["faces"]
    assert body["max_attempts"] == corrections.MAX_ATTEMPTS
    assert {a["aspect"] for a in body["not_assessed"]} >= {"hands", "anatomy"}


def test_two_attempts_per_finding_then_a_refusal_that_shows_it(client, no_queue):
    asset_id = _soft_face_asset("limit")
    key = "sharpness:soft_face@100,100,200,200"
    first = client.post(f"/api/assets/{asset_id}/corrections", json={"finding": key})
    assert first.status_code == 200, first.text
    job = db.get_job(first.json()["job_id"])
    assert job.kind == "detail" and job.params["source_asset_id"] == asset_id
    assert job.params["targets"] == ["face"]
    second = client.post(f"/api/assets/{asset_id}/corrections", json={"finding": key}).json()
    assert second["correction"]["attempt"] == 2 and second["attempts_left"] == 0
    third = client.post(f"/api/assets/{asset_id}/corrections", json={"finding": key})
    assert third.status_code == 409
    body = third.json()
    assert "At most 2 fix attempts" in body["detail"] and "soft face" in body["detail"]
    assert body["code"] == "correction_limit"
    assert body["state"]["finding"]["finding"] == key and len(body["state"]["attempts"]) == 2
    estimate = client.post(f"/api/assets/{asset_id}/corrections",
                           json={"finding": "identity:warn@image"})
    assert estimate.status_code == 400 and estimate.json()["code"] == "not_correctable"


def test_an_output_is_confirmed_or_not_by_the_same_check(client, no_queue, detections):
    asset_id = _soft_face_asset("confirm")
    key = "sharpness:soft_face@100,100,200,200"
    detections.append(_face(100, 100, 200))

    first = client.post(f"/api/assets/{asset_id}/corrections", json={"finding": key}).json()
    fixed = _asset(_textured(), "confirm-fixed", job_id=first["job_id"],
                   generator="detail")
    rows = evaluations.evaluate_asset(fixed, source="post_save")
    marked = next(r for r in rows if r.check == "sharpness")
    assert marked.details["correction"]["outcome"] == "confirmed"
    assert marked.details["correction"]["source_asset_id"] == asset_id

    second = client.post(f"/api/assets/{asset_id}/corrections", json={"finding": key}).json()
    still = _textured()
    still.paste(still.crop((100, 100, 300, 300)).filter(ImageFilter.GaussianBlur(4)), (100, 100))
    unfixed = _asset(still, "confirm-unfixed", job_id=second["job_id"], generator="detail")
    rows = evaluations.evaluate_asset(unfixed, source="post_save")
    assert next(r for r in rows if r.check == "sharpness").details["correction"]["outcome"] \
        == "not_confirmed"

    attempts = client.get(f"/api/assets/{asset_id}/corrections").json()["attempts"]
    assert [a["outcome"] for a in attempts] == ["confirmed", "not_confirmed"]
    assert [a["output_asset_id"] for a in attempts] == [fixed, unfixed]
    # Fixing the fix counts against the original asset: both attempts are used up.
    assert corrections.root_of(unfixed) == asset_id
    on_fix = client.get(f"/api/assets/{unfixed}/corrections").json()
    assert on_fix["root_asset_id"] == asset_id
    proposal = next(p for p in on_fix["proposals"] if p["finding"] == key)
    assert (proposal["attempts_used"], proposal["attempts_left"]) == (2, 0)
    refused = client.post(f"/api/assets/{unfixed}/corrections", json={"finding": key})
    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "correction_limit"
    assert len(client.get(f"/api/assets/{asset_id}/corrections").json()["attempts"]) == 2


def test_a_finished_attempt_is_settled_on_read_when_the_pass_missed_it(client, no_queue,
                                                                       detections):
    asset_id = _soft_face_asset("reconcile")
    key = "sharpness:soft_face@100,100,200,200"
    detections.append(_face(100, 100, 200))
    job_id = client.post(f"/api/assets/{asset_id}/corrections",
                         json={"finding": key}).json()["job_id"]
    out = _asset(_textured(), "reconcile-out", job_id=job_id, generator="detail")
    db.set_job_status(job_id, JobStatus.running)
    db.set_job_status(job_id, JobStatus.done, result={"asset_ids": [out]})
    attempts = client.get(f"/api/assets/{asset_id}/corrections").json()["attempts"]
    assert attempts[0]["outcome"] == "confirmed" and attempts[0]["output_asset_id"] == out
