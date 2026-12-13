"""Files in and out, views and regions, as an agent uses them over MCP.

Every image here is a few pixels made with Pillow in `tmp_path` or the test
output folder. No job runs and nothing imports a model.
"""
from __future__ import annotations

import base64
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client
from mcp.types import ImageContent
from PIL import Image

from backend.app import db
from backend.app.agent import files, mcp_server
from backend.app.config import settings


def _call(name: str, args: dict[str, Any]):
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool(name, args)

    return anyio.run(run)


def _ok(name: str, args: dict[str, Any]) -> dict[str, Any]:
    result = _call(name, args)
    assert result.is_error is False, result.content
    return result.structured_content


def _problem(result) -> dict:
    assert result.is_error is True, result.content
    body = result.structured_content
    assert isinstance(body["detail"], str) and isinstance(body["code"], str)
    return body


def _file(folder: Path, name: str, colour=(200, 40, 40), size=(24, 16),
          mode: str = "RGB") -> Path:
    path = folder / name
    Image.new(mode, size, colour).save(path)
    return path


def _image(colour=(120, 130, 140), size=(64, 48), meta: dict | None = None,
           mode: str = "RGB") -> int:
    settings.ensure_dirs()
    path = settings.images_dir / f"files-{uuid.uuid4().hex}.png"
    Image.new(mode, size, colour).save(path)
    return int(db.add_asset("image", path, width=size[0], height=size[1],
                            generator="import", meta=meta or {}).id or 0)


# ---- A: import by path ---------------------------------------------------------------------
def test_import_by_path_keeps_good_files_and_names_each_failure(client, tmp_path):
    good = _file(tmp_path, "red.png")
    other = _file(tmp_path, "wide.jpg", colour=(10, 200, 10), size=(40, 10))
    text = tmp_path / "notes.png"
    text.write_text("SECRET-LINE do not echo")
    missing = tmp_path / "gone.png"
    body = _ok("import_asset", {"paths": [str(good), str(text), str(missing), str(tmp_path),
                                          str(other)], "tags": ["from-disk"]})
    assert [a["path"] for a in body["assets"]] == [str(good), str(other)]
    assert [(a["width"], a["height"]) for a in body["assets"]] == [(24, 16), (40, 10)]
    failed = {row["index"]: row for row in body["failed"]}
    assert set(failed) == {1, 2, 3}
    assert failed[1]["code"] == "invalid_request" and "valid image" in failed[1]["detail"]
    assert failed[2]["code"] == "not_found"
    assert "regular file" in failed[3]["detail"]
    assert "SECRET-LINE" not in json.dumps(body)
    stored = db.get_asset(body["assets"][0]["id"])
    assert stored is not None and stored.tags == ["from-disk"]


def test_import_by_path_refuses_when_nothing_imports_and_takes_one_source(client, tmp_path):
    refused = _problem(_call("import_asset", {"paths": [str(tmp_path / "none.png")]}))
    assert refused["code"] == "not_found" and refused["field"] == "paths[0]"
    assert refused["state"]["failed"][0]["path"].endswith("none.png")
    both = _problem(_call("import_asset", {"paths": ["/x.png"], "data_url": "data:x"}))
    assert both["code"] == "invalid_request"
    many = _problem(_call("import_asset", {"paths": [str(tmp_path / "a.png")] * 51}))
    assert many["code"] == "out_of_range"
    relative = _problem(_call("import_asset", {"paths": ["images/a.png"]}))
    assert relative["state"]["failed"][0]["code"] == "invalid_request"


def test_a_mask_by_path_is_single_and_must_fit(client, tmp_path):
    source = _image(size=(24, 16))
    mask = _file(tmp_path, "mask.png", colour=255, size=(24, 16), mode="L")
    two = _problem(_call("import_asset", {"paths": [str(mask), str(mask)], "role": "mask"}))
    assert two["code"] == "invalid_request"
    stored = _ok("import_asset", {"paths": [str(mask)], "role": "mask",
                                  "source_asset_id": source})
    assert stored["assets"][0]["width"] == 24
    wrong = _file(tmp_path, "small.png", colour=255, size=(8, 8), mode="L")
    refused = _problem(_call("import_asset", {"paths": [str(wrong)], "role": "mask",
                                              "source_asset_id": source}))
    assert refused["code"] == "invalid_mask"


@pytest.mark.skipif(os.name == "nt", reason="Windows paths are native on Windows")
def test_windows_paths_are_translated_only_under_wsl(client, monkeypatch):
    monkeypatch.setattr(files, "under_wsl", lambda: True)
    assert files.local_path(r"C:\Users\x\a.png", "p") == Path("/mnt/c/Users/x/a.png")
    assert files.local_path("D:/art/b.png", "p") == Path("/mnt/d/art/b.png")
    assert files.local_path(r"\\wsl$\Ubuntu\home\me\c.png", "p") == Path("/home/me/c.png")
    assert files.local_path("~/d.png", "p") == Path.home() / "d.png"
    body = _problem(_call("import_asset", {"paths": [r"C:\Users\nobody-here\a.png"]}))
    assert body["code"] == "not_found"
    assert "/mnt/c/Users/nobody-here/a.png" in body["detail"]
    monkeypatch.setattr(files, "under_wsl", lambda: False)
    off = _problem(_call("import_asset", {"paths": [r"C:\Users\x\a.png"]}))
    assert off["code"] == "invalid_request" and "WSL" in off["detail"]


# ---- B: save to a folder -------------------------------------------------------------------
def test_export_files_writes_named_files_with_their_sizes(client, tmp_path):
    a = _image(colour=(250, 10, 10), size=(64, 32),
               meta={"prompt": "A Red Lighthouse, at dusk!"})
    b = _image(colour=(10, 10, 250), size=(20, 40))
    folder = tmp_path / "project" / "assets"
    body = _ok("export", {"action": "files", "asset_ids": [a, b], "dir": str(folder)})
    assert body["dir"] == str(folder)
    first, second = body["files"]
    assert first["path"] == str(folder / f"asset-{a}-a-red-lighthouse-at-dusk.png")
    assert second["path"] == str(folder / f"asset-{b}.png")
    assert (first["width"], first["height"]) == (64, 32)
    assert first["bytes"] == Path(first["path"]).stat().st_size
    stored = db.get_asset(a)
    assert stored is not None
    assert Path(first["path"]).read_bytes() == Path(stored.path).read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        Path(f["path"]).name for f in body["files"])

    resized = _ok("export", {"action": "files", "asset_ids": [a], "dir": str(folder),
                             "format": "jpg", "max_px": 32, "names": ["hero"]})
    [hero] = resized["files"]
    assert hero["path"] == str(folder / "hero.jpg")
    with Image.open(hero["path"]) as opened:
        assert opened.format == "JPEG" and opened.size == (32, 16)
    assert (hero["width"], hero["height"]) == (32, 16)


def test_export_files_never_overwrites_unless_asked_and_leaves_no_temp_file(client, tmp_path):
    a = _image(colour=(1, 2, 3), size=(16, 16))
    existing = tmp_path / "hero.png"
    existing.write_bytes(b"keep me")
    refused = _problem(_call("export", {"action": "files", "asset_ids": [a],
                                        "dir": str(tmp_path), "names": ["hero.png"]}))
    assert refused["code"] == "conflict" and str(existing) in refused["detail"]
    assert existing.read_bytes() == b"keep me"
    replaced = _ok("export", {"action": "files", "asset_ids": [a], "dir": str(tmp_path),
                              "names": ["hero.png"], "overwrite": True})
    assert replaced["files"][0]["path"] == str(existing)
    with Image.open(existing) as opened:
        assert opened.size == (16, 16)
    assert [p.name for p in tmp_path.iterdir()] == ["hero.png"]


@pytest.mark.parametrize(("args", "code", "field"), [
    ({"names": ["../x.png"]}, "invalid_request", "names[0]"),
    ({"names": ["x.jpg"]}, "invalid_request", "names[0]"),
    ({"names": ["a", "b"]}, "invalid_request", "names"),
    ({"dir": "relative/folder"}, "invalid_request", "dir"),
    ({"asset_ids": [10**9]}, "not_found", "asset_ids"),
    ({"format": "gif"}, "invalid_request", "format"),
])
def test_export_files_refuses_by_name(client, tmp_path, args, code, field):
    a = _image(size=(8, 8))
    body = _problem(_call("export", {"action": "files", "asset_ids": [a],
                                     "dir": str(tmp_path / "out"), **args}))
    assert (body["code"], body["field"]) == (code, field), body
    assert not (tmp_path / "out").exists()


def test_export_files_honours_the_metadata_setting_when_re_encoding(client, tmp_path,
                                                                     monkeypatch):
    from PIL.PngImagePlugin import PngInfo

    settings.ensure_dirs()
    path = settings.images_dir / f"files-{uuid.uuid4().hex}.png"
    info = PngInfo()
    info.add_text("parameters", "a lighthouse, Steps: 8")
    Image.new("RGB", (16, 16), (5, 5, 5)).save(path, pnginfo=info)
    asset = int(db.add_asset("image", path, width=16, height=16, generator="local_image",
                             meta={"prompt": "a lighthouse"}).id or 0)
    on = _ok("export", {"action": "files", "asset_ids": [asset], "dir": str(tmp_path / "on"),
                        "format": "webp"})
    with Image.open(on["files"][0]["path"]) as opened:
        assert "lighthouse" in str(opened.getexif().get(0x9286))
    monkeypatch.setattr(type(settings), "effective_bool",
                        lambda _self, name: name != "embed_metadata")
    for fmt in ("original", "png", "jpg"):
        off = _ok("export", {"action": "files", "asset_ids": [asset],
                             "dir": str(tmp_path / f"off-{fmt}"), "format": fmt})
        data = Path(off["files"][0]["path"]).read_bytes()
        assert b"lighthouse" not in data, fmt


# ---- C: views ------------------------------------------------------------------------------
def _picture(result) -> Image.Image:
    block = next(c for c in result.content if isinstance(c, ImageContent))
    return Image.open(io.BytesIO(base64.b64decode(block.data)))


def test_view_of_one_image_is_downsized_and_keeps_transparency(client):
    plain = _image(size=(1000, 500), meta={"prompt": "a long " + "word " * 60})
    result = _call("view_assets", {"asset_ids": [plain], "max_px": 200})
    body = result.structured_content
    picture = _picture(result)
    assert picture.format == "JPEG" and picture.size == (200, 100)
    assert body["view"] == "image" and (body["width"], body["height"]) == (200, 100)
    [cell] = body["cells"]
    assert cell["asset_id"] == plain and (cell["width"], cell["height"]) == (1000, 500)
    assert cell["prompt"].startswith("a long word") and len(cell["prompt"]) <= 100
    clear = _image(colour=(9, 9, 9, 0), size=(64, 64), mode="RGBA")
    assert _picture(_call("view_assets", {"asset_ids": [clear]})).format == "PNG"


def test_a_contact_sheet_puts_each_asset_in_its_labelled_cell(client):
    colours = [(230, 20, 20), (20, 230, 20), (20, 20, 230), (230, 230, 20), (20, 230, 230)]
    ids = [_image(colour=c, size=(120, 80)) for c in colours]
    result = _call("view_assets", {"asset_ids": ids, "max_px": 256})
    body = result.structured_content
    sheet = _picture(result).convert("RGB")
    assert body["view"] == "sheet" and sheet.size == (body["width"], body["height"])
    assert max(sheet.size) <= 512
    assert [c["asset_id"] for c in body["cells"]] == ids
    columns = len({c["box"][0] for c in body["cells"]})
    assert columns == 3
    for cell, colour in zip(body["cells"], colours, strict=True):
        x, y, w, h = cell["box"]
        sample = sheet.getpixel((x + w // 2, y + h // 2))
        assert all(abs(a - b) < 16 for a, b in zip(sample, colour, strict=True)), cell
        corner = sheet.crop((x, y, x + w // 3, y + h // 6)).convert("L")
        assert corner.getextrema() == (0, 255) or corner.getextrema()[1] > 200
        assert corner.getextrema()[0] < 40
    assert _problem(_call("view_assets", {"asset_ids": [10**9]}))["code"] == "not_found"
    assert _problem(_call("view_assets", {"asset_ids": ids, "max_px": 64}))["code"] == \
        "invalid_request"


def test_the_view_route_returns_the_same_picture_and_cell_map(client):
    ids = [_image(colour=(200, 0, 0), size=(90, 60)), _image(colour=(0, 0, 200), size=(60, 90))]
    response = client.get("/api/assets/view", params={"ids": ",".join(map(str, ids)),
                                                      "max_px": 200})
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    cells = json.loads(response.headers["x-brush-cells"])
    assert [c["asset_id"] for c in cells] == ids
    tool = _call("view_assets", {"asset_ids": ids, "max_px": 200}).structured_content
    assert cells == tool["cells"]
    missing = client.get("/api/assets/view", params={"ids": "999999999"})
    assert missing.status_code == 404 and missing.json()["code"] == "not_found"


def test_inline_images_attach_one_view_for_all_outputs(client):
    ids = [_image(colour=(10 * i, 50, 90), size=(300, 200)) for i in range(1, 4)]
    views = [{"id": i, "kind": "image", "file_url": f"/api/assets/{i}/file"} for i in ids]
    result = mcp_server._result({"assets": views}, assets=views, inline=True)
    images = [c for c in result.content if isinstance(c, ImageContent)]
    assert len(images) == 1
    cells = json.loads(result.content[-1].text)
    assert cells["view"] == "sheet" and [c["asset_id"] for c in cells["cells"]] == ids
    single = mcp_server._result({}, assets=views[:1], inline=True)
    [one] = [c for c in single.content if isinstance(c, ImageContent)]
    with Image.open(io.BytesIO(base64.b64decode(one.data))) as opened:
        assert opened.size == (300, 200)
    assert not any(isinstance(c, ImageContent)
                   for c in mcp_server._result({}, assets=views).content)


# ---- D: regions and cuts -------------------------------------------------------------------
@pytest.fixture()
def local_ready(monkeypatch):
    from backend.app.backends import local

    monkeypatch.setattr(local, "unavailable_reason", lambda: "")


def _white(mask: Image.Image) -> tuple[int, int, int, int] | None:
    return mask.point(lambda v: 255 if v >= 128 else 0).getbbox()


def _mask_ids() -> set[int]:
    from sqlmodel import select

    from backend.app.models import Asset

    with db.session() as s:
        return {int(a.id or 0) for a in s.exec(select(Asset).where(Asset.generator == "mask"))}


def test_a_box_mask_is_white_exactly_inside_the_box_at_the_target_size():
    from backend.app.mask_shapes import MaskShape, rasterise

    mask = rasterise(MaskShape(box=[0.25, 0.5, 0.75, 1.0], feather=0), (200, 100))
    assert mask.size == (200, 100) and mask.mode == "L"
    assert _white(mask) == (50, 50, 150, 100)
    assert mask.histogram()[255] == 100 * 50
    soft = rasterise(MaskShape(box=[0.25, 0.5, 0.75, 1.0], feather=0.05), (200, 100))
    assert soft.getpixel((60, 75)) > 200 and 0 < soft.getpixel((50, 75)) < 255
    inverted = rasterise(MaskShape(ellipse=[0.0, 0.0, 1.0, 1.0], feather=0, invert=True),
                         (100, 100))
    assert inverted.getpixel((50, 50)) == 0 and inverted.getpixel((0, 0)) == 255
    triangle = rasterise(MaskShape(polygon=[[0, 0], [1, 0], [0, 1]], feather=0), (10, 10))
    assert triangle.getpixel((1, 1)) == 255 and triangle.getpixel((9, 9)) == 0


def test_an_inpaint_turn_compiles_from_a_box_and_stores_the_mask_only_when_run(
        client, no_queue, local_ready):
    target = _image(size=(64, 48))
    before = len(db.list_jobs(limit=100_000))
    masks = _mask_ids()
    box = {"box": [0.25, 0.25, 0.75, 0.75], "feather": 0}
    dry = _ok("turn", {"body": {"dry_run": True, "text": "a red door", "intent": {
        "operation": "inpaint", "target": target, "mask": box}}})
    shape = dry["compiled"]["mask_shape"]
    assert shape["shape"]["box"] == [0.25, 0.25, 0.75, 0.75]
    assert (shape["width"], shape["height"]) == (64, 48) and shape["asset_id"] is None
    assert shape["white_fraction"] == 0.25
    [job] = dry["compiled"]["jobs"]
    assert job["kind"] == "inpaint"
    assert job["inputs"]["mask"]["box"] == [0.25, 0.25, 0.75, 0.75]
    assert _mask_ids() == masks
    made = _ok("turn", {"wait": False, "body": {"text": "a red door", "intent": {
        "operation": "inpaint", "target": target, "mask": box}}})
    mask_id = made["compiled"]["mask_shape"]["asset_id"]
    assert made["intent"]["mask"] == mask_id
    stored = db.get_asset(mask_id)
    assert stored is not None and stored.generator == "mask"
    assert stored.meta["mask"] == {"source": "shape", "source_asset_id": target, "shape": {
        "box": [0.25, 0.25, 0.75, 0.75], "feather": 0.0, "invert": False}}
    with Image.open(stored.path) as opened:
        assert opened.size == (64, 48) and _white(opened) == (16, 12, 48, 36)
    assert len(db.list_jobs(limit=100_000)) == before + 1


@pytest.mark.parametrize(("mask", "code", "field"), [
    ({"box": [0.5, 0.2, 0.4, 0.9]}, "invalid_mask", "intent.mask.box"),
    ({"box": [0.1, 0.2, 1.4, 0.9]}, "out_of_range", "intent.mask.box"),
    ({"polygon": [[0, 0], [0.5, 0.5], [1, 1]]}, "invalid_mask", "intent.mask.polygon"),
    ({"box": [0, 0, 1, 1], "ellipse": [0, 0, 1, 1]}, "invalid_request", "intent.mask"),
])
def test_a_bad_shape_is_refused_by_name_and_stores_nothing(client, no_queue, local_ready,
                                                           mask, code, field):
    target = _image(size=(32, 32))
    masks = _mask_ids()
    body = _problem(_call("turn", {"body": {"text": "x", "intent": {
        "operation": "inpaint", "target": target, "mask": mask}}}))
    assert (body["code"], body["field"]) == (code, field), body
    assert _mask_ids() == masks


def test_a_turn_says_when_its_text_became_the_prompt(client, no_queue, local_ready):
    target = _image(size=(32, 32))
    box = {"box": [0.25, 0.25, 0.75, 0.75]}
    plain = _ok("turn", {"body": {"dry_run": True, "text": "make the door red", "intent": {
        "operation": "inpaint", "target": target, "mask": box}}})["compiled"]
    assert plain["prompt"] == {"text": "make the door red", "source": "text"}
    assert "prompt_from_text" in [d["code"] for d in plain["decisions"]]
    given = _ok("turn", {"body": {"dry_run": True, "text": "make the door red", "intent": {
        "operation": "inpaint", "target": target, "mask": box,
        "prompt": "a red door"}}})["compiled"]
    assert given["prompt"] == {"text": "a red door", "source": "intent.prompt"}
    assert "prompt_from_text" not in [d["code"] for d in given["decisions"]]


def test_a_turn_finds_its_session_from_its_parent(client, no_queue, local_ready):
    target = _image(size=(32, 32))
    intent = {"operation": "inpaint", "target": target, "mask": {"box": [0, 0, 0.5, 0.5]}}
    first = _ok("turn", {"wait": False, "body": {"text": "a red door", "intent": intent}})
    sid = first["session_id"]
    follow = _ok("turn", {"body": {"dry_run": True, "parent_id": first["id"],
                                   "text": "a blue door", "intent": intent}})
    assert follow["session_id"] == sid
    other = _ok("session", {"action": "start", "body": {"title": "elsewhere"}})["id"]
    clash = _problem(_call("turn", {"session_id": other, "body": {
        "parent_id": first["id"], "text": "x", "intent": intent}}))
    assert (clash["code"], clash["field"]) == ("invalid_request", "session_id")
    missing = _problem(_call("turn", {"body": {"parent_id": 10**9, "text": "x",
                                               "intent": intent}}))
    assert (missing["code"], missing["field"]) == ("not_found", "parent_id")


def test_a_compact_turn_says_a_shared_warning_once_and_full_keeps_everything(client):
    from backend.app.agent import core
    from backend.app.models import AssetRead, JobRead

    same = "the model ignored the negative prompt"
    ids = [_image(meta={"warnings": [same]}), _image(meta={"warnings": [same, "soft focus"]})]
    job = JobRead.of(db.create_job("image_local", {"prompt": "x"})).model_dump()
    view = {"id": 1, "status": "succeeded", "compiled": {"jobs": [{"kind": "x"}],
                                                         "backend": "local"},
            "jobs": [job],
            "outputs": [AssetRead.of(db.get_asset(i)).model_dump() for i in ids]}
    compact = core.turn_view(view)
    assert compact["warnings"] == [same] and "jobs" not in compact["compiled"]
    assert "warnings" not in compact["outputs"][0]
    assert compact["outputs"][1]["warnings"] == ["soft focus"]
    full = core.turn_view(view, full=True)
    assert "warnings" not in full and full["compiled"]["jobs"] == [{"kind": "x"}]
    assert full["outputs"][0]["warnings"] == [same]


def test_a_missing_mask_points_at_mcp_calls_not_routes(client, no_queue, local_ready):
    target = _image(size=(32, 32))
    turn = _problem(_call("turn", {"body": {"text": "x", "intent": {
        "operation": "inpaint", "target": target}}}))
    ran = _problem(_call("run", {"request": {"kind": "inpaint", "params": {"prompt": "x"},
                                             "inputs": {"images": [target]}}}))
    for body in (turn, ran):
        hints = " ".join(body["suggestions"])
        assert body["field"].endswith("mask") and "region_mask" in hints and "edit" in hints
        assert "/api/" not in hints and " tool" not in hints
    assert "{box: [" in turn["suggestions"][0]


def test_a_refused_turn_discards_the_mask_it_drew(client, no_queue, local_ready):
    target = _image(size=(32, 32))
    masks = _mask_ids()
    body = _problem(_call("turn", {"body": {"text": "x", "state": {"settings": {
        "steps": 999}}, "intent": {"operation": "inpaint", "target": target,
                                   "mask": {"box": [0, 0, 0.5, 0.5]}}}}))
    assert body["field"] == "state.settings.steps"
    assert _mask_ids() == masks


def test_a_dry_run_and_an_unsettled_job_carry_an_estimate_only_when_history_allows(
        client, no_queue, local_ready, monkeypatch):
    from backend.app import eta

    request = {"kind": "image_local", "params": {"prompt": "a fox"}, "dry_run": True}
    monkeypatch.setattr(eta, "rate_for", lambda kind, samples=20: (None, 0))
    assert "estimate" not in _ok("run", {"request": request})
    monkeypatch.setattr(eta, "rate_for", lambda kind, samples=20: (500.0, 10))
    dry = _ok("run", {"request": request})
    assert dry["estimate"]["seconds"] > 0 and dry["estimate"]["confidence"] == "estimated"
    queued = _ok("run", {"request": {**request, "dry_run": False}, "wait": False})
    assert queued["settled"] is False and queued["estimate"]["seconds"] > 0


def test_a_dry_turn_lists_identical_jobs_once_and_sums_their_estimate(client, monkeypatch):
    from backend.app import eta
    from backend.app.agent import core

    job = {"kind": "image_edit", "inputs": {}, "params": {"prompt": "a rooftop"}}
    sent = {"dry_run": True, "compiled": {"jobs": [job] * 8, "job_count": 8}}
    monkeypatch.setattr(eta, "rate_for", lambda kind, samples=20: (None, 0))
    assert "estimate" not in core.dry_turn_view(sent)
    monkeypatch.setattr(eta, "rate_for", lambda kind, samples=20: (500.0, 10))
    one = core.estimate("image_edit", job["params"])["estimate"]["seconds"]
    compact = core.dry_turn_view(sent)
    assert compact["compiled"]["jobs"] == [job] and compact["compiled"]["job_count"] == 8
    assert compact["estimate"]["seconds"] == 8 * one
    assert core.dry_turn_view(sent, full=True)["compiled"]["jobs"] == [job] * 8


def test_run_takes_a_shape_as_inputs_mask(client, no_queue, local_ready):
    target = _image(size=(64, 64))
    request = {"kind": "inpaint", "params": {"prompt": "a window"},
               "inputs": {"images": [target], "mask": {"ellipse": [0.1, 0.1, 0.9, 0.9]}}}
    masks = _mask_ids()
    dry = _ok("run", {"request": {**request, "dry_run": True}})
    assert dry["dry_run"] is True and dry["mask"]["asset_id"] is None
    assert _mask_ids() == masks
    ran = _ok("run", {"request": request, "wait": False})
    mask = db.get_asset(ran["mask"]["asset_id"])
    assert mask is not None and (mask.width, mask.height) == (64, 64)
    stored = db.get_job(ran["job_id"])
    assert stored is not None and stored.params["mask_path"] == mask.path


def test_transform_crops_rotates_and_resizes_into_a_new_asset_with_lineage(client):
    source = _image(colour=(10, 20, 30), size=(200, 100), meta={"prompt": "a wide field"})
    made = _ok("transform_asset", {"asset_id": source, "crop": [0.0, 0.0, 0.5, 1.0],
                                   "rotate": 90, "resize": {"max_px": 50}})
    asset = made["asset"]
    assert (asset["width"], asset["height"]) == (50, 50)
    assert made["applied"] == {"source_asset_id": source, "rotate": 90,
                               "crop": [0, 0, 100, 100], "resize": [50, 50]}
    row = db.get_asset(asset["id"])
    assert row is not None and row.generator == "transform" and row.id != source
    assert row.meta["post"][-1]["operation"] == "transform"
    assert row.meta["post"][-1]["source_asset_id"] == source
    assert row.meta["prompt"] == "a wide field"
    wide = _ok("transform_asset", {"asset_id": source, "resize": {"width": 100}})
    assert (wide["asset"]["width"], wide["asset"]["height"]) == (100, 50)
    flipped = _ok("transform_asset", {"asset_id": source, "flip": "vertical"})
    assert (flipped["asset"]["width"], flipped["asset"]["height"]) == (200, 100)
    for args, code in (({}, "invalid_request"),
                       ({"crop": [0, 0, 1, 1], "resize": {"width": 200, "height": 100}},
                        "invalid_request"),
                       ({"crop": [0.5, 0, 0.5, 1]}, "invalid_request"),
                       ({"crop": [0, 0, 2, 1]}, "out_of_range")):
        body = _problem(_call("transform_asset", {"asset_id": source, **args}))
        assert body["code"] == code, (args, body)
    http = client.post(f"/api/assets/{source}/transform", json={"rotate": 270})
    assert http.status_code == 200
    assert (http.json()["asset"]["width"], http.json()["asset"]["height"]) == (100, 200)
    assert client.post(f"/api/assets/{source}/transform", json={}).status_code == 400
