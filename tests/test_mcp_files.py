"""Files in and out, views and regions, as an agent uses them over MCP.

Every image here is a few pixels made with Pillow in `tmp_path` or the test
output folder. No job runs and nothing imports a model.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import anyio
from mcp import Client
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
