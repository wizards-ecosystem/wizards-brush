import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.routers import assets


@pytest.mark.parametrize("outcome", ["success", "interrupted", "invalid-range"])
def test_gallery_export_removes_only_its_spool(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(assets, "settings", SimpleNamespace(
        ensure_dirs=lambda: None, effective_bool=lambda _: False, temp_path=tmp_path,
    ))
    monkeypatch.setattr(assets.db, "get_assets", lambda _: [])
    existing = tmp_path / "previous.zip"
    existing.write_bytes(b"previous export")

    async def run():
        response = await assets.export_zip(assets.IdsReq(ids=[]))
        spool = Path(response.path)
        assert spool.is_file() and spool != existing
        statuses = []

        async def send(message):
            assert spool.exists()
            if message["type"] == "http.response.start":
                statuses.append(message["status"])
            if message["type"] == "http.response.body" and outcome == "interrupted":
                raise BrokenPipeError("interrupted transfer")

        async def receive():
            raise AssertionError("file response should not read the request body")

        scope = {
            "type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST", "extensions": {},
            "headers": [(b"range", b"bytes=999999999-")] if outcome == "invalid-range" else [],
        }
        if outcome == "interrupted":
            with pytest.raises(BrokenPipeError, match="interrupted transfer"):
                await response(scope, receive, send)
        else:
            await response(scope, receive, send)
        assert statuses == [416 if outcome == "invalid-range" else 200]
        assert not spool.exists()

    asyncio.run(run())
    assert existing.read_bytes() == b"previous export"
