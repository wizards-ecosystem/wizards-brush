"""The remote session's connection: health from `/api/host/health`, build
staleness, bounded and uncompressed reads, secret redaction, and the checks a
downloaded clip passes before it is saved. No network, no torch."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

import backend.app.remote_gpu_client as cc
from backend.app.remote import client as session


def _host(**over):
    return {"role": "session_host", "build": "", "features": [], "kinds": [], **over}


def _answering(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **{k: v for k, v in kw.items()
                                                                  if k != "transport"}))


def test_health_no_url():
    import asyncio

    from backend.app.config import settings

    prev = settings.load_overrides()
    settings.save_overrides({})
    try:
        h = asyncio.run(cc.remote_gpu_health())
        assert h == {"connected": False, "url": "", "reason": "no url set"}
    finally:
        settings.save_overrides(prev)


def test_health_flags_a_host_running_other_code(monkeypatch, remote_gpu_env):
    """A host built from other code is invisible otherwise: a fix made here looks
    live while the remote session still runs the old build."""
    import asyncio

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_host(build="deadbeefcafe"))

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **{k: v for k, v in kw.items()
                                                                  if k != "transport"}))
    monkeypatch.setattr(cc, "local_build_id", lambda: "0123456789ab")
    assert asyncio.run(cc.remote_gpu_health())["build_stale"] is True


def test_matching_builds_are_not_flagged(monkeypatch, remote_gpu_env):
    import asyncio

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_host(build="0123456789ab"))

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **{k: v for k, v in kw.items()
                                                                  if k != "transport"}))
    monkeypatch.setattr(cc, "local_build_id", lambda: "0123456789ab")
    assert asyncio.run(cc.remote_gpu_health())["build_stale"] is False


def test_a_session_without_a_build_marker_is_unknown_not_stale(monkeypatch, remote_gpu_env):
    import asyncio

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_host())

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **{k: v for k, v in kw.items()
                                                                  if k != "transport"}))
    monkeypatch.setattr(cc, "local_build_id", lambda: "0123456789ab")
    assert asyncio.run(cc.remote_gpu_health())["build_stale"] is False


def test_a_reader_on_another_thread_never_sees_a_half_replaced_health(monkeypatch,
                                                                      remote_gpu_env):
    """Health is refreshed from worker threads while the event loop reads the
    cache. A read landing between emptying the cache and filling it again would
    report a connected host as disconnected."""
    import asyncio
    import threading

    seen: list[dict] = []

    class Interleaving(dict):
        def clear(self) -> None:
            super().clear()
            reader = threading.Thread(target=lambda: seen.append(cc.last_health()))
            reader.start()
            reader.join(0.5)
            readers.append(reader)

    readers: list[threading.Thread] = []
    monkeypatch.setattr(cc, "_LAST_HEALTH", Interleaving(connected=True, features=["image"]))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_host(features=["image", "image_alt"]))

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(cc.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **{k: v for k, v in kw.items()
                                                                  if k != "transport"}))
    asyncio.run(cc.remote_gpu_health())
    for reader in readers:
        reader.join()
    assert readers and all(snapshot.get("connected") for snapshot in seen)
    assert seen[-1]["features"] == ["image", "image_alt"]


def test_health_response_is_bounded(monkeypatch, remote_gpu_env):
    import asyncio

    monkeypatch.setattr(cc, "MAX_CONTROL_RESPONSE_BYTES", 16)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 17)

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(
        cc.httpx,
        "AsyncClient",
        lambda **kw: real(
            transport=transport, **{key: value for key, value in kw.items() if key != "transport"}
        ),
    )
    health = asyncio.run(cc.remote_gpu_health())
    assert health["connected"] is False
    assert "response exceeded" in health["reason"]


def test_compressed_health_response_is_rejected(monkeypatch, remote_gpu_env):
    import asyncio
    import gzip

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=gzip.compress(b"x" * (8 * 1024 * 1024)),
        )

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(
        cc.httpx,
        "AsyncClient",
        lambda **kw: real(
            transport=transport, **{key: value for key, value in kw.items() if key != "transport"}
        ),
    )
    health = asyncio.run(cc.remote_gpu_health())
    assert health["connected"] is False
    assert "compressed response" in health["reason"]


def test_health_asks_the_session_host_route_with_the_api_token(monkeypatch, remote_gpu_env):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["token"] = request.headers.get("X-API-Token")
        return httpx.Response(200, json=_host(kinds=["txt2img"]))

    _answering(monkeypatch, handler)
    health = asyncio.run(cc.remote_gpu_health())
    assert seen["path"] == "/api/host/health" and seen["token"]
    assert health["connected"] is True and session.last_host()["kinds"] == ["txt2img"]


@pytest.mark.parametrize("response", [
    httpx.Response(404, text="Not Found"),
    httpx.Response(200, json={"ok": True, "worker_alive": True, "features": ["edit"]}),
])
def test_a_0_3_worker_is_not_a_session_host(monkeypatch, remote_gpu_env, response):
    """The old worker answered /health and 404 on the host route; neither connects."""
    _answering(monkeypatch, lambda request: response)
    health = asyncio.run(cc.remote_gpu_health())
    assert health["connected"] is False
    assert "not a Brush session host" in health["reason"] and "new session" in health["reason"]
    assert session.last_host() is None and cc.last_features() == set()


def test_an_unreachable_host_reason_never_carries_the_secret(monkeypatch, remote_gpu_env):
    _url, secret = cc.connection()

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"refused for {secret}")

    _answering(monkeypatch, handler)
    health = asyncio.run(cc.remote_gpu_health())
    assert health["connected"] is False and secret not in health["reason"]
    assert "***" in health["reason"]


def test_a_chunked_oversized_response_is_rejected_while_reading():
    class Chunks(httpx.SyncByteStream):
        def __iter__(self):
            yield b"12345678"
            yield b"901234567"

    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks()))
    with httpx.Client(transport=transport) as http, pytest.raises(RuntimeError,
                                                                  match="response exceeded"):
        cc._sync_request(http, "GET", "http://host.test/x", limit=16)


def test_a_downloaded_clip_is_written_probed_and_keeps_the_disk_reserve(monkeypatch, tmp_path):
    import shutil

    destination = tmp_path / "clip.mp4"
    seen: dict[str, object] = {}
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _path: SimpleNamespace(free=cc.MIN_REMOTE_DISK_RESERVE_BYTES + 100))
    monkeypatch.setattr("backend.app.utils.io.validate_video_file",
                        lambda path, **limits: seen.update(path=path, limits=limits))
    session._write_video(destination, b"video")
    assert destination.read_bytes() == b"video" and seen["path"] == destination
    assert seen["limits"]["max_side"] == cc.MAX_REMOTE_VIDEO_SIDE


def test_a_clip_that_fails_its_probe_is_not_kept(monkeypatch, tmp_path):
    def refuse(path, **limits):
        raise RuntimeError("too long")

    monkeypatch.setattr("backend.app.utils.io.validate_video_file", refuse)
    with pytest.raises(RuntimeError, match="too long"):
        session._write_video(tmp_path / "clip.mp4", b"video")
    assert not (tmp_path / "clip.mp4").exists()


def test_a_clip_that_would_eat_the_disk_reserve_is_refused(monkeypatch, tmp_path):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _path: SimpleNamespace(free=cc.MIN_REMOTE_DISK_RESERVE_BYTES + 4))
    with pytest.raises(RuntimeError, match="free disk space"):
        session._write_video(tmp_path / "clip.mp4", b"video")
    assert not (tmp_path / "clip.mp4").exists()


def test_video_probe_rejects_dimensions_before_reading_a_frame(monkeypatch, tmp_path):
    import sys

    from backend.app.utils.io import validate_video_file

    class MetadataOnly:
        def __init__(self):
            self.reads = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.reads += 1
            if self.reads == 1:
                return {"source_size": (8192, 8192), "duration": 2.0, "fps": 20.0}
            raise AssertionError("a frame was decoded before dimensions were accepted")

        def close(self):
            return None

    reader = MetadataOnly()
    monkeypatch.setitem(
        sys.modules, "imageio_ffmpeg", SimpleNamespace(read_frames=lambda _path: reader),
    )
    with pytest.raises(RuntimeError, match="dimensions"):
        validate_video_file(
            tmp_path / "untrusted.mp4", max_side=4096,
            max_pixels=16_777_216, max_seconds=60.0, max_fps=60.0, max_frames=180,
        )
    assert reader.reads == 1


@pytest.mark.parametrize(
    "metadata,match",
    [
        ({"source_size": (1280, 704), "fps": 20.0}, "metadata"),
        ({"source_size": (1280, 704), "duration": float("nan"), "fps": 20.0}, "duration"),
        ({"source_size": (1280, 704), "duration": 2.0, "fps": 1_000_000.0}, "frame rate"),
        ({"source_size": (1280, 704), "duration": 10.0, "fps": 30.0}, "frame count"),
    ],
)
def test_video_probe_rejects_unbounded_timing_metadata(
    monkeypatch, tmp_path, metadata, match,
):
    import sys

    from backend.app.utils.io import validate_video_file

    class Reader:
        def __iter__(self):
            return self

        def __next__(self):
            return metadata

        def close(self):
            return None

    monkeypatch.setitem(
        sys.modules, "imageio_ffmpeg", SimpleNamespace(read_frames=lambda _path: Reader()),
    )
    with pytest.raises(RuntimeError, match=match):
        validate_video_file(
            tmp_path / "untrusted.mp4", max_side=2048, max_pixels=4_194_304,
            max_seconds=60.0, max_fps=60.0, max_frames=180,
        )


def test_derived_video_reserves_aggregate_output_space(monkeypatch, tmp_path):
    from backend.app.utils import io as io_utils

    first = tmp_path / "one.mp4"
    second = tmp_path / "two.mp4"
    first.write_bytes(b"1" * 10)
    second.write_bytes(b"2" * 10)
    required = 64 * 1024 * 1024 + 128 * 1024 * 1024
    monkeypatch.setattr(io_utils.shutil, "disk_usage", lambda _path: SimpleNamespace(free=required - 1))
    with pytest.raises(RuntimeError, match="free disk space"):
        io_utils.require_video_output_space(tmp_path, [first, second])
