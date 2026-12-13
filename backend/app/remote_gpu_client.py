"""The connection to the remote session: its URL and secret, its health, and
the bounded HTTP reads every call to it goes through.

The remote session is another install of this app started with
`SESSION_HOST=true`. Its `/api/host/health` answer is the one source for what
it can run: `remote_gpu_status` re-checks it when stale, and `last_health`
is the synchronous view the registry and the resolver read. Jobs themselves
are `remote.client`'s. Every error surfaced from here has the secret removed.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx

from .config import settings

# A configured session is still a network peer: a stale, compromised or
# misrouted endpoint must not be able to make this process buffer an
# arbitrary response.
MAX_CONTROL_RESPONSE_BYTES = 1024 * 1024
MAX_PREVIEW_BYTES = 512 * 1024
MAX_REMOTE_IMAGE_SIDE = 16_384
MAX_REMOTE_IMAGE_PIXELS = 64_000_000
MAX_REMOTE_VIDEO_SIDE = 2048
MAX_REMOTE_VIDEO_PIXELS = 4_194_304
MIN_REMOTE_DISK_RESERVE_BYTES = 128 * 1024 * 1024
HEALTH_TIMEOUT = 8.0
NOT_A_HOST = ("it is not a Brush session host. A 0.3.x Remote GPU worker is not one; "
              "start a new session from this version")


def _declared_length(response: httpx.Response, limit: int) -> None:
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if encoding and encoding != "identity":
        raise RuntimeError("Remote GPU returned a compressed response")
    raw = response.headers.get("content-length")
    if raw is None:
        return
    try:
        length = int(raw)
    except ValueError as exc:
        raise RuntimeError("Remote GPU returned an invalid Content-Length") from exc
    if length < 0 or length > limit:
        raise RuntimeError(f"Remote GPU response exceeded the {limit // 1024 // 1024} MB limit")


def _read_bounded(response: httpx.Response, limit: int) -> bytes:
    """Read a sync response while bounding declared and actual wire bytes."""
    _declared_length(response, limit)
    # Mock/custom transports may hand HTTPX an already-materialized response.
    # The production transport remains streamed; retain a defensive length
    # check for pre-read responses so tests and injected transports still fail
    # closed.
    if response.is_stream_consumed:
        if len(response.content) > limit:
            raise RuntimeError(
                f"Remote GPU response exceeded the {limit // 1024 // 1024} MB limit"
            )
        return response.content
    chunks: list[bytes] = []
    size = 0
    for chunk in response.iter_raw():
        size += len(chunk)
        if size > limit:
            raise RuntimeError(
                f"Remote GPU response exceeded the {limit // 1024 // 1024} MB limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def _aread_bounded(response: httpx.Response, limit: int) -> bytes:
    """Async counterpart of `_read_bounded`, including chunked responses."""
    _declared_length(response, limit)
    if response.is_stream_consumed:
        if len(response.content) > limit:
            raise RuntimeError(
                f"Remote GPU response exceeded the {limit // 1024 // 1024} MB limit"
            )
        return response.content
    chunks: list[bytes] = []
    size = 0
    async for chunk in response.aiter_raw():
        size += len(chunk)
        if size > limit:
            raise RuntimeError(
                f"Remote GPU response exceeded the {limit // 1024 // 1024} MB limit"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _json_object(data: bytes, what: str) -> dict[str, Any]:
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Remote GPU returned invalid {what} JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Remote GPU returned invalid {what} data")
    return value


def _sync_request(
    client: httpx.Client, method: str, url: str, *, limit: int, **kwargs: Any,
) -> tuple[int, bytes]:
    request_headers = {**dict(kwargs.pop("headers", {}) or {}), "Accept-Encoding": "identity"}
    with client.stream(method, url, headers=request_headers, **kwargs) as response:
        return response.status_code, _read_bounded(response, limit)


def _base_and_secret() -> tuple[str, str]:
    ov = settings.load_overrides()
    url = settings.effective_remote_gpu_url
    secret = (
        ov.get("remote_gpu_shared_secret")
        or ov.get("colab_shared_secret")
        or settings.remote_gpu_shared_secret
    )
    return url, secret


def connection() -> tuple[str, str]:
    """(base URL, API token) the app uses for the remote session right now."""
    return _base_and_secret()


def redacted(text: str) -> str:
    """`text` with the configured shared secret removed."""
    return _redact(text, _base_and_secret()[1])


# The last session host health, refreshed by every remote_gpu_health() call.
# The registry is built synchronously (GET /api/models) but must know what the
# session can actually do, so it reads this rather than this install's .env.
_LAST_HEALTH: dict = {"features": [], "connected": False}
# The caches are written from worker threads too (a handler refreshes health
# with its own event loop), so a reader must never see one half-replaced.
_CACHE_LOCK = threading.Lock()


def _replace(cache: dict, payload: dict) -> None:
    with _CACHE_LOCK:
        cache.clear()
        cache.update(payload)


def _snapshot(cache: dict) -> dict:
    with _CACHE_LOCK:
        return dict(cache)


def last_features() -> set[str]:
    """Features the connected session host reported; empty when none is."""
    return set(_snapshot(_LAST_HEALTH).get("features") or [])


def last_health() -> dict:
    """The most recent /health payload, as a read-only snapshot.

    A copy, not the live dict. `_LAST_HEALTH` is mutated in place by the polling
    coroutine, so handing out the object itself would let a caller read a
    half-updated payload — or write to it.
    """
    return _snapshot(_LAST_HEALTH)


# The last complete answer (with its reason, which _LAST_HEALTH drops on
# failure) and when it was obtained, for remote_gpu_status().
_LAST_ANSWER: dict = {"connected": False, "url": "", "reason": "not checked yet"}
_LAST_CHECKED = [float("-inf")]


async def remote_gpu_status(max_age: float = 15.0) -> dict:
    """The remote session's state, re-checked when older than `max_age` s.

    For callers that act on the answer - the job API refusing work that cannot
    run, Variant Set creation - where a stale "connected" or "disconnected" is
    wrong but a network round trip per request is waste. Nothing refreshes the
    state in the background unless a browser is polling /api/system.
    """
    if time.monotonic() - _LAST_CHECKED[0] > max_age:
        return await remote_gpu_health()
    return _snapshot(_LAST_ANSWER)


async def remote_gpu_health() -> dict:
    """Ask the session host's health now, and remember the answer."""
    answer = await _check_health()
    _replace(_LAST_ANSWER, answer)
    _LAST_CHECKED[0] = time.monotonic()
    return answer


async def _check_health() -> dict:
    from .remote import client

    url, secret = _base_and_secret()
    if not url:
        _disconnected()
        return {"connected": False, "url": "", "reason": "no url set"}
    try:
        async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT) as c, c.stream(
            "GET", f"{url}{client.HEALTH_PATH}",
            headers={"X-API-Token": secret, "Accept-Encoding": "identity"},
        ) as response:
            status = response.status_code
            data = await _aread_bounded(response, MAX_CONTROL_RESPONSE_BYTES)
        if status == 404:
            reason = f"the URL answers, but {NOT_A_HOST}"
        elif status != 200:
            reason = f"http {status}"
        else:
            body = _json_object(data, "session host health")
            if body.get("role") == "session_host":
                client.remember(body)
                remote_build = str(body.get("build") or "")
                local = local_build_id()
                out = {**body, "connected": True, "url": url,
                       "build_stale": bool(remote_build and local) and remote_build != local}
                _replace(_LAST_HEALTH, out)
                return out
            reason = f"the URL answers, but {NOT_A_HOST}"
    except Exception as e:  # noqa: BLE001 — any failure is "not connected", with its reason
        reason = redacted(str(e))
    _disconnected()
    return {"connected": False, "url": url, "reason": reason}


def _disconnected() -> None:
    from .remote import client

    client.forget()
    _replace(_LAST_HEALTH, {"connected": False, "features": []})


def local_build_id() -> str:
    """This checkout's build identity, the one a session host reports as `build`.
    A host built from other code is reported stale; "" turns the check off."""
    from .version import build_id

    return build_id()


def _redact(text: str, secret: str) -> str:
    """Never echo the shared secret back into an error surfaced to the UI/logs."""
    return text.replace(secret, "***") if secret else text
