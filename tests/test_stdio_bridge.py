"""The stdio bridge forwards JSON-RPC and does not start an MCP server."""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import httpx

from backend.app.agent.stdio_bridge import Bridge, sse_payloads


def test_sse_payloads_keep_each_event():
    body = (
        "event: message\n"
        "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n"
        "\n"
        "data: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{}}\n"
        "\n"
        ": keep-alive\n"
        "\n"
    )
    assert sse_payloads(body) == [
        '{"jsonrpc":"2.0","method":"notifications/progress"}',
        '{"jsonrpc":"2.0","id":2,"result":{}}',
    ]


def test_bridge_tracks_the_session_and_protocol():
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        message = json.loads(request.content)
        if message["method"] == "initialize":
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2026-07-28"}},
                headers={"mcp-session-id": "sess-1"},
            )
        if message["method"] == "notifications/initialized":
            return httpx.Response(202)
        sse = "data: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"ok\":true}}\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        bridge = Bridge("http://brush.test/api/mcp", "sekret", http)
        first = bridge.forward({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
        })
        assert json.loads(first[0])["result"]["protocolVersion"] == "2026-07-28"
        assert bridge.forward({
            "jsonrpc": "2.0", "method": "notifications/initialized",
        }) == []
        lines = bridge.forward({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert json.loads(lines[0])["result"] == {"ok": True}

    assert seen[0].headers["x-api-token"] == "sekret"
    assert seen[0].headers["authorization"] == "Bearer sekret"
    assert seen[2].headers["mcp-session-id"] == "sess-1"
    assert seen[2].headers["mcp-protocol-version"] == "2026-07-28"


def test_a_refused_probe_does_not_pin_a_session_and_a_lost_one_is_dropped():
    sent: list[str | None] = []
    live = {"sess-ok"}

    def handle(request: httpx.Request) -> httpx.Response:
        message = json.loads(request.content)
        session = request.headers.get("mcp-session-id")
        sent.append(session)
        if message["method"] == "server/discover":
            return httpx.Response(400, json={"jsonrpc": "2.0", "id": None, "error": {
                "code": -32600, "message": "Bad Request: Missing session ID"}},
                headers={"mcp-session-id": "sess-thrown-away"})
        if message["method"] == "initialize":
            if session is not None:
                return httpx.Response(404, json={"jsonrpc": "2.0", "id": None, "error": {
                    "code": -32600, "message": "Session not found"}})
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
                "protocolVersion": "2025-11-25"}}, headers={"mcp-session-id": "sess-ok"})
        if session not in live:
            return httpx.Response(404, json={"jsonrpc": "2.0", "id": None, "error": {
                "code": -32600, "message": "Session not found"}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        bridge = Bridge("http://brush.test/api/mcp", "", http)
        assert "error" in json.loads(bridge.forward(
            {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {}})[0])
        started = json.loads(bridge.forward(
            {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}})[0])
        assert started["result"]["protocolVersion"] == "2025-11-25"
        assert "result" in json.loads(bridge.forward(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})[0])
        live.clear()
        assert "error" in json.loads(bridge.forward(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/list"})[0])
        live.add("sess-ok")
        assert "result" in json.loads(bridge.forward(
            {"jsonrpc": "2.0", "id": 5, "method": "initialize", "params": {}})[0])
    assert sent == [None, None, "sess-ok", "sess-ok", None]


def test_unauthorized_becomes_a_jsonrpc_error():
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"detail": "unauthorized"})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        bridge = Bridge("http://brush.test/api/mcp", "nope", http)
        lines = bridge.forward({"jsonrpc": "2.0", "id": 7, "method": "initialize"})
    error = json.loads(lines[0])["error"]
    assert error["message"] == "unauthorized"
    assert error["code"] == -32000


def test_bridge_module_does_not_import_the_server():
    script = (
        "import sys\n"
        "import backend.app.agent.stdio_bridge\n"
        "assert 'backend.app.agent.mcp_server' not in sys.modules\n"
        "assert 'mcp' not in sys.modules\n"
    )
    subprocess.check_call([sys.executable, "-c", script])


def _serve_app():
    """The app on a real loopback port, in a thread, for clients that open sockets."""
    import importlib
    import threading
    import time

    import uvicorn

    from backend.app.main import app

    importlib.import_module("conftest")._settle_leftover_jobs()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning",
                                           lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the app did not start"
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, thread, f"http://127.0.0.1:{port}/api/mcp"


def test_a_client_connects_over_http_and_through_the_bridge():
    import os
    from pathlib import Path

    import anyio
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    root = Path(__file__).resolve().parent.parent
    turn = {"body": {"dry_run": True, "text": "a lighthouse",
                     "intent": {"operation": "generate"}}}
    server, thread, url = _serve_app()

    async def probe(target: Any) -> None:
        async with Client(target) as mcp:
            names = {tool.name for tool in (await mcp.list_tools()).tools}
            assert {"capabilities", "turn", "run"} <= names
            result = await mcp.call_tool("turn", turn)
            assert result.is_error is False, result.content
            assert result.structured_content["dry_run"] is True

    try:
        anyio.run(probe, url)
        anyio.run(probe, StdioServerParameters(
            command=sys.executable, args=["-m", "backend.app.agent.stdio_bridge", "--url", url],
            cwd=str(root), env={**os.environ, "PYTHONPATH": str(root)}))
    finally:
        server.should_exit = True
        thread.join(timeout=30)
