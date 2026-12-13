"""The MCP surface, through the Python SDK's in-process client.

The job runner is faked: a background task marks the job done with a tiny PNG
while the tool's wait loop is polling. Nothing here imports a model.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import re
import uuid
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client
from mcp.types import ImageContent, ListToolsResult
from PIL import Image

from backend.app import db
from backend.app.agent import mcp_server
from backend.app.routers import common, job_api
from backend.app.routers.common import persist_image
from backend.app.studio import targets

_TOOLS = {
    "capabilities", "turn", "session", "run", "job",
    "search_assets", "view_assets", "fetch_asset", "import_asset", "transform_asset",
    "annotate_assets", "evaluate",
    "references", "training", "presets", "recipes", "variant_set", "export", "canvas",
}
_PAYLOAD_CEILING = 14_556


def _call(name: str, args: dict[str, Any]):
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            return await mcp.call_tool(name, args)

    return anyio.run(run)


def _problem(result) -> dict:
    assert result.is_error is True, result.content
    body = result.structured_content
    assert body == json.loads(result.content[0].text)
    assert isinstance(body["detail"], str) and isinstance(body["code"], str)
    return body


def _install_runner(monkeypatch):
    async def enqueue(kind, job_id, handler):
        async def run() -> None:
            db.mark_running(job_id)
            db.set_progress(job_id, 0.4, "sampling")
            await asyncio.sleep(0.05)
            asset_id = persist_image(
                Image.new("RGBA", (8, 8), (10, 20, 30, 255)),
                job_id=job_id, generator=kind, meta={"seed": 1}, tag="mcp",
            )
            db.mark_done(job_id, {"asset_ids": [asset_id]})

        asyncio.get_running_loop().create_task(run())

    monkeypatch.setattr(common, "enqueue", enqueue)
    monkeypatch.setattr(mcp_server, "WAIT_SLICE_SECONDS", 0.05)
    monkeypatch.setattr(job_api, "_POLL_SECONDS", 0.01)


# ---- the published surface -----------------------------------------------------------------
def test_the_agents_guide_lists_every_tool_once():
    guide = (Path(__file__).resolve().parent.parent / "docs" / "agents.md").read_text()
    table = guide.split("\n## Tools\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([a-z_]+)` \|", table, flags=re.MULTILINE)
    assert sorted(rows) == sorted(_TOOLS), "docs/agents.md tool table and the registered tools disagree"
    assert len(rows) == len(set(rows)), "docs/agents.md lists a tool twice"


def test_the_tool_list_is_small_and_stays_under_its_ceiling(client):
    async def run():
        async with Client(mcp_server.mcp) as mcp:
            listed = await mcp.list_tools()
            assert {tool.name for tool in listed.tools} == _TOOLS
            payload = ListToolsResult(tools=listed.tools).model_dump_json(
                by_alias=True, exclude_none=True)
            assert len(payload) < _PAYLOAD_CEILING, len(payload)
            assert "/api/" not in payload and "docs/" not in payload
            for tool in listed.tools:
                props = tool.input_schema.get("properties", {})
                assert "ctx" not in props
                assert '"title"' not in json.dumps(tool.input_schema), tool.name
                assert tool.description and "\n" not in tool.description
            run_tool = next(tool for tool in listed.tools if tool.name == "run")
            assert run_tool.input_schema["properties"]["inline_images"]["default"] is False
            templates = await mcp.list_resource_templates()
            assert [t.uri_template for t in templates.resource_templates] == [
                "brush://assets/{asset_id}"]

    anyio.run(run)


def test_capabilities_name_what_runs_and_a_kind_schema_matches_http(client):
    body = _call("capabilities", {}).structured_content
    assert body["operations"] and body["intent"]["operations"]
    assert {"characters", "outfits", "styles", "scenes", "reference_sets"} <= set(body)
    assert body["limits"]["wait_seconds"] == 60.0
    assert "schema" not in body["intent"]
    routing = body["remote_gpu"]["routing"]
    assert "else the Remote GPU" in routing["turn"] and "auto_may_use_remote" not in routing
    assert set(routing["run_preset"]) == set(targets.DEFAULT_POLICY)
    with_schema = _call("capabilities", {"intent_schema": True}).structured_content
    assert "intent" in with_schema["intent"]["schema"]
    described = _call("capabilities", {"kind": "image_local"}).structured_content
    http = client.get("/api/jobs/kinds").json()
    expected = next(row["params"] for row in http if row["kind"] == "image_local")
    assert described["params"] == expected


def test_capabilities_say_what_the_local_gpu_holds_without_loading_anything(client, monkeypatch):
    import sys

    from backend.app.config import settings
    from backend.app.engine.residency import ComponentKey, OffloadMode, Placement
    from backend.app.generators import components, local_image

    monkeypatch.setattr(local_image, "_STORE", components.Store())
    monkeypatch.delenv("LOCAL_OFFLOAD", raising=False)
    gpu = _call("capabilities", {}).structured_content["local_gpu"]
    assert gpu["resident_models"] == [] and gpu["components"] == []
    assert gpu["offload"]["setting"] == settings.local_offload.value
    assert gpu["free_vram_gb"] is None, "no torch, so no guess"
    assert "torch" not in sys.modules

    store = components.Store()
    encoder = ComponentKey("qwen3", "text_encoder", "a3768440", "4bit")
    for model in ("Tongyi-MAI/Z-Image-Turbo", "black-forest-labs/FLUX.2-klein-4B"):
        transformer = ComponentKey(model, "transformer", "c0ffee", "4bit")
        store.add(transformer, object(), 3 * 1024 ** 3, Placement.GPU)
        store.add(encoder, object(), 2_822_193_152, Placement.GPU)
        store.assemble(components.Assembly(
            model=model, keys={"transformer": transformer, "text_encoder": encoder}, aux={},
            classes=(), init_config={}, placement=Placement.GPU,
            shared=frozenset({"text_encoder"})))
    monkeypatch.setattr(local_image, "_STORE", store)
    monkeypatch.setattr(settings, "local_offload", OffloadMode.ON)
    monkeypatch.setenv("LOCAL_OFFLOAD", "on")
    gpu = _call("capabilities", {}).structured_content["local_gpu"]
    assert [m["model"] for m in gpu["resident_models"]] == [
        "black-forest-labs/FLUX.2-klein-4B", "Tongyi-MAI/Z-Image-Turbo"]
    shared = next(c for c in gpu["components"] if c["component"].startswith("qwen3/"))
    assert shared["gb"] == 2.63 and len(shared["used_by"]) == 2
    assert gpu["offload"] == {"setting": "on", "set_by": "LOCAL_OFFLOAD in the environment",
                              "meaning": gpu["offload"]["meaning"]}
    assert "auto keeps a model on the GPU" in gpu["offload"]["meaning"]


# ---- refusals ------------------------------------------------------------------------------
_BAD: dict[str, tuple[dict[str, Any], str]] = {
    "capabilities": ({"kind": "no-such-kind"}, "kind_unavailable"),
    "turn": ({"body": {"text": "x", "intent": {"operation": "dance"}}}, "invalid_request"),
    "session": ({"action": "get"}, "missing_input"),
    "run": ({"request": {"kind": "image_local", "params": {"promt": "x"}}}, "unknown_setting"),
    "job": ({"job_id": "not a number"}, "invalid_request"),
    "search_assets": ({"kind": "audio"}, "invalid_request"),
    "view_assets": ({"asset_ids": [10**9]}, "not_found"),
    "transform_asset": ({"asset_id": 10**9, "rotate": 90}, "not_found"),
    "fetch_asset": ({"asset_id": 10**9}, "not_found"),
    "import_asset": ({"data_url": "https://example.test/a.png"}, "invalid_request"),
    "annotate_assets": ({"asset_ids": [1], "rating": 9}, "out_of_range"),
    "evaluate": ({"asset_id": 1, "action": "correct"}, "missing_input"),
    "references": ({"action": "get"}, "missing_input"),
    "training": ({"action": "plan"}, "missing_input"),
    "presets": ({"action": "get", "preset": "custom/does-not-exist"}, "unknown_preset"),
    "recipes": ({"action": "save", "body": {"name": "x"}}, "invalid_request"),
    "variant_set": ({"action": "status"}, "missing_input"),
    "export": ({"action": "sprites"}, "missing_input"),
    "canvas": ({"action": "save"}, "missing_input"),
}


def test_every_tool_has_a_refusal_case():
    assert set(_BAD) == _TOOLS


@pytest.mark.parametrize("name", sorted(_BAD))
def test_every_tool_answers_a_bad_argument_with_a_problem_object(client, name):
    arguments, code = _BAD[name]
    body = _problem(_call(name, arguments))
    assert body["code"] == code, body


def test_an_unknown_tool_is_a_problem_object_with_the_real_names(client):
    body = _problem(_call("generate", {"prompt": "x"}))
    assert body["code"] == "not_found" and body["valid_options"] == sorted(_TOOLS)


# ---- direct jobs ---------------------------------------------------------------------------
def test_run_waits_and_reports_increasing_progress(client, monkeypatch):
    _install_runner(monkeypatch)
    seen: list[float] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        seen.append(progress)

    async def run():
        async with Client(mcp_server.mcp) as mcp:
            result = await mcp.call_tool(
                "run",
                {"request": {"kind": "image_local", "params": {"prompt": "a small cup",
                                                                "seed": 11}},
                 "inline_images": True, "full": True},
                progress_callback=on_progress,
            )
            assert result.is_error is False, result.content
            body = result.structured_content
            assert body["settled"] is True
            assert body["job"]["client"] == "mcp"
            asset = body["assets"][0]
            assert asset["file_url"] == f"/api/assets/{asset['id']}/file"
            assert asset["client"] == "mcp"
            types = [block.type for block in result.content]
            assert "resource_link" in types
            assert any(isinstance(block, ImageContent) for block in result.content)
            stored = db.get_job(body["job_id"])
            assert stored is not None and stored.client == "mcp"
            compact = await mcp.call_tool("job", {"job_id": body["job_id"]})
            assert set(compact.structured_content["job"]) <= {
                "id", "kind", "status", "progress", "message", "error", "group_id", "plan_id"}
            assert not any(isinstance(b, ImageContent) for b in compact.content)
            resource = await mcp.read_resource(f"brush://assets/{asset['id']}")
            assert json.loads(resource.contents[0].text)["id"] == asset["id"]

    anyio.run(run)
    assert seen
    assert all(later > earlier for earlier, later in itertools.pairwise(seen))


def test_a_dry_run_and_an_unknown_setting_queue_nothing(client):
    before = {job.id for job in db.list_jobs(limit=100_000)}
    dry = _call("run", {"request": {"kind": "image_local", "dry_run": True,
                                    "params": {"prompt": "a cup on a table", "seed": 5}}})
    assert dry.is_error is False, dry.content
    assert dry.structured_content["dry_run"] is True
    assert dry.structured_content["would_queue"] == 1
    assert dry.structured_content["job_id"] is None
    body = _problem(_call("run", {"request": {"kind": "image_local",
                                              "params": {"prompt": "a cup", "promt": "nope"}}}))
    assert body["code"] == "unknown_setting" and body["field"] == "promt"
    assert "prompt" in body["valid_options"] and body["suggestions"]
    assert {job.id for job in db.list_jobs(limit=100_000)} == before


def test_a_repeated_request_id_is_the_same_job(client, no_queue):
    rid = f"mcp-idem-{uuid.uuid4().hex}"
    request = {"kind": "image_local", "params": {"prompt": "a cup", "seed": 3},
               "request_id": rid}
    first = _call("run", {"request": request, "wait": False}).structured_content
    again = _call("run", {"request": request, "wait": False}).structured_content
    assert again["duplicate"] is True and again["job_id"] == first["job_id"]
    assert first["duplicate"] is False


def test_a_wait_answers_inside_its_budget(client, no_queue, monkeypatch):
    monkeypatch.setattr(mcp_server, "WAIT_BUDGET_SECONDS", 0.1)
    monkeypatch.setattr(mcp_server, "WAIT_SLICE_SECONDS", 0.05)
    monkeypatch.setattr(job_api, "_POLL_SECONDS", 0.01)
    body = _call("run", {"request": {"kind": "image_local",
                                     "params": {"prompt": "a slow cup"}}}).structured_content
    assert body["settled"] is False and body["job"]["status"] == "queued"
    waited = _call("job", {"job_id": body["job_id"], "action": "wait", "timeout": 0.05})
    assert waited.structured_content["settled"] is False


def test_recipes_save_list_get_and_run(client, monkeypatch):
    _install_runner(monkeypatch)
    name = f"MCP cup {uuid.uuid4().hex[:8]}"
    saved = _call("recipes", {"action": "save", "body": {
        "name": name, "kind": "image_local", "params": {"prompt": "a cup", "seed": 11},
        "expose": ["prompt"], "field_descriptions": {"prompt": "What to draw."}}})
    assert saved.is_error is False, saved.content
    body = saved.structured_content
    assert body["client"] == "mcp"
    assert body["input_schema"]["properties"]["prompt"]["description"] == "What to draw."
    listed = _call("recipes", {}).structured_content["recipes"]
    assert any(row["slug"] == body["slug"] for row in listed)
    detail = _call("recipes", {"action": "get", "recipe": body["slug"]}).structured_content
    assert detail["params"]["seed"] == 11
    dry = _call("run", {"request": {"recipe": name, "inputs": {"prompt": "a blue cup"},
                                    "dry_run": True}, "wait": False})
    assert dry.is_error is False, dry.content
    assert dry.structured_content["dry_run"] is True
    assert dry.structured_content["params"]["seed"] == 11
    assert dry.structured_content["slug"] == body["slug"]
    assert dry.structured_content["job_id"] is None
    refused = _problem(_call("run", {"request": {"recipe": body["slug"],
                                                 "inputs": {"steps": 4}, "dry_run": True}}))
    assert refused["code"] == "unknown_setting" and refused["field"] == "steps"
    assert refused["valid_options"] == ["prompt"]
    queued = _call("run", {"request": {"recipe": body["slug"], "inputs": {"prompt": "a blue cup"}},
                           "wait": False})
    assert queued.is_error is False, queued.content
    assert queued.structured_content["recipe"]["recipe_id"] == body["id"]
    job = db.get_job(queued.structured_content["job_id"])
    assert job is not None and job.client == "mcp" and job.params["seed"] == 11


# ---- transports ----------------------------------------------------------------------------
def test_streamable_http_initialize(client):
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "brush-test", "version": "0"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    direct = client.post("/api/mcp", json=payload, headers=headers)
    assert direct.status_code == 200, direct.text
    assert "protocolVersion" in direct.text
    slashed = client.post("/api/mcp/", json=payload, headers=headers)
    assert slashed.status_code == 200, slashed.text


def test_mcp_refuses_a_non_loopback_host_and_a_cross_site_fetch(client):
    assert client.post("/api/mcp", json={}, headers={"Host": "evil.example"}).status_code == 421
    cross = client.post("/api/mcp", json={}, headers={
        "Origin": "https://evil.example",
        "Sec-Fetch-Site": "cross-site",
    })
    assert cross.status_code == 403


def test_mcp_allows_a_non_loopback_host_when_the_token_matches(client, monkeypatch):
    from backend.app.config import settings

    monkeypatch.setattr(settings, "api_token", "tok123")
    headers = {"Host": "evil.example", "Authorization": "Bearer tok123"}
    allowed = client.post("/api/mcp", json={}, headers=headers)
    assert allowed.status_code not in {401, 421}
    refused = client.post("/api/mcp", json={}, headers={"Authorization": "Bearer wrong"})
    assert refused.status_code == 401


def test_mcp_rejects_an_oversized_body(client):
    from backend.app.main import app
    from backend.app.security import MAX_REQUEST_BYTES

    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/mcp",
        "raw_path": b"/api/mcp",
        "query_string": b"",
        "headers": [
            (b"host", b"localhost"),
            (b"content-type", b"application/json"),
            (b"content-length", str(MAX_REQUEST_BYTES + 1).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    async def run():
        await app(scope, receive, send)

    anyio.run(run)
    assert sent[0]["status"] == 413
    assert b"request body too large" in sent[1]["body"]
