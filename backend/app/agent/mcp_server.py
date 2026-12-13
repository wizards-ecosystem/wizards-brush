"""MCP server for Brush: a thin adapter over the services the HTTP API uses.

Mounted at ``/api/mcp`` by the app. Streamable HTTP sessions are started from
the app lifespan (`open_sessions`), because a mounted app's own lifespan does
not run. The session manager can be entered only once, so each lifespan builds
a fresh one; the test suite starts the app once per module.

Every tool answers with a `CallToolResult` whose structured content is the
result, or, on a refusal, the API's problem object (`detail`, `code`, `field`,
`valid_options`, `suggestions`) with `isError` set. Arguments the SDK itself
rejects are answered the same way.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import json
from collections.abc import Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, cast

from fastapi import HTTPException
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError, UnexpectedToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    ToolAnnotations,
)
from pydantic import Field, ValidationError
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Match, NoMatchFound
from starlette.types import Receive, Scope, Send

from .. import client_tag
from ..models import AssetRead
from ..problems import RequestError, as_request_error, close_suggestions, error_body
from ..routers.job_api import DryRunResult, JobCreate, JobSubmission, PreparedPlan
from ..version import get_version
from . import core

# A tool that waits answers inside this budget, then says `settled: false`.
# The slice is how often progress is read; tests shorten it.
WAIT_SLICE_SECONDS = 2.0
WAIT_BUDGET_SECONDS = 55.0
_MAX_BODY = 80 * 1024 * 1024

_INSTRUCTIONS = (
    "Brush makes and edits images on this machine. The usual path: "
    "1) capabilities: what can run, saved characters, outfits, styles and scenes by id, "
    "and the intent vocabulary. "
    "2) import_asset with paths: your own files on this machine become asset ids. "
    "3) turn: describe the change as an intent (operation, target, references by role, keep, "
    "count, prompt); for inpaint, intent.mask may be a box, ellipse or polygon in fractions "
    "of the target. The server compiles it into jobs, runs them and waits up to 55 s. Pass "
    "the previous turn's id as parent_id to carry its references and settings forward. "
    "4) session read_turn or job wait until settled, then view_assets to see the outputs on "
    "one labelled contact sheet and choose. "
    "For characters, compare the face, hair and build with the references, and separately "
    "inspect anatomy, texture and the requested scene. A face score is not an image-quality "
    "verdict. Inspect finalists individually at higher resolution before exporting. "
    "5) export action files writes the chosen images into your project folder. "
    "transform_asset crops, rotates and resizes. Use run for a job a turn cannot express. "
    "dry_run checks a request and queues nothing; a request_id makes a retry return the "
    "original instead of a second job. A list answers next_offset (search_assets: "
    "next_cursor); send it back as body.offset (cursor) for the next page. A refusal is a "
    "JSON problem object with detail, code, field and suggestions. Do not invent settings; "
    "nothing here rents hardware."
)

Body = Annotated[dict[str, Any] | None, Field(description="The action's JSON body.")]


def _seconds(description: str) -> Any:
    return Field(description=description, ge=0, le=core.WAIT_MAX_SECONDS, allow_inf_nan=False)


class BrushServer(MCPServer):
    """Arguments the SDK rejects come back as problem objects too."""

    async def call_tool(self, name: str, arguments: dict[str, Any],
                        context: Any = None) -> Any:
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as exc:
            if isinstance(exc, UnexpectedToolError):
                raise
            if isinstance(exc.__cause__, ValidationError):
                return _problem(core.invalid(exc.__cause__))
            if self._tool_manager.get_tool(name) is None:
                names = sorted(tool.name for tool in self._tool_manager.list_tools())
                return _problem(RequestError(
                    404, f"unknown tool '{name}'", code="not_found", field="name",
                    valid_options=names, suggestions=close_suggestions(name, names)))
            raise


mcp = BrushServer(
    "The Wizard's Brush",
    title="Brush",
    version=get_version(),
    instructions=_INSTRUCTIONS,
)


def _problem(exc: HTTPException) -> CallToolResult:
    body = error_body(as_request_error(exc))
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(body))],
                          structured_content=body, is_error=True)


def _view(asset_ids: list[int], max_px: int) -> list[Any]:
    """The view of `asset_ids` as an image block and its cell map, or nothing when
    none can be shown."""
    try:
        data, mime, cells = core.render_view(asset_ids, max_px)
    except HTTPException:
        return []
    return [ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type=mime),
            TextContent(type="text", text=json.dumps(cells))]


def _result(data: Any, *, assets: Iterable[dict[str, Any]] = (),
            inline: bool = False) -> CallToolResult:
    content: list[Any] = [TextContent(type="text", text=json.dumps(data))]
    shown: list[int] = []
    for asset in assets:
        asset_id = asset.get("id")
        if not isinstance(asset_id, int):
            continue
        content.append(ResourceLink(name=f"asset-{asset_id}", uri=f"brush://assets/{asset_id}",
                                    mime_type="application/json",
                                    description=str(asset.get("file_url") or "")))
        if asset.get("kind") == "image" and not asset.get("trashed"):
            shown.append(asset_id)
    if inline and shown:
        content.extend(_view(shown[:core.VIEW_MAX_ASSETS], core.VIEW_DEFAULT_PX))
    return CallToolResult(content=content, structured_content=data)


Tool = Callable[..., Awaitable[CallToolResult]]
Effect = Literal["read", "additive", "destructive"]


def hints(title: str, effect: Effect, *, idempotent: bool = False) -> ToolAnnotations:
    """MCP annotations for a tool whose worst action has `effect`.

    `destructive` means an action cancels work, moves assets to the trash or
    overwrites stored content with no revision kept. Hints equal to the
    protocol's defaults are left out of the published list.
    """
    read_only = effect == "read"
    return ToolAnnotations(
        title=title,
        read_only_hint=True if read_only else None,
        destructive_hint=False if effect == "additive" else None,
        idempotent_hint=True if idempotent and not read_only else None,
        open_world_hint=False,
    )


def _tool(title: str, effect: Effect, *, idempotent: bool = False) -> Callable[[Tool], Tool]:
    """Register a tool that runs as client `mcp` and answers refusals with
    problem objects. `effect` is what its most consequential action does."""

    def register(fn: Tool) -> Tool:
        @functools.wraps(fn)
        async def guarded(*args: Any, **kwargs: Any) -> CallToolResult:
            try:
                with client_tag.use("mcp"):
                    return await fn(*args, **kwargs)
            except HTTPException as exc:
                return _problem(exc)
            except ValidationError as exc:
                return _problem(core.invalid(exc))

        mcp.tool(annotations=hints(title, effect, idempotent=idempotent))(guarded)
        registered = mcp._tool_manager.get_tool(fn.__name__)
        assert registered is not None
        registered.parameters = _plain_schema(registered.parameters)
        registered.description = " ".join((fn.__doc__ or "").split())
        return guarded

    return register


def _plain_schema(node: Any) -> Any:
    """The published input schema without generated titles, null defaults or
    open-object markers. An optional value is written as its type alone and is
    simply not in `required`. Arguments are still checked against the full
    signature, which accepts null for them."""
    if isinstance(node, list):
        return [_plain_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _plain_schema(value) for key, value in node.items()
           if not (key == "title" and isinstance(value, str))
           and not (key == "additionalProperties" and value is True)}
    options = out.get("anyOf")
    if isinstance(options, list) and {"type": "null"} in options and len(options) == 2:
        other = next(option for option in options if option != {"type": "null"})
        out.pop("anyOf")
        out = {**other, **out}
    if "default" in out and out["default"] is None:
        out.pop("default")
    return out


def _transport_security() -> TransportSecuritySettings:
    """Leave the SDK host allow-list off.

    The list is captured when the session starts, so it cannot follow
    API_TOKEN or a Host the bind address does not name. The app's own
    middleware is the live check: a non-loopback Host is refused until
    API_TOKEN is set, and then the token is the boundary.
    """
    return TransportSecuritySettings(enable_dns_rebinding_protection=False)


class MountedMCP:
    """ASGI app for ``/api/mcp``. The real server is installed in `open_sessions`."""

    def __init__(self) -> None:
        self.inner: Any = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") == "http" and scope.get("path") in ("", "/"):
            scope = cast(Scope, {**scope, "path": "/"})
        inner = self.inner
        if inner is None:
            await JSONResponse({"detail": "MCP session is not running"}, status_code=503)(
                scope, receive, send,
            )
            return
        await inner(scope, receive, send)


http_app = MountedMCP()


class ExactMCP(BaseRoute):
    """POST ``/api/mcp`` with no trailing slash.

    Starlette's mount only matches ``/api/mcp/{rest}``, so the slash-less URL
    falls through to the SPA's GET catch-all and answers 405 once the frontend
    is built. Cursor and the docs use the slash-less URL.
    """

    def __init__(self, path: str, app: Any) -> None:
        self.path = path
        self.app = app

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] == "http" and scope.get("path") == self.path:
            return Match.FULL, {}
        return Match.NONE, {}

    def url_path_for(self, name: str, /, **path_params: Any) -> Any:
        raise NoMatchFound(name, path_params)

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        rewritten = dict(scope)
        root = rewritten.get("root_path", "")
        rewritten["root_path"] = f"{root}{self.path}"
        rewritten["path"] = f"{rewritten['root_path']}/"
        await self.app(rewritten, receive, send)


exact_route = ExactMCP("/api/mcp", http_app)


@asynccontextmanager
async def open_sessions():
    """Run the Streamable HTTP session manager for one app lifespan."""
    http_app.inner = mcp.streamable_http_app(
        streamable_http_path="/",
        max_request_body_size=_MAX_BODY,
        transport_security=_transport_security(),
    )
    try:
        async with mcp.session_manager.run():
            yield
    finally:
        http_app.inner = None


# ---- waiting -------------------------------------------------------------------------------
async def _wait_job(job_id: int, budget: float, ctx: Context) -> core.JobWait:
    """The job once it settles or `budget` seconds pass, reporting progress."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget
    last = -1.0
    view = await core.wait(job_id, 0)
    while True:
        progress = float(view.job.progress or 0.0)
        if progress > last:
            last = progress
            await ctx.report_progress(progress, 1.0, view.job.message or None)
        remaining = deadline - loop.time()
        if view.settled or remaining <= 0:
            return view
        view = await core.wait(job_id, min(WAIT_SLICE_SECONDS, remaining))


async def _job_answer(view: core.JobWait, *, full: bool, inline: bool,
                      extra: dict[str, Any] | None = None) -> CallToolResult:
    def build() -> CallToolResult:
        assets = [core.asset_view(a, full=full) for a in view.assets]
        data = {**(extra or {}), "settled": view.settled,
                "job": core.job_view(view.job, full=full), "assets": assets}
        if not view.settled:
            data.update(core.estimate(view.job.kind, {}, int(view.job.id)))
        return _result(data, assets=assets, inline=inline)

    return await asyncio.to_thread(build)


async def _submitted(result: JobSubmission | DryRunResult | PreparedPlan, *, wait: bool,
                     full: bool, inline: bool, ctx: Context,
                     extra: dict[str, Any] | None = None) -> CallToolResult:
    if isinstance(result, PreparedPlan):
        return _result({**(extra or {}), **core.plan_view(result, full=full)})
    if isinstance(result, DryRunResult):
        return _result({**(extra or {}), **result.model_dump(mode="json"),
                        **await asyncio.to_thread(core.estimate, result.kind, result.params)})
    head = {**(extra or {}), "job_id": result.job_id, "job_ids": list(result.job_ids),
            "duplicate": result.duplicate}
    view = await _wait_job(result.job_id, WAIT_BUDGET_SECONDS if wait else 0.0, ctx)
    return await _job_answer(view, full=full, inline=inline, extra=head)


async def _settled_turn(session_id: int, turn_id: int, budget: float,
                        ctx: Context) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget
    last = -1.0
    while True:
        view = await core.read_turn(session_id, turn_id)
        jobs = view.get("jobs") or []
        progress = (sum(float(j.get("progress") or 0.0) for j in jobs) / len(jobs)
                    if jobs else 1.0)
        if progress > last:
            last = progress
            await ctx.report_progress(progress, 1.0, view.get("status"))
        remaining = deadline - loop.time()
        if view.get("status") not in ("queued", "running") or remaining <= 0:
            return view
        await asyncio.sleep(min(WAIT_SLICE_SECONDS, remaining))


async def _turn_answer(view: dict[str, Any], *, full: bool, inline: bool) -> CallToolResult:
    def build() -> CallToolResult:
        data = core.turn_view(view, full=full)
        data["settled"] = view.get("status") not in ("queued", "running")
        return _result(data, assets=data["outputs"], inline=inline)

    return await asyncio.to_thread(build)


# ---- discover ------------------------------------------------------------------------------
@_tool("Capabilities", "read")
async def capabilities(
    kind: Annotated[str | None, Field(description="A kind: return its inputs and settings "
                                                  "JSON Schema.")] = None,
    intent_schema: bool = False,
) -> CallToolResult:
    """Call first. What can run where (operation x backend x model, and why not when
    unavailable), the turn intent vocabulary, saved references, presets, recipes and
    collections by id, and limits."""
    return _result(await core.capabilities(kind, intent_schema=intent_schema))


# ---- converse ------------------------------------------------------------------------------
@_tool("Turn", "additive")
async def turn(
    body: Annotated[dict[str, Any], Field(description=(
        "{parent_id, text, intent: {operation, target, mask, count, keep, references, "
        "prompt}, state, jobs, compile, dry_run, request_id}. The model is sent intent.prompt; "
        "without it, the whole text (variations reuse the target's prompt); compiled.prompt."
        "source says which. compile defaults to true when jobs is empty. mask: an asset id or "
        "{box | ellipse | polygon} in fractions."))],
    ctx: Context,
    session_id: Annotated[int | None, Field(description=(
        "Omit: parent_id's session, else a new one."))] = None,
    wait: bool = True,
    full: bool = False,
    inline_images: bool = False,
) -> CallToolResult:
    """Make or edit images by describing the change. With parent_id a turn continues: its
    references and settings carry over ("six more, same character and outfit" is
    {operation: variations, target, count: 6, keep: [identity, outfit]}). Answers with
    jobs, outputs and the compiler's account."""
    sent = await core.send_turn(session_id, body)
    if sent.get("dry_run"):
        return _result(await asyncio.to_thread(core.dry_turn_view, sent, full=full))
    view = (await _settled_turn(int(sent["session_id"]), int(sent["id"]),
                                WAIT_BUDGET_SECONDS if wait else 0.0, ctx))
    if sent.get("duplicate") is not None:
        view["duplicate"] = sent["duplicate"]
    return await _turn_answer(view, full=full, inline=inline_images)


@_tool("Sessions", "additive")
async def session(
    action: Literal["start", "list", "get", "update", "read_turn", "select"],
    ctx: Context,
    session_id: int | None = None,
    turn_id: int | None = None,
    body: Body = None,
    wait: Annotated[float, _seconds("read_turn: seconds to wait for its jobs, "
                                    "at most 60.")] = 0,
    full: bool = False,
    inline_images: bool = False,
) -> CallToolResult:
    """Conversations as trees of turns. start {title}; list {limit, offset, include_archived};
    get (turn summaries); update {title, archived, head_turn_id}; read_turn (jobs, outputs,
    checks, compiled account); select {asset_ids} keeps a turn's best outputs."""
    if action in ("start", "list", "get", "update"):
        return _result(await core.session(action, session_id, body))
    sid = core.need(session_id, "session_id", action)
    tid = core.need(turn_id, "turn_id", action)
    if action == "select":
        view = await core.select(sid, tid, body)
    else:
        view = await _settled_turn(sid, tid, wait, ctx)
    return await _turn_answer(view, full=full, inline=inline_images)


# ---- direct jobs ---------------------------------------------------------------------------
@_tool("Run a job", "additive")
async def run(
    request: Annotated[dict[str, Any], Field(description=(
        "Kind form {kind, params, inputs, request_id} (capabilities kind: its schema), preset "
        "form {preset_id | operation, prompt, settings, inputs, ...} or recipe run {recipe, "
        "inputs, request_id}. inputs.mask may be a shape, as in turn. Add dry_run: true to "
        "check without queueing."))],
    ctx: Context,
    wait: bool = True,
    full: bool = False,
    inline_images: bool = False,
) -> CallToolResult:
    """Queue one job directly, for what a turn cannot express (a tool kind, a preset, a
    recipe, exact settings). Waits up to 55 s unless wait is false."""
    request, shaped, checked = await core.run_shaped(request)
    if checked is not None:
        return _result({**checked.model_dump(mode="json"), "mask": shaped,
                        **await asyncio.to_thread(core.estimate, checked.kind, checked.params)})
    extra = {"mask": shaped} if shaped is not None else {}
    try:
        if "recipe" in request:
            ran = await core.run_recipe(request)
        else:
            submitted = await core.submit(core.parse(JobCreate, request, field="request"))
    except HTTPException:
        if shaped is not None:
            from .. import mask_shapes

            mask_shapes.discard(int(shaped["asset_id"]))
        raise
    if "recipe" in request:
        recipe = {k: ran[k] for k in ("recipe_id", "slug", "name")}
        if ran.get("dry_run"):
            return _result(ran)
        submission = JobSubmission(job_id=int(ran["job_id"]), job_ids=list(ran["job_ids"]),
                                   group_id=ran.get("group_id"), duplicate=ran["duplicate"])
        return await _submitted(submission, wait=wait, full=full, inline=inline_images,
                                ctx=ctx, extra={**extra, "recipe": recipe})
    return await _submitted(submitted, wait=wait, full=full, inline=inline_images, ctx=ctx,
                            extra=extra)


@_tool("Job", "destructive")
async def job(
    job_id: int,
    ctx: Context,
    action: Literal["get", "wait", "cancel", "retry", "replay"] = "get",
    timeout: Annotated[float | None, _seconds(
        "wait: seconds, default 30, at most 60. cancel: seconds to wait for it to settle.")]
    = None,
    reseed: Annotated[bool, Field(description="retry: a new seed (make more) instead of "
                                              "the same one.")] = False,
    mode: Annotated[Literal["exact", "latest"], Field(description=(
        "replay a preset job: its stored plan, or the latest preset revision."))] = "exact",
    dry_run: bool = False,
    request_id: str | None = None,
    full: bool = False,
    inline_images: bool = False,
) -> CallToolResult:
    """A job by id: get (with outputs; full adds params and its plan), wait until it settles,
    cancel (says whether it was removed, asked to stop or already settled), retry or replay."""
    if action in ("get", "wait"):
        budget = 0.0 if action == "get" else (30.0 if timeout is None else timeout)
        view = await _wait_job(job_id, budget, ctx)
        extra: dict[str, Any] = {}
        if full and view.job.plan_id is not None:
            extra["plan"] = await core.stored_plan(int(view.job.plan_id))
        return await _job_answer(view, full=full, inline=inline_images, extra=extra)
    if action == "cancel":
        return _result(await core.cancel(job_id, wait_seconds=float(timeout or 0.0)))
    if action == "retry":
        return _result(await core.rerun(job_id, reseed=reseed))
    result = await core.replay(job_id, mode=mode, dry_run=dry_run, request_id=request_id)
    return await _submitted(result, wait=False, full=full, inline=inline_images, ctx=ctx)


# ---- assets --------------------------------------------------------------------------------
@_tool("Search assets", "read")
async def search_assets(
    q: str | None = None,
    kind: Literal["image", "video"] | None = None,
    favorite: bool | None = None,
    min_rating: int = 0,
    collection: int | str | None = None,
    semantic: bool = False,
    has_findings: bool = False,
    limit: int = 20,
    cursor: str | None = None,
    trashed: bool = False,
    full: bool = False,
) -> CallToolResult:
    """Search assets by text, rating, favourite, collection or has_findings (a
    check flagged it); semantic ranks by meaning. 50 a page at most, then next_cursor."""
    found = await core.search(q=q, kind=kind, favorite=favorite, min_rating=min_rating,
                              collection=collection, semantic=semantic, limit=limit,
                              cursor=cursor, trashed=trashed, full=full,
                              has_findings=has_findings)
    return _result(found)


@_tool("View assets", "read")
async def view_assets(
    asset_ids: Annotated[list[int], Field(min_length=1, max_length=core.VIEW_MAX_ASSETS)],
    max_px: Annotated[int, Field(ge=core.VIEW_MIN_PX, le=core.VIEW_MAX_PX)]
    = core.VIEW_DEFAULT_PX,
) -> CallToolResult:
    """Look at images cheaply: one is downsized to max_px; several become one contact sheet,
    each cell labelled with its asset id. The text maps cells to ids, sizes and prompts."""
    data, mime, cells = await asyncio.to_thread(core.render_view, asset_ids, max_px)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(cells)),
                 ImageContent(type="image", data=base64.b64encode(data).decode(),
                              mime_type=mime)],
        structured_content=cells,
    )


@_tool("Transform an asset", "additive")
async def transform_asset(
    asset_id: int,
    crop: Annotated[list[float] | None, Field(description="[x0, y0, x1, y1] fractions")]
    = None,
    resize: Annotated[dict[str, int] | None, Field(description="{max_px} or {width, height}")]
    = None,
    rotate: Literal[0, 90, 180, 270] = 0,
    flip: Literal["horizontal", "vertical"] | None = None,
) -> CallToolResult:
    """A new image from one: crop, then rotate clockwise and flip, then resize. The source
    is kept as its lineage."""
    made = await asyncio.to_thread(core.transform_asset, asset_id, crop=crop, resize=resize,
                                   rotate=rotate, flip=flip)
    return _result(made, assets=[made["asset"]])


@_tool("Fetch an asset", "read")
async def fetch_asset(asset_id: int) -> CallToolResult:
    """Full-resolution bytes, up to 16 MB. To look, use view_assets; to save to disk, export
    files."""
    data, mime, view = await asyncio.to_thread(core.asset_bytes, asset_id)
    fmt = mime.split("/", 1)[1] if "/" in mime else "png"
    answer = {"asset": view, "bytes": len(data)}
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(answer)),
                 Image(data=data, format=fmt).to_image_content()],
        structured_content=answer,
    )


@_tool("Import an asset", "additive")
async def import_asset(
    paths: Annotated[list[str] | None, Field(description=(
        "1-50 local image files; ~ and, under WSL, Windows paths work."))] = None,
    data_url: Annotated[str | None, Field(description="Or one data:image/...;base64 URL.")]
    = None,
    role: Literal["source", "mask"] = "source",
    source_asset_id: Annotated[int | None, Field(description="mask: the image it is for; "
                                                             "sizes must match.")] = None,
    tags: list[str] | None = None,
    collection: Annotated[int | str | None, Field(description="A collection id or name; a "
                                                              "new name is created.")] = None,
    filename: str = "",
) -> CallToolResult:
    """Add images, or one mask (white = change), to the gallery from file paths or a data
    URL and get asset ids. A file that fails is listed in failed; the rest are kept."""
    if (paths is None) == (data_url is None):
        raise RequestError(400, "send paths or data_url, exactly one", code="invalid_request",
                           field="paths")
    if paths is not None:
        found = await core.import_paths(paths, role=role, source_asset_id=source_asset_id,
                                        tags=list(tags or []), collection=collection)
        return _result(found, assets=found["assets"])
    assert data_url is not None
    stored = await core.import_asset(data_url, role=role, source_asset_id=source_asset_id,
                                     tags=list(tags or []), collection=collection,
                                     filename=filename)
    view = core.asset_view(stored)
    return _result(view, assets=[view])


@_tool("Annotate assets", "destructive", idempotent=True)
async def annotate_assets(
    asset_ids: list[int],
    rating: int | None = None,
    favorite: bool | None = None,
    tags: Annotated[list[str] | None, Field(description="Replaces the tags.")] = None,
    add_tags: list[str] | None = None,
    collection_add: Annotated[list[int | str] | None, Field(
        description="Collection ids or names; a new name is created.")] = None,
    collection_remove: list[int | str] | None = None,
    trash: Annotated[bool | None, Field(description="true moves to the trash; false "
                                                    "restores.")] = None,
) -> CallToolResult:
    """Rate (0-5), favourite, tag, file into collections, trash or restore assets."""
    return _result(await asyncio.to_thread(
        core.annotate, asset_ids, rating=rating, favorite=favorite, tags=tags,
        add_tags=add_tags, collection_add=collection_add, collection_remove=collection_remove,
        trash=trash))


@_tool("Evaluate", "additive")
async def evaluate(
    asset_id: int,
    action: Literal["read", "run", "corrections", "correct"] = "read",
    checks: Annotated[list[str] | None, Field(description="run: only these checks.")] = None,
    finding: Annotated[str | None, Field(description="correct: a finding from "
                                                     "corrections.")] = None,
    full: bool = False,
) -> CallToolResult:
    """What the checks found on an image (faces, sharpness, exposure, duplicates, identity)
    and what is not assessed; run them again; list proposed fixes; run one fix as a job."""
    return _result(await core.evaluate(asset_id, action, checks=checks, finding=finding,
                                       full=full))


# ---- characters and references -------------------------------------------------------------
@_tool("References", "additive")
async def references(
    action: Literal["list", "get", "save", "archive", "unarchive", "identity", "score"] = "list",
    reference_set: int | None = None,
    revision: int | None = None,
    body: Body = None,
    kind: Annotated[Literal["generic", "character", "outfit", "style", "scene"] | None,
                    Field(description="list: only this kind.")] = None,
    include_archived: bool = False,
    full: bool = False,
) -> CallToolResult:
    """Characters, outfits, styles and scenes (reference sets). save {name, kind,
    description, images: [asset ids]}: images fill the kind's role (character: identity,
    generic: reference, else the kind's name). With reference_set: {definition,
    base_revision}. identity: face agreement. score {asset_ids}."""
    return _result(await core.references(action, reference_set, revision, body, kind=kind,
                                         include_archived=include_archived, full=full))


@_tool("Train a character adapter", "destructive")
async def training(
    action: Literal["plan", "start", "list", "get", "cancel", "resume", "delete"],
    character: Annotated[int | None, Field(description="A character's reference set id.")]
    = None,
    run_id: int | None = None,
    body: Body = None,
    request_id: str | None = None,
) -> CallToolResult:
    """Train a character's LoRA: tens of minutes; holds the GPU. plan {settings, revision,
    device: local|remote} queues nothing; start {settings, captions, device}; list; get;
    cancel; resume {device} from its checkpoint; delete {detach}. Likeness is an estimate."""
    return _result(await core.training(action, character, run_id, body, request_id))


# ---- batch and documents -------------------------------------------------------------------
@_tool("Presets", "additive")
async def presets(
    action: Literal["list", "get", "revisions", "save", "update", "clone", "archive",
                    "unarchive"] = "list",
    preset: Annotated[str | None, Field(description="A preset id like custom/storybook.")] = None,
    revision: int | None = None,
    body: Body = None,
    q: str | None = None,
    include_archived: bool = False,
) -> CallToolResult:
    """Versioned studio presets. save takes a definition; update {definition, base_revision,
    on_conflict}; clone {revision, name, id}. Run one with run {preset_id, prompt}."""
    return _result(await core.presets(action, preset, revision, body, q=q,
                                      include_archived=include_archived))


@_tool("Recipes", "destructive")
async def recipes(
    action: Literal["list", "get", "save"] = "list",
    recipe: Annotated[str | None, Field(description="An id, slug or name. save with it "
                                                    "replaces that recipe.")] = None,
    body: Body = None,
    full: bool = False,
) -> CallToolResult:
    """Saved generators: frozen settings with a few exposed fields (input_schema). save
    {name, kind, params, expose}. Run one with run {recipe, inputs}."""
    return _result(await core.recipes(action, recipe, body, full=full))


@_tool("Variant sets", "destructive")
async def variant_set(
    action: Literal["preview", "create", "status", "cancel", "retry", "rerun_item"],
    variant_set: int | None = None,
    item: int | None = None,
    body: Body = None,
    timeout: Annotated[float, _seconds("status: seconds to wait, at most 60.")] = 0,
    items: bool = False,
) -> CallToolResult:
    """Batches: named axes x one template over shared sources. preview and create take
    {recipe | recipe_id, sources, name, request_id}; retry {include_canceled}; rerun_item
    {reseed, cascade}."""
    return _result(await core.variant_set(action, variant_set, item, body, timeout=timeout,
                                          items=items))


@_tool("Export", "additive")
async def export(
    action: Literal["files", "sprites_preview", "sprites", "artifact", "fetch"],
    asset_ids: list[int] | None = None,
    dir: Annotated[str | None, Field(description="files: a local folder")] = None,
    format: Literal["original", "png", "jpg", "webp"] = "original",
    max_px: Annotated[int | None, Field(ge=16, le=16384)] = None,
    names: Annotated[list[str] | None, Field(description="files: a name per asset")] = None,
    overwrite: bool = False,
    variant_set: int | None = None,
    profile: Annotated[dict[str, Any] | None, Field(description=(
        "Sprite profile {mode: grid | atlas, columns, cell_width, cell_height, fit, trim, "
        "max_width, max_height, allow_multiple_pages}"))] = None,
    artifact: int | None = None,
) -> CallToolResult:
    """files: write assets into a folder (atomic; overwrite replaces files) and
    answer paths, bytes and sizes. sprites: sheets from a variant set as
    artifacts; artifact and fetch read one."""
    if action == "files":
        ids = core.need(asset_ids, "asset_ids", action)
        folder = core.need(dir, "dir", action)
        return _result(await asyncio.to_thread(
            core.export_files, ids, folder, fmt=format, max_px=max_px, names=names,
            overwrite=overwrite))
    if action != "fetch":
        return _result(await core.export(action, variant_set, artifact, profile))
    artifact_id = core.need(artifact, "artifact", action)
    data, view = await asyncio.to_thread(core.artifact_bytes, artifact_id)
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(view)),
                 EmbeddedResource(type="resource", resource=BlobResourceContents(
                     uri=f"brush://artifacts/{artifact_id}", mime_type=view["mime_type"],
                     blob=base64.b64encode(data).decode()))],
        structured_content={"artifact": view, "bytes": len(data)},
    )


@_tool("Canvas", "additive")
async def canvas(
    action: Literal["list", "get", "create", "save", "flatten", "add_layer"] = "list",
    canvas: int | None = None,
    revision: int | None = None,
    body: Body = None,
    include_archived: bool = False,
) -> CallToolResult:
    """Layered canvas documents over gallery assets. create {name, document}; save
    {document, base_revision}; flatten {allow_missing} writes a new image; add_layer
    {base_revision, asset_id | job_id, from_layer}."""
    return _result(await core.canvas(action, canvas, revision, body,
                                     include_archived=include_archived))


@mcp.resource("brush://assets/{asset_id}", mime_type="application/json")
async def asset_resource(asset_id: str) -> dict[str, Any]:
    """One asset as JSON, including file_url. Fetch the bytes from that URL."""
    from .. import db

    try:
        row = db.get_asset(int(asset_id))
    except ValueError:
        row = None
    if row is None:
        raise ResourceNotFoundError("asset not found")
    return core.public_asset(AssetRead.of(row))
