"""FastAPI entry point: wires routers, serves /output files and the built SPA."""
from __future__ import annotations

import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import client_tag, discovery, enrichment, log, notify
from .agent.mcp_server import exact_route as mcp_exact_route
from .agent.mcp_server import http_app as mcp_http_app
from .agent.mcp_server import open_sessions
from .agent.openai_compat import error_response as openai_error_response
from .agent.openai_compat import router as openai_router
from .config import ROOT, settings
from .db import (
    acquire_process_lock,
    init_db,
    prune_job_history,
    reconcile_orphans,
    release_process_lock,
    remote_orphans,
    sweep_orphan_files,
)
from .generators.base import setup_hf_env
from .problems import RequestError, error_body
from .queue import resume_queued, start_all
from .routers import (
    artifacts,
    assets,
    canvas,
    collections,
    evaluations,
    grid,
    images,
    job_api,
    jobs,
    library,
    loras,
    recipes,
    reference_sets,
    resource_imports,
    resources,
    sessions,
    studio,
    system,
    targets,
    tools,
    training,
    variant_sets,
    videos,
    wildcards,
)
from .routers import (
    remote_gpu as remote_gpu_router,
)
from .routers import (
    settings as settings_router,
)
from .routers.common import error_responses
from .security import BrowserSecurityMiddleware, allowed_origins, browser_session_token
from .version import get_version

log.setup()
logger = log.get("startup")


def _warm_and_sweep() -> None:
    """Background startup work: sweep stale temp files and pre-load the local model
    so the first generation isn't a cold-start stall. Runs off the event loop."""
    try:
        removed = sweep_orphan_files()
        if removed:
            logger.info("swept %d orphaned temp file(s)", removed)
    except Exception as e:  # noqa: BLE001
        logger.warning("orphan sweep skipped: %s", e)
    try:
        queued = enrichment.backfill_hashes()
        if queued:
            logger.info("queued %d asset(s) for content hashing", queued)
    except Exception as e:  # noqa: BLE001 — backfill is catch-up work, never blocking
        logger.warning("hash backfill skipped: %s", e)
    try:
        pruned = prune_job_history()
        if pruned:
            logger.info("pruned %d old job row(s)", pruned)
    except Exception as e:  # noqa: BLE001 — housekeeping never blocks startup
        logger.warning("job history prune skipped: %s", e)
    try:
        # Bounded: hashes at most a few GB of new LoRA files per start, so a
        # large library is verified over several starts or a rescan.
        from .resources import catalogue as resource_catalogue
        from .resources import intake

        resource_catalogue.refresh()
        intake.sweep_uploads()
        from . import artifacts as artifact_store

        artifact_store.sweep()
    except Exception as e:  # noqa: BLE001 — the catalogue is advisory at startup
        logger.warning("resource catalogue refresh skipped: %s", e)
    # Detect the GPU once, here, where paying the torch import is already the
    # plan. health() then reads a cache instead of importing anything, so the
    # settings page never pulls the heavy stack into the request path.
    if settings.probe_device:
        try:
            from .backends.local import probe_device

            name, vram = probe_device()
            logger.info("local device: %s",
                        f"{name} ({vram} GB)" if name else "none (CPU only)")
        except Exception as e:  # noqa: BLE001 — a machine with no GPU is normal
            logger.warning("device probe skipped: %s", e)
    # Same reasoning, same thread: resolving the quantization backend can import
    # torch and run a subprocess preflight, and GET /api/models must never pay
    # for that on the event loop.
    try:
        from .generators.registry import probe_lora_support

        blocked = [name for name, ok in probe_lora_support().items() if not ok]
        if blocked:
            logger.info("LoRA picker hidden for %s: their quantization backend "
                        "cannot merge adapters", ", ".join(sorted(blocked)))
    except Exception as e:  # noqa: BLE001 — a capability probe never blocks startup
        logger.warning("lora capability probe skipped: %s", e)
    if not settings.warm_up:
        return
    try:
        from .generators import local_image

        logger.info("warming up local image pipeline …")
        local_image.warm_up()
    except Exception as e:  # noqa: BLE001
        logger.warning("warm-up skipped: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    import threading

    setup_hf_env()
    # NOTIFY_IDLE_SECONDS lives in settings; the watcher is built at import time
    # with a module default. Without this the setting is documented and inert.
    notify.configure()
    # Before anything touches the database: refuse to start if another instance
    # already holds it. Two processes would run two job lanes over one queue.
    acquire_process_lock()
    init_db()
    try:
        from .variant_sets.shipped import ensure_shipped

        ensure_shipped()
    except Exception as e:  # noqa: BLE001 — missing recipes must not stop startup
        logger.warning("shipped variant recipes skipped: %s", e)
    try:
        from .resources.imports import recover_on_startup

        if interrupted := recover_on_startup():
            logger.info("%d provider import(s) were interrupted; retry them to resume",
                        interrupted)
    except Exception as e:  # noqa: BLE001 — an import ledger must not stop startup
        logger.warning("provider import recovery skipped: %s", e)
    try:
        from .studio.catalogue import ensure_curated

        if installed := ensure_curated():
            logger.info("installed %d curated preset revision(s)", installed)
    except Exception as e:  # noqa: BLE001 — a bad manifest must not stop startup
        logger.warning("curated presets skipped: %s", e)
    abandoned_remote = remote_orphans()
    n = reconcile_orphans()
    if n:
        logger.info("reconciled %d job(s) left running by the previous process", n)
    if abandoned_remote:
        import asyncio

        from .remote_gpu_client import cancel_remote_identity

        reclaimed = await asyncio.gather(*(
            asyncio.to_thread(cancel_remote_identity, token, client_id)
            for _job_id, token, client_id in abandoned_remote
        ))
        logger.info("reclaimed %d/%d interrupted Remote GPU job(s)",
                    sum(bool(done) for done in reclaimed), len(abandoned_remote))
    start_all()
    # After the lanes exist: anything still queued never started, so it survives
    # the restart instead of being thrown away with the one job that was running.
    resumed = await resume_queued()
    if resumed:
        logger.info("resumed %d queued job(s)", resumed)
    try:
        from .sessions import complete_unsubmitted

        if completed := await complete_unsubmitted():
            logger.info("submitted %d conversation turn(s) left unsubmitted", completed)
    except Exception as e:  # noqa: BLE001 — a turn that cannot recover must not stop startup
        logger.warning("unsubmitted turn recovery skipped: %s", e)
    # Then Variant Sets: settle children that finished or were canceled while no
    # listener was running, and queue items that became runnable meanwhile.
    try:
        from .variant_sets.service import reconcile_all

        settled = await reconcile_all()
        if settled:
            logger.info("reconciled %d active variant set(s)", settled)
    except Exception as e:  # noqa: BLE001 — a set that cannot recover must not stop startup
        logger.warning("variant set reconciliation skipped: %s", e)
    threading.Thread(target=_warm_and_sweep, daemon=True).start()
    # Rented hardware bills whether or not this process is alive, so say plainly
    # what the last run left behind. A previous process may have been killed in a
    # way that ran no shutdown code at all.
    _adopt_remote_session()
    # The mounted MCP app's lifespan does not run, so its session manager has
    # to be entered here. A manager can be entered once; open_sessions builds
    # a new one for each process start, including each test module.
    async with open_sessions():
        try:
            yield
        finally:
            _release_remote_session()
            release_process_lock()


def _adopt_remote_session() -> None:
    """Report rented hardware a previous process left running.

    Not a failure path: a pod outliving the app is normal when the app was
    killed rather than stopped. The point is that it is *said out loud* at
    startup, because the alternative is discovering it on a bill.
    """
    try:
        from . import provisioners

        provisioner = provisioners.get_provisioner()
        session = provisioner.adopt()
    except Exception as exc:  # noqa: BLE001 — never block startup on an optional feature
        logger.warning("could not check for a leftover Remote GPU session: %s", exc)
        return
    if session is None:
        return
    cost = session.cost_estimate_usd()
    spend = f", about ${cost:.2f} so far" if cost is not None else ""
    if session.unresolved_stop:
        logger.warning(
            "stopping %s %s was not confirmed before the last exit (%s); it may still be "
            "billing%s. Retry Stop from Settings: it checks with the provider first.",
            provisioner.label, session.id, session.stop_error or session.state, spend,
        )
        return
    logger.warning(
        "a Remote GPU session from a previous run is still up: %s %s (%.0f min%s). "
        "Stop it from Settings, or it keeps billing.",
        provisioner.label, session.id, session.elapsed_s() / 60.0, spend,
    )


def _release_remote_session() -> None:
    """Terminate rented hardware on a clean shutdown.

    This is best-effort by nature. A SIGKILL, an OOM kill or a lost machine runs
    none of this, which is exactly why the worker carries its own idle switch —
    this path is the fast, tidy case, not the guarantee.
    """
    if not settings.remote_gpu_stop_on_exit:
        return
    try:
        from . import provisioners

        provisioner = provisioners.get_provisioner()
        if provisioner.id == "manual":
            return
        if provisioner.status() is None:
            return
        logger.info("terminating the rented Remote GPU session")
        provisioner.stop()
    except Exception as exc:  # noqa: BLE001 — shutdown must complete regardless
        logger.error(
            "could not terminate the rented Remote GPU session (%s). "
            "It may still be billing — check your provider's console.", exc,
        )


_API_DESCRIPTION = """\
Everything the app does is available here; the web UI is one client of this API.

**Authentication.** When `API_TOKEN` is set, send `X-API-Token: <token>` with every
`/api` request. With it unset (the default) the API is open to this machine only.

**Start here if you are a program or an AI agent:** `GET /llms.txt` is a plain-text
guide addressed to this server, and this document declares the token header and
this server's address, so API tools can import it as-is.

**The short path.** `GET /api/jobs/kinds` lists what can run and each kind's settings
schema. Bring inputs in with `POST /api/assets/import`, queue work with
`POST /api/jobs`, block on `GET /api/jobs/{id}/wait`, then fetch outputs with
`GET /api/assets/{id}/file`. Variant Sets fan one source out into every combination
of named axes: `POST /api/variant-sets`, then `GET /api/variant-sets/{id}/wait`.

Every submission accepts a `request_id`; resubmitting it returns the original work
instead of queuing it twice, so a client can retry blindly after a network error.
The full guide with examples is `docs/api.md` in the repository.
Agents use the same API through MCP at `/api/mcp`, or the OpenAI image API at
`/api/openai/v1`; see `docs/agents.md`.
"""

_API_TAGS = [
    {"name": "jobs", "description": "Queue any generator or tool, follow it, wait for it."},
    {"name": "variant-sets", "description": "Durable fan-outs over named axes, with "
                                            "finishing, validation and export."},
    {"name": "presets", "description": "Studio presets: curated and custom creative setups, "
                                       "by immutable revision."},
    {"name": "resources", "description": "Models and adapters: identity, installs, licence, "
                                         "and safe local import."},
    {"name": "targets", "description": "Where work can run: capability reports and the "
                                       "routing policy."},
    {"name": "assets", "description": "The gallery: import, search, download, export."},
    {"name": "images", "description": "Multipart image generation routes used by the UI."},
    {"name": "videos", "description": "Multipart video generation routes used by the UI."},
    {"name": "tools", "description": "Per-tool routes; `POST /api/jobs` covers them too."},
    {"name": "openai", "description": "OpenAI-compatible image generation and edits."},
]

# The OpenAPI document and its explorers are served by `discovery`, which adds
# the auth scheme and this server's own address to what FastAPI generates.
app = FastAPI(title="The Wizard's Brush", version=get_version(), lifespan=lifespan,
              description=_API_DESCRIPTION, openapi_tags=_API_TAGS,
              openapi_url=None, docs_url=None, redoc_url=None)


@app.exception_handler(RequestError)
async def request_error(request, exc: RequestError):
    """Job refusals keep `detail` as a string and add the fields an agent can fix.

    The OpenAI image routes use that API's error envelope instead.
    """
    if request.url.path.startswith("/api/openai/"):
        return openai_error_response(exc)
    return JSONResponse(error_body(exc), status_code=exc.status_code)

# CORS is deliberately NOT "*".
#
# The SPA is served from the same origin as the API, so it never needs a CORS
# grant; the only real consumer is the Vite dev server on another port. With
# allow_origins=["*"] and API_TOKEN empty (the default), any page the user
# happened to have open could POST /api/assets/bulk-delete at localhost:8000 and
# wipe the gallery. Same-origin requests carry no Origin header and are
# unaffected by any of this, so the tighter default costs nothing.
def _allowed_origins() -> list[str]:
    return allowed_origins(settings.cors_origins)


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _token_ok(supplied: str) -> bool:
    """Constant-time API-token check, shared by the HTTP and WS auth layers."""
    return secrets.compare_digest(supplied or "", settings.api_token)


def _presented_token(request) -> str | None:
    """A token header when the caller sent one. None when both were left off.

    A present header is checked on its own: a wrong `X-API-Token` or
    `Authorization: Bearer` does not fall through to the browser cookie.
    """
    api_header = request.headers.get("x-api-token")
    if api_header is not None:
        return api_header
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip()
    return None


# Opt-in token auth (set API_TOKEN in .env). CLI callers use a header. Browsers
# exchange that header once for server-set HttpOnly cookies: one scoped to /api
# and one to /files for media elements. Reusable credentials stay out of URLs,
# script-readable storage, access logs, downloads, and markup.
@app.middleware("http")
async def api_auth(request, call_next):
    if settings.api_token:
        clearing_browser_session = (
            request.method == "DELETE" and request.url.path == "/api/auth/session"
        )
        presented = _presented_token(request)
        api_credential_ok = (
            _token_ok(presented)
            if presented is not None
            else secrets.compare_digest(
                request.cookies.get("wb_api_token") or "",
                browser_session_token(settings.api_token, "api"),
            )
        )
        if (request.url.path.startswith("/api")
                and not clearing_browser_session
                and not api_credential_ok):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        media_cookie_ok = secrets.compare_digest(
            request.cookies.get("wb_media_token") or "",
            browser_session_token(settings.api_token, "media"),
        )
        if request.url.path.startswith("/files/") and not media_cookie_ok:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.middleware("http")
async def tag_client(request, call_next):
    """Record UI vs token-named API on jobs created during this request.

    MCP tools and the OpenAI image routes override this for the jobs they submit.
    """
    token = client_tag.bind_request(request)
    try:
        return await call_next(request)
    finally:
        client_tag.reset(token)


app.add_middleware(BrowserSecurityMiddleware, settings=settings)

# API routers (grid after images — it reuses images' registered handlers)
# job_api precedes jobs: GET /jobs/kinds must match before GET /jobs/{job_id}.
for r in (system.router, settings_router.router, remote_gpu_router.router,
          images.router, videos.router,
          tools.router, job_api.router, jobs.router, assets.router, evaluations.router,
          library.router,
          wildcards.router, loras.router, collections.router, grid.router,
          variant_sets.router, recipes.router, studio.router, resources.router,
          resource_imports.router, targets.router, reference_sets.router,
          artifacts.router, canvas.router, sessions.router, training.router,
          openai_router):
    app.include_router(r, prefix="/api", responses=error_responses(401))

# Streamable HTTP MCP. The mount matches /api/mcp/ and below. The exact route
# matches /api/mcp, which a built SPA's catch-all would otherwise answer 405.
# Both are registered before that catch-all.
app.router.routes.append(mcp_exact_route)
app.mount("/api/mcp", mcp_http_app)
# Public, data-free self-description (/openapi.json, /docs, /redoc, /llms.txt).
# Registered before the SPA catch-all below, which would otherwise answer them.
app.include_router(discovery.router)

# Cache policy for generated media.
#
# Every file we serve under /files is immutable: names carry a millisecond stamp
# plus a counter, so a given URL always means the same bytes. Without a policy
# the browser revalidates each thumbnail on every gallery scroll, which is a
# round trip per tile for content that provably cannot have changed.
#
# 404s are cached briefly too. A thumbnail that does not exist will not exist a
# second later either, and a broken tile in a long gallery would otherwise
# re-request on every render.
_IMMUTABLE_MAX_AGE = 86_400        # a day
_MISS_MAX_AGE = 300                # five minutes


@app.middleware("http")
async def media_cache_control(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith("/files/"):
        return response
    if response.status_code == 404:
        response.headers.setdefault("Cache-Control", f"public, max-age={_MISS_MAX_AGE}")
    elif 200 <= response.status_code < 300:
        response.headers.setdefault(
            "Cache-Control",
            f"{'private' if settings.api_token else 'public'}, "
            f"max-age={_IMMUTABLE_MAX_AGE}, immutable",
        )
    return response


# Serve generated media directly. Each media subdir is mounted individually so
# the DB and runtime_settings.json (which can hold the Remote GPU secret) in the output root
# are never reachable over HTTP.
settings.ensure_dirs()
for sub, d in (("images", settings.images_dir), ("videos", settings.videos_dir),
               ("thumbs", settings.thumbs_dir), ("uploads", settings.uploads_dir)):
    app.mount(f"/files/{sub}", StaticFiles(directory=str(d)), name=f"files-{sub}")

# Serve the built frontend (after `npm run build`); falls back to a hint in dev.
_DIST = ROOT / "frontend" / "dist"
if _DIST.exists():
    _DIST_RESOLVED = _DIST.resolve()  # once, not per request

    # Two opposite caching rules, because these are two different kinds of file.
    #
    # Everything under /assets is content-hashed by Vite: the name changes when
    # the bytes do, so it can be cached forever and never revalidated.
    #
    # index.html is the opposite: its name never changes and its whole job is to
    # name the current bundle. Served with only ETag/Last-Modified — which is
    # what FileResponse does by default — a browser is free to reuse it from
    # cache without asking, so a plain refresh keeps loading the PREVIOUS
    # bundle and the app looks like it never updated. `no-cache` does not mean
    # "do not store", it means "revalidate before use": with the ETag that is a
    # 304 and a few bytes, and the user always gets the deployed build.
    _IMMUTABLE = "public, max-age=31536000, immutable"
    _REVALIDATE = "no-cache"

    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="spa-assets")

    @app.middleware("http")
    async def _spa_cache_headers(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/assets/"):
            response.headers.setdefault("cache-control", _IMMUTABLE)
        elif not path.startswith(("/api", "/files")):
            response.headers["cache-control"] = _REVALIDATE
        return response

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str):
        # Resolve and confine to dist/ so "../" can't escape into the repo.
        try:
            candidate = (_DIST / full_path).resolve()
            candidate.relative_to(_DIST_RESOLVED)
        except (ValueError, OSError):
            candidate = None
        if full_path and candidate and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    async def dev_root():
        return JSONResponse({
            "app": "The Wizard's Brush",
            "note": "Frontend not built. Run `npm run dev` in ./frontend (port 5173), "
                    "or `bash scripts/start.sh` to build + serve here.",
            "api_docs": "/docs",
        })
