"""A stand-in session host for development and evaluation. Not for production.

It answers the `/api/host/*` routes `backend/app/remote/client.py` calls on a
real session host (another install with `SESSION_HOST=true`): health, content
uploads, job submit keyed by request id, job state with outputs, preview,
cancel, skip, ack, ack by request id, and output download, all behind the
`X-API-Token` header. Every image, edit and inpaint job is answered with a
deterministic placeholder PNG drawn with Pillow at the requested size: the
prompt, the seed and a colour derived from both, so different requests give
visibly different pictures. A prompt that mentions night or darkness gets a
black backdrop, which the app's exposure check flags. Video jobs fail.

It never imports torch and never touches a GPU.

    python scripts/dev_fake_worker.py --port 8766 --secret s3cret
    python scripts/dev_fake_worker.py --delay 2 --slow-prompt panorama --fail-prompt explode

`--delay` is the time each job takes. `--slow-prompt` makes matching jobs take
`--slow-delay` instead, so a client can cancel one. `--fail-prompt` makes
matching jobs fail. Matching is a case-insensitive substring of any prompt.
`scripts/dev_scratch_app.py` starts this beside an isolated app.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import os
import random
import shutil
import sys
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DARK_WORDS = ("night", "midnight", "dark")
MAX_SIDE = 4096
EDIT_AREA = 1024 * 1024
FEATURES = ["edit_inpaint"]
KINDS_IMAGE = frozenset({"image_colab"})
KINDS_EDIT = frozenset({"image_edit"})
KINDS_INPAINT = frozenset({"inpaint_remote"})


@dataclass
class Behaviour:
    secret: str
    delay: float = 0.0
    slow_prompts: list[str] = field(default_factory=list)
    slow_delay: float = 600.0
    fail_prompts: list[str] = field(default_factory=list)
    build: str = ""


@dataclass
class FakeJob:
    kind: str
    params: dict[str, Any]
    files: dict[str, str]
    created: float
    duration: float
    failure: str = ""
    canceled: bool = False
    result: list[int] | None = None


def _matches(prompts: list[str], needles: list[str]) -> bool:
    lowered = [p.lower() for p in prompts]
    return any(n.lower() in p for n in needles if n for p in lowered)


def _prompts(params: dict[str, Any]) -> list[str]:
    listed = params.get("prompts")
    if isinstance(listed, list) and listed:
        return [str(p) for p in listed]
    return [str(params.get("prompt") or "")]


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def placeholder(prompt: str, seed: int, width: int, height: int,
                inputs: list[Image.Image] | None = None, label: str = "stand-in") -> Image.Image:
    """The deterministic picture for one (prompt, seed) at one size."""
    width = max(16, min(MAX_SIDE, int(width)))
    height = max(16, min(MAX_SIDE, int(height)))
    digest = hashlib.sha256(f"{prompt}\x00{seed}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    dark = any(word in prompt.lower() for word in DARK_WORDS)
    base = (0, 0, 0) if dark else (64 + digest[0] % 160, 64 + digest[1] % 160,
                                   64 + digest[2] % 160)
    img = Image.new("RGB", (width, height), base)
    draw = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        x1 = min(width, x0 + rng.randrange(width // 8 + 1, width // 2 + 2))
        y1 = min(height, y0 + rng.randrange(height // 8 + 1, height // 2 + 2))
        tone = tuple(rng.randrange(40, 110) if dark else rng.randrange(256) for _ in range(3))
        shape = draw.ellipse if rng.random() < 0.5 else draw.rectangle
        shape((x0, y0, x1, y1), fill=tone)
    if inputs:
        thumb = max(16, min(width, height) // 5)
        for i, source in enumerate(inputs[:4]):
            small = source.convert("RGB").resize((thumb, thumb))
            img.paste(small, (8 + i * (thumb + 8), height - thumb - 8))
    size = max(10, min(width, height) // 28)
    font = _font(size)
    lines = [label, f"seed {seed}", *textwrap.wrap(prompt, width=max(12, int(width / (size * 0.6))))]
    y = 8
    ink = (235, 235, 235) if dark else (20, 20, 20)
    for line in lines[:12]:
        draw.text((10, y), line, fill=ink, font=font)
        y += int(size * 1.3)
    return img


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _open(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        opened.load()
        return opened.convert("RGB")


def edit_size(width: int, height: int, area: int = EDIT_AREA) -> tuple[int, int]:
    """The first input's aspect at about `area` pixels, in multiples of 16, as an
    edit model sizes its output."""
    scale = (area / (width * height)) ** 0.5
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


def _paths(params: dict[str, Any], key: str) -> list[str]:
    value = params.get(key)
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)] if value else []


def render(kind: str, params: dict[str, Any], files: dict[str, bytes]) -> list[bytes]:
    """The PNG outputs for one job."""
    seed = int(params.get("seed") or 0)
    prompt = str(params.get("prompt") or "")
    if kind in KINDS_IMAGE:
        prompts = _prompts(params)
        batch = max(1, int(params.get("batch") or 1), len(prompts))
        width, height = int(params.get("width") or 1024), int(params.get("height") or 1024)
        return [_png(placeholder(prompts[min(i, len(prompts) - 1)], seed + i, width, height))
                for i in range(batch)]
    sources = [_open(files[p]) for p in [*_paths(params, "image_paths"),
                                         *_paths(params, "image_path")] if p in files][:3]
    if kind in KINDS_EDIT:
        if not sources:
            raise ValueError("image_paths required")
        width, height = edit_size(*sources[0].size)
        return [_png(placeholder(prompt, seed, width, height, inputs=sources,
                                 label="stand-in edit"))]
    if kind in KINDS_INPAINT:
        if not sources:
            raise ValueError("image_path required")
        return [_png(placeholder(prompt, seed, *sources[0].size, label="stand-in inpaint"))]
    raise ValueError(f"the stand-in session host does not run {kind}")


def build_app(behaviour: Behaviour) -> FastAPI:
    app = FastAPI(title="Stand-in session host", openapi_url=None, docs_url=None,
                  redoc_url=None)
    uploads: dict[str, bytes] = {}
    jobs: dict[int, FakeJob] = {}
    by_request: dict[str, int] = {}
    outputs: dict[int, bytes] = {}
    counter = {"job": 0, "asset": 0}

    def auth(token: str | None) -> None:
        if not hmac.compare_digest(token or "", behaviour.secret):
            raise HTTPException(status_code=401, detail="bad or missing X-API-Token")

    def owned(job_id: int) -> FakeJob:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such host job")
        return job

    def settle(job: FakeJob) -> str:
        if job.canceled:
            return "canceled"
        if job.failure:
            return "error" if time.monotonic() - job.created >= min(job.duration, 0.5) else "running"
        if time.monotonic() - job.created < job.duration:
            return "running"
        if job.result is None:
            try:
                files = {p: uploads[sha] for p, sha in job.files.items() if sha in uploads}
                job.result = []
                for data in render(job.kind, job.params, files):
                    counter["asset"] += 1
                    outputs[counter["asset"]] = data
                    job.result.append(counter["asset"])
            except Exception as error:  # noqa: BLE001 - reported the way a host does
                job.failure = str(error)
                return "error"
        return "done"

    @app.get("/api/host/health")
    def health(x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        pending = sum(1 for job in jobs.values() if settle(job) == "running")
        return {
            "role": "session_host", "version": "stand-in", "build": behaviour.build,
            "device": {"name": "stand-in (no GPU)", "vram_total_gb": 0.0, "vram_free_gb": 0.0},
            "kinds": sorted(KINDS_IMAGE | KINDS_EDIT | KINDS_INPAINT), "features": FEATURES,
            "models": {}, "resident_models": [], "image_variant": None,
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1),
            "host_ram_total_gb": None, "host_ram_available_gb": None,
            "queue_depth": pending, "stand_in": True,
        }

    @app.head("/api/host/files/{sha256}")
    def has_file(sha256: str, x_api_token: str | None = Header(None)) -> Response:
        auth(x_api_token)
        return Response(status_code=200 if sha256 in uploads else 404)

    @app.put("/api/host/files/{sha256}")
    async def put_file(sha256: str, request: Request,
                       x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        data = await request.body()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise HTTPException(status_code=400, detail="hash mismatch")
        created = sha256 not in uploads
        uploads[sha256] = data
        return {"sha256": sha256, "created": created}

    @app.post("/api/host/jobs")
    def create(body: dict[str, Any], x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        request_id = str(body.get("request_id") or "")
        if request_id in by_request:
            return {"job_id": by_request[request_id], "duplicate": True}
        kind = str(body.get("kind") or "")
        params = dict(body.get("params") or {})
        prompts = _prompts(params)
        duration = behaviour.slow_delay if _matches(prompts, behaviour.slow_prompts) \
            else behaviour.delay
        failure = ""
        if kind not in KINDS_IMAGE | KINDS_EDIT | KINDS_INPAINT:
            failure = f"the stand-in session host does not run {kind}"
        elif _matches(prompts, behaviour.fail_prompts):
            failure = ("CUDA out of memory. Tried to allocate 2.00 GiB "
                       "(stand-in failure for --fail-prompt)")
        counter["job"] += 1
        jobs[counter["job"]] = FakeJob(kind, params, dict(body.get("files") or {}),
                                       time.monotonic(), max(0.0, duration), failure)
        by_request[request_id] = counter["job"]
        return {"job_id": counter["job"], "duplicate": False}

    @app.get("/api/host/jobs/{job_id}")
    def read(job_id: int, x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        job = owned(job_id)
        status = settle(job)
        elapsed = time.monotonic() - job.created
        progress = 1.0 if status == "done" else (
            min(0.99, elapsed / job.duration) if job.duration else 0.0)
        made = [{"asset_id": a, "kind": "image", "generator": f"stand-in:{job.kind}",
                 "meta": {"prompt": job.params.get("prompt")},
                 "sha256": hashlib.sha256(outputs[a]).hexdigest(), "size": len(outputs[a])}
                for a in (job.result or []) if a in outputs] if status == "done" else []
        return {"job_id": job_id, "status": status, "progress": round(progress, 3),
                "message": status, "error": job.failure if status == "error" else "",
                "tip": "", "result": {}, "outputs": made, "preview_seq": 0, "load": None}

    @app.get("/api/host/jobs/{job_id}/preview")
    def preview(job_id: int, x_api_token: str | None = Header(None)) -> Response:
        auth(x_api_token)
        owned(job_id)
        return Response(status_code=204)

    @app.post("/api/host/jobs/{job_id}/cancel")
    def cancel(job_id: int, x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        owned(job_id).canceled = True
        return {"job_id": job_id, "changed": True}

    @app.post("/api/host/jobs/{job_id}/skip")
    def skip(job_id: int, x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        owned(job_id)
        return {"job_id": job_id, "changed": False}

    def drop(job_id: int) -> None:
        job = jobs.pop(job_id, None)
        if job is not None:
            job.canceled = job.canceled or job.result is None
            for asset in job.result or []:
                outputs.pop(asset, None)

    @app.post("/api/host/jobs/{job_id}/ack")
    def ack(job_id: int, x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        owned(job_id)
        drop(job_id)
        return {"job_id": job_id, "acked": True}

    @app.post("/api/host/requests/{client_id}/ack")
    def ack_request(client_id: str, x_api_token: str | None = Header(None)) -> dict[str, Any]:
        auth(x_api_token)
        job_id = by_request.get(client_id)
        if job_id is not None:
            drop(job_id)
        return {"request_id": client_id, "found": job_id is not None}

    @app.get("/api/host/assets/{asset_id}/file")
    def asset_file(asset_id: int, x_api_token: str | None = Header(None)) -> Response:
        auth(x_api_token)
        if asset_id not in outputs:
            raise HTTPException(status_code=404, detail="no such host asset")
        return Response(content=outputs[asset_id], media_type="image/png")

    return app


def _local_build() -> str:
    sys.path.insert(0, str(ROOT))
    try:
        from backend.app.version import build_id
        return build_id()
    except (ImportError, OSError):
        return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--secret", default=os.environ.get("FAKE_WORKER_SECRET", ""),
                        help="shared secret; defaults to $FAKE_WORKER_SECRET")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds each job takes")
    parser.add_argument("--slow-prompt", action="append", default=[],
                        help="jobs whose prompt contains this take --slow-delay")
    parser.add_argument("--slow-delay", type=float, default=600.0)
    parser.add_argument("--fail-prompt", action="append", default=[],
                        help="jobs whose prompt contains this fail")
    parser.add_argument("--build", default=None,
                        help="build id to report; defaults to this checkout's build")
    args = parser.parse_args(argv)
    if not args.secret:
        parser.error("a shared secret is required (--secret or $FAKE_WORKER_SECRET)")
    import uvicorn

    behaviour = Behaviour(secret=args.secret, delay=args.delay, slow_prompts=args.slow_prompt,
                          slow_delay=args.slow_delay, fail_prompts=args.fail_prompt,
                          build=_local_build() if args.build is None else args.build)
    uvicorn.run(build_app(behaviour), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
