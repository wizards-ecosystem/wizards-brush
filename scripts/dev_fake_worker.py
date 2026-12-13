"""A stand-in Remote GPU worker for development and evaluation. Not for production.

It speaks the protocol `backend/app/remote_gpu_client.py` uses against the real
worker (`worker/api.py`): a submit that returns a token, `GET /result/{token}`,
`POST /ack/{token}`, `POST /cancel/{token}`, `POST /cancel/client/{id}` and
`GET /health`, all behind the `X-Gen-Secret` header. Every image, edit and
inpaint request is answered with a deterministic placeholder PNG drawn with
Pillow at the requested size: the prompt, the seed and a colour derived from
both, so different requests give visibly different pictures. A prompt that
mentions night or darkness gets a black backdrop, which the app's exposure
check flags. Video requests fail with a worker-style error.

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
import base64
import hashlib
import hmac
import io
import os
import random
import shutil
import sys
import textwrap
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DARK_WORDS = ("night", "midnight", "dark")
MAX_SIDE = 4096
EDIT_AREA = 1024 * 1024
FEATURES = ["cancel", "cancel_client", "edit", "ack", "edit_inpaint"]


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
    path: str
    body: dict[str, Any]
    created: float
    duration: float
    failure: str = ""
    canceled: bool = False
    result: dict[str, Any] | None = None
    delivered: bool = False


def _matches(prompts: list[str], needles: list[str]) -> bool:
    lowered = [p.lower() for p in prompts]
    return any(n.lower() in p for n in needles if n for p in lowered)


def _prompts(body: dict[str, Any]) -> list[str]:
    listed = body.get("prompts")
    if isinstance(listed, list) and listed:
        return [str(p) for p in listed]
    return [str(body.get("prompt") or "")]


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


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _decode(raw: Any) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(str(raw)))) as opened:
        opened.load()
        return opened.convert("RGB")


def edit_size(width: int, height: int, area: int = EDIT_AREA) -> tuple[int, int]:
    """The first input's aspect at about `area` pixels, in multiples of 16, as an
    edit model sizes its output."""
    scale = (area / (width * height)) ** 0.5
    return max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16)


def render(path: str, body: dict[str, Any]) -> dict[str, Any]:
    """The finished result for a submitted body, in the real worker's shape."""
    if path == "/image":
        prompts = _prompts(body)
        seeds = body.get("seeds") or [body.get("seed", 0)]
        n = max(len(prompts), len(seeds))
        width, height = int(body.get("width") or 1024), int(body.get("height") or 1024)
        images = [_png_b64(placeholder(prompts[min(i, len(prompts) - 1)],
                                       int(seeds[min(i, len(seeds) - 1)]), width, height))
                  for i in range(n)]
        return {"images_b64": images, "image_b64": images[0]}
    if path == "/edit":
        sources = [_decode(raw) for raw in body.get("images_b64") or []][:3]
        if not sources:
            raise ValueError("images_b64 required")
        width, height = edit_size(*sources[0].size)
        img = placeholder(str(body.get("prompt") or ""), int(body.get("seed") or 0),
                          width, height, inputs=sources, label="stand-in edit")
        return {"image_b64": _png_b64(img)}
    if path == "/inpaint":
        source = _decode(body.get("image_b64"))
        img = placeholder(str(body.get("prompt") or ""), int(body.get("seed") or 0),
                          *source.size, label="stand-in inpaint")
        return {"image_b64": _png_b64(img)}
    raise ValueError(f"the stand-in worker does not render {path.strip('/')}")


def build_app(behaviour: Behaviour) -> FastAPI:
    app = FastAPI(title="Stand-in Remote GPU worker", openapi_url=None, docs_url=None,
                  redoc_url=None)
    jobs: dict[str, FakeJob] = {}
    by_client: dict[str, str] = {}

    def auth(secret: str | None) -> None:
        if not hmac.compare_digest(secret or "", behaviour.secret):
            raise HTTPException(status_code=401, detail="bad or missing X-Gen-Secret")

    def settle(job: FakeJob) -> str:
        if job.canceled:
            return "error"
        if job.failure:
            return "error" if time.monotonic() - job.created >= min(job.duration, 0.5) else "running"
        if time.monotonic() - job.created < job.duration:
            return "running"
        if job.result is None:
            try:
                job.result = render(job.path, job.body)
            except Exception as error:  # noqa: BLE001 - reported the way the worker does
                job.failure = str(error)
                return "error"
        return "done"

    def submit(path: str, body: dict[str, Any]) -> dict[str, str]:
        client_id = str(body.get("client_job_id") or "")
        if client_id and by_client.get(client_id) in jobs:
            return {"token": by_client[client_id]}
        prompts = _prompts(body)
        duration = behaviour.slow_delay if _matches(prompts, behaviour.slow_prompts) \
            else behaviour.delay
        failure = ""
        if path in ("/t2v", "/i2v"):
            failure = "the stand-in worker does not render video"
        elif _matches(prompts, behaviour.fail_prompts):
            failure = ("CUDA out of memory. Tried to allocate 2.00 GiB "
                       "(stand-in failure for --fail-prompt)")
        token = uuid.uuid4().hex
        jobs[token] = FakeJob(path, body, time.monotonic(), max(0.0, duration), failure)
        if client_id:
            by_client[client_id] = token
        return {"token": token}

    def submitter(path: str):
        def endpoint(request_body: dict[str, Any],
                     x_gen_secret: str | None = Header(None)) -> dict[str, str]:
            auth(x_gen_secret)
            return submit(path, request_body)
        return endpoint

    for route in ("/image", "/edit", "/inpaint", "/t2v", "/i2v"):
        app.post(route)(submitter(route))

    @app.get("/result/{token}")
    def result(token: str, x_gen_secret: str | None = Header(None)) -> dict[str, Any]:
        auth(x_gen_secret)
        job = jobs.get(token)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown token")
        status = settle(job)
        elapsed = time.monotonic() - job.created
        if status == "done":
            progress = 1.0
        else:
            progress = min(0.99, elapsed / job.duration) if job.duration else 0.0
        out: dict[str, Any] = {"status": status, "progress": round(progress, 3),
                               "error": "canceled" if job.canceled else job.failure}
        if status == "done":
            out["result"] = job.result
            job.delivered = True
        return out

    @app.post("/ack/{token}")
    def ack(token: str, x_gen_secret: str | None = Header(None)) -> dict[str, bool]:
        auth(x_gen_secret)
        job = jobs.pop(token, None)
        return {"ok": job is not None}

    @app.post("/cancel/{token}")
    def cancel(token: str, x_gen_secret: str | None = Header(None)) -> dict[str, bool]:
        auth(x_gen_secret)
        job = jobs.get(token)
        if job is not None:
            job.canceled = True
        return {"ok": job is not None}

    @app.post("/cancel/client/{client_id}")
    def cancel_client(client_id: str, x_gen_secret: str | None = Header(None)) -> dict[str, bool]:
        auth(x_gen_secret)
        job = jobs.get(by_client.get(client_id, ""))
        if job is not None:
            job.canceled = True
        return {"ok": job is not None}

    @app.get("/health")
    def health(request: Request, x_gen_secret: str | None = Header(None)) -> dict[str, Any]:
        auth(x_gen_secret)
        pending = sum(1 for job in jobs.values() if settle(job) == "running")
        return {
            "ok": True, "worker_alive": True, "queue_depth": pending,
            "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1),
            "gpu": "stand-in (no GPU)", "vram_total_gb": 0.0, "vram_used_gb": 0.0,
            "vram_allocated_gb": 0.0, "features": list(FEATURES),
            "image_model": "stand-in", "edit_model": "stand-in", "models_loaded": [],
            "models": [], "image_loaded": False, "video_mode": None,
            "protocol": {"jobs": 1}, "build": behaviour.build, "stand_in": True,
        }

    return app


def _local_build() -> str:
    sys.path.insert(0, str(ROOT))
    try:
        from worker import build_id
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
                        help="build id to report; defaults to this checkout's worker build")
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
