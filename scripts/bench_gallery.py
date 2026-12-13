#!/usr/bin/env python3
"""Time the gallery listing against a synthetic library.

    python scripts/bench_gallery.py --output-dir .runtime/tmp/bench-gallery --assets 20000

Builds (or reuses) a scratch library of synthetic assets in `--output-dir`
and reports OFFSET against cursor paging, the cost of the total count, and the
substring search, so a decision such as adding a full-text index rests on
numbers from the current code. It never opens the configured library: the
output directory is required and must not already hold a database it did not
build.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import random
import statistics
import sys
import time
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MARKER = "bench_gallery.marker"
WORDS = ("portrait", "lighthouse", "forest", "river", "studio", "neon", "desert", "harbor",
         "market", "garden", "mountain", "alley", "library", "cathedral", "meadow", "glacier",
         "canyon", "bazaar", "orchard", "reef")
STYLES = ("oil painting", "film grain", "soft light", "35mm", "volumetric fog", "high detail",
          "watercolor", "isometric", "cinematic", "pastel palette")


def _prompt(rng: random.Random, n: int) -> str:
    subject = " ".join(rng.sample(WORDS, 4))
    extra = []
    if n % 20 == 0:
        extra.append("castle")
    if n % 1000 == 0:
        extra.append("zebra")
    return f"{subject} {' '.join(extra)}, {', '.join(rng.sample(STYLES, 4))}"


def build(count: int) -> None:
    from PIL import Image
    from sqlalchemy import text

    from backend.app import db
    from backend.app.config import settings

    db.init_db()
    thumbs = []
    for n in range(16):
        name = f"bench_thumb_{n}.png"
        Image.new("RGB", (16, 16), (n * 15, 80, 255 - n * 15)).save(settings.thumbs_dir / name)
        thumbs.append(name)
    rng = random.Random(7)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    content, assets = [], []
    for n in range(count):
        created = start + timedelta(seconds=n * 37 + rng.random())
        used = rng.random() < 0.08
        content.append({"hash": f"{n:064x}", "size": 1000, "mime": "image/png",
                        "created": created.strftime("%Y-%m-%d %H:%M:%S.%f")})
        meta = {"prompt": _prompt(rng, n), "negative": "blurry, lowres", "seed": rng.randrange(2**32),
                "steps": 8, "guidance": 1.0, "width": 1024, "height": 1024, "model": "z-image-turbo"}
        assets.append({
            "kind": "image", "path": str(settings.images_dir / f"bench_{n}.png"),
            "filename": f"bench_{n}.png", "thumb": thumbs[n % 16], "width": 1024, "height": 1024,
            "generator": "image_local", "meta": json.dumps(meta),
            "created": created.strftime("%Y-%m-%d %H:%M:%S.%f"),
            "favorite": rng.random() < 0.05,
            "rating": rng.choice((0,) * 17 + (3, 4, 5)),
            "tags": json.dumps(rng.sample(WORDS, 2)),
            "caption": f"a {rng.choice(WORDS)} scene with {rng.choice(WORDS)}",
            "used": rng.randrange(1, 6) if used else 0,
            "last_used": (created + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S.%f") if used else None,
            "content": n + 1,
        })
    with db.session() as s:
        s.execute(text("INSERT INTO assetcontent (id, hash, size_bytes, mime_type, created_at) "
                       "VALUES (NULL, :hash, :size, :mime, :created)"), content)
        s.execute(text(
            "INSERT INTO asset (kind, path, filename, thumb, width, height, generator, meta_json, "
            "created_at, favorite, rating, grade_json, tags_json, caption, is_missing, needs_verify, "
            "enrich_level, used_count, last_used_at, content_id) VALUES (:kind, :path, :filename, "
            ":thumb, :width, :height, :generator, :meta, :created, :favorite, :rating, '{}', :tags, "
            ":caption, 0, 0, 3, :used, :last_used, :content)"), assets)
        s.commit()


def timed(fn: Callable[[], object], runs: int) -> float:
    fn()
    samples = []
    for _ in range(runs):
        began = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - began) * 1000)
    return statistics.median(samples)


def _run_route(route: Callable[[], Coroutine[Any, Any, object]]) -> object:
    return asyncio.run(route())


def measure(runs: int) -> list[tuple[str, float]]:
    from backend.app import db
    from backend.app.routers.assets import list_assets

    out: list[tuple[str, float]] = []
    total = db.page_assets(limit=1).total or 0

    def cursor_at(sort: str, position: int) -> str:
        cursor = None
        while position > 0:
            step = min(position, 500)
            cursor = db.page_assets(sort=sort, limit=step, cursor=cursor, with_total=False).next_cursor
            position -= step
        assert cursor is not None
        return cursor

    deep = max(total - 200, 0)
    page = functools.partial(db.page_assets, limit=60, with_total=False)
    for sort in ("newest", "rating"):
        deep_cursor = cursor_at(sort, deep)
        route = functools.partial(list_assets, limit=60, sort=sort, cursor=deep_cursor)
        out += [
            (f"{sort}: first page, offset=0 with count",
             timed(functools.partial(db.page_assets, sort=sort, limit=60), runs)),
            (f"{sort}: first page, no count", timed(functools.partial(page, sort=sort), runs)),
            (f"{sort}: page at {deep}, offset (no count)",
             timed(functools.partial(page, sort=sort, offset=deep), runs)),
            (f"{sort}: page at {deep}, cursor (no count)",
             timed(functools.partial(page, sort=sort, cursor=deep_cursor), runs)),
            (f"{sort}: page at {deep}, route GET /api/assets?cursor= (with serialisation)",
             timed(functools.partial(_run_route, route), runs)),
        ]
    out.append(("count(*) unfiltered, plus a one-row probe",
                timed(functools.partial(db.page_assets, limit=0), runs)))
    for q in ("castle", "zebra", "no-such-token"):
        out += [
            (f"q={q}: first page, no count", timed(functools.partial(page, q=q), runs)),
            (f"q={q}: count, plus a one-row probe",
             timed(functools.partial(db.page_assets, q=q, limit=0), runs)),
        ]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", required=True, help="scratch OUTPUT_DIR inside the checkout")
    parser.add_argument("--assets", type=int, default=20000)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    target = Path(args.output_dir).resolve()
    marker = target / MARKER
    if (target / "gen.db").exists() and not marker.exists():
        print(f"refusing: {target} holds a library this script did not build", file=sys.stderr)
        return 2
    target.mkdir(parents=True, exist_ok=True)
    os.environ["OUTPUT_DIR"] = str(target)
    sys.path.insert(0, str(ROOT))
    from backend.app import db

    if not marker.exists():
        began = time.perf_counter()
        build(args.assets)
        marker.write_text("synthetic\n")
        print(f"built {args.assets} assets in {time.perf_counter() - began:.1f}s")
    else:
        db.init_db()
    print(f"library: {db.page_assets(limit=1).total} live assets, median of {args.runs} runs")
    for label, ms in measure(args.runs):
        print(f"{ms:9.2f} ms  {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
