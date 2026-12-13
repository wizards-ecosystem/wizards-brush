#!/usr/bin/env python3
"""Make a character profile from one portrait, with synthetic images only.

    python scripts/character_pack.py --library .runtime/tmp/pack/output \\
        --source portrait.png --name "Synthetic character" --report pack.json

Each shot in `training.bootstrap.SHOTS` is rendered by FLUX.2 klein reference
editing from the source, and the renders that pass are varied by
`bootstrap.EDITS`. Renders whose face matches the source at the face identity
bound become entries of a new character reference set, after the
source itself; the report lists every render with its score. The images and
the set are written into the scratch library named by --library, never into
the app's own output folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image

KLEIN = "black-forest-labs/FLUX.2-klein-4B"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", required=True, type=Path,
                        help="a scratch library folder inside the checkout")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--name", default="Synthetic character")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default=KLEIN)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--quality", default="Standard")
    args = parser.parse_args()
    library = args.library.resolve()
    live = {(ROOT / "output").resolve()}
    if os.environ.get("OUTPUT_DIR"):
        live.add((ROOT / os.environ["OUTPUT_DIR"]).resolve())
    if library in live:
        print("Refusing to write into the app's own library; name a scratch folder.",
              file=sys.stderr)
        return 2
    os.environ["OUTPUT_DIR"] = str(library)

    from backend.app import db, references
    from backend.app.generators import identity, local_image
    from backend.app.generators.vram import peak_vram, reset_peak_vram
    from backend.app.models import AssetKind
    from backend.app.training import bootstrap, memory
    from backend.app.utils.io import save_image

    db.init_db()
    source = identity.as_rgb(Image.open(args.source))
    timings: list[float] = []
    vram: dict[str, float] = {}

    def render(refs: list[Image.Image], shot: bootstrap.Shot, seed: int) -> Image.Image:
        started = time.monotonic()
        reset_peak_vram()
        out = local_image.generate(mode="reference_edit", prompt=bootstrap.edit_prompt(shot),
                                   seed=seed, steps=args.steps, guidance=1.0, model=args.model,
                                   references=refs, quality=args.quality)
        timings.append(time.monotonic() - started)
        for key, value in peak_vram().items():
            vram[key] = max(vram.get(key, 0.0), value)
        return out

    def progress(done: int, item: bootstrap.Render) -> None:
        score = "none" if item.similarity is None else f"{item.similarity:.3f}"
        print(f"[{done}] {item.shot.label} seed {item.seed}: {score} "
              f"{'kept' if item.kept else item.reason} ({timings[-1]:.1f}s)", flush=True)

    pack = bootstrap.reference_pack(source, render, identity.compare, seed=args.seed,
                                    limit=references.MAX_ENTRIES - 1, progress=progress)
    entries = []
    saved_source = save_image(source, "pack-source")
    first = db.add_asset(AssetKind.image.value, saved_source.path, thumb=saved_source.thumb,
                         width=source.width, height=source.height, generator="pack_source",
                         content_hash=saved_source.content_hash,
                         size_bytes=saved_source.size_bytes, mime_type="image/png")
    entries.append({"asset_id": first.id, "note": "source"})
    kept = sorted(pack.kept, key=lambda r: -(r.similarity or 0.0))
    for item in kept[:references.MAX_ENTRIES - 1]:
        assert item.image is not None
        saved = save_image(item.image, f"pack-{item.shot.label}")
        asset = db.add_asset(AssetKind.image.value, saved.path, thumb=saved.thumb,
                             width=item.image.width, height=item.image.height,
                             generator="pack_reference_edit",
                             meta={"shot": item.shot.label, "seed": item.seed,
                                   "source_similarity": item.similarity},
                             content_hash=saved.content_hash, size_bytes=saved.size_bytes,
                             mime_type="image/png")
        entries.append({"asset_id": asset.id, "note": item.shot.label})
    created = references.create(args.name, {"roles": [{"role": "identity", "entries": entries}]},
                                kind="character")
    report = {"set_id": created["id"], "revision": created["revision"],
              "entries": len(entries), **pack.summary(),
              "seconds_per_render": [round(t, 2) for t in timings],
              "peak_vram": vram, "peak_rss_gb": memory.peak_rss_gb()}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "renders"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
