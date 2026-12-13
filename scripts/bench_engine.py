"""Benchmark the local engine through `local_image.generate`, the app's own entry point.

    bench_engine.py zimage --out .runtime/bench/a [--count 3] [--size 1024] [--seed 1234]
    bench_engine.py switch --out .runtime/bench/b
    bench_engine.py compare first.png second.png

`zimage` loads Z-Image-Turbo and renders `count` images at 9 steps; the first
call's load is timed from the loader's own stages. `switch` renders Z-Image,
edits that image with FLUX.2 klein (reference edit, 4 steps, 768x768), then
renders Z-Image again, timing each switch. `compare` prints the largest
per-channel pixel difference of two images. Prints one JSON document. Images
are written to `--out`, which must be outside the checkout or under `.runtime/`.
Uses whatever `.env` and environment configure (LOCAL_OFFLOAD, LOCAL_QUANT,
LOCAL_IMAGE_MODEL, LOCAL_IMAGE_MODEL_KLEIN).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROMPTS = (
    "A candid photograph of a woman in her thirties reading at a sunlit kitchen table, "
    "natural window light, 50mm lens, shallow depth of field, visible skin texture",
    "Full-body photograph of a man in a charcoal suit walking across a rainy city street "
    "at dusk, reflections on wet asphalt, both hands visible, cinematic",
)
EDIT_PROMPT = "the same person wearing a red wool coat, standing in a snowy park"


class HostMemory:
    """Peak anonymous and total resident memory of this process, sampled every 0.2 s."""

    def __init__(self) -> None:
        self.peak = {"rss_anon_gb": 0.0, "rss_gb": 0.0}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        status = Path("/proc/self/status")
        while True:
            values = {}
            for line in status.read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("RssAnon", "VmRSS"):
                    values[key] = int(value.split()[0]) / 2 ** 20
            self.peak["rss_anon_gb"] = max(self.peak["rss_anon_gb"],
                                           round(values.get("RssAnon", 0.0), 2))
            self.peak["rss_gb"] = max(self.peak["rss_gb"], round(values.get("VmRSS", 0.0), 2))
            time.sleep(0.2)


def _output_dir(raw: str) -> Path:
    out = Path(raw).expanduser().resolve()
    runtime = (ROOT / ".runtime").resolve()
    inside = out == ROOT or ROOT in out.parents
    if inside and runtime not in (out, *out.parents):
        raise SystemExit(f"refusing to write inside the checkout outside .runtime/: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _call(memory: HostMemory, **kwargs):
    from backend.app.generators import local_image
    from backend.app.generators.base import LoadReporter

    stages: list[tuple[float, str, str]] = []
    start = time.perf_counter()
    reporter = LoadReporter(lambda stage, detail, extra: stages.append(
        (round(time.perf_counter() - start, 2), stage, detail)) if not extra.get("beat") else None)
    first_step: list[float] = []

    def progress(fraction, message, preview=None):
        if message.startswith("step") and not first_step:
            first_step.append(time.perf_counter() - start)

    warnings: list[str] = []
    metrics: dict[str, float] = {}
    image = local_image.generate(report=reporter, progress_cb=progress, warnings=warnings,
                                 metrics=metrics, **kwargs)
    wall = time.perf_counter() - start
    ready = next((t for t, stage, _ in stages if stage == "ready"), None)
    return image, {
        "wall_s": round(wall, 2),
        "ready_s": ready,
        "to_first_step_s": round(first_step[0], 2) if first_step else None,
        "stages": stages,
        "warnings": warnings,
        "metrics": metrics,
        "host_peak_so_far": dict(memory.peak),
    }


def _engine_state() -> dict:
    from backend.app.generators import local_image

    store = getattr(local_image, "_STORE", None)
    if store is None:
        return {"resident": list(getattr(local_image, "_STATE", {}))}
    return {
        "resident": list(local_image.resident_models()),
        "placement": {m: a.placement.value for m, a in store.assemblies.items()},
        "components_gb": {str(k): round(e.bytes / 1024 ** 3, 3) for k, e in store.entries.items()},
    }


def _artifacts() -> list[str]:
    from backend.app.config import settings

    path = getattr(settings, "quantized_path", None)
    if path is None or not path.is_dir():
        return []
    return sorted(p.name for p in path.iterdir() if p.is_dir())


def _zimage_kwargs(seed: int, size: int, prompt: str) -> dict:
    from backend.app.config import settings

    return {"mode": "txt2img", "prompt": prompt, "steps": 9, "guidance": 0.0, "seed": seed,
            "width": size, "height": size, "model": settings.local_image_model}


def bench_zimage(args, memory: HostMemory) -> dict:
    out = _output_dir(args.out)
    result: dict = {"scenario": "zimage", "artifacts_before": _artifacts(), "runs": []}
    for index in range(args.count):
        image, run = _call(memory, **_zimage_kwargs(args.seed + index, args.size,
                                                    PROMPTS[index % len(PROMPTS)]))
        path = out / f"zimage-{index}.png"
        image.save(path)
        run["image"] = str(path)
        result["runs"].append(run)
        print(json.dumps({"run": index, **run}), file=sys.stderr, flush=True)
    result["artifacts_after"] = _artifacts()
    result["engine"] = _engine_state()
    return result


def bench_switch(args, memory: HostMemory) -> dict:
    from backend.app.config import settings

    out = _output_dir(args.out)
    klein = settings.local_image_model_klein
    if not klein:
        raise SystemExit("LOCAL_IMAGE_MODEL_KLEIN is not set")
    result: dict = {"scenario": "switch", "artifacts_before": _artifacts(), "steps": []}

    def zimage(seed: int, prompt: str) -> dict:
        return _zimage_kwargs(seed, args.size, prompt)

    def edit(seed: int, reference) -> dict:
        return {"mode": "reference_edit", "prompt": EDIT_PROMPT, "steps": 4, "guidance": 1.0,
                "seed": seed, "width": 768, "height": 768, "model": klein,
                "references": [reference]}

    plan = (("zimage", "1-zimage.png", lambda last: zimage(args.seed, PROMPTS[0])),
            ("klein reference edit", "2-klein-edit.png", lambda last: edit(args.seed, last)),
            ("zimage again", "3-zimage.png", lambda last: zimage(args.seed + 1, PROMPTS[1])),
            ("klein again", "4-klein-edit.png", lambda last: edit(args.seed + 1, last)))
    last = None
    for name, filename, kwargs in plan:
        try:
            image, run = _call(memory, **kwargs(last))
        except Exception as e:  # noqa: BLE001 - a failed step is a measurement too
            result["steps"].append({"step": name, "error": str(e), "engine": _engine_state()})
            break
        image.save(out / filename)
        result["steps"].append({"step": name, **run, "engine": _engine_state()})
        print(json.dumps(result["steps"][-1]), file=sys.stderr, flush=True)
        if name.startswith("zimage"):
            last = image
    result["artifacts_after"] = _artifacts()
    return result


def compare(first: str, second: str) -> dict:
    from PIL import Image, ImageChops

    a, b = Image.open(first).convert("RGB"), Image.open(second).convert("RGB")
    if a.size != b.size:
        return {"same_size": False, "sizes": [a.size, b.size]}
    difference = ImageChops.difference(a, b)
    highest = max(max(level for level, count in enumerate(band.histogram()) if count)
                  for band in difference.split())
    histogram = difference.convert("L").histogram()
    return {"same_size": True, "max_abs_diff": highest,
            "identical_pixels_fraction": round(histogram[0] / (a.width * a.height), 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenario", choices=("zimage", "switch", "compare"))
    parser.add_argument("images", nargs="*")
    parser.add_argument("--out", default=str(ROOT / ".runtime" / "bench"))
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.scenario == "compare":
        if len(args.images) != 2:
            raise SystemExit("compare takes two image paths")
        print(json.dumps(compare(*args.images), indent=2))
        return
    memory = HostMemory()
    from backend.app.config import settings

    started = time.perf_counter()
    result = (bench_zimage if args.scenario == "zimage" else bench_switch)(args, memory)
    result.update({
        "total_s": round(time.perf_counter() - started, 2),
        "host_peak": memory.peak,
        "settings": {"local_offload": str(settings.local_offload),
                     "local_quant": settings.local_quant,
                     "model": settings.local_image_model},
    })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
