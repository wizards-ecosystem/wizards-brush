"""Probe renders for checkpoint choice, scored against references never trained on.

Every probe is rendered by the app's own local generation path with the
checkpoint applied as an ordinary LoRA, at fixed prompts, seeds and size, and
the same probes are rendered without an adapter as the baseline. A render is
measured by its strongest face against the held-out references' centroid
(`likeness`), its nearest training image (`train_similarity`), the face's
share of the image height and a difference hash of the image; `selection`
turns those into a choice. Results are written to the run as they are made,
so a resumed evaluation renders only what is missing.
"""
from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from typing import Any

from PIL import Image

from .. import identity_eval, profiles
from ..generators.identity import SAME_PERSON_MIN
from . import dataset, families, runs, selection, storage

Progress = Callable[..., None]
Render = Callable[[str, int, str | None, float], Image.Image]


def render_with(target: str) -> Render:
    """Renders through `local_image.generate`, as any local klein job would."""
    def render(prompt: str, seed: int, adapter: str | None, scale: float) -> Image.Image:
        from ..generators import local_image

        width, height = families.PROBE_SIZE
        loras = [{"path": adapter, "weight": scale}] if adapter else []
        warnings: list[str] = []
        image = local_image.generate(mode="txt2img", prompt=prompt, seed=seed,
                                     steps=families.PROBE_STEPS, guidance=1.0, model=target,
                                     width=width, height=height, loras=loras,
                                     warnings=warnings)
        if adapter and any("not applied" in w for w in warnings):
            raise RuntimeError("; ".join(warnings))
        return image
    return render


def measure(image: Image.Image, holdout: Sequence[Any], train: Sequence[Any]) -> dict[str, Any]:
    found = profiles.scan_image(image)
    out: dict[str, Any] = {"face": found.status, "dhash": dataset.dhash(image),
                           "likeness": None, "train_similarity": None, "face_share": None}
    if found.box is not None:
        out["face_share"] = round(found.box[3] / image.height, 4)
    if found.embedding is None or found.status not in ("ok", "multiple_faces"):
        return out
    labels = [str(i) for i in range(len(holdout))]
    out["likeness"] = identity_eval.candidate_scores(holdout, labels, [found.embedding])[0][
        "centroid_similarity"]
    if train:
        out["train_similarity"] = identity_eval.candidate_scores(
            train, [str(i) for i in range(len(train))], [found.embedding])[0][
            "nearest_similarity"]
    return out


def _key(step: int | None, scale: float, confirm: bool = False) -> str:
    key = "baseline" if step is None else f"{step}@{scale:g}"
    return f"confirm-{key}" if confirm else key


def _jpeg(image: Image.Image) -> bytes:
    preview = image.copy()
    preview.thumbnail((384, 384))
    buffer = io.BytesIO()
    preview.convert("RGB").save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


def evaluate(run_id: int, render: Render, holdout: Sequence[Any], train: Sequence[Any],
             progress: Progress, *, bound: float = SAME_PERSON_MIN) -> dict[str, Any]:
    """Baseline, every checkpoint at scale 1, the best checkpoint at the other
    scales, then the chosen (step, scale) and the baseline again on fresh
    seeds to confirm. Returns the evaluation as stored on the run."""
    row = runs.require(run_id)
    trigger = row.manifest.get("trigger", "")
    noun = row.manifest.get("class_word") or "person"
    prompts = families.probe_prompts(trigger, noun)
    steps = [int(c["step"]) for c in row.checkpoints]
    evaluation = dict(row.evaluation)
    results: dict[str, list[dict[str, Any]]] = dict(evaluation.get("results", {}))
    planned = 1 + len(steps) + len(families.PROBE_SCALES) - 1
    total = len(prompts) * (planned * len(families.PROBE_SEEDS)
                            + 2 * len(families.CONFIRM_SEEDS))
    probe_dir = storage.probe_dir(row.token)
    probe_dir.mkdir(parents=True, exist_ok=True)

    def done_count() -> int:
        return sum(len(v) for v in results.values())

    def run_set(step: int | None, scale: float, confirm: bool = False) -> dict[str, Any]:
        key = _key(step, scale, confirm)
        seeds = families.CONFIRM_SEEDS if confirm else families.PROBE_SEEDS
        if len(results.get(key, [])) < len(prompts) * len(seeds):
            items: list[dict[str, Any]] = []
            adapter = (storage.checkpoint_library_path(row.token, step)
                       if step is not None else None)
            for framing, prompt in prompts:
                for seed in seeds:
                    image = render(prompt, seed, adapter, scale)
                    image.save(probe_dir / f"{key.replace('@', '_')}-{framing}-{seed}.jpg",
                               quality=88)
                    items.append({"framing": framing, "seed": seed,
                                  **measure(image, holdout, train)})
                    progress((done_count() + len(items)) / total,
                             f"probe {done_count() + len(items)}/{total} ({key})",
                             preview=_jpeg(image))
            results[key] = items
            evaluation["results"] = results
            runs.update(run_id, evaluation_json=evaluation)
        return selection.summarize(results[key], bound)

    baseline = run_set(None, 0.0)
    summaries = {step: run_set(step, 1.0) for step in steps}
    chosen, reasons = selection.choose(summaries, baseline)
    scales: dict[float, dict[str, Any]] = {}
    if chosen is not None:
        scales = {scale: (summaries[chosen] if scale == 1.0 else run_set(chosen, scale))
                  for scale in families.PROBE_SCALES}
    scale = selection.choose_scale(scales, baseline) if scales else None
    confirmation: dict[str, Any] = {}
    if chosen is not None and scale is not None:
        run_set(None, 0.0, confirm=True)
        run_set(chosen, scale, confirm=True)
        confirmation = {
            "seeds": list(families.CONFIRM_SEEDS),
            "baseline": selection.summarize(results[_key(None, 0.0, True)], bound),
            "adapter": selection.summarize(results[_key(chosen, scale, True)], bound),
            **selection.confirm(results[_key(chosen, scale, True)],
                                results[_key(None, 0.0, True)]),
        }
    evaluation.update({
        "prompts": [{"framing": f, "prompt": p} for f, p in prompts],
        "seeds": list(families.PROBE_SEEDS), "size": list(families.PROBE_SIZE),
        "bound": bound, "baseline": baseline,
        "checkpoints": [{"step": step, "scale": 1.0, **summaries[step],
                         "rejected": reasons.get(step, [])} for step in steps],
        "scales": [{"scale": s, **summary} for s, summary in sorted(scales.items())],
        "chosen_step": chosen, "chosen_scale": scale, "confirmation": confirmation,
    })
    runs.update(run_id, evaluation_json=evaluation, chosen_step=chosen, adapter_scale=scale)
    return evaluation
