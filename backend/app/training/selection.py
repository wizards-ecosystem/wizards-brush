"""Choosing a checkpoint and a scale from probe measurements, never from loss.

Each probe render records the face similarity to the held-out references'
centroid (`likeness`), to the nearest training image (`train_similarity`), the
face's share of the image height and a difference hash of the image. A
checkpoint is a candidate only while its probes still follow their prompts:
the framings must still order by face size (close-up > half body > full body)
at least as often as the model without an adapter manages, or half the time,
and the renders for different prompts must still differ from each other by at
least half as much as the baseline's do. Among candidates, the highest mean
held-out likeness wins; a tie goes to the earlier step. These are automated
estimates, labelled as such wherever they are shown.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

ORDER = ("close_up", "half_body", "full_body")


def _mean(values: Sequence[float]) -> float | None:
    return round(math.fsum(values) / len(values), 4) if values else None


def summarize(results: Sequence[Mapping[str, Any]], bound: float) -> dict[str, Any]:
    scored = [r for r in results if r.get("likeness") is not None]
    likeness = [float(r["likeness"]) for r in scored]
    train = [float(r["train_similarity"]) for r in scored
             if r.get("train_similarity") is not None]
    by_seed: dict[Any, dict[str, Mapping[str, Any]]] = {}
    for r in results:
        by_seed.setdefault(r.get("seed"), {})[str(r.get("framing"))] = r
    ordered = distinct = 0.0
    seeds = 0
    distances: list[float] = []
    for group in by_seed.values():
        if not all(f in group for f in ORDER):
            continue
        seeds += 1
        shares = [float(v) for f in ORDER if (v := group[f].get("face_share")) is not None]
        if len(shares) == len(ORDER):
            ordered += shares[0] > shares[1] > shares[2]
        bits = [int(h) for f in ORDER if (h := group[f].get("dhash")) is not None]
        if len(bits) == len(ORDER):
            distances += [float((a ^ b).bit_count())
                          for i, a in enumerate(bits) for b in bits[i + 1:]]
    if distances:
        distinct = math.fsum(distances) / len(distances)
    mean_likeness, mean_train = _mean(likeness), _mean(train)
    return {
        "probes": len(results), "scored": len(scored),
        "likeness": mean_likeness,
        "passing": sum(1 for v in likeness if v + 1e-9 >= bound),
        "train_similarity": mean_train,
        "copy_gap": (round(mean_train - mean_likeness, 4)
                     if mean_train is not None and mean_likeness is not None else None),
        "framing_order": round(ordered / seeds, 4) if seeds else None,
        "distinct": round(distinct, 2) if distances else None,
    }


def guard(summary: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[str]:
    """Why a checkpoint's probes look collapsed, or [] when they do not."""
    reasons = []
    if summary.get("scored", 0) * 2 < summary.get("probes", 0):
        reasons.append(f"a face was found in only {summary.get('scored', 0)} of "
                       f"{summary.get('probes', 0)} probes")
    order = summary.get("framing_order")
    base_order = baseline.get("framing_order")
    need = min(float(base_order), 0.5) if base_order is not None else 0.5
    if order is not None and order + 1e-9 < need:
        reasons.append(f"framing followed the prompt in {order:.0%} of seeds (needs {need:.0%})")
    distinct, base_distinct = summary.get("distinct"), baseline.get("distinct")
    if distinct is not None and base_distinct and distinct < 0.5 * float(base_distinct):
        reasons.append(f"probes for different prompts are too alike ({distinct:.1f} bits apart, "
                       f"baseline {float(base_distinct):.1f})")
    return reasons


def choose(candidates: Mapping[int, Mapping[str, Any]],
           baseline: Mapping[str, Any]) -> tuple[int | None, dict[int, list[str]]]:
    """The checkpoint step with the best held-out likeness among those not
    collapsed, and every step's guard reasons."""
    reasons = {step: guard(summary, baseline) for step, summary in candidates.items()}
    eligible = [(float(s["likeness"]), -step, step) for step, s in candidates.items()
                if not reasons[step] and s.get("likeness") is not None]
    if not eligible:
        return None, reasons
    return max(eligible)[2], reasons


def choose_scale(scales: Mapping[float, Mapping[str, Any]],
                 baseline: Mapping[str, Any]) -> float | None:
    """The adapter scale with the best held-out likeness among those not collapsed;
    a tie goes to the scale closer to 1."""
    eligible = [(float(s["likeness"]), -abs(scale - 1.0), scale) for scale, s in scales.items()
                if not guard(s, baseline) and s.get("likeness") is not None]
    return max(eligible)[2] if eligible else None
