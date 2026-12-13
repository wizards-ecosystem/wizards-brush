"""Choosing a checkpoint and a scale from probe measurements, never from loss.

Each probe render records the face similarity to the held-out references'
centroid (`likeness`), to the nearest training image (`train_similarity`), the
face's share of the image height and a difference hash of the image. A
checkpoint is a candidate only while its probes still follow their prompts:
the framings must still order by face size (close-up > half body > full body)
at least as often as the model without an adapter manages, or half the time,
and the renders for different prompts must still differ from each other by at
least half as much as the baseline's do, and they must not resemble one
training photo much more than the held-out set (`copy_gap`). Among candidates,
the highest mean held-out likeness wins; a tie goes to the earlier step.

Choosing the best of several noisy means favours whichever drew lucky
probes, so the choice is then confirmed on fresh seeds: the adapter and the
baseline render the same prompts again and the paired gain decides. These are
automated estimates, labelled as such wherever they are shown.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

ORDER = ("close_up", "half_body", "full_body")
# A checkpoint whose probes sit this much closer to one training photo than to
# the held-out set, beyond what the baseline shows, is reproducing photos.
COPY_GAP_MARGIN = 0.15
# The confirmation must raise held-out likeness by at least this much on
# average, with a paired t statistic of at least `MIN_T` over fresh seeds.
MIN_GAIN = 0.05
MIN_T = 2.0
T_CAP = 99.0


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
    gap, base_gap = summary.get("copy_gap"), baseline.get("copy_gap")
    if gap is not None and gap - max(0.0, float(base_gap or 0.0)) > COPY_GAP_MARGIN:
        reasons.append(f"probes resemble one training photo more than the held-out set "
                       f"(copy gap {gap:.3f}, baseline {float(base_gap or 0.0):.3f})")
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


def confirm(adapter: Sequence[Mapping[str, Any]], baseline: Sequence[Mapping[str, Any]], *,
            min_gain: float = MIN_GAIN, min_t: float = MIN_T) -> dict[str, Any]:
    """Whether fresh probes with the adapter beat the same probes without it.

    Probes pair by (framing, seed); a pair counts when both found a face. It
    passes when at least half the probes pair, the mean gain is `min_gain` or
    more and the paired t statistic is `min_t` or more.
    """
    before = {(r.get("framing"), r.get("seed")): r.get("likeness") for r in baseline}
    gains = [float(r["likeness"]) - float(b) for r in adapter
             if r.get("likeness") is not None
             and (b := before.get((r.get("framing"), r.get("seed")))) is not None]
    out: dict[str, Any] = {"probes": len(adapter), "pairs": len(gains), "gain": None,
                           "t": None, "min_gain": min_gain, "min_t": min_t, "passes": False}
    if len(gains) < 2:
        return out
    mean = math.fsum(gains) / len(gains)
    spread = math.sqrt(math.fsum((g - mean) ** 2 for g in gains) / (len(gains) - 1))
    t = (mean / (spread / math.sqrt(len(gains))) if spread > 0
         else math.copysign(T_CAP, mean) if mean else 0.0)
    out.update(gain=round(mean, 4), t=round(max(-T_CAP, min(T_CAP, t)), 2),
               passes=len(gains) * 2 >= len(adapter) and mean >= min_gain and t >= min_t)
    return out
