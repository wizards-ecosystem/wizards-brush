"""Identity statistics over face embeddings: reference sets, candidates, impostors.

The image half (`scan`) detects and embeds one face per image through
`generators.identity`; everything else works on L2-normalised embedding vectors
and knows nothing about where they came from. Numbers here describe the
supplied data only. A decision threshold exists only when impostor faces were
supplied to calibrate it against.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from PIL import Image

from .generators import identity

# The aligned crop is 112 px; a face much smaller than this is upsampled into
# it and its embedding is mostly interpolation.
MIN_FACE_PX = 48
# A reference is an outlier when its leave-one-out similarity sits this many
# robust standard deviations (1.4826 * MAD) below the set's median.
OUTLIER_MADS = 3.0

Status = Literal["ok", "no_face", "multiple_faces", "too_small", "unreadable"]


@dataclass
class FaceScan:
    label: str
    status: Status
    face_count: int = 0
    face_px: float | None = None
    confidence: float | None = None
    box: tuple[float, float, float, float] | None = None
    embedding: Any = field(default=None, repr=False)
    error: str | None = None

    @property
    def scored(self) -> bool:
        return self.status == "ok" and self.embedding is not None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"label": self.label, "status": self.status,
                               "face_count": self.face_count}
        if self.face_px is not None:
            out["face_px"] = round(self.face_px, 1)
        if self.confidence is not None:
            out["confidence"] = round(self.confidence, 4)
        if self.box is not None:
            out["box"] = [round(v, 1) for v in self.box]
        if self.error:
            out["error"] = self.error
        return out


def scan(label: str, image: Image.Image, *, min_face_px: float = MIN_FACE_PX,
         detect: Callable[[Image.Image], list[identity.Face]] = identity.detect,
         embed: Callable[[Image.Image, identity.Face], Any] = identity.embed) -> FaceScan:
    """Detect faces and embed the one face worth scoring.

    Faces smaller than `min_face_px` (shorter box side) do not count as
    candidates; two or more that do make the image ambiguous, so it is flagged
    rather than scored against whichever the detector ranked first.
    """
    faces = detect(image)
    if not faces:
        return FaceScan(label, "no_face")
    usable = [face for face in faces if face.size >= min_face_px]
    chosen = usable[0] if usable else max(faces, key=lambda face: face.size)
    result = FaceScan(label, "ok", face_count=len(faces), face_px=chosen.size,
                      confidence=chosen.score, box=chosen.box)
    if not usable:
        result.status = "too_small"
    elif len(usable) > 1:
        result.status = "multiple_faces"
    else:
        result.embedding = embed(image, chosen)
        if result.embedding is None:
            result.status = "unreadable"
            result.error = "the face could not be embedded"
    return result


Vector = tuple[float, ...]


def unit(vector: Any) -> Vector:
    """`vector` scaled to length 1, as plain floats."""
    values = tuple(float(v) for v in vector)
    norm = math.sqrt(sum(v * v for v in values))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("an embedding has no direction")
    return tuple(v / norm for v in values)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embeddings differ in length")
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def _units(embeddings: Sequence[Any]) -> list[Vector]:
    if not embeddings:
        raise ValueError("no embeddings")
    return [unit(e) for e in embeddings]


def _mean_direction(vectors: Sequence[Vector]) -> Vector:
    return unit(math.fsum(column) for column in zip(*vectors, strict=True))


def centroid(embeddings: Sequence[Any]) -> Vector:
    """The normalised mean direction of a set of embeddings."""
    return _mean_direction(_units(embeddings))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    position = (len(ordered) - 1) * q / 100.0
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values: Sequence[float]) -> dict[str, Any]:
    v = [float(x) for x in values]
    if not v:
        return {"n": 0}
    mean = math.fsum(v) / len(v)
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in v) / len(v))
    out: dict[str, Any] = {"n": len(v), "mean": round(mean, 4), "std": round(std, 4),
                           "min": round(min(v), 4)}
    for name, q in (("p5", 5), ("p25", 25), ("median", 50), ("p75", 75), ("p95", 95)):
        out[name] = round(percentile(v, q), 4)
    out["max"] = round(max(v), 4)
    return out


def leave_one_out(embeddings: Sequence[Any]) -> list[float]:
    """Each embedding's cosine to the centroid of all the others."""
    vectors = _units(embeddings)
    if len(vectors) < 2:
        return []
    return [dot(v, _mean_direction(vectors[:i] + vectors[i + 1:]))
            for i, v in enumerate(vectors)]


def pairwise(embeddings: Sequence[Any]) -> list[float]:
    vectors = _units(embeddings)
    return [dot(vectors[i], vectors[j])
            for i in range(len(vectors)) for j in range(i + 1, len(vectors))]


def outliers(scores: Sequence[float], *, mads: float = OUTLIER_MADS) -> list[int]:
    """Indices whose score is `mads` robust deviations below the median.

    Needs at least four scores: below that a median and its spread say
    nothing about which member disagrees. When more than half the scores are
    equal the MAD is zero, and the mean absolute deviation (scaled to the same
    normal-consistent units) stands in for it.
    """
    v = [float(s) for s in scores]
    if len(v) < 4:
        return []
    median = percentile(v, 50)
    deviations = [abs(s - median) for s in v]
    spread = 1.4826 * percentile(deviations, 50)
    if spread <= 0:
        spread = 1.2533 * math.fsum(deviations) / len(deviations)
    if spread <= 0:
        return []
    return [i for i, s in enumerate(v) if s < median - mads * spread]


def reference_summary(embeddings: Sequence[Any], labels: Sequence[str]) -> dict[str, Any]:
    """Internal agreement of a reference set, and which members disagree with it."""
    if len(embeddings) != len(labels):
        raise ValueError("one label per embedding")
    loo = leave_one_out(embeddings)
    return {
        "count": len(embeddings),
        "centroid": [round(v, 6) for v in centroid(embeddings)],
        "leave_one_out": [{"label": label, "similarity": round(score, 4)}
                          for label, score in zip(labels, loo, strict=True)],
        "leave_one_out_distribution": distribution(loo),
        "pairwise_distribution": distribution(pairwise(embeddings)),
        "outliers": [labels[i] for i in outliers(loo)],
        "outlier_rule": f"leave-one-out similarity below median - {OUTLIER_MADS:g} x 1.4826 x MAD",
    }


def candidate_scores(references: Sequence[Any], reference_labels: Sequence[str],
                     candidates: Sequence[Any]) -> list[dict[str, Any]]:
    """Each candidate against the reference centroid and its nearest reference.

    `near_copy` marks a candidate nearer to one reference than to the set's
    centroid and nearer to it than any two references are to each other:
    agreement with a single image rather than with the identity the set shares,
    the signature of memorisation. A candidate that simply matches the identity
    well sits closest to the centroid, which averages the references' noise.
    """
    if len(references) != len(reference_labels):
        raise ValueError("one label per reference")
    refs = _units(references)
    center = _mean_direction(refs)
    widest = max(pairwise(references), default=None)
    out = []
    for vector in candidates:
        v = unit(vector)
        sims = [dot(ref, v) for ref in refs]
        nearest = max(range(len(sims)), key=sims.__getitem__)
        to_center = dot(v, center)
        row: dict[str, Any] = {
            "centroid_similarity": round(to_center, 4),
            "nearest_reference": reference_labels[nearest],
            "nearest_similarity": round(sims[nearest], 4),
            "nearest_margin": round(sims[nearest] - to_center, 4),
        }
        if widest is not None:
            row["near_copy"] = sims[nearest] > widest and sims[nearest] > to_center
        out.append(row)
    return out


def calibrate(genuine: Sequence[float], impostor: Sequence[float],
              *, max_false_accept: float | None = None) -> dict[str, Any]:
    """An empirical accept threshold separating genuine from impostor scores.

    Accept means score >= threshold. With `max_false_accept` the threshold is
    the lowest one whose false-accept rate stays within it; otherwise the one
    minimising the larger of the two error rates (the equal-error point), then
    their sum.
    """
    _, summary = _calibrate(genuine, impostor, max_false_accept=max_false_accept)
    return summary


def _calibrate(genuine: Sequence[float], impostor: Sequence[float], *,
               max_false_accept: float | None) -> tuple[float, dict[str, Any]]:
    g = [float(s) for s in genuine]
    i = [float(s) for s in impostor]
    if not g or not i:
        raise ValueError("calibration needs genuine and impostor scores")
    best: tuple[float, float, float] | None = None
    for t in [*sorted(set(g + i)), math.inf]:
        far = sum(s >= t for s in i) / len(i)
        frr = sum(s < t for s in g) / len(g)
        if max_false_accept is not None:
            if far <= max_false_accept:
                best = (t, far, frr)
                break
        elif best is None or (max(far, frr), far + frr) < (max(best[1], best[2]),
                                                          best[1] + best[2]):
            best = (t, far, frr)
    if best is None:
        raise ValueError("no threshold meets the false-accept bound")
    threshold, far, frr = best
    return threshold, {
        "threshold": round(threshold, 4) if math.isfinite(threshold) else None,
        "rule": (f"lowest threshold with false accept <= {max_false_accept:g}"
                 if max_false_accept is not None else "equal error (minimise the larger rate)"),
        "false_accept_rate": round(far, 4),
        "false_reject_rate": round(frr, 4),
        "genuine": len(g),
        "impostors": len(i),
        "scope": "measured on the supplied genuine and impostor faces only",
    }


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for k in range(start, end + 1):
            ranks[order[k]] = (start + end) / 2.0
        start = end + 1
    return ranks


def rank_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's rho (average ranks for ties), or None when undefined."""
    if len(x) != len(y):
        raise ValueError("paired values")
    if len(x) < 3:
        return None
    rx, ry = _ranks([float(v) for v in x]), _ranks([float(v) for v in y])
    mx, my = math.fsum(rx) / len(rx), math.fsum(ry) / len(ry)
    cov = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = math.fsum((a - mx) ** 2 for a in rx)
    vy = math.fsum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return round(cov / math.sqrt(vx * vy), 4)


def _scan_counts(scans: Sequence[FaceScan]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in scans:
        counts[item.status] = counts.get(item.status, 0) + 1
    return counts


def report(references: Sequence[FaceScan], candidates: Sequence[FaceScan] = (),
           impostors: Sequence[FaceScan] = (), *,
           max_false_accept: float | None = None) -> dict[str, Any]:
    """The whole evaluation as one JSON-ready dictionary."""
    refs = [r for r in references if r.scored]
    out: dict[str, Any] = {
        "references": {"images": [r.as_dict() for r in references],
                       "status_counts": _scan_counts(references)},
    }
    if len(refs) < 2:
        out["references"]["summary"] = None
        out["note"] = "fewer than two scoreable references; nothing to compare against"
        return out
    ref_vectors = [r.embedding for r in refs]
    ref_labels = [r.label for r in refs]
    summary = reference_summary(ref_vectors, ref_labels)
    out["references"]["summary"] = summary
    center = centroid(ref_vectors)

    scored = [c for c in candidates if c.scored]
    rows = candidate_scores(ref_vectors, ref_labels, [c.embedding for c in scored])
    by_scan = {id(c): row for c, row in zip(scored, rows, strict=True)}
    centroid_sims = [row["centroid_similarity"] for row in rows]
    out["candidates"] = {
        "images": [{**c.as_dict(), **by_scan.get(id(c), {})} for c in candidates],
        "status_counts": _scan_counts(candidates),
        "centroid_distribution": distribution(centroid_sims),
        "nearest_distribution": distribution([row["nearest_similarity"] for row in rows]),
        "near_copies": sum(1 for row in rows if row.get("near_copy")),
        "face_size_rank_correlation": rank_correlation(
            [c.face_px or 0.0 for c in scored], centroid_sims),
    }

    if not impostors:
        out["threshold"] = None
        out["threshold_note"] = "no impostor faces supplied; distributions only"
        return out
    fakes = [f for f in impostors if f.scored]
    impostor_sims = [dot(unit(f.embedding), center) for f in fakes]
    impostor_rows = {id(f): round(s, 4) for f, s in zip(fakes, impostor_sims, strict=True)}
    out["impostors"] = {"images": [{**f.as_dict(), **({"centroid_similarity": impostor_rows[id(f)]}
                                                      if id(f) in impostor_rows else {})}
                                   for f in impostors],
                        "status_counts": _scan_counts(impostors),
                        "centroid_distribution": distribution(impostor_sims)}
    if not impostor_sims:
        out["threshold"] = None
        out["threshold_note"] = "no impostor face could be scored"
        return out
    cutoff, out["threshold"] = _calibrate(leave_one_out(ref_vectors), impostor_sims,
                                         max_false_accept=max_false_accept)
    out["threshold"]["genuine_source"] = "reference leave-one-out similarities"
    if math.isfinite(cutoff):
        for candidate, entry in zip(candidates, out["candidates"]["images"], strict=True):
            if candidate.scored:
                entry["accepted"] = dot(unit(candidate.embedding), center) >= cutoff
    return out
