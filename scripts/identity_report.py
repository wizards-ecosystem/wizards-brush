#!/usr/bin/env python3
"""Measure how consistently a set of images shows one face.

    python scripts/identity_report.py --references refs/*.png \\
        --candidates generated.txt --impostors others.txt --out ~/eval/report.json

Each of --references, --candidates and --impostors takes image paths, text
files listing one path per line (blank lines and `#` comments skipped, relative
paths resolved from the list's folder), or both. References define the
identity; candidates are scored against them; impostors are faces of other
people and are the only thing a decision threshold is calibrated from. Without
them the report holds distributions and no threshold.

The report names every input file, so it is written outside this repository
unless --force-inside-repo is given. Runs on the CPU; the YuNet and SFace
weights are fetched once at their pinned SHA-256.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, UnidentifiedImageError

from backend.app import identity_eval
from backend.app.generators import identity

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def expand(entries: list[str]) -> list[Path]:
    paths: list[Path] = []
    for entry in entries:
        path = Path(entry).expanduser()
        if path.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(path.resolve())
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                listed = Path(line).expanduser()
                paths.append((listed if listed.is_absolute() else path.parent / listed).resolve())
    return paths


def scan_all(paths: list[Path], min_face_px: float) -> list[identity_eval.FaceScan]:
    scans = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.load()
                rgb = identity.as_rgb(image)
        except (OSError, UnidentifiedImageError) as error:
            scans.append(identity_eval.FaceScan(str(path), "unreadable", error=str(error)))
            continue
        scans.append(identity_eval.scan(str(path), rgb, min_face_px=min_face_px))
        del rgb
    return scans


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def models() -> dict[str, Any]:
    from backend.app.generators.postprocess import WEIGHTS

    return {
        "detector": {"id": identity.YUNET_ID, "file": identity.YUNET_FILE,
                     "method": identity.DETECTION_METHOD,
                     "sha256": _sha256(WEIGHTS / identity.YUNET_FILE)},
        "recognizer": {"id": identity.SFACE_ID, "file": identity.SFACE_FILE,
                       "sha256": _sha256(WEIGHTS / identity.SFACE_FILE)},
        "preprocessing": "FaceRecognizerSF.alignCrop on YuNet landmarks, FaceRecognizerSF.feature",
    }


def inside_repo(path: Path) -> bool:
    return path.resolve().is_relative_to(ROOT)


def summary_lines(result: dict[str, Any]) -> list[str]:
    lines = []
    refs = result["references"]
    lines.append(f"references: {refs['status_counts']}")
    summary = refs.get("summary")
    if summary:
        loo = summary["leave_one_out_distribution"]
        lines.append(f"  leave-one-out median {loo['median']} (min {loo['min']}), "
                     f"outliers {len(summary['outliers'])}")
    if "candidates" in result:
        cands = result["candidates"]
        dist = cands["centroid_distribution"]
        lines.append(f"candidates: {cands['status_counts']}")
        if dist.get("n"):
            lines.append(f"  centroid median {dist['median']} (p5 {dist['p5']}), "
                         f"near-copies {cands['near_copies']}, "
                         f"face-size rho {cands['face_size_rank_correlation']}")
    threshold = result.get("threshold")
    if threshold:
        lines.append(f"threshold {threshold['threshold']}: false accept "
                     f"{threshold['false_accept_rate']}, false reject {threshold['false_reject_rate']}")
    else:
        lines.append(result.get("threshold_note", "no threshold"))
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--references", nargs="+", required=True,
                        help="images of the identity, or text files listing them")
    parser.add_argument("--candidates", nargs="+", default=[],
                        help="images to score against the references")
    parser.add_argument("--impostors", nargs="+", default=[],
                        help="faces of other identities, for an empirical threshold")
    parser.add_argument("--out", required=True, help="JSON report path")
    parser.add_argument("--force-inside-repo", action="store_true",
                        help="allow --out inside this repository")
    parser.add_argument("--min-face-px", type=float, default=identity_eval.MIN_FACE_PX,
                        help="shorter face-box side below which a face is not scored")
    parser.add_argument("--max-false-accept", type=float, default=None,
                        help="calibrate to this false-accept rate instead of the equal-error point")
    args = parser.parse_args(argv)

    out = Path(args.out).expanduser()
    if inside_repo(out) and not args.force_inside_repo:
        parser.error(f"{out} is inside the repository; pass --force-inside-repo to allow it")
    if reason := identity.unavailable_reason():
        parser.error(reason)

    references = scan_all(expand(args.references), args.min_face_px)
    candidates = scan_all(expand(args.candidates), args.min_face_px)
    impostors = scan_all(expand(args.impostors), args.min_face_px)
    result = {
        "generated": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "models": models(),
        "settings": {"min_face_px": args.min_face_px, "max_false_accept": args.max_false_accept,
                     "outlier_rule_mads": identity_eval.OUTLIER_MADS},
        **identity_eval.report(references, candidates, impostors,
                               max_false_accept=args.max_false_accept),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print("\n".join(summary_lines(result)))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
