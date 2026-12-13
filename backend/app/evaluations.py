"""Stored evaluations: what the checks in `validators` found on each asset.

Every caller that runs checks records the results here as `evaluation` rows:
the default technical pass after an image is saved (queued on the enrichment
worker), an explicit request, and Variant Set stages (whose verdicts are still
decided and stored on the item exactly as before). Rows are appended, one per
check per run; readers take the latest row per method (`measured_by`).

Measured and estimated are kept apart by `tier`. What no check can judge is
listed in `NOT_ASSESSED` and returned with every read, so a clean result is
never mistaken for a judgement of hands or anatomy.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from fastapi import HTTPException
from sqlmodel import col, select

from . import db, log, validators
from .models import AssetKind, Evaluation
from .validators import Result, technical

logger = log.get("evaluate")

NOT_ASSESSED: list[dict[str, str]] = [
    {"aspect": "hands",
     "reason": "No licensed, validated malformed-hand detector exists, and small "
               "vision-language models are near chance at finding hand errors."},
    {"aspect": "anatomy",
     "reason": "Extra or missing limbs and wrong proportions are not detected; published "
               "detectors are unlicensed and small vision-language models abstain or guess."},
    {"aspect": "skin texture",
     "reason": "There is no validated measure of over-smoothed or plastic-looking skin."},
    {"aspect": "text legibility",
     "reason": "Text in the image is neither read nor compared with the prompt."},
]

# Results with no registered check: the Variant Set finishing policy.
_UNREGISTERED_METHODS = {validators.POLICY_ONLY: "variant_sets.finishing/1"}


def _status(result: Result) -> str:
    return "unavailable" if not result.available else result.status


def _tier_and_method(result: Result) -> tuple[str, str]:
    check = validators.describe(result.validator)
    tier = check.tier if check is not None else "objective"
    method = result.method or (check.method if check is not None
                               else _UNREGISTERED_METHODS.get(result.validator,
                                                              f"{result.validator}/1"))
    return tier, method


def record(asset_id: int, job_id: int | None, results: Sequence[Result], *,
           source: str) -> list[Evaluation]:
    """Append one row per result. `source` says which caller ran the checks."""
    rows = []
    for result in results:
        tier, method = _tier_and_method(result)
        details = {**result.details, "message": result.message, "source": source}
        rows.append(Evaluation(
            asset_id=asset_id, job_id=job_id, check=result.validator, tier=tier,
            status=_status(result), score=result.score, threshold=result.threshold,
            region_json=json.dumps(list(result.region)) if result.region else None,
            details_json=json.dumps(details, default=str), measured_by=method))
    if not rows:
        return []
    with db.session() as s:
        for row in rows:
            s.add(row)
        s.commit()
        for row in rows:
            s.refresh(row)
    return rows


def evaluate_asset(asset_id: int, *, source: str,
                   checks: list[str] | None = None) -> list[Evaluation] | None:
    """Run the default checks (or the named ones) on a live image asset and
    record them. None when the asset is gone or is not an image."""
    asset = db.get_asset(asset_id)
    if asset is None or asset.kind != AssetKind.image.value or not asset.path:
        return None
    job = db.get_job(asset.job_id) if asset.job_id is not None else None
    results = validators.evaluate(asset.path, meta=asset.meta, asset_id=asset_id,
                                  job_id=asset.job_id, params=job.params if job else {},
                                  checks=checks)
    from . import corrections

    results = corrections.settle(asset_id, asset.job_id, results)
    return record(asset_id, asset.job_id, results, source=source)


def view(row: Evaluation) -> dict[str, Any]:
    details = row.details
    return {"id": row.id, "check": row.check, "tier": row.tier, "status": row.status,
            "message": str(details.pop("message", "")), "score": row.score,
            "threshold": row.threshold, "region": row.region, "measured_by": row.measured_by,
            "job_id": row.job_id, "source": details.pop("source", None), "details": details,
            "created_at": row.created_at.isoformat() if isinstance(row.created_at, datetime)
            else row.created_at}


def rows_for(asset_id: int) -> list[Evaluation]:
    with db.session() as s:
        return list(s.exec(select(Evaluation).where(Evaluation.asset_id == asset_id)
                           .order_by(col(Evaluation.id).desc())))


def latest_by_check(rows: Sequence[Evaluation]) -> dict[str, Evaluation]:
    """The newest row of each check, from rows sorted newest first."""
    out: dict[str, Evaluation] = {}
    for row in rows:
        out.setdefault(row.check, row)
    return out


def grouped(asset_id: int) -> dict[str, Any]:
    """Rows grouped by check: the latest per method, newest method first."""
    rows = rows_for(asset_id)
    checks: dict[str, dict[str, Evaluation]] = {}
    for row in rows:
        checks.setdefault(row.check, {}).setdefault(row.measured_by, row)
    out = []
    for name, by_method in checks.items():
        described = validators.describe(name)
        latest = next(iter(by_method.values()))
        out.append({"check": name, "tier": latest.tier,
                    "measures": described.measures if described else "",
                    "status": latest.status,
                    "results": [view(row) for row in by_method.values()]})
    return {"asset_id": asset_id, "evaluated": bool(rows), "checks": out,
            "summary": summaries([asset_id]).get(asset_id),
            "not_assessed": NOT_ASSESSED}


_STATUS_RANK = {"pass": 0, "unavailable": 1, "warn": 2, "fail": 3}


def summaries(asset_ids: list[int]) -> dict[int, dict[str, Any]]:
    """asset_id -> {counts: {status: n}, worst, findings} over each check's latest row.

    `findings` names what was flagged, one entry per check and issue with how
    many times it was found, so a tile can say what without a request of its
    own. One query for a whole page. Unevaluated assets are absent.
    """
    from . import corrections

    out: dict[int, dict[str, Any]] = {}
    for row in db.latest_evaluations(asset_ids):
        entry = out.setdefault(int(row.asset_id),
                               {"counts": {}, "worst": "pass", "findings": []})
        entry["counts"][row.status] = entry["counts"].get(row.status, 0) + 1
        if _STATUS_RANK.get(row.status, 0) > _STATUS_RANK.get(entry["worst"], 0):
            entry["worst"] = row.status
        if row.status not in ("warn", "fail"):
            continue
        details = row.details
        issues = [f.issue for f in corrections.findings(
            row.check, row.status, row.tier, details, row.region,
            str(details.get("message") or ""))] or [row.status]
        for issue in issues:
            same = next((f for f in entry["findings"]
                         if f["check"] == row.check and f["issue"] == issue), None)
            if same is not None:
                same["count"] += 1
            else:
                entry["findings"].append({"check": row.check, "issue": issue,
                                          "tier": row.tier, "status": row.status, "count": 1})
    return out


def require_image(asset_id: int) -> None:
    """Refuse an asset that is missing, trashed, or not an image."""
    asset = db.get_asset(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.kind != AssetKind.image.value:
        raise HTTPException(status_code=400, detail=f"asset {asset_id} is not an image")


def read(asset_id: int) -> dict[str, Any]:
    """The asset's stored evaluations, grouped by check."""
    if db.get_asset(asset_id) is None:
        raise HTTPException(status_code=404, detail="asset not found")
    return grouped(asset_id)


def run(asset_id: int, checks: list[str] | None = None) -> dict[str, Any]:
    """Run the default checks, or the named ones, record them, and return the
    asset's evaluations."""
    require_image(asset_id)
    if checks is not None:
        known = validators.default_checks()
        unknown = [name for name in checks if name not in known]
        if unknown:
            raise HTTPException(status_code=400,
                                detail=f"unknown check(s) {unknown}; known: {known}")
    evaluate_asset(asset_id, source="request", checks=checks)
    return grouped(asset_id)


def stored_hashes(asset_ids: list[int]) -> dict[int, int]:
    """asset_id -> difference hash from its latest near-duplicate row, if any."""
    if not asset_ids:
        return {}
    with db.session() as s:
        rows = list(s.exec(
            select(Evaluation).where(col(Evaluation.asset_id).in_(asset_ids),
                                     Evaluation.check == "near_duplicate",
                                     Evaluation.measured_by == technical.DUPLICATE_METHOD)
            .order_by(col(Evaluation.id).desc())))
    out: dict[int, int] = {}
    for row in rows:
        raw = row.details.get("dhash")
        if row.asset_id not in out and isinstance(raw, str):
            try:
                out[row.asset_id] = int(raw, 16)
            except ValueError:
                continue
    return out
