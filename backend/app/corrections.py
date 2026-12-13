"""Bounded corrections: a fix proposed from an objective finding, run only on request.

A finding is proposed for a fix only when it is objective, names a region or a
whole-image defect, and an existing tool addresses it (`FIXES`). The fix is an
ordinary job of that tool's kind on the asset, linked to it the way tools
record lineage; the original is never replaced. When the output is saved, the
same check runs on it and the attempt is recorded as `confirmed` (the finding
is gone from that region) or `not_confirmed`.

At most `MAX_ATTEMPTS` attempts run per finding per source asset. The count
follows a chain of fixes back to the asset the finding was first made on, so
fixing a fix does not reset it. Published correction loops converge in two or
three iterations or not at all, which is where the limit comes from.

Estimates (identity and any learned score) are never corrected, and nothing on
`evaluations.NOT_ASSESSED` is ever proposed.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from sqlmodel import col, select

from . import db, evaluations, log
from .models import Correction, Evaluation, JobStatus
from .problems import RequestError
from .validators import Result

logger = log.get("corrections")

MAX_ATTEMPTS = 2
SAME_REGION_IOU = 0.3


@dataclass(frozen=True)
class Fix:
    tool: str
    params: dict[str, Any]
    why: str
    scope: str


FIXES: dict[tuple[str, str], Fix] = {
    ("sharpness", "soft_face"): Fix(
        "detail", {"targets": ["face"], "denoise": 0.35},
        why="The detail tool re-renders a face at a larger working size with a masked "
            "low-denoise pass, which restores fine detail without changing the composition.",
        scope="The detail tool re-renders every detected face (up to four), not only this "
              "one; the output is a new asset and the original is kept."),
}

NO_FIX: dict[tuple[str, str], str] = {
    ("faces", "small_face"): "The detail tool re-renders a face at its own pixel size, so a "
                             "fix could not change or confirm the size this finding measures.",
    ("faces", "cropped_face"): "Restoring a head cut off by the frame means extending the "
                               "canvas, which is generation, not a bounded fix.",
    ("sharpness", "soft_image"): "No existing tool restores focus across a whole image.",
    ("exposure", "clipped"): "No existing tool recovers clipped pixels.",
    ("near_duplicate", "duplicate"): "A duplicate is resolved by keeping one image or "
                                     "generating again, not by a fix.",
}

_LOCK = threading.Lock()


@dataclass(frozen=True)
class Finding:
    check: str
    issue: str
    tier: str
    message: str
    region: list[int] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        where = ",".join(str(v) for v in self.region) if self.region else "image"
        return f"{self.check}:{self.issue}@{where}"

    def view(self) -> dict[str, Any]:
        return {"finding": self.key, "check": self.check, "issue": self.issue,
                "tier": self.tier, "region": self.region, "message": self.message}


def _iou(a: list[int], b: list[int]) -> float:
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - w * h
    return w * h / union if union > 0 else 0.0


def same_region(a: list[int] | None, b: list[int] | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return _iou(a, b) >= SAME_REGION_IOU


def findings(check: str, status: str, tier: str, details: dict[str, Any],
             region: list[int] | None, message: str) -> list[Finding]:
    """What one result found, one finding per region or whole-image defect."""
    if status not in ("warn", "fail"):
        return []
    if check == "faces":
        return [Finding("faces", f"{issue}_face", tier,
                        f"{issue} face of {face.get('size_px')} px", list(face["box"]))
                for face in details.get("faces") or [] for issue in face.get("issues") or []]
    if check == "sharpness":
        out = [Finding("sharpness", "soft_face", tier,
                       f"soft face (Laplacian variance {face['variance']})", list(face["box"]))
               for face in details.get("soft_faces") or []]
        if details.get("whole_image"):
            out.append(Finding("sharpness", "soft_image", tier, message))
        return out
    if check == "exposure":
        return [Finding("exposure", "clipped", tier, message)]
    if check == "near_duplicate":
        return [Finding("near_duplicate", "duplicate", tier, message,
                        details={"duplicates": details.get("duplicates") or []})]
    return [Finding(check, status, tier, message, region)]


def _of_row(row: Evaluation) -> list[Finding]:
    details = row.details
    return findings(row.check, row.status, row.tier, details, row.region,
                    str(details.get("message") or ""))


def _measured_regions(details: dict[str, Any]) -> list[list[int]]:
    return [list(face["box"]) for face in details.get("faces") or [] if face.get("box")]


def _outcome(correction: Correction, result: Result) -> tuple[str, str]:
    """(outcome, why) for an attempt, judged by the same check on its output."""
    if not result.available:
        return "not_confirmed", f"the {result.validator} check could not run on the output"
    region = correction.region
    if region is not None and not any(same_region(region, box)
                                      for box in _measured_regions(result.details)):
        return "not_confirmed", "the region was not found again on the output"
    remaining = [f for f in findings(result.validator, result.status, "objective", result.details,
                                     list(result.region) if result.region else None,
                                     result.message)
                 if f.issue == correction.issue and same_region(region, f.region)]
    if remaining:
        return "not_confirmed", f"the finding remains: {remaining[0].message}"
    return "confirmed", "the same check no longer finds it"


def _view(c: Correction, attempt: int | None = None) -> dict[str, Any]:
    return {"id": c.id, "finding": c.finding, "check": c.check, "issue": c.issue,
            "region": c.region, "tool": c.tool, "job_id": c.job_id, "asset_id": c.asset_id,
            "root_asset_id": c.root_asset_id, "output_asset_id": c.output_asset_id,
            "outcome": c.outcome, "attempt": attempt, "created_at": c.created_at.isoformat()}


def settle(asset_id: int, job_id: int | None, results: list[Result]) -> list[Result]:
    """Judge pending attempts whose job made `asset_id`, and mark the results
    of the check that judged them."""
    if job_id is None:
        return results
    with db.session() as s:
        pending = list(s.exec(select(Correction).where(Correction.job_id == job_id,
                                                       Correction.outcome == "pending")))
        if not pending:
            return results
        by_check = {r.validator: i for i, r in enumerate(results)}
        out = list(results)
        for c in pending:
            index = by_check.get(c.check)
            if index is None:
                continue
            outcome, why = _outcome(c, out[index])
            c.outcome, c.output_asset_id, c.updated_at = outcome, asset_id, datetime.now(UTC)
            s.add(c)
            out[index] = replace(out[index], details={
                **out[index].details,
                "correction": {"id": c.id, "source_asset_id": c.asset_id,
                               "root_asset_id": c.root_asset_id, "finding": c.finding,
                               "outcome": outcome, "why": why}})
        s.commit()
    return out


def root_of(asset_id: int) -> int:
    """The asset a chain of fixes started from."""
    asset = db.get_asset(asset_id, include_deleted=True)
    with db.session() as s:
        made = s.exec(select(Correction).where(Correction.output_asset_id == asset_id)).first()
        if made is None and asset is not None and asset.job_id is not None:
            made = s.exec(select(Correction).where(Correction.job_id == asset.job_id)).first()
    return made.root_asset_id if made is not None else asset_id


def _attempts(root: int) -> list[Correction]:
    with db.session() as s:
        return list(s.exec(select(Correction).where(Correction.root_asset_id == root)
                           .order_by(col(Correction.id))))


def _matching(attempts: list[Correction], finding: Finding) -> list[Correction]:
    return [c for c in attempts if c.check == finding.check and c.issue == finding.issue
            and same_region(c.region, finding.region)]


def _ordinal(attempts: list[Correction], index: int) -> int:
    """Which attempt at its finding `attempts[index]` was, counting from 1."""
    c = attempts[index]
    return len([d for d in attempts[:index + 1] if d.check == c.check and d.issue == c.issue
                and same_region(d.region, c.region)])


def reconcile(root: int) -> None:
    """Settle attempts whose job ended before (or without) the post-save pass."""
    for c in _attempts(root):
        if c.outcome != "pending" or c.job_id is None:
            continue
        job = db.get_job(c.job_id)
        if job is None or job.status in (JobStatus.error.value, JobStatus.canceled.value):
            with db.session() as s:
                row = s.get(Correction, c.id)
                if row is not None:
                    row.outcome, row.updated_at = "failed", datetime.now(UTC)
                    s.add(row)
                    s.commit()
            continue
        if job.status != JobStatus.done.value:
            continue
        outputs = [int(a) for a in (job.result.get("asset_ids") or db.asset_ids_for_job(c.job_id))]
        if outputs:
            evaluations.evaluate_asset(outputs[0], source="correction", checks=[c.check])


def proposals(asset_id: int) -> dict[str, Any]:
    """What could be fixed on this asset, what could not and why, and the
    attempts already made. Evaluates the asset first if it never was."""
    rows = evaluations.rows_for(asset_id)
    if not rows:
        evaluations.evaluate_asset(asset_id, source="request")
        rows = evaluations.rows_for(asset_id)
    root = root_of(asset_id)
    reconcile(root)
    attempts = _attempts(root)
    proposed, not_proposed = [], []
    for row in evaluations.latest_by_check(rows).values():
        for finding in _of_row(row):
            fix = FIXES.get((finding.check, finding.issue))
            if finding.tier != "objective":
                not_proposed.append({**finding.view(), "reason": "An estimate is never "
                                     "corrected automatically: it is a learned opinion, "
                                     "not a measured defect."})
            elif fix is None:
                not_proposed.append({**finding.view(), "reason": NO_FIX.get(
                    (finding.check, finding.issue), "No existing tool addresses this finding.")})
            else:
                used = len(_matching(attempts, finding))
                proposed.append({**finding.view(), "tool": fix.tool, "params": fix.params,
                                 "why": fix.why, "scope": fix.scope, "attempts_used": used,
                                 "attempts_left": max(0, MAX_ATTEMPTS - used)})
    return {"asset_id": asset_id, "root_asset_id": root, "max_attempts": MAX_ATTEMPTS,
            "evaluated": bool(rows), "proposals": proposed, "not_proposed": not_proposed,
            "attempts": [_view(c, _ordinal(attempts, i)) for i, c in enumerate(attempts)],
            "not_assessed": evaluations.NOT_ASSESSED}


def reserve(asset_id: int, key: str) -> tuple[Correction, dict[str, Any]]:
    """Check the limit and record a pending attempt, atomically for this process."""
    with _LOCK:
        found = proposals(asset_id)
        match = next((p for p in found["proposals"] if p["finding"] == key), None)
        if match is None:
            refused = next((p for p in found["not_proposed"] if p["finding"] == key), None)
            if refused is not None:
                raise RequestError(400, f"{key} has no proposed fix: {refused['reason']}",
                                   code="not_correctable", field="finding")
            raise RequestError(400, f"{key} is not a current finding on asset {asset_id}",
                               code="unknown_finding", field="finding",
                               valid_options=[p["finding"] for p in found["proposals"]])
        if match["attempts_used"] >= MAX_ATTEMPTS:
            earlier = [a for a in found["attempts"] if a["check"] == match["check"]
                       and a["issue"] == match["issue"]
                       and same_region(a["region"], match["region"])]
            raise RequestError(
                409, f"At most {MAX_ATTEMPTS} fix attempts run per finding per source asset, "
                     f"and {match['attempts_used']} have run for {key}. The finding remains: "
                     f"{match['message']}.",
                code="correction_limit", field="finding", retryable=False,
                state={"finding": {k: match[k] for k in
                                   ("finding", "check", "issue", "region", "message")},
                       "attempts": earlier})
        row = Correction(root_asset_id=found["root_asset_id"], asset_id=asset_id, finding=key,
                         check=match["check"], issue=match["issue"],
                         region_json=json.dumps(match["region"]) if match["region"] else None,
                         tool=match["tool"])
        with db.session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
        return row, match


def attach_job(correction_id: int, job_id: int) -> dict[str, Any]:
    with db.session() as s:
        row = s.get(Correction, correction_id)
        assert row is not None
        row.job_id, row.updated_at = job_id, datetime.now(UTC)
        s.add(row)
        s.commit()
        s.refresh(row)
        attempts = _attempts(row.root_asset_id)
        return _view(row, _ordinal(attempts, [c.id for c in attempts].index(row.id)))


async def run(asset_id: int, finding: str) -> dict[str, Any]:
    """Run one proposed fix as an ordinary tool job on the asset."""
    import asyncio

    from .routers.job_api import JobCreate, JobInputs, JobSubmission, create_job

    evaluations.require_image(asset_id)
    row, proposal = await asyncio.to_thread(reserve, asset_id, finding)
    assert row.id is not None
    try:
        submitted = await create_job(JobCreate(
            kind=proposal["tool"], params=dict(proposal["params"]),
            inputs=JobInputs(images=[asset_id])))
    except Exception:
        await asyncio.to_thread(release, int(row.id))
        raise
    assert isinstance(submitted, JobSubmission)
    attempt = await asyncio.to_thread(attach_job, int(row.id), submitted.job_id)
    return {"job_id": submitted.job_id, "correction": attempt,
            "attempts_left": max(0, MAX_ATTEMPTS - int(attempt["attempt"] or 0))}


def release(correction_id: int) -> None:
    """Forget an attempt whose job could not be submitted."""
    with db.session() as s:
        row = s.get(Correction, correction_id)
        if row is not None:
            s.delete(row)
            s.commit()
