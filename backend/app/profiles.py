"""Character identity: how well a character set agrees with itself, and how
closely another image matches it.

Faces are detected, aligned and embedded through `generators.identity` and
cached per asset in the private `faceembedding` table; the statistics are
`identity_eval`'s. Results carry similarities, statuses and asset ids, never
an embedding. The score sees only the face, and its bound is
`identity.SAME_PERSON_MIN` unless the character's profile sets `identity_min`.

The first scan of an image runs OpenCV on the CPU and can take seconds, so
callers on the event loop run these functions in a worker thread. OpenCV and
numpy are imported only inside the functions that scan.
"""
from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from PIL import Image
from sqlalchemy.exc import IntegrityError
from sqlmodel import col, select

from . import db, identity_eval, log, references
from .generators import identity
from .identity_eval import FaceScan
from .models import Asset, FaceEmbedding
from .problems import RequestError

logger = log.get("profiles")

MODEL_ID = f"{identity.SFACE_ID}+{identity.DETECTION_METHOD}+min{identity_eval.MIN_FACE_PX}"
MAX_SCORE_ASSETS = 32
# Statuses whose embedding a candidate is scored with. A reference must be "ok":
# an image showing two people cannot say which of them the character is.
_SCOREABLE = frozenset({"ok", "multiple_faces"})

def _scan(image: Image.Image) -> FaceScan:
    """Detect faces and embed the strongest usable one, as a unit tuple.

    Unlike `identity_eval.scan`, an image with several usable faces keeps the
    embedding of the strongest, still marked `multiple_faces`, so an output can
    be scored on its strongest face while a reference with two faces is not used.
    """
    if reason := identity.unavailable_reason():
        raise RequestError(503, reason, code="identity_unavailable")
    faces = identity.detect(image)
    found = identity_eval.scan("", image, detect=lambda _img: faces, embed=identity.embed)
    if found.status == "multiple_faces":
        usable = [f for f in faces if f.size >= identity_eval.MIN_FACE_PX]
        found.embedding = identity.embed(image, usable[0])
    if found.embedding is not None:
        try:
            found.embedding = identity_eval.unit(found.embedding)
        except ValueError:
            found.embedding = None
            found.status = "unreadable"
    return found


def scan_image(image: Image.Image) -> FaceScan:
    """The strongest face of an image that is not a library asset, uncached."""
    return _scan(image)


def scan_file(path: Path, label: str = "") -> FaceScan:
    """The strongest face of an image file, uncached: the scan a library asset
    gets, for a file that is not one (a session host's copy of a reference)."""
    try:
        with Image.open(path) as img:
            img.load()
            found = _scan(identity.as_rgb(img))
    except OSError:
        return FaceScan(label, "unreadable", error="the image could not be read")
    found.label = label
    return found


def _pack(vector: Sequence[float] | None) -> bytes | None:
    if vector is None:
        return None
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack(blob: bytes | None) -> tuple[float, ...] | None:
    if not blob:
        return None
    return struct.unpack(f"<{len(blob) // 4}f", blob)


def _from_row(row: FaceEmbedding) -> FaceScan:
    box = json.loads(row.box_json) if row.box_json else None
    status = cast(identity_eval.Status, row.status)
    return FaceScan(str(row.asset_id), status, face_count=row.face_count,
                    face_px=row.face_px, confidence=row.confidence,
                    box=(box[0], box[1], box[2], box[3]) if box else None,
                    embedding=_unpack(row.vector))


def _scan_asset(asset_id: int) -> FaceScan:
    """A fresh scan of one live image asset. Read failures are not cached."""
    asset = db.get_asset(asset_id)
    if asset is None or asset.kind != "image" or not asset.path:
        return FaceScan(str(asset_id), "unreadable", error="not a live image asset")
    found = scan_file(Path(asset.path), str(asset_id))
    if found.error:
        return found
    with db.session() as s:
        s.merge(FaceEmbedding(
            asset_id=asset_id, model=MODEL_ID, status=found.status,
            face_count=found.face_count, face_px=found.face_px, confidence=found.confidence,
            box_json=json.dumps(list(found.box)) if found.box else "",
            vector=_pack(found.embedding), created_at=datetime.now(UTC)))
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
    return found


def live_asset_ids(asset_ids: Sequence[int]) -> set[int]:
    """The ids among `asset_ids` that are live assets."""
    wanted = list(dict.fromkeys(int(i) for i in asset_ids))
    if not wanted:
        return set()
    with db.session() as s:
        found = s.exec(select(Asset.id).where(
            col(Asset.id).in_(wanted), col(Asset.deleted_at).is_(None)))
        return {int(i) for i in found if i is not None}


def cached_scans(asset_ids: Sequence[int]) -> dict[int, FaceScan]:
    """The scans the cache already answers, in two queries and with no scanning.

    A trashed or missing asset is `unreadable`, as in `scans`. A live asset with
    no cached scan under the current model is absent from the result.
    """
    wanted = list(dict.fromkeys(int(i) for i in asset_ids))
    if not wanted:
        return {}
    with db.session() as s:
        rows = list(s.exec(select(FaceEmbedding).where(
            col(FaceEmbedding.asset_id).in_(wanted), FaceEmbedding.model == MODEL_ID)))
    out = {row.asset_id: _from_row(row) for row in rows}
    live = live_asset_ids(wanted)
    for asset_id in wanted:
        if asset_id not in live:
            out[asset_id] = FaceScan(str(asset_id), "unreadable",
                                     error="the asset is missing or in the trash")
    return out


def scans(asset_ids: Sequence[int]) -> dict[int, FaceScan]:
    """One face scan per asset id, from the cache where it has one."""
    wanted = list(dict.fromkeys(int(i) for i in asset_ids))
    out = cached_scans(wanted)
    for asset_id in wanted:
        if asset_id not in out:
            out[asset_id] = _scan_asset(asset_id)
    return out


def _health(ids: Sequence[int], scanned: dict[int, FaceScan]) -> dict[str, Any]:
    total = len(ids)
    if any(i not in scanned for i in ids):
        return {"state": "unknown", "usable": 0, "total": total, "outliers": 0}
    vectors = [scanned[i].embedding for i in ids if scanned[i].scored]
    outliers = 0
    if len(vectors) >= 2:
        labels = [str(i) for i in range(len(vectors))]
        outliers = len(identity_eval.reference_summary(vectors, labels)["outliers"])
    if not vectors:
        state = "no_face"
    else:
        state = "ok" if len(vectors) == total and len(vectors) >= 2 and not outliers else "review"
    return {"state": state, "usable": len(vectors), "total": total, "outliers": outliers}


def cached_health(identity_ids: dict[int, Sequence[int]]) -> dict[int, dict[str, Any]]:
    """How each character set's identity references agree, from the cache alone.

    `identity_ids` maps a set id to its identity asset ids. When any of a set's
    references has no cached scan the state is `unknown` and nothing is
    scanned. The agreement statistics are `identity_summary`'s.
    """
    every = [i for ids in identity_ids.values() for i in ids]
    scanned = cached_scans(every)
    return {set_id: _health(ids, scanned) for set_id, ids in identity_ids.items()}


def character(set_id: int, revision: int | None) -> dict[str, Any]:
    found = references.get(set_id, revision)
    if found["kind"] != "character":
        raise RequestError(400, f"reference set {set_id} is a {found['kind']} set; identity "
                                "is measured on character sets only",
                           code="not_a_character", field="reference_set")
    return found


def threshold(found: dict[str, Any]) -> dict[str, Any]:
    own = (found["definition"].get("profile") or {}).get("identity_min")
    if own is not None:
        return {"value": float(own), "source": "profile"}
    return {"value": identity.SAME_PERSON_MIN, "source": "general"}


def _entry_view(asset_id: int, found: FaceScan) -> dict[str, Any]:
    view = found.as_dict()
    view.pop("label", None)
    return {"asset_id": asset_id, **view}


def _references(found: dict[str, Any]) -> tuple[list[dict[str, Any]], list[int], list[Any]]:
    """(per-entry views, usable asset ids, their vectors), in entry order."""
    roles = {r["role"]: r for r in found["definition"]["roles"]}
    ids = [int(e["asset_id"]) for e in roles["identity"]["entries"]]
    scanned = scans(ids)
    entries, usable, vectors = [], [], []
    for asset_id in ids:
        item = scanned[asset_id]
        entries.append(_entry_view(asset_id, item))
        if item.scored:
            usable.append(asset_id)
            vectors.append(item.embedding)
    return entries, usable, vectors


def _head(found: dict[str, Any]) -> dict[str, Any]:
    return {"id": found["id"], "name": found["name"], "revision": found["revision"],
            "digest": found["digest"], "embedding_model": MODEL_ID,
            "threshold": threshold(found)}


def identity_summary(set_id: int, revision: int | None = None) -> dict[str, Any]:
    """How a character's identity references agree with each other."""
    found = character(set_id, revision)
    entries, usable, vectors = _references(found)
    out = {**_head(found), "entries": entries, "usable": len(usable),
           "agreement": None, "outliers": []}
    if len(usable) < 2:
        out["note"] = "fewer than two usable identity references; nothing to compare"
        return out
    labels = [str(i) for i in range(len(usable))]
    summary = identity_eval.reference_summary(vectors, labels)
    out["agreement"] = {
        "leave_one_out": [{"asset_id": usable[int(row["label"])],
                           "similarity": row["similarity"]}
                          for row in summary["leave_one_out"]],
        "leave_one_out_distribution": summary["leave_one_out_distribution"],
        "pairwise_distribution": summary["pairwise_distribution"],
        "outlier_rule": summary["outlier_rule"],
    }
    out["outliers"] = [usable[int(label)] for label in summary["outliers"]]
    return out


def _score_row(found: FaceScan, usable: list[int], vectors: list[Any],
               bound: float) -> dict[str, Any]:
    if found.status not in _SCOREABLE or found.embedding is None:
        return {"similarity": None, "passes": None}
    row = identity_eval.candidate_scores(vectors, [str(i) for i in range(len(usable))],
                                         [found.embedding])[0]
    similarity = row["centroid_similarity"]
    return {"similarity": similarity,
            "nearest_reference": usable[int(row["nearest_reference"])],
            "nearest_similarity": row["nearest_similarity"],
            "near_copy": row.get("near_copy"),
            "passes": similarity + 1e-9 >= bound}


def _usable(found: dict[str, Any]) -> tuple[list[int], list[Any]]:
    _entries, usable, vectors = _references(found)
    if not usable:
        raise RequestError(400, f"reference set {found['id']} has no usable identity reference; "
                                "each needs exactly one clear face",
                           code="no_usable_references", field="reference_set",
                           suggestions=["The set's identity summary gives each entry's status."])
    return usable, vectors


def score(set_id: int, asset_ids: Sequence[int],
          revision: int | None = None) -> dict[str, Any]:
    """Each asset's strongest face against the character's reference centroid."""
    found = character(set_id, revision)
    usable, vectors = _usable(found)
    bound = threshold(found)["value"]
    scanned = scans(asset_ids)
    rows = [{**_entry_view(int(a), scanned[int(a)]),
             **_score_row(scanned[int(a)], usable, vectors, bound)}
            for a in asset_ids]
    return {**_head(found), "usable": len(usable), "scores": rows}


def judge(image: Image.Image, ref: dict[str, Any], *, source: Image.Image | None = None,
          minimum: float | None = None) -> dict[str, Any]:
    """An output's `identity` record against the identity it was asked to keep.

    `ref` is a job's ``identity_ref``: a character set at a revision, scored
    against the set's references, or raw asset ids, compared with the first
    (`source`). `minimum`, when given, replaces the set's or general bound.
    A check that cannot run returns a `status` saying why instead of a score.
    """
    if ref.get("reference_set") is not None:
        set_id, revision = int(ref["reference_set"]), ref.get("revision")
        binding: dict[str, Any] = {"reference_set": set_id, "revision": revision}
        try:
            row = score_image(set_id, revision, image)
        except RequestError as error:
            status = {"identity_unavailable": "unavailable",
                      "no_usable_references": "no_usable_references"}.get(error.code, "error")
            return {**binding, "status": status, "detail": str(error.detail)}
        except Exception as error:  # noqa: BLE001 - a failed check never fails the output
            return {**binding, "status": "error", "detail": str(error)}
        bound = row["threshold"]
        value, origin = ((float(minimum), "request") if minimum is not None
                         else (float(bound["value"]), str(bound["source"])))
        binding["revision"] = row["revision"]
        if row["similarity"] is None:
            return {**binding, "status": row["status"], "threshold": value,
                    "threshold_source": origin}
        similarity = float(row["similarity"])
        return {**binding, "similarity": round(similarity, 4), "threshold": value,
                "threshold_source": origin, "passes": similarity + 1e-9 >= value,
                "near_copy": row.get("near_copy")}
    ids = [int(i) for i in ref.get("asset_ids") or []]
    first: dict[str, Any] = {"asset_id": ids[0]} if ids else {}
    value, origin = ((float(minimum), "request") if minimum is not None
                     else (identity.SAME_PERSON_MIN, "general"))
    if source is None:
        return {**first, "status": "unreadable",
                "detail": "the identity reference could not be read"}
    try:
        compared = identity.compare(identity.as_rgb(source), identity.as_rgb(image))
    except RuntimeError as error:
        return {**first, "status": "unavailable", "detail": str(error)}
    except Exception as error:  # noqa: BLE001 - a failed check never fails the output
        return {**first, "status": "error", "detail": str(error)}
    if compared is None:
        return {**first, "status": "no_face", "threshold": value, "threshold_source": origin,
                "detail": "no usable face in the identity reference or the output"}
    return {**first, "similarity": round(compared, 4), "threshold": value,
            "threshold_source": origin, "passes": compared + 1e-9 >= value}


def identity_warning(record: dict[str, Any]) -> str | None:
    """The job warning an `identity` record calls for, if any."""
    if record.get("passes") is True:
        return None
    if record.get("passes") is False:
        return (f"Identity check: similarity {record['similarity']:.2f} is below "
                f"{record['threshold']:.2f} ({record['threshold_source']}); this output may "
                "not show the same person.")
    reason = record.get("detail") or str(record.get("status", "")).replace("_", " ")
    return f"Identity was not checked: {reason}."


def score_image(set_id: int, revision: int | None, image: Image.Image) -> dict[str, Any]:
    """One image (not necessarily an asset) against a character, uncached."""
    found = character(set_id, revision)
    usable, vectors = _usable(found)
    bound = threshold(found)["value"]
    scanned = _scan(identity.as_rgb(image))
    return {**_head(found), **_entry_view(0, scanned),
            **_score_row(scanned, usable, vectors, bound)}
