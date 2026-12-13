"""A character's identity references as a training plan, before any GPU time.

`plan` is pure: given what is known about each reference (size, content hash,
a perceptual hash, its face scan and embedding), it decides which images train,
which are held out for evaluation and never trained on, and which are rejected
and why, then places a crop of each training image in an aspect bucket. The
same inputs and seed always give the same plan. `gather` reads those facts
from the library.

References whose faces are near-identical are one photograph for the split:
they are all trained on or all held out.

Rejections: an unreadable image, a face count other than one usable face, an
identity outlier by the reference-agreement rule in `identity_eval`, and an
exact or near duplicate of an earlier entry (earlier entries are canonical).
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .. import identity_eval

Framing = Literal["close_up", "half_body", "full_body"]
FRAMINGS: tuple[Framing, ...] = ("close_up", "half_body", "full_body")

# A difference hash is 64 bits; renders of one scene that differ only in
# compression or a few pixels sit within a handful of bits.
NEAR_DUPLICATE_BITS = 6
# A crop smaller than its bucket is enlarged up to this factor (and reported);
# beyond it the image is too small to teach anything at that resolution.
MAX_UPSCALE = 2.0
# Faces this close are taken to be one photograph (a re-export or a tighter
# crop) and are kept on one side of the split. A conservative estimate, not a
# calibrated threshold: different photos of one person score well below it.
SAME_PHOTO_COSINE = 0.97
MIN_TRAIN = 8
MIN_HOLDOUT = 2
# Face height as a share of image height: above the first a close-up, above
# the second a half-body shot, else a full-body shot.
CLOSE_UP_FACE = 0.22
HALF_BODY_FACE = 0.09


@dataclass
class Reference:
    """What the plan needs to know about one identity entry."""
    asset_id: int
    width: int
    height: int
    content_hash: str = ""
    dhash: int | None = None
    face_status: str = "unreadable"
    face_box: tuple[float, float, float, float] | None = None
    embedding: Any = field(default=None, repr=False)
    readable: bool = True


@dataclass
class Item:
    asset_id: int
    content_hash: str
    role: Literal["train", "holdout", "rejected"]
    reason: str = ""
    framing: Framing | None = None
    crop: tuple[int, int, int, int] | None = None
    bucket: tuple[int, int] | None = None
    upscale: float | None = None
    caption: str = ""

    def view(self) -> dict[str, Any]:
        out: dict[str, Any] = {"asset_id": self.asset_id, "content_hash": self.content_hash,
                               "role": self.role}
        if self.reason:
            out["reason"] = self.reason
        if self.framing:
            out["framing"] = self.framing
        if self.crop:
            out["crop"] = list(self.crop)
        if self.bucket:
            out["bucket"] = list(self.bucket)
        if self.upscale is not None:
            out["upscale"] = self.upscale
        if self.caption:
            out["caption"] = self.caption
        return out


def buckets(resolution: int, multiple: int = 16) -> list[tuple[int, int]]:
    """Width x height pairs of about `resolution`**2 pixels, multiples of
    `multiple`, from 1:2 portrait to 2:1 landscape."""
    area = resolution * resolution
    out: set[tuple[int, int]] = set()
    for ratio in (1 / 2, 9 / 16, 2 / 3, 3 / 4, 4 / 5, 1, 5 / 4, 4 / 3, 3 / 2, 16 / 9, 2):
        w = round(math.sqrt(area * ratio) / multiple) * multiple
        h = round(math.sqrt(area / ratio) / multiple) * multiple
        out.add((w, h))
    return sorted(out, key=lambda wh: wh[0] / wh[1])


def nearest_bucket(width: int, height: int, options: Sequence[tuple[int, int]]) -> tuple[int, int]:
    aspect = math.log(width / height)
    return min(options, key=lambda wh: abs(math.log(wh[0] / wh[1]) - aspect))


def framing_of(face_box: tuple[float, float, float, float] | None, height: int) -> Framing:
    if not face_box or height <= 0:
        return "full_body"
    share = face_box[3] / height
    if share >= CLOSE_UP_FACE:
        return "close_up"
    if share >= HALF_BODY_FACE:
        return "half_body"
    return "full_body"


def crop_box(width: int, height: int, bucket: tuple[int, int],
             face_box: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    """The largest region of the bucket's aspect inside the image, placed to keep
    the face centred across and in the upper third down. (x, y, w, h)."""
    target = bucket[0] / bucket[1]
    if width / height > target:
        ch, cw = height, max(1, round(height * target))
    else:
        cw, ch = width, max(1, round(width / target))
    if face_box:
        cx = face_box[0] + face_box[2] / 2
        cy = face_box[1] + face_box[3] / 2
    else:
        cx, cy = width / 2, height / 3
    x = int(min(max(cx - cw / 2, 0), width - cw))
    y = int(min(max(cy - ch / 3, 0), height - ch))
    return x, y, cw, ch


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _order_key(seed: int, content_hash: str, asset_id: int) -> str:
    return hashlib.sha256(f"{seed}:{content_hash or asset_id}".encode()).hexdigest()


def same_photo_groups(refs: Sequence[Reference]) -> list[list[int]]:
    """Asset ids grouped where faces are near-identical (`SAME_PHOTO_COSINE`),
    in first-seen order. Embeddings are only read, never stored."""
    vectors = [identity_eval.unit(r.embedding) for r in refs]
    parent = list(range(len(refs)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(refs)):
        for j in range(i + 1, len(refs)):
            if identity_eval.dot(vectors[i], vectors[j]) >= SAME_PHOTO_COSINE:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i, ref in enumerate(refs):
        groups.setdefault(root(i), []).append(ref.asset_id)
    return list(groups.values())


def _holdout(items: dict[int, Item], groups: list[list[int]], count: int,
             seed: int) -> set[int]:
    """At least `count` asset ids, taken a whole same-photo group at a time and
    in turn from each framing, so the evaluation covers every framing the set
    has and no photograph sits on both sides of the split."""
    by_framing: dict[str, list[list[int]]] = {f: [] for f in FRAMINGS}
    for group in groups:
        lead = items[group[0]]
        by_framing[lead.framing or "full_body"].append(group)
    for bucket in by_framing.values():
        bucket.sort(key=lambda g: _order_key(seed, items[g[0]].content_hash, g[0]))
    chosen: list[int] = []
    while len(chosen) < count and any(by_framing.values()):
        for framing in sorted(FRAMINGS, key=lambda f: -len(by_framing[f])):
            if by_framing[framing] and len(chosen) < count:
                chosen += by_framing[framing].pop(0)
    return set(chosen)


@dataclass
class Plan:
    resolution: int
    items: list[Item]
    problems: list[str]

    @property
    def train(self) -> list[Item]:
        return [i for i in self.items if i.role == "train"]

    @property
    def holdout(self) -> list[Item]:
        return [i for i in self.items if i.role == "holdout"]

    @property
    def rejected(self) -> list[Item]:
        return [i for i in self.items if i.role == "rejected"]

    @property
    def usable(self) -> bool:
        return not self.problems

    def view(self) -> dict[str, Any]:
        upscaled = [i.asset_id for i in self.train if i.upscale]
        return {
            "resolution": self.resolution,
            "counts": {"references": len(self.items), "train": len(self.train),
                       "holdout": len(self.holdout), "rejected": len(self.rejected),
                       "upscaled": len(upscaled)},
            "framings": {f: sum(1 for i in self.train if i.framing == f) for f in FRAMINGS},
            "items": [i.view() for i in self.items],
            "problems": list(self.problems),
        }


def plan(refs: Sequence[Reference], *, resolution: int, seed: int,
         holdout_share: float = 0.2, multiple: int = 16) -> Plan:
    items: dict[int, Item] = {}
    usable: list[Reference] = []
    for ref in refs:
        if ref.asset_id in items:
            continue
        item = Item(ref.asset_id, ref.content_hash, "rejected")
        items[ref.asset_id] = item
        if not ref.readable:
            item.reason = "the image could not be read"
        elif ref.face_status != "ok" or ref.embedding is None:
            item.reason = {
                "no_face": "no face was found",
                "multiple_faces": "more than one face; the plan cannot tell which is the character",
                "too_small": "the face is too small to identify",
            }.get(ref.face_status, "the face could not be read")
        else:
            usable.append(ref)

    kept: list[Reference] = []
    for ref in usable:
        twin = next((k for k in kept if ref.content_hash and k.content_hash == ref.content_hash),
                    None)
        if twin is None and ref.dhash is not None:
            twin = next((k for k in kept if k.dhash is not None
                         and hamming(k.dhash, ref.dhash) <= NEAR_DUPLICATE_BITS), None)
        if twin is not None:
            items[ref.asset_id].reason = f"a near duplicate of asset {twin.asset_id}"
            continue
        kept.append(ref)

    if len(kept) >= 4:
        loo = identity_eval.leave_one_out([k.embedding for k in kept])
        median = identity_eval.percentile(loo, 50)
        flagged = set(identity_eval.outliers(loo))
        for index in sorted(flagged):
            items[kept[index].asset_id].reason = (
                f"the face disagrees with the rest of the set (similarity {loo[index]:.3f}, "
                f"set median {median:.3f})")
        kept = [k for i, k in enumerate(kept) if i not in flagged]

    options = buckets(resolution, multiple)
    for ref in kept:
        item = items[ref.asset_id]
        item.role = "train"
        item.framing = framing_of(ref.face_box, ref.height)
        item.bucket = nearest_bucket(ref.width, ref.height, options)
        item.crop = crop_box(ref.width, ref.height, item.bucket, ref.face_box)
        factor = item.bucket[0] / item.crop[2]
        if factor > 1.0 + 1e-6:
            item.upscale = round(factor, 2)

    eligible = [items[r.asset_id] for r in kept]
    count = max(MIN_HOLDOUT, round(len(eligible) * holdout_share))
    problems: list[str] = []
    held_out = _holdout(items, same_photo_groups(kept), count, seed) if kept else set()
    if len(eligible) - len(held_out) < MIN_TRAIN or len(held_out) < MIN_HOLDOUT:
        problems.append(
            f"{len(eligible)} usable references leave {max(0, len(eligible) - len(held_out))} "
            f"to train after holding out {len(held_out)}; training needs at least "
            f"{MIN_TRAIN} to train and {MIN_HOLDOUT} distinct photographs to hold out")
    else:
        for asset_id in held_out:
            held = items[asset_id]
            held.role, held.crop, held.bucket, held.upscale = "holdout", None, None, None
    for item in items.values():
        if item.role == "train" and item.upscale is not None and item.upscale > MAX_UPSCALE:
            item.role = "rejected"
            item.reason = (f"too small for {resolution} px training: it would be enlarged "
                           f"{item.upscale:g}x")
    if not problems and len([i for i in items.values() if i.role == "train"]) < MIN_TRAIN:
        problems.append(f"fewer than {MIN_TRAIN} references are large enough to train at "
                        f"{resolution} px; choose a lower resolution")
    return Plan(resolution, list(items.values()), problems)


def dhash(image: Any) -> int:
    """A 64-bit difference hash of a Pillow image."""
    small = image.convert("L").resize((9, 8))
    pixels = list(small.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            left, right = pixels[row * 9 + col], pixels[row * 9 + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits
