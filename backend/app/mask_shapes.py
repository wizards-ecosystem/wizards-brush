"""Masks drawn from a shape instead of painted.

A box, an ellipse or a polygon in fractions of the target image becomes an
ordinary `mask` asset at the target's size, white where it should change. The
stored asset id is what a turn records and a job replays; the shape is kept
only as the account of how the mask was made.
"""
from __future__ import annotations

from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from .problems import RequestError

GENERATOR = "mask"
DEFAULT_FEATHER = 0.01
MAX_POINTS = 64
SHAPES = ("box", "ellipse", "polygon")


class MaskShape(BaseModel):
    """One of box, ellipse or polygon, in fractions 0..1 of the target from its top-left."""
    model_config = ConfigDict(extra="forbid")

    box: list[float] | None = Field(default=None, min_length=4, max_length=4,
                                    description="[x0, y0, x1, y1]")
    ellipse: list[float] | None = Field(default=None, min_length=4, max_length=4,
                                        description="[x0, y0, x1, y1], the bounding box")
    polygon: list[list[float]] | None = Field(default=None, min_length=3,
                                              max_length=MAX_POINTS,
                                              description="[[x, y], ...]")
    feather: float = Field(default=DEFAULT_FEATHER, ge=0, le=0.25, allow_inf_nan=False,
                           description="Edge softness as a fraction of the shorter side.")
    invert: bool = Field(default=False, description="Change everything outside the shape.")

    def kind(self) -> str:
        return next(name for name in SHAPES if getattr(self, name) is not None)

    def account(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class Resolved(NamedTuple):
    """A mask input after any shape was drawn.

    `asset_id` is the stored mask, or the id that was given. A shape that was
    drawn but not stored (a dry run) leaves it None; `account` then says what
    would be stored.
    """
    asset_id: int | None
    account: dict[str, Any] | None = None


def _bad(message: str, field: str, code: str = "invalid_mask") -> RequestError:
    return RequestError(400, message, code=code, field=field,
                        suggestions=["Give coordinates as fractions 0..1 of the image, from "
                                     "its top-left: {box: [x0, y0, x1, y1]}."])


def check(shape: MaskShape, field: str) -> None:
    """Refuse a shape that is missing, doubled, out of range or has no area."""
    given = [name for name in SHAPES if getattr(shape, name) is not None]
    if len(given) != 1:
        raise _bad(f"{field} needs exactly one of box, ellipse or polygon", field,
                   code="invalid_request")
    name = given[0]
    where = f"{field}.{name}"
    points: list[tuple[float, float]]
    if name == "polygon":
        assert shape.polygon is not None
        if any(len(point) != 2 for point in shape.polygon):
            raise _bad(f"{where}: each point is [x, y]", where, code="invalid_request")
        points = [(float(x), float(y)) for x, y in shape.polygon]
    else:
        values = getattr(shape, name)
        points = [(float(values[0]), float(values[1])), (float(values[2]), float(values[3]))]
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise _bad(f"{where}: coordinates are fractions from 0 to 1; got [{x}, {y}]",
                       where, code="out_of_range")
    if name == "polygon":
        area = 0.0
        for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
            area += ax * by - bx * ay
        if abs(area) / 2 <= 0.0:
            raise _bad(f"{where} encloses no area", where)
    else:
        (x0, y0), (x1, y1) = points
        if x1 <= x0 or y1 <= y0:
            raise _bad(f"{where} needs x0 < x1 and y0 < y1; got {getattr(shape, name)}", where)


def rasterise(shape: MaskShape, size: tuple[int, int], field: str = "mask") -> Any:
    """The shape as a single-channel image of `size`, white inside (outside when inverted)."""
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    check(shape, field)
    width, height = size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    name = shape.kind()
    if name == "polygon":
        assert shape.polygon is not None
        draw.polygon([(x * width, y * height) for x, y in shape.polygon], fill=255)
    else:
        x0, y0, x1, y1 = getattr(shape, name)
        box = (round(x0 * width), round(y0 * height), round(x1 * width) - 1,
               round(y1 * height) - 1)
        if box[2] < box[0] or box[3] < box[1]:
            raise _bad(f"{field}.{name} is smaller than one pixel on a {width}x{height} image",
                       f"{field}.{name}")
        if name == "box":
            draw.rectangle(box, fill=255)
        else:
            draw.ellipse(box, fill=255)
    radius = shape.feather * min(width, height)
    if radius >= 0.5:
        mask = mask.filter(ImageFilter.GaussianBlur(radius))
    if shape.invert:
        mask = ImageOps.invert(mask)
    if mask.getbbox() is None:
        raise _bad(f"{field} covers nothing on a {width}x{height} image", field)
    return mask


def white_fraction(mask: Any) -> float:
    histogram = mask.histogram()
    return round(sum(histogram[128:]) / max(1, mask.width * mask.height), 4)


def resolve(value: int | MaskShape | None, target: int | None, *, field: str,
            target_field: str, persist: bool) -> Resolved:
    """A mask asset id for `value`. A shape is drawn at the target's size and,
    with `persist`, stored as a mask asset whose source is the target."""
    from . import db

    if not isinstance(value, MaskShape):
        return Resolved(value)
    if target is None:
        raise RequestError(400, f"a shape in {field} is drawn on the target; {target_field} "
                                "is missing", code="missing_input", field=target_field)
    source = db.get_asset(target)
    if source is None or source.kind != "image" or not source.width or not source.height:
        raise RequestError(404, f"{target_field}: asset {target} is not a gallery image",
                           code="not_found", field=target_field)
    mask = rasterise(value, (int(source.width), int(source.height)), field)
    account: dict[str, Any] = {"shape": value.account(), "width": mask.width,
                               "height": mask.height, "white_fraction": white_fraction(mask),
                               "source_asset_id": target, "asset_id": None}
    if not persist:
        return Resolved(None, account)
    asset_id = store(mask, value, target)
    return Resolved(asset_id, {**account, "asset_id": asset_id})


def store(mask: Any, shape: MaskShape, target: int) -> int:
    from . import db
    from .models import AssetKind
    from .utils.io import save_image

    saved = save_image(mask, "mask")
    meta = {"mask": {"source": "shape", "shape": shape.account(), "source_asset_id": target}}
    asset = db.add_asset(AssetKind.image.value, saved.path, thumb=saved.thumb,
                         width=saved.width, height=saved.height, generator=GENERATOR,
                         meta=meta, content_hash=saved.content_hash,
                         size_bytes=saved.size_bytes, mime_type="image/png")
    assert asset.id is not None
    return int(asset.id)


def discard(asset_id: int) -> None:
    """Remove a mask stored for a request that was then refused."""
    from . import db

    db.delete_assets([asset_id])
    db.purge_deleted([asset_id])
