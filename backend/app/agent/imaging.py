"""Pillow-only image work for the agent surface: encode, downsize, lay out, cut.

Nothing here touches the database or the GPU; callers run it in a thread.
"""
from __future__ import annotations

import io
from typing import Any

from PIL import Image

from ..metadata import NATIVE_CHUNK

FORMATS = {"png": ("PNG", ".png", "image/png"), "jpg": ("JPEG", ".jpg", "image/jpeg"),
           "webp": ("WEBP", ".webp", "image/webp")}
_SUFFIXES = {".png": "png", ".jpg": "jpg", ".jpeg": "jpg", ".webp": "webp"}
_GENERATION = ("parameters", NATIVE_CHUNK)
_PROVENANCE = "XML:com.adobe.xmp"
_EXIF_USER_COMMENT = 0x9286


def format_of_suffix(suffix: str) -> str | None:
    return _SUFFIXES.get(suffix.lower())


def has_alpha(image: Image.Image) -> bool:
    if "A" not in image.getbands() and "transparency" not in image.info:
        return False
    low = image.convert("RGBA").getchannel("A").getextrema()[0]
    return isinstance(low, (int, float)) and low < 255


def fit(image: Image.Image, max_px: int | None) -> Image.Image:
    """`image` shrunk so its longer side is at most `max_px`; never enlarged."""
    if max_px is None or max(image.size) <= max_px:
        return image
    out = image.copy()
    out.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return out


_SHEET_FACTOR = 2
_GAP = 4
_BACKGROUND = (32, 32, 32)
_MATTE = (128, 128, 128, 255)


def flat(image: Image.Image) -> Image.Image:
    """RGB, with any transparency laid on neutral grey, as the gallery thumbnails are."""
    if has_alpha(image):
        rgba = image.convert("RGBA")
        base = Image.new("RGBA", rgba.size, _MATTE)
        base.alpha_composite(rgba)
        return base.convert("RGB")
    return image.convert("RGB")


def view_bytes(image: Image.Image) -> tuple[bytes, str]:
    """A view to look at: PNG when it is transparent, otherwise JPEG."""
    buf = io.BytesIO()
    if has_alpha(image):
        image.convert("RGBA").save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "image/png"
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue(), "image/jpeg"


def _font(size: int) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except (AttributeError, ImportError, OSError):
        return ImageFont.load_default()


def sheet_layout(count: int, max_px: int) -> tuple[int, int, int]:
    """(columns, rows, cell side) for `count` cells within `max_px` times the sheet factor."""
    import math

    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    limit = max_px * _SHEET_FACTOR
    cell = min(max_px, (limit - _GAP * (columns + 1)) // columns)
    return columns, rows, cell


def contact_sheet(images: list[Image.Image], labels: list[str],
                  max_px: int) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """A grid of `images` in order, each in a square cell with its label in the
    top-left corner. Returns the sheet and each cell's (x, y, width, height)."""
    from PIL import ImageDraw

    columns, rows, cell = sheet_layout(len(images), max_px)
    sheet = Image.new("RGB", (columns * cell + _GAP * (columns + 1),
                              rows * cell + _GAP * (rows + 1)), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _font(max(12, cell // 12))
    boxes: list[tuple[int, int, int, int]] = []
    for index, (image, label) in enumerate(zip(images, labels, strict=True)):
        x = _GAP + (index % columns) * (cell + _GAP)
        y = _GAP + (index // columns) * (cell + _GAP)
        shown = flat(fit(image, cell))
        sheet.paste(shown, (x + (cell - shown.width) // 2, y + (cell - shown.height) // 2))
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        pad = max(3, (bottom - top) // 4)
        draw.rectangle((x, y, x + right - left + 2 * pad, y + bottom - top + 2 * pad),
                       fill=(0, 0, 0))
        draw.text((x + pad - left, y + pad - top), label, font=font, fill=(255, 255, 255))
        boxes.append((x, y, cell, cell))
    return sheet, boxes


_TURNS = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
          270: Image.Transpose.ROTATE_90}
_FLIPS = {"horizontal": Image.Transpose.FLIP_LEFT_RIGHT,
          "vertical": Image.Transpose.FLIP_TOP_BOTTOM}


def crop_box(crop: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = size
    x0, y0, x1, y1 = crop
    return (round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height))


def transform(image: Image.Image, *, box: tuple[int, int, int, int] | None, rotate: int,
              flip: str | None, size: tuple[int, int] | None) -> Image.Image:
    """Crop to `box`, then rotate clockwise and flip, then resize to `size`."""
    out = image.crop(box) if box is not None else image.copy()
    if rotate:
        out = out.transpose(_TURNS[rotate])
    if flip is not None:
        out = out.transpose(_FLIPS[flip])
    if size is not None and size != out.size:
        out = out.resize(size, Image.Resampling.LANCZOS)
    return out


def generation_text(image: Image.Image) -> dict[str, str]:
    """The text chunks a stored PNG carries that matter for export."""
    found: dict[Any, Any] = dict(getattr(image, "text", None) or image.info)
    return {key: value for key, value in found.items()
            if key in (*_GENERATION, _PROVENANCE) and isinstance(value, str)}


def carries_generation(info: dict[str, Any]) -> bool:
    return any(key in info for key in _GENERATION)


def encode(image: Image.Image, fmt: str, text: dict[str, str], *, generation: bool,
           provenance: bool) -> bytes:
    """`image` as `fmt` bytes, carrying the generation and provenance text the
    privacy settings allow. A JPEG has no alpha, so transparency is laid on white."""
    pillow, _suffix, _mime = FORMATS[fmt]
    kept = {key: value for key, value in text.items()
            if (key in _GENERATION and generation) or (key == _PROVENANCE and provenance)}
    buf = io.BytesIO()
    if fmt == "png":
        from PIL.PngImagePlugin import PngInfo

        info = PngInfo()
        for key, value in kept.items():
            info.add_text(key, value)
        image.save(buf, format=pillow, pnginfo=info if kept else None)
        return buf.getvalue()
    options: dict[str, Any] = {"quality": 92}
    if fmt == "jpg":
        if has_alpha(image):
            flat = Image.new("RGB", image.size, (255, 255, 255))
            flat.paste(image.convert("RGBA"), mask=image.convert("RGBA").getchannel("A"))
            image = flat
        image = image.convert("RGB")
    else:
        image = image.convert("RGBA" if has_alpha(image) else "RGB")
    if "parameters" in kept:
        exif = Image.Exif()
        exif[_EXIF_USER_COMMENT] = b"ASCII\x00\x00\x00" + kept["parameters"].encode("utf-8")
        options["exif"] = exif
    if _PROVENANCE in kept:
        options["xmp"] = kept[_PROVENANCE].encode("utf-8")
    image.save(buf, format=pillow, **options)
    return buf.getvalue()
