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
