"""Non-secret model settings for a manually configured session host."""
from __future__ import annotations

from .config import Settings, settings

_KNOBS = (
    "qwen_edit_model", "video_model", "hunyuan_video_model", "ltx_video_model",
    "image_lightning_lora", "edit_lightning_lora", "video_lightning_lora",
    "controlnet_model", "preview_every", "fbcache_threshold", "enable_sage_attention",
)


def fields() -> tuple[str, ...]:
    """Every model slot a variant reads, then the other knobs a host job reads."""
    from .generators import variants

    slots = dict.fromkeys(v.setting for v in variants.VARIANTS)
    return (*slots, *(name for name in _KNOBS if name not in slots))


def deploy_env() -> dict[str, str]:
    """The payload as environment: each setting under its own variable name."""
    out = {}
    for name in fields():
        value = getattr(settings, name)
        alias = Settings.model_fields[name].alias or name.upper()
        out[alias] = str(value).lower() if isinstance(value, bool) else str(value)
    return out
