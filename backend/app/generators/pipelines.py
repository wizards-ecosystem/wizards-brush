"""The large-model pipelines: Qwen-Image and its slots, Qwen-Image-Edit, and video.

These checkpoints are 20-58 GB, so they are loaded whole as one Diffusers
pipeline rather than as components in the local store, and one of them is
resident at a time: loading another evicts the first. Loading also claims the
device from the component store (`base.claim_device`), and the store claims it
back before its own loads, so the two never hold the card together.

Every load is preceded by `plan()`, which sizes the model from its safetensors
headers and either places it on the GPU, offloads it (and says so in a job
warning), or refuses before any download, naming what it needs and what the
device has.

Runs in-process on whichever machine executes the job, under `GPU_LOCK`.
Heavy imports stay inside functions.
"""
from __future__ import annotations

import contextlib
import gc
import inspect
import io
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from .. import log
from ..config import settings
from ..model_sources import revision_for
from .base import GPU_LOCK, LoadReporter, res_for, setup_hf_env

logger = log.get("pipelines")

GIB = 1024 ** 3
HEADROOM = GIB
LTX_MIN_FREE_GB = 60

HIDREAM_CODE_REV = "2c2d29ff729e48f33e41f49edfdbd81d5ac103b4"
# HiDream-O1's official runner is pinned to one commit and reaches into
# transformers' internals, so it runs on a window of the stack, not a floor.
# Advertising the slot outside that window meant the UI offered a model whose
# every job failed in the first second - measured twice: torch 2.8 was too old
# (2026-09-26), and transformers 5 removed the "default" rotary-embedding init
# the runner looks up (`KeyError: 'default'`, 2026-10-11).
HIDREAM_MIN_TORCH = (2, 10)
HIDREAM_MAX_TRANSFORMERS = (4, 99)

ProgressCb = Callable[..., None]
Placement = Literal["gpu", "offload"]


# ---- which models -----------------------------------------------------------------------
def image_model_for(variant: str | None) -> str:
    """Repo id for a remote-lane image variant, falling back to its primary slot."""
    from . import variants

    return variants.resolve(variant, lane="colab")


def image_variant_name(variant: str | None) -> str:
    from . import variants

    return variants.get(variant, lane="colab").name


def video_model_for(engine: str) -> str:
    return {"hunyuan": settings.hunyuan_video_model,
            "ltx": settings.ltx_video_model}.get(engine, settings.video_model) or ""


def hidream_code_dir() -> Path:
    return settings.models_path / "tools" / "hidream-o1"


# ---- what this install can do ---------------------------------------------------------
def _version_tuple(version: str) -> tuple[int, int] | None:
    """Major and minor of a version string such as "2.8.0+cu128"; None if unreadable."""
    try:
        major, minor = (int(part) for part in version.split("+", 1)[0].split(".")[:2])
    except ValueError:
        return None
    return major, minor


def torch_at_least(version: str, minimum: tuple[int, int]) -> bool:
    parts = _version_tuple(version)
    return parts is not None and parts >= minimum


def hidream_stack_ok(torch_version: str, transformers_version: str) -> bool:
    """Whether the pinned HiDream runner can run on this torch and transformers."""
    parts = _version_tuple(transformers_version)
    return (torch_at_least(torch_version, HIDREAM_MIN_TORCH)
            and parts is not None and parts <= HIDREAM_MAX_TRANSFORMERS)


def _installed(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def hidream_supported() -> bool:
    """Whether this install can serve the HiDream slot, read without importing torch."""
    if not settings.a100_image_model_hidream:
        return False
    return hidream_stack_ok(_installed("torch"), _installed("transformers"))


_FLF2V: dict[str, bool] = {}


def supports_flf2v(model: str) -> bool:
    """Does this video model actually use a last frame?

    Signature presence is not enough: WanImageToVideoPipeline.__call__ accepts
    `last_image` on every Wan model, and Wan 2.2 TI2V-5B drops it internally.
    Measured: the same seed with and without a last frame produced
    pixel-identical video. The real requirement is an `image_encoder`
    component, read from model_index.json before any weights load. A session
    host may fetch that file; a client reads only its cache.
    """
    if not model:
        return False
    if model in _FLF2V:
        return _FLF2V[model]
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model, "model_index.json", token=settings.hf_token or None,
                               cache_dir=str(settings.hf_hub_path), revision=revision_for(model),
                               local_files_only=not settings.session_host)
        ok = "image_encoder" in json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — unknown means "do not offer it"
        return False
    _FLF2V[model] = ok
    return ok


def features() -> list[str]:
    """What these pipelines can do on this install, as the registry gates controls.

    A session host reports this in its health, and the client gates forms on it
    while that host is connected.
    """
    out = ["edit_inpaint"]
    if supports_flf2v(settings.video_model):
        out.append("flf2v")
    if settings.image_lightning_lora:
        out.append("speed_image")
    if settings.edit_lightning_lora:
        out.append("speed_edit")
    if settings.video_lightning_lora:
        out.append("speed_video")
    if settings.hunyuan_video_model:
        out.append("hunyuan")
    if settings.ltx_video_model:
        out.append("ltx")
    if settings.a100_image_model_alt:
        out.append("image_alt")
    if hidream_supported():
        out.append("image_hidream")
    return out


def model_slots() -> dict[str, str]:
    """Configured repo per slot, so a client can tell what a host would load."""
    from . import variants

    slots = {f"image:{v.name}": variants.repo_of(v) for v in variants.available("colab")}
    slots.update({"edit": settings.qwen_edit_model, "video:wan": settings.video_model,
                  "video:hunyuan": settings.hunyuan_video_model,
                  "video:ltx": settings.ltx_video_model})
    return {k: v for k, v in slots.items() if v}


# ---- sizing -------------------------------------------------------------------------------
_VARIANT_FILE = re.compile(r"\.(fp16|fp32|bf16|fp8|int8)(-\d+-of-\d+)?\.(safetensors|bin)$")
_WEIGHT_SUFFIXES = (".safetensors", ".bin")
_FLOAT_DTYPES = {"F64", "F32", "F16", "BF16"}


@dataclass(frozen=True)
class Weights:
    """Resident bytes per component and source bytes still to download.

    Quantized streaming loads also name their host and device loading peaks;
    ordinary bf16 pipelines are assembled whole in host RAM.
    """
    components: Mapping[str, int]
    download: int
    host_peak: int | None = None
    load_peak: int | None = None

    @property
    def total(self) -> int:
        return sum(self.components.values())

    @property
    def largest(self) -> int:
        return max(self.components.values(), default=0)


def _chosen(names: Iterable[str]) -> list[str]:
    """The weight files a bf16 load reads: per folder, safetensors over .bin and
    the plain file over a dtype variant of it."""
    by_dir: dict[str, list[str]] = {}
    for name in names:
        if name.endswith(_WEIGHT_SUFFIXES):
            by_dir.setdefault(name.rsplit("/", 1)[0] if "/" in name else "", []).append(name)
    out: list[str] = []
    for files in by_dir.values():
        safe = [f for f in files if f.endswith(".safetensors")] or files
        plain = [f for f in safe if not _VARIANT_FILE.search(f)] or safe
        out.extend(plain)
    return out


def _load_bytes(dtype_counts: Mapping[str, int]) -> int:
    """Bytes once loaded in bf16: float tensors at 2 bytes, others as stored."""
    from ..engine.weights import _DTYPE_BYTES

    return sum(count * (2 if dtype in _FLOAT_DTYPES else _DTYPE_BYTES.get(dtype, 2))
               for dtype, count in dtype_counts.items())


def _local_snapshot(repo: str) -> Path | None:
    root = settings.hf_hub_path / f"models--{repo.replace('/', '--')}" / "snapshots"
    revision = revision_for(repo)
    if revision and (root / revision).is_dir():
        return root / revision
    if not root.is_dir():
        return None
    snaps = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime,
                   reverse=True)
    return snaps[0] if snaps else None


def _cached_weights(snapshot: Path) -> Weights | None:
    from ..engine.weights import read_header

    names = [p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*")
             if p.is_file() or p.is_symlink()]
    components: dict[str, int] = {}
    for name in _chosen(names):
        path = snapshot / name
        try:
            if name.endswith(".safetensors"):
                counts: dict[str, int] = {}
                for t in read_header(path):
                    counts[t.dtype] = counts.get(t.dtype, 0) + t.params
                size = _load_bytes(counts)
            else:
                size = path.resolve().stat().st_size
        except (OSError, ValueError):
            return None
        part = name.split("/", 1)[0] if "/" in name else ""
        components[part] = components.get(part, 0) + size
    return Weights(components, 0) if components else None


def _hub_weights(repo: str) -> Weights | None:
    """Sizes from the Hub's file listing and safetensors headers, without the weights."""
    from huggingface_hub import HfApi

    api = HfApi(token=settings.hf_token or None)
    revision = revision_for(repo)
    info = api.model_info(repo, revision=revision, files_metadata=True)
    sizes = {s.rfilename: int(s.size or 0) for s in info.siblings or []}
    components: dict[str, int] = {}
    download = 0
    for name in _chosen(sizes):
        download += sizes[name]
        size = sizes[name]
        if name.endswith(".safetensors"):
            with contextlib.suppress(Exception):
                meta = api.parse_safetensors_file_metadata(repo, name, revision=revision)
                size = _load_bytes(dict(meta.parameter_count.items()))
        part = name.split("/", 1)[0] if "/" in name else ""
        components[part] = components.get(part, 0) + size
    return Weights(components, download) if components else None


def _complete(snapshot: Path) -> bool:
    """Whether a cached snapshot holds a whole pipeline: its `model_index.json`,
    a folder for every component it names, weights in every folder that has a
    model config, and every shard a safetensors index lists. A snapshot that
    holds only `model_index.json` (read to judge capabilities) is not a model."""
    try:
        index = json.loads((snapshot / "model_index.json").read_text())
        if not isinstance(index, dict) or not index:
            return False
        for name, value in index.items():
            if name.startswith("_") or not isinstance(value, list) or None in value:
                continue
            folder = snapshot / name
            files = [p.name for p in folder.iterdir() if p.is_file()]
            if "config.json" in files and not any(f.endswith(_WEIGHT_SUFFIXES) for f in files):
                return False
            for shard_index in folder.glob("*.safetensors.index.json"):
                shards = set(json.loads(shard_index.read_text())["weight_map"].values())
                if not shards or any(not (folder / shard).is_file() for shard in shards):
                    return False
        return True
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return False


def weights(repo: str) -> Weights | None:
    """The model's size: from its headers when the whole pipeline is cached,
    else from the Hub's file metadata, before anything is downloaded.

    None only for a cached model whose sizes cannot be read, which loads with a
    warning. A model that is not cached and cannot be sized is refused: loading
    it would start a download whose size nobody checked.
    """
    snapshot = _local_snapshot(repo)
    cached = snapshot is not None and _complete(snapshot)
    if cached and snapshot is not None and (found := _cached_weights(snapshot)) is not None:
        return found
    try:
        found = _hub_weights(repo)
    except Exception as error:  # noqa: BLE001 — offline, gated or unknown: cannot size
        if cached:
            logger.info("could not size %s from the Hub: %s", repo, error)
            return None
        reason = (str(error).strip().splitlines() or [type(error).__name__])[0][:200]
        raise DoesNotFit(f"{repo} is not in the model cache and the Hub could not be reached "
                         f"to size it ({reason}), so it was not downloaded.") from None
    if found is None and not cached:
        raise DoesNotFit(f"{repo} is not in the model cache and the Hub lists no weights for "
                         "it, so it was not downloaded.")
    return found


_EDIT_BF16 = ("img_in", "txt_in", "time_text_embed", "transformer_blocks.0.img_mod",
              "norm_out", "proj_out")


def _quantized_edit_weights(repo: str) -> Weights:
    from ..engine.weights import Tensor, device_bytes, read_header

    snapshot = _local_snapshot(repo)
    headers: dict[str, list[Tensor]] = {}
    cached = snapshot is not None and _complete(snapshot)
    try:
        if cached and snapshot is not None:
            sizes = {p.relative_to(snapshot).as_posix(): p.stat().st_size
                     for p in snapshot.rglob("*") if p.is_file()}
            for name in _chosen(sizes):
                if not name.endswith(".safetensors"):
                    raise ValueError("a component has no safetensors headers")
                headers[name] = read_header(snapshot / name)
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=settings.hf_token or None)
            revision = revision_for(repo)
            info = api.model_info(repo, revision=revision, files_metadata=True)
            sizes = {s.rfilename: int(s.size or 0) for s in info.siblings or []}
            for name in _chosen(sizes):
                if not name.endswith(".safetensors"):
                    raise ValueError("a component has no safetensors headers")
                meta = api.parse_safetensors_file_metadata(repo, name, revision=revision)
                headers[name] = [Tensor(key, value.dtype, tuple(value.shape), value.data_offsets)
                                 for key, value in meta.tensors.items()]
        components: dict[str, int] = {}
        shard_peak, tensor_peak = 0, 0
        for name, tensors in headers.items():
            if not tensors:
                raise ValueError("a component's safetensors header is empty")
            part = name.split("/", 1)[0]
            quantized = part in {"transformer", "text_encoder"}
            keep = tuple(f"{key}." for key in _EDIT_BF16) if part == "transformer" else ()
            size = sum(device_bytes([tensor], "4bit" if quantized and
                                    not tensor.name.startswith(keep) and
                                    tensor.dtype in _FLOAT_DTYPES and
                                    not tensor.name.endswith("lm_head.weight") else "none")
                       for tensor in tensors)
            components[part] = components.get(part, 0) + size
            shard_peak = max(shard_peak, sizes[name], device_bytes(tensors, "none"),
                             max(t.offsets[1] for t in tensors))
            if quantized:
                tensor_peak = max(tensor_peak, max(device_bytes([t], "none") for t in tensors))
        if not {"transformer", "text_encoder"} <= components.keys():
            raise ValueError("transformer and text_encoder headers are required")
    except Exception as error:  # noqa: BLE001
        reason = (str(error).strip().splitlines() or [type(error).__name__])[0][:200]
        raise DoesNotFit(f"{repo} could not be sized for NF4 from safetensors headers "
                         f"({reason}); no quantized load was attempted.") from None
    total = sum(components.values())
    download = sum(max(sizes[name], max(t.offsets[1] for t in tensors))
                   for name, tensors in headers.items())
    return Weights(components, 0 if cached else download,
                   host_peak=total + shard_peak, load_peak=total + tensor_peak)


@dataclass(frozen=True)
class Device:
    """Memory a load may use: GPU memory free once everything this process holds
    is evicted, and host RAM available now. None where it cannot be read."""
    cuda: bool
    vram: int | None
    host_ram: int | None
    disk: int | None


def device_memory() -> Device:
    from .vram import allocated_bytes, free_host_ram_bytes, free_model_disk_bytes, free_vram_bytes

    free = free_vram_bytes()
    cuda = free is not None
    return Device(cuda, (free + allocated_bytes()) if free is not None else None,
                  free_host_ram_bytes(), free_model_disk_bytes())


class DoesNotFit(RuntimeError):
    """Refused before any download or load, naming the need and what the device has."""

    refusal = True


def _gb(n: int | None) -> str:
    return "unknown" if n is None else f"{n / GIB:.1f} GiB"


@dataclass
class Plan:
    placement: Placement
    warnings: list[str] = field(default_factory=list)
    quantization: Literal["none", "4bit"] = "none"
    resident_bytes: int = 0


def plan(repo: str, *, working: int, offloadable: bool = True, preencode: bool = False,
         sizes: Weights | None = None, device: Device | None = None) -> Plan:
    """Where `repo` loads on this device, or DoesNotFit.

    On the GPU when its weights plus `working` plus 1 GiB fit the free memory;
    with Diffusers model offload when its largest component plus `working` fits
    there. For edits the VAE encodes references before denoising and stays on
    the device alongside the transformer. The host peak defaults to the full bf16
    pipeline. A streamed quantized load checks its transient device peak before
    offload too. A cached model whose size cannot be read loads with a warning that
    it was not sized; an uncached one is sized from the Hub or refused.
    `LOCAL_OFFLOAD` on forces offload and off forbids it.
    """
    device = device if device is not None else device_memory()
    if not device.cuda:
        raise DoesNotFit(f"{repo} needs a CUDA GPU and this device has none.")
    sizes = sizes if sizes is not None else weights(repo)
    mode = str(settings.local_offload)
    if sizes is None:
        return Plan("offload" if mode == "on" and offloadable else "gpu",
                    [f"{repo} could not be sized before loading; it was loaded without a "
                     "fit check."])
    if sizes.download and device.disk is not None and \
            sizes.download + GIB > device.disk:
        raise DoesNotFit(f"{repo} needs {_gb(sizes.download)} of disk to download and this "
                         f"device has {_gb(device.disk)} free.")
    on_gpu = sizes.total + working + HEADROOM
    resident = sizes.largest
    if preencode:
        resident = sizes.components.get("vae", 0) + max(
            (size for key, size in sizes.components.items() if key != "vae"), default=0)
    offloaded = resident + working + HEADROOM
    from .vram import HOST_SAFETY

    host_need = int((sizes.host_peak if sizes.host_peak is not None else sizes.total)
                    * HOST_SAFETY)
    host_fits = device.host_ram is None or host_need <= device.host_ram
    vram = device.vram
    if sizes.load_peak is not None and (vram is None or sizes.load_peak + HEADROOM > vram):
        raise DoesNotFit(f"{repo} needs {_gb(sizes.load_peak + HEADROOM)} of GPU memory "
                         f"while loading before model offload; this device has {_gb(vram)}.")
    if mode != "on" and vram is not None and on_gpu <= vram and host_fits:
        return Plan("gpu", resident_bytes=sizes.total)
    if offloadable and mode != "off" and vram is not None and offloaded <= vram and host_fits:
        return Plan("offload", [f"{repo} needs {_gb(on_gpu)} of GPU memory and "
                                f"{_gb(vram)} is free, so it ran with model offload (slower)."],
                    resident_bytes=resident)
    if mode == "on" and vram is None:
        return Plan("offload")
    if not host_fits and vram is not None and (on_gpu <= vram or offloaded <= vram):
        raise DoesNotFit(f"{repo} loads through host RAM and needs {_gb(host_need)} of it; "
                         f"this device has {_gb(device.host_ram)} of host RAM available.")
    options = f"{_gb(on_gpu)} of GPU memory"
    if offloadable and mode != "off":
        options += (f", or {_gb(offloaded)} of GPU memory and {_gb(host_need)} of host RAM "
                    "offloaded")
    raise DoesNotFit(f"{repo} needs {options}; this device has {_gb(vram)} of GPU memory "
                     f"and {_gb(device.host_ram)} of host RAM available.")


def _edit_plan(repo: str, *, working: int) -> Plan:
    device = device_memory()
    try:
        return plan(repo, working=working, device=device, preencode=True)
    except DoesNotFit:
        if not device.cuda or settings.local_quant not in {"4bit", "nunchaku"}:
            raise
    sizes = _quantized_edit_weights(repo)
    decided = plan(repo, working=working, sizes=sizes, device=device, preencode=True)
    decided.quantization = "4bit"
    decided.warnings.append(
        f"{repo} ran with bitsandbytes NF4 on transformer blocks and text_encoder, bf16 on "
        f"other weights, placement={decided.placement}; bf16 did not fit this device.")
    return decided


# ---- resident pipelines -------------------------------------------------------------------
_PIPES: dict[str, Any] = {"image": None, "image_variant": None, "edit": None,
                          "edit_inpaint": None, "video": None, "video_mode": None,
                          "video_engine": None, "image_speed": False, "edit_speed": False,
                          "video_speed": False, "edit_warnings": [], "edit_quantization": "none",
                          "edit_resident_bytes": 0}
_RESIDENT_KEYS = ("image", "edit", "video")
_NF4_SPEED_REFUSAL = ("Speed mode is unavailable with the NF4 edit fallback: Lightning's "
                      "additional memory is not included in its fit check. Turn speed mode off.")


def resident_models() -> tuple[str, ...]:
    out: list[str] = []
    if _PIPES["image"] is not None:
        out.append(image_model_for(_PIPES["image_variant"]))
    if _PIPES["edit"] is not None:
        out.append(settings.qwen_edit_model)
    if _PIPES["video"] is not None:
        out.append(video_model_for(str(_PIPES["video_engine"] or "wan")))
    return tuple(out)


def resident_image_variant() -> str | None:
    return _PIPES["image_variant"] if _PIPES["image"] is not None else None


def free_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _vram_line(stage: str) -> None:
    import torch

    if not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    logger.info("vram after %s: %.1f GiB allocated, %.1f GiB reserved, %.1f/%.1f GiB in use",
                stage, torch.cuda.memory_allocated() / GIB, torch.cuda.memory_reserved() / GIB,
                (total - free) / GIB, total / GIB)


def evict() -> None:
    """Drop every resident large pipeline. A no-op, and torch-free, when none is."""
    if not any(_PIPES[k] is not None for k in _RESIDENT_KEYS) and not _PIPES["edit_inpaint"]:
        return
    _PIPES.update(image=None, image_variant=None, edit=None, edit_inpaint=None,
                  video=None, video_mode=None, video_engine=None, edit_warnings=[],
                  edit_quantization="none", edit_resident_bytes=0)
    free_memory()
    _vram_line("evict")
    import torch

    left = torch.cuda.memory_allocated() / GIB if torch.cuda.is_available() else 0.0
    if left > 1.0:
        # Said now, by name: otherwise the symptom is an OOM on the next model
        # that cannot be read back to its cause.
        logger.warning("%.1f GiB still allocated after evicting every pipeline: something "
                       "else holds a reference to the old model", left)


def _claim(repo: str, *, working: int, offloadable: bool = True,
           warnings: list[str] | None = None, report: LoadReporter | None = None,
           prepared: Plan | None = None) -> Placement:
    """Plan `repo`, then free the device for it: the store's components and any
    resident large pipeline. Refuses before freeing anything."""
    from .base import claim_device

    if report is not None:
        report.stage("planning", repo)
    decided = prepared or plan(repo, working=working, offloadable=offloadable)
    if warnings is not None:
        warnings.extend(decided.warnings)
    claim_device("pipelines")
    evict()
    setup_hf_env()
    if report is not None:
        report.stage("loading", repo, placement=decided.placement)
    return decided.placement


def _place(pipe: Any, placement: Placement) -> None:
    if placement == "offload":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")


def _hub(repo: str) -> dict[str, Any]:
    return {"cache_dir": str(settings.hf_hub_path), "revision": revision_for(repo),
            "token": settings.hf_token or None}


# ---- optional speedups (never fatal) ------------------------------------------------------
def _try_fbcache(pipe: Any) -> None:
    if settings.fbcache_threshold <= 0:
        return
    try:
        from diffusers.hooks import FirstBlockCacheConfig

        pipe.transformer.enable_cache(FirstBlockCacheConfig(threshold=settings.fbcache_threshold))
    except Exception as e:  # noqa: BLE001
        logger.info("first-block cache unavailable: %s", e)


def _try_sage(pipe: Any) -> None:
    if not settings.enable_sage_attention:
        return
    try:
        pipe.transformer.set_attention_backend("sage")
    except Exception as e:  # noqa: BLE001
        logger.info("SageAttention unavailable: %s", e)


def pick_lightning_weight(files: Iterable[str], kind: str) -> str | None:
    """Choose which file in a Lightning repo belongs to this pipeline.

    The lightx2v repos hold 4- and 8-step variants, bf16 and fp32 weights, and
    sometimes full fp8 checkpoints that are not LoRAs at all, and
    load_lora_weights() without a weight_name picks an arbitrary file. Exclude
    full checkpoints, match the Edit/base split against the pipeline, then
    prefer bf16, the 4-step variant (speed requests are clamped to 4 steps), and
    the highest version. None when nothing matches.
    """
    want_edit = kind == "edit"
    candidates = [f for f in files if f.endswith(".safetensors") and "lightning" in f.lower()
                  and ("edit" in f.lower()) == want_edit]
    if not candidates:
        return None

    def rank(name: str) -> tuple[bool, bool, float]:
        low = name.lower()
        version = 0.0
        for token in low.replace("-", " ").replace("/", " ").split():
            if token.startswith("v") and token[1:].replace(".", "", 1).isdigit():
                version = max(version, float(token[1:]))
        return "bf16" in low, "4steps" in low, version

    return max(candidates, key=rank)


def _try_lightning(pipe: Any, repo: str, kind: str) -> bool:
    """Load a Lightning distill LoRA once per pipe, disabled until a request asks."""
    if not repo:
        return False
    try:
        from huggingface_hub import HfApi

        weight = pick_lightning_weight(
            HfApi(token=settings.hf_token or None).list_repo_files(
                repo, revision=revision_for(repo)), kind)
    except Exception as e:  # noqa: BLE001 — listing is a convenience, never fatal
        logger.info("could not list %s (%s); letting diffusers choose", repo, e)
        weight = None
    if weight is None:
        logger.warning("no %s Lightning weight matched in %s; diffusers will pick one, which "
                       "may be the wrong adapter", kind, repo)
    try:
        extra = {"weight_name": weight} if weight else {}
        pipe.load_lora_weights(repo, adapter_name="lightning", cache_dir=str(settings.hf_hub_path),
                               revision=revision_for(repo), **extra)
        pipe.disable_lora()
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("Lightning LoRA unavailable (%s): %s", repo, e)
        return False


def _require_speed(kind: str) -> None:
    """Refuse a speed request the pipe cannot honour.

    The builders clamp steps to 4 and CFG to 1.0 before a speed request, which
    only makes sense with a Lightning LoRA active; without one a non-distilled
    model runs 4 steps and returns noise with no error anywhere.
    """
    if kind == "edit" and _PIPES["edit_quantization"] == "4bit":
        raise DoesNotFit(_NF4_SPEED_REFUSAL)
    if not _PIPES.get(f"{kind}_speed"):
        setting = {"video": "VIDEO", "edit": "EDIT"}.get(kind, "IMAGE")
        raise RuntimeError(f"Speed mode was requested but no Lightning LoRA is loaded for the "
                           f"{kind} pipeline. Set {setting}_LIGHTNING_LORA, or turn speed "
                           "mode off.")


def _set_speed(pipe: Any, on: bool) -> None:
    with contextlib.suppress(Exception):
        if on:
            pipe.set_adapters(["lightning"])
            pipe.enable_lora()
        else:
            pipe.disable_lora()


def _tune_scheduler(pipe: Any) -> None:
    """Give an SDXL checkpoint the sampler it was tuned for.

    SDXL repos ship EulerDiscreteScheduler, but community checkpoints are tuned
    on DPM++ 2M SDE Karras (published at 30 steps, CFG 2.5-4.5); the shipped
    default is quietly worse. Only SDXL: Qwen-Image, Flux and Wan ship
    flow-matching schedulers that are part of how they were trained, and
    swapping those breaks them.
    """
    if "StableDiffusionXL" not in type(pipe).__name__:
        return
    try:
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, algorithm_type="sde-dpmsolver++", use_karras_sigmas=True)
    except Exception as e:  # noqa: BLE001 — the shipped scheduler still generates
        logger.info("keeping %s (%s)", type(pipe.scheduler).__name__, e)


# ---- HiDream -----------------------------------------------------------------------------
class _HiDreamResult:
    def __init__(self, image: Image.Image) -> None:
        self.images = [image]


class _HiDreamPipe:
    """Adapter from the official Pixel-DiT runner to a pipeline call."""

    def __init__(self, model: Any, processor: Any, generate_image: Any) -> None:
        self.model = model
        self.processor = processor
        self.generate_image = generate_image
        self._interrupt = False

    def disable_lora(self) -> None:
        return None

    def __call__(self, prompt: str, num_inference_steps: int = 50, width: int = 1024,
                 height: int = 1024, guidance_scale: float = 5.0, generator: Any = None,
                 callback_on_step_end: Any = None, **_kwargs: Any) -> _HiDreamResult:
        seed = int(generator.initial_seed()) if generator is not None else 0

        def progress(step: int, _total: int, _preview: Any) -> None:
            if callback_on_step_end is not None:
                callback_on_step_end(self, step, None, {})

        return _HiDreamResult(self.generate_image(
            model=self.model, processor=self.processor, prompt=prompt, ref_image_paths=[],
            height=height, width=width, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, shift=3.0, timesteps_list=None,
            scheduler_name="default", seed=seed, callback=progress))


def _prepare_hidream() -> Path:
    """Fetch the official HiDream runner at a reviewed commit.

    The model repository holds weights but not the sampling code. Its official
    source defaults to FlashAttention and documents changing that flag when the
    kernel is unavailable, so this copy takes the documented portable path.
    """
    code = hidream_code_dir()
    git = ["git", "-C", str(code)]
    if not (code / ".git").is_dir():
        code.mkdir(parents=True, exist_ok=True)
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "remote", "add", "origin",
                        "https://github.com/HiDream-ai/HiDream-O1-Image.git"], check=True)
    current = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=False).stdout.strip()
    if current != HIDREAM_CODE_REV:
        subprocess.run([*git, "fetch", "-q", "--depth", "1", "origin", HIDREAM_CODE_REV],
                       check=True)
        subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    pipeline_file = code / "models" / "pipeline.py"
    source = pipeline_file.read_text()
    portable = source.replace('"use_flash_attn": True', '"use_flash_attn": False')
    if portable == source and '"use_flash_attn": False' not in source:
        raise RuntimeError("the pinned HiDream runner no longer exposes its attention flag")
    if portable != source:
        pipeline_file.write_text(portable)
    return code


def _load_hidream(model_id: str) -> _HiDreamPipe:
    import torch
    import transformers

    if not hidream_stack_ok(str(torch.__version__), str(transformers.__version__)):
        raise RuntimeError(
            "HiDream-O1's pinned runner needs torch >= 2.10 and transformers < 5; this "
            f"runtime has torch {torch.__version__} and transformers {transformers.__version__}")
    code = _prepare_hidream()
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from models.pipeline import generate_image  # type: ignore[import-not-found]
    from models.qwen3_vl_transformers import (  # type: ignore[import-not-found]
        Qwen3VLForConditionalGeneration,
    )
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, **_hub(model_id))
    custom_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", **_hub(model_id)).eval()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    tokenizer.boi_token = "<|boi_token|>"
    tokenizer.bor_token = "<|bor_token|>"
    tokenizer.eor_token = "<|eor_token|>"
    tokenizer.bot_token = "<|bot_token|>"
    tokenizer.tms_token = "<|tms_token|>"
    return _HiDreamPipe(custom_model, processor, generate_image)


# ---- loaders ------------------------------------------------------------------------------
def get_image_pipe(variant: str, *, working: int, warnings: list[str] | None = None,
                   report: LoadReporter | None = None) -> Any:
    """The image pipeline for `variant`, loading (and evicting) as needed.

    One image model is resident: switching costs a full reload, and on each
    model's first use a download. `_PIPES["image_variant"]` records which one
    is up so a run of jobs on the same model pays nothing.
    """
    name = image_variant_name(variant)
    model = image_model_for(name)
    if _PIPES["image"] is not None and _PIPES["image_variant"] == name:
        return _PIPES["image"]
    placement = _claim(model, working=working, offloadable=name != "hidream",
                       warnings=warnings, report=report)
    import torch

    if name == "hidream":
        pipe = _load_hidream(model)
    else:
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(model, torch_dtype=torch.bfloat16,
                                                 add_watermarker=False, **_hub(model))
        _tune_scheduler(pipe)
        _place(pipe, placement)
    # The image Lightning LoRA is a Qwen-Image-2512 adapter: never merged into
    # another family's pipeline.
    _PIPES["image_speed"] = (_try_lightning(pipe, settings.image_lightning_lora, "image")
                             if name == "quality" else False)
    if name != "hidream":
        _try_fbcache(pipe)
        _try_sage(pipe)
    _PIPES.update(image=pipe, image_variant=name)
    _vram_line("image pipeline ready")
    return pipe


def _forward_multimodal_types(pipe: Any) -> None:
    encoder = getattr(pipe, "text_encoder", None)
    processor = getattr(pipe, "processor", None)
    create_types = getattr(processor, "create_mm_token_type_ids", None)
    if (encoder is None or not callable(create_types)
            or getattr(encoder, "_brush_multimodal_types_hook", None) is not None
            or "mm_token_type_ids" not in inspect.signature(encoder.forward).parameters):
        return

    def forward_types(_module: Any, args: tuple, kwargs: dict[str, Any]):
        input_ids = kwargs.get("input_ids")
        if (kwargs.get("mm_token_type_ids") is None and input_ids is not None
                and (kwargs.get("image_grid_thw") is not None
                     or kwargs.get("video_grid_thw") is not None)):
            kwargs["mm_token_type_ids"] = input_ids.new_tensor(create_types(input_ids))
        return args, kwargs

    encoder._brush_multimodal_types_hook = encoder.register_forward_pre_hook(
        forward_types, with_kwargs=True)


def _resident_edit_fits(working: int) -> bool:
    from .vram import allocated_bytes, free_vram_bytes

    resident = _PIPES["edit_resident_bytes"]
    if not resident:
        return True
    free = free_vram_bytes()
    return free is None or max(0, resident - allocated_bytes()) + working + HEADROOM <= free


def get_edit_pipe(*, working: int, warnings: list[str] | None = None,
                  report: LoadReporter | None = None, speed: bool = False) -> Any:
    if _PIPES["edit"] is not None and _resident_edit_fits(working):
        if speed:
            _require_speed("edit")
        if warnings is not None:
            warnings.extend(w for w in _PIPES["edit_warnings"] if w not in warnings)
        return _PIPES["edit"]
    model = settings.qwen_edit_model
    decided = _edit_plan(model, working=working)
    if decided.quantization == "4bit":
        if speed:
            raise DoesNotFit(_NF4_SPEED_REFUSAL)
        if settings.edit_lightning_lora:
            decided.warnings.append("Configured Lightning adapter was not loaded for the NF4 "
                                    "edit fallback; its fit check excludes adapter memory. "
                                    "Speed mode is unavailable.")
    placement = _claim(model, working=working, warnings=warnings, report=report,
                       prepared=decided)
    import diffusers
    import torch

    extra: dict[str, Any] = {}
    if decided.quantization == "4bit":
        from .local_image import _bnb_config

        transformer = _bnb_config("diffusers", "4bit")
        transformer.llm_int8_skip_modules = list(_EDIT_BF16)
        text_encoder = _bnb_config("transformers", "4bit")
        text_encoder.llm_int8_skip_modules = ["lm_head"]
        extra = {"quantization_config": diffusers.PipelineQuantizationConfig(
            quant_mapping={"transformer": transformer, "text_encoder": text_encoder}),
            "low_cpu_mem_usage": True}
    cls = (getattr(diffusers, "QwenImageEditPlusPipeline", None)
           or getattr(diffusers, "QwenImageEditPipeline", None) or diffusers.DiffusionPipeline)
    pipe = cls.from_pretrained(model, torch_dtype=torch.bfloat16, add_watermarker=False,
                               **extra, **_hub(model))
    _forward_multimodal_types(pipe)
    _place(pipe, placement)
    _vram_line("edit model on device")
    _PIPES["edit_speed"] = (decided.quantization == "none" and
                            _try_lightning(pipe, settings.edit_lightning_lora, "edit"))
    _try_fbcache(pipe)
    _try_sage(pipe)
    _PIPES["edit"] = pipe
    _PIPES["edit_warnings"] = decided.warnings
    _PIPES["edit_quantization"] = decided.quantization
    _PIPES["edit_resident_bytes"] = decided.resident_bytes
    if not _resident_edit_fits(working):
        raise DoesNotFit(f"{model} loaded but has insufficient GPU memory for this edit. "
                         "Reduce the output size or number of references.")
    return pipe


def _edit_inpaint_cls() -> Any:
    import diffusers

    return getattr(diffusers, "QwenImageEditInpaintPipeline", None)


def _ensure_edit_inpaint(plus_pipe: Any) -> None:
    """Share the loaded edit modules with the masked inpaint pipeline.

    Restyle and masked inpaint are the same checkpoint, so the inpaint
    pipeline is constructed from the Plus pipeline's own component objects.

    Never `from_pipe` here. Measured on an A100, 2026-10-11: `from_pipe`
    without an explicit dtype resolves float32 and finishes with
    `new_pipeline.to(dtype=float32)`, which converts the shared bf16 modules in
    place - a 54 GiB edit model on its way to 108 GiB. It ran out of memory, and
    every edit then failed in the text encoder with nothing naming the cause.
    Direct construction has no cast to get wrong.
    """
    if _PIPES.get("edit_inpaint") is not None:
        return
    cls = _edit_inpaint_cls()
    if cls is None:
        _PIPES["edit_inpaint"] = False
        return
    wanted = inspect.signature(cls.__init__).parameters
    components = {name: module for name, module in plus_pipe.components.items()
                  if name in wanted}
    failure = ""
    try:
        _PIPES["edit_inpaint"] = cls(**components)
    except Exception as exc:  # noqa: BLE001 — must not take the edit pipeline down
        _PIPES["edit_inpaint"] = False
        failure = str(exc)
    if failure:
        # Outside the except: while `exc` is alive its traceback pins every
        # local of the failed constructor, and the memory stays allocated.
        free_memory()
        logger.warning("edit inpaint unavailable: %s", failure)


def get_edit_inpaint_pipe(*, working: int, warnings: list[str] | None = None,
                          report: LoadReporter | None = None,
                          speed: bool = False) -> tuple[Any, Any]:
    """(edit pipe, inpaint pipe sharing its modules), built on first use."""
    plus = get_edit_pipe(working=working, warnings=warnings, report=report, speed=speed)
    if _PIPES.get("edit_inpaint") is None:
        _ensure_edit_inpaint(plus)
    pipe = _PIPES.get("edit_inpaint")
    if pipe in (None, False):
        raise RuntimeError("This install cannot inpaint with the edit model: "
                           "QwenImageEditInpaintPipeline is not in its Diffusers build.")
    return plus, pipe


def _load_named(model: str, names: list[str]) -> Any:
    import diffusers
    import torch

    for name in names:
        cls = getattr(diffusers, name, None)
        if cls is not None:
            return cls.from_pretrained(model, torch_dtype=torch.bfloat16, add_watermarker=False,
                                       **_hub(model))
    return diffusers.DiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.bfloat16, add_watermarker=False, **_hub(model))


def _load_wan(model: str, mode: str, *, cached_only: bool = False) -> Any:
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

    source = {**_hub(model), "local_files_only": cached_only}
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32,
                                           **source)
    cls = WanPipeline if mode == "t2v" else WanImageToVideoPipeline
    return cls.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16,
                               add_watermarker=False, **source)


def _load_hunyuan(model: str, mode: str) -> Any:
    return _load_named(model, ["HunyuanVideo15ImageToVideoPipeline",
                               "HunyuanVideoImageToVideoPipeline"] if mode == "i2v"
                       else ["HunyuanVideo15Pipeline", "HunyuanVideoPipeline"])


def _load_ltx(model: str, mode: str) -> Any:
    return _load_named(model, ["LTX2ImageToVideoPipeline", "LTXImageToVideoPipeline"]
                       if mode == "i2v" else ["LTX2Pipeline", "LTXPipeline"])


_VIDEO_LOADERS = {"wan": _load_wan, "hunyuan": _load_hunyuan, "ltx": _load_ltx}


def _ltx_disk_check(free_bytes: int | None) -> None:
    """LTX-2 checkpoints are 150-200 GB: refuse below 60 GB free even when the
    repo cannot be sized, because the failure otherwise is a download that runs
    for many minutes and dies with no space left after evicting the resident
    pipeline."""
    if free_bytes is not None and free_bytes < LTX_MIN_FREE_GB * 1e9:
        raise DoesNotFit(f"Only {free_bytes / 1e9:.0f} GB of disk is free and LTX-2 "
                         "checkpoints are 150-200 GB. Free space or use a larger disk.")


def get_video_pipe(mode: str, engine: str, *, working: int, warnings: list[str] | None = None,
                   report: LoadReporter | None = None, cached_only: bool = False) -> Any:
    """mode 't2v' or 'i2v'; engine 'wan' | 'hunyuan' | 'ltx'. One resident pipe."""
    if engine not in _VIDEO_LOADERS:
        engine = "wan"
    if (_PIPES["video"] is not None and _PIPES["video_mode"] == mode
            and _PIPES["video_engine"] == engine):
        return _PIPES["video"]
    model = video_model_for(engine)
    if not model:
        raise RuntimeError(f"No {engine} video model is configured on this install.")
    if engine == "ltx":
        from .vram import free_model_disk_bytes

        _ltx_disk_check(free_model_disk_bytes())
    placement = _claim(model, working=working, warnings=warnings, report=report)
    pipe = (_load_wan(model, mode, cached_only=True) if cached_only
            else _VIDEO_LOADERS[engine](model, mode))
    _place(pipe, placement)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    # The video Lightning LoRA is a Wan adapter; another engine would fail or distort.
    _PIPES["video_speed"] = (_try_lightning(pipe, settings.video_lightning_lora, "video")
                             if engine == "wan" else False)
    _try_fbcache(pipe)
    _try_sage(pipe)
    _PIPES.update(video=pipe, video_mode=mode, video_engine=engine)
    _vram_line("video pipeline ready")
    return pipe


# ---- running ------------------------------------------------------------------------------
def _latent_preview(pipe: Any, kw: Mapping[str, Any], width: int, height: int) -> bytes | None:
    """Rough latent -> tiny JPEG (structure only). Never fails a job."""
    try:
        import numpy as np
        import torch

        lat = kw.get("latents")
        if lat is None:
            return None
        if lat.dim() == 3 and hasattr(pipe, "_unpack_latents"):
            lat = pipe._unpack_latents(lat, height, width, getattr(pipe, "vae_scale_factor", 8))
        if lat.dim() == 5:
            lat = lat[:, :, lat.shape[2] // 2]
        if lat.dim() != 4:
            return None
        x = lat[0].detach().float().cpu()
        third = max(1, x.shape[0] // 3)
        t = torch.stack([x[0:third].mean(0), x[third:2 * third].mean(0),
                         x[2 * third:3 * third].mean(0)], dim=-1)
        lo, hi = t.min(), t.max()
        t = (t - lo) / (hi - lo) if float(hi - lo) > 1e-6 else torch.zeros_like(t)
        img = Image.fromarray((t.numpy() * 255.0).astype(np.uint8))
        img.thumbnail((160, 160))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=60)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _step_callback(cb: ProgressCb, total: int, width: int, height: int,
                   offset: int = 0, steps: int | None = None) -> Callable[..., Any]:
    """A diffusers step callback that reports progress and previews through `cb`.

    `cb` raises CancelledJob or SkipItem to stop: the exception leaves the
    pipeline, so a canceled run never returns its partly denoised image.
    """
    steps = steps or total

    def callback(pipe: Any, step: int, _t: Any, kw: dict[str, Any]) -> dict[str, Any]:
        preview = None
        every = settings.preview_every
        if every and (step + 1) % every == 0 and (step + 1) < steps:
            preview = _latent_preview(pipe, kw, width, height)
        cb((offset + step + 1) / max(1, total), f"step {step + 1}/{steps}", preview=preview)
        return kw

    return callback


def _finished(pipe: Any, out: Any) -> Any:
    """Diffusers' `_interrupt` makes a pipeline return early rather than raise,
    holding a partly denoised result. Nothing here sets it, but a pipeline that
    comes back interrupted is canceled, never a success."""
    if getattr(pipe, "_interrupt", False):
        with contextlib.suppress(Exception):
            pipe._interrupt = False
        from ..queue import CancelledJob

        raise CancelledJob()
    return out


def _cfg_call(sig: Mapping[str, Any], call: dict[str, Any], guidance: float,
              negative: str) -> None:
    """Negative prompt and CFG the way this pipeline takes them: Qwen-Image uses
    `true_cfg_scale` for real CFG and keeps `guidance_scale` at 1.0."""
    if "negative_prompt" in sig and (negative or ("true_cfg_scale" in sig and guidance > 1)):
        call["negative_prompt"] = negative
    if "true_cfg_scale" in sig:
        call["true_cfg_scale"] = guidance
        call["guidance_scale"] = 1.0
    else:
        call["guidance_scale"] = guidance


def _generator(seed: int) -> Any:
    import torch

    return torch.Generator(device="cpu").manual_seed(int(seed))


def generate_image(variant: str, *, prompt: str, negative: str, seed: int, steps: int,
                   guidance: float, width: int, height: int, speed: bool, cb: ProgressCb,
                   index: int = 0, count: int = 1, warnings: list[str] | None = None,
                   report: LoadReporter | None = None) -> Image.Image:
    """One image from the remote-lane image model `variant`."""
    from .vram import working_bytes

    with GPU_LOCK:
        pipe = get_image_pipe(variant, working=working_bytes(width, height),
                              warnings=warnings, report=report)
        if report is not None:
            report.stage("ready")
        if speed:
            _require_speed("image")
        _set_speed(pipe, speed)
        sig = inspect.signature(pipe.__call__).parameters
        call: dict[str, Any] = {
            "prompt": prompt, "num_inference_steps": steps, "width": width, "height": height,
            "generator": _generator(seed),
            "callback_on_step_end": _step_callback(cb, steps * count, width, height,
                                                   offset=index * steps, steps=steps)}
        _cfg_call(sig, call, guidance, negative)
        out = _finished(pipe, pipe(**call))
        image = out.images[0]
        del out
        free_memory()
        return image


def edit_dimensions(width: int, height: int, *, side: int = 1024) -> tuple[int, int]:
    ratio = width / height
    target_width = math.sqrt(side * side * ratio)
    return round(target_width / 32) * 32, round(target_width / ratio / 32) * 32


def edit_image(images: list[Image.Image], *, prompt: str, negative: str, seed: int, steps: int,
               guidance: float, speed: bool, cb: ProgressCb, warnings: list[str] | None = None,
               report: LoadReporter | None = None, width: int | None = None,
               height: int | None = None) -> Image.Image:
    """An instruction edit of 1-3 images with the edit model."""
    from .vram import working_bytes

    first = images[0]
    explicit_size = width is not None or height is not None
    if explicit_size and (width is None or height is None):
        raise ValueError("Edit output dimensions require both width and height.")
    output_width, output_height = (
        (width, height) if width is not None and height is not None
        else edit_dimensions(*images[-1].size))
    reference_pixels = sum(math.prod(edit_dimensions(*image.size)) for image in images)
    with GPU_LOCK:
        pipe = get_edit_pipe(working=working_bytes(output_width, output_height,
                                                   reference_pixels),
                             warnings=warnings, report=report, speed=speed)
        if report is not None:
            report.stage("ready")
        if speed:
            _require_speed("edit")
        _set_speed(pipe, speed)
        sig = inspect.signature(pipe.__call__).parameters
        call: dict[str, Any] = {
            "image": images if len(images) > 1 else first, "prompt": prompt,
            "num_inference_steps": steps, "generator": _generator(seed),
            "callback_on_step_end": _step_callback(cb, steps, output_width, output_height)}
        if explicit_size:
            call.update(width=output_width, height=output_height)
        _cfg_call(sig, call, guidance, negative)
        out = _finished(pipe, pipe(**call))
        image = out.images[0]
        del out
        free_memory()
        return image


def inpaint_image(image: Image.Image, mask: Image.Image, *, prompt: str, negative: str,
                  seed: int, steps: int, guidance: float, strength: float, speed: bool,
                  cb: ProgressCb, warnings: list[str] | None = None,
                  report: LoadReporter | None = None) -> Image.Image:
    """Masked inpaint with the edit model; the caller owns cropping and compositing."""
    from .vram import working_bytes

    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    with GPU_LOCK:
        plus, pipe = get_edit_inpaint_pipe(working=working_bytes(image.width, image.height),
                                           warnings=warnings, report=report, speed=speed)
        if report is not None:
            report.stage("ready")
        if speed:
            _require_speed("edit")
        _set_speed(plus, speed)
        _set_speed(pipe, speed)
        sig = inspect.signature(pipe.__call__).parameters
        call: dict[str, Any] = {
            "image": image, "mask_image": mask, "prompt": prompt, "num_inference_steps": steps,
            "generator": _generator(seed),
            "callback_on_step_end": _step_callback(cb, steps, image.width, image.height)}
        if "strength" in sig:
            call["strength"] = float(strength)
        _cfg_call(sig, call, guidance, negative)
        out = _finished(pipe, pipe(**call))
        result = out.images[0]
        del out
        free_memory()
        return result


def wan_negative() -> str:
    return ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
            "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
            "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
            "杂乱的背景，三条腿，背景人很多，倒着走")


def generate_video(mode: str, *, engine: str, prompt: str, negative: str, seed: int,
                   num_frames: int, steps: int, guidance: float, fps: int, resolution: str,
                   orientation: str, out: Path, cb: ProgressCb,
                   image: Image.Image | None = None, last_image: Image.Image | None = None,
                   speed: bool = False, warnings: list[str] | None = None,
                   report: LoadReporter | None = None, cached_only: bool = False) -> Path:
    """Render one clip to `out` (mp4). `mode` is 't2v' or 'i2v'."""
    from ..utils.io import fit_image
    from .vram import working_bytes

    if mode == "i2v":
        if image is None:
            raise RuntimeError("Image to video needs a first frame.")
        orient = ("portrait" if image.height > image.width
                  else "square" if image.height == image.width else "landscape")
        w, h = res_for(resolution, orient)
        first: Image.Image | None = fit_image(image, w, h)
    else:
        w, h = res_for(resolution, orientation)
        first = None
    model = video_model_for(engine)
    if last_image is not None and not supports_flf2v(model):
        # Refused rather than dropped: the frame used to disappear here whenever
        # the model could not use it, and the user got an ordinary i2v.
        raise RuntimeError(f"{model} does not support first+last-frame conditioning: it has "
                           "no image_encoder, so a last frame has nothing to condition. Use a "
                           "Wan FLF2V checkpoint, or drop the last frame.")
    with GPU_LOCK:
        pipe = get_video_pipe(mode, engine, working=working_bytes(w, h) * 4,
                              warnings=warnings, report=report, cached_only=cached_only)
        if report is not None:
            report.stage("ready")
        if engine != "hunyuan":
            if speed:
                _require_speed("video")
            _set_speed(pipe, speed)
        sig = inspect.signature(pipe.__call__).parameters
        neg = negative or (wan_negative() if engine != "hunyuan" else "")
        call: dict[str, Any] = {
            "prompt": prompt, "height": h, "width": w, "num_frames": num_frames,
            "guidance_scale": guidance, "num_inference_steps": steps,
            "generator": _generator(seed),
            "callback_on_step_end": _step_callback(cb, steps, w, h)}
        if neg and "negative_prompt" in sig:
            call["negative_prompt"] = neg
        if first is not None:
            call["image"] = first
        if last_image is not None:
            if "last_image" not in sig:
                raise RuntimeError(f"{model}'s pipeline takes no last frame.")
            call["last_image"] = fit_image(last_image, w, h)
        frames = _finished(pipe, pipe(**call)).frames[0]
        from diffusers.utils import export_to_video

        out.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(out), fps=fps)
        del frames
        free_memory()
        return out
