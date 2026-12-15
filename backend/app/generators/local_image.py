"""Local image generator for a 16 GB-class GPU — model-agnostic.

Loads whatever model id it's asked for — the `model_variant` control picks one
from the catalogue in `variants.py` — as a set of components held in one store
(`components.py`): a component two models name (FLUX.2 klein's and Z-Image's
Qwen3 encoder) is loaded once. Before a load, `engine.residency` plans what to
keep, evict and load, and whether the model sits on the GPU or is offloaded,
from component sizes and the device's free memory. Quantised components are
read from a pre-quantised artifact after their first load (`quantcache.py`).
Img2img/inpaint/reference editing reuse the same resident components.

Heavy imports are lazy so the web process starts instantly.
"""
from __future__ import annotations

import contextlib
import gc
import inspect
import json
import math
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from huggingface_hub import hf_hub_download
from PIL import Image

from .. import log
from ..config import settings
from ..engine import residency
from ..engine.families import FamilySpec, Guidance, Operation, by_class, by_id
from ..engine.identify import family_key, for_model, refusal
from ..engine.residency import ComponentKey, OffloadMode, Placement
from ..errors import is_oom
from ..model_sources import revision_for
from ..modelprobe import short_name
from ..utils.io import fit_image
from . import components, offload
from .base import (
    GPU_LOCK,
    LoadReporter,
    claim_device,
    dims_for_ratio,
    res_for,
    setup_hf_env,
)
from .components import Assembly
from .latent_start import prepare as _latent_start

logger = log.get("local_image")

_STORE = components.Store()
# Guards the lazy load so a startup warm-up and a first user request can't both
# trigger a (very expensive) double load.
_LOAD_LOCK = threading.Lock()
# Cache resolution and blob writes do not use CUDA. Keep their serialization
# separate so a first-run transfer never occupies the global device mutex.
_DOWNLOAD_LOCK = threading.Lock()


class _BasePrefetchRequired(RuntimeError):
    """Nunchaku could not materialize; fetch the ordinary transformer off-lock."""


def _release_to_os() -> None:
    """Hand freed heap pages back to the kernel.

    `gc.collect()` makes Python drop the objects, but glibc keeps the arenas —
    so after evicting a 16 GB model the process RSS barely moves and
    MemAvailable does not recover. Anything that then *measures* free memory to
    decide whether a load fits reads the memory we just released as still taken,
    and refuses a load that would have fitted comfortably.
    """
    import ctypes
    import sys

    # An optimisation, not a requirement: Windows and macOS have no glibc, and
    # their allocators return pages on their own terms.
    if not sys.platform.startswith("linux"):
        return
    with contextlib.suppress(Exception):        # not glibc, or no malloc_trim
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        # empty_cache cannot return blocks still referenced by in-flight
        # kernels. Every upstream allocator cleaner synchronizes first for this
        # reason; without it this function frees less than its name promises.
        with contextlib.suppress(Exception):
            torch.cuda.synchronize()
        torch.cuda.empty_cache()
    _release_to_os()


def _should_empty_cuda_cache(reserved: int, active: int, driver_free: int) -> bool:
    """Whether reclaimable allocator blocks are a meaningful share of capacity."""
    cached = max(0, int(reserved) - int(active))
    reclaimable_free = max(0, int(driver_free)) + cached
    return cached > 0 and cached * 4 > reclaimable_free


def _soft_free_if_pressure() -> None:
    """Return an unusually large CUDA cache without walking the Python heap.

    Normal generations should reuse allocator blocks; a full gc/empty/trim on
    every item makes the next item allocate them all again. Only return cached
    blocks when they exceed 25% of the genuinely reclaimable free memory.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return
        stats = torch.cuda.memory_stats()
        reserved = int(stats.get("reserved_bytes.all.current", 0))
        active = int(stats.get("active_bytes.all.current", 0))
        driver_free, _total = torch.cuda.mem_get_info()
        if _should_empty_cuda_cache(reserved, active, int(driver_free)):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 — allocator telemetry is best effort
        return


def resolve_model(variant: str | None) -> str:
    """Map a UI variant name to a model id. See `variants.py` for the catalogue."""
    from . import variants

    return variants.resolve(variant)


def free_all(reason: str = "") -> None:
    """Drop every resident component and large pipeline, and release the allocator's cache.

    Called after an out-of-memory failure, and by training before it takes the
    whole card (`reason` says which, for the log). Without it the next job
    inherits a fragmented allocator and models still holding VRAM, so it fails
    too and the problem looks like the app rather than the one oversized
    request. The shared device lock makes this atomic with a local generation;
    it is an RLock so the local OOM path can enter it again.
    """
    from . import pipelines

    with GPU_LOCK:
        pipelines.evict()
        _STORE.clear()
        _free()
    logger.info("released resident models%s", f": {reason}" if reason else "")


def release_store() -> None:
    """Drop the component store's models and release the allocator's cache."""
    with GPU_LOCK:
        if not _STORE.resident_models() and not _STORE.residents():
            return
        _STORE.clear()
        _free()


def resident_models() -> tuple[str, ...]:
    """Model ids that would run now without loading anything, most recently used first.

    Read without the load lock on purpose. The scheduler uses this to decide
    which queued job to run next, and blocking every dequeue behind a lock held
    across a model load would be far worse than acting on a value that is a
    moment stale. A wrong answer costs one avoidable load; a held lock costs the
    whole queue.
    """
    return _STORE.resident_models()


def engine_state() -> dict[str, list[dict[str, Any]]]:
    """Resident models and components now. Never loads; lock-free like `resident_models`."""
    for _ in range(3):
        with contextlib.suppress(RuntimeError):
            return _STORE.describe()
    return {"models": [], "components": []}


def resolve_classes(model: str, *, local_files_only: bool = False):
    """Return (base, img2img, inpaint) pipeline classes for the model, from the
    task classes its family declares. None means the family cannot do that task.

    Public because `quant.preflight` runs it in a subprocess: a kernel mismatch
    SIGABRTs the process, so the check happens somewhere expendable. Reaching
    across for a private name would have made that a hidden coupling between two
    modules that already depend on each other.
    """
    import diffusers

    with open(
        hf_hub_download(
            model,
            "model_index.json",
            token=settings.hf_token or None,
            cache_dir=settings.hf_hub_path,
            local_files_only=local_files_only,
            revision=revision_for(model),
        )
    ) as fh:
        idx = json.load(fh)
    base_name = idx.get("_class_name", "DiffusionPipeline")
    base = getattr(diffusers, base_name)
    spec = by_class(base_name)
    if spec is None:
        return (base, *_derived_task_classes(diffusers, base_name))

    def task(operation: Operation):
        name = spec.class_for(operation)
        return getattr(diffusers, name) if name else None

    return base, task(Operation.IMAGE_TO_IMAGE), task(Operation.INPAINT)


def _derived_task_classes(diffusers: Any, base_name: str) -> tuple[Any, Any]:
    """Task classes guessed from a pipeline name the family registry does not know."""
    img2img = getattr(diffusers, base_name.replace("Pipeline", "Img2ImgPipeline"), None)
    inpaint_name = {
        "Flux2Pipeline": "Flux2KleinInpaintPipeline",
    }.get(base_name, base_name.replace("Pipeline", "InpaintPipeline"))
    inpaint = getattr(diffusers, inpaint_name, None)
    if inpaint is None and "Klein" in base_name:
        inpaint = getattr(diffusers, "Flux2KleinInpaintPipeline", None)
    return img2img, inpaint


def _is_missing_checkpoint(e: BaseException) -> bool:
    """Whether a nunchaku load failed because no SVDQuant checkpoint exists.

    That is a legitimate reason to fall back — the model simply has not been
    published in that format — and is distinct from the wheel being wrong, which
    is a setup bug the user needs to see.
    """
    msg = str(e).lower()
    return ("404" in msg or "not found" in msg or "does not appear to have"
            in msg or "no published nunchaku checkpoint" in msg)


# Being short of memory is a moment, not a verdict. The lane is serialized, so
# whatever is holding the RAM is on its way out; giving it a little time is the
# difference between a queue that drains and a queue that throws away work the
# user asked for. Six tries at five seconds covers an eviction settling.
_RAM_WAIT_TRIES = 6
_RAM_WAIT_SECONDS = 5.0


def _host_need(lay: components.Layout, plan: residency.Plan) -> int:
    """Host memory a load under `plan` holds, from the same header sizes as the plan.

    Every load streams its weights through host memory one file at a time, so
    the largest shard still to load (at bf16, before quantisation) is in
    transit at once. Offloaded components then live in host memory for good.
    """
    loading = [p for p in lay.parts if p.key in plan.load]
    if not loading:
        return 0
    need = max(_transit(lay.model, p, plan.placement) for p in loading)
    if plan.placement is Placement.OFFLOAD:
        need += sum(p.estimate for p in lay.parts)
    from . import vram

    return int(need * vram.HOST_SAFETY)


def _artifact(model: str, part: components.Part) -> dict[str, Any]:
    from . import quantcache

    return quantcache.identity(repo=model, component=part.role, revision=part.directory.parent.name,
                               class_name=part.class_name, quant=_bnb_settings(part.quant))


def _transit(model: str, part: components.Part, placement: Placement) -> int:
    """Host bytes one part holds while it loads.

    A quantised part streams to the device one shard at a time. An unquantised
    one is built whole in host memory and then moved, so all of it is in transit.
    """
    if part.quant == "none" and placement is Placement.GPU:
        return max(part.transit, part.estimate)
    if part.quant in ("4bit", "fp8") and placement is Placement.GPU:
        from . import quantcache

        return quantcache.transit_bytes(_artifact(model, part)) or part.transit
    return part.transit


def host_ram_shortfall(model: str) -> tuple[int, int] | None:
    """(needed, available) when the host could not back loading `model` onto the GPU now.

    Advisory and torch-free: it assumes the planned GPU placement and the
    configured quantisation, and answers None whenever either number is unknown
    (a model not downloaded yet has no headers to read). It runs on the request
    path, so it never hashes weights: a shared encoder whose fingerprint is not
    cached yet counts as still to load.
    """
    from . import vram

    try:
        snapshot = _snapshot(model, local_files_only=True)
        quant = "4bit" if settings.local_quant == "nunchaku" else settings.local_quant
        lay = components.layout(model, snapshot, _quantized_roles(model), quant,
                                fingerprints=_fingerprints(), cached_only=True)
    except Exception:  # noqa: BLE001 — an estimate must never raise
        return None
    loading = [p for p in lay.parts if p.key not in _STORE.entries]
    free = vram.free_host_ram_bytes()
    if not loading or free is None:
        return None
    need = int(max(_transit(lay.model, p, Placement.GPU) for p in loading) * vram.HOST_SAFETY)
    return (need, free) if need > free else None


def _await_host_ram(model: str, need: int, rep: LoadReporter) -> None:
    """Block until the host can back this load. Raise only if it never can.

    Failing the job on the first look was wrong: an eviction frees gigabytes a
    moment later, and a job that is merely early would be marked failed forever
    for a condition that had already passed. So this retries, releasing memory
    between attempts, and reports the wait so it is visible rather than looking
    like a hang. It still gives up eventually: waiting without limit on memory
    that is never coming back is a stalled queue with no explanation.
    """
    import time

    from . import vram

    if need <= 0:
        return
    free = None
    for attempt in range(_RAM_WAIT_TRIES):
        free = vram.free_host_ram_bytes()
        if free is None or free >= need:
            return
        if attempt == 0:
            logger.info("%s needs ~%.1f GB and %.1f GB is free — waiting for memory",
                        short_name(model), need / 1024 ** 3, free / 1024 ** 3)
        rep.stage("waiting", f"for system memory ({free / 1024 ** 3:.1f} of "
                             f"{need / 1024 ** 3:.1f} GB free)")
        _free()
        time.sleep(_RAM_WAIT_SECONDS)
    free = vram.free_host_ram_bytes()
    if free is None or free >= need:
        return
    raise RuntimeError(
        f"{short_name(model)} needs about {need / 1024 ** 3:.1f} GB of system RAM to load "
        f"and only {free / 1024 ** 3:.1f} GB came free after waiting "
        f"{int(_RAM_WAIT_TRIES * _RAM_WAIT_SECONDS)}s. Close what else is running, pick a "
        f"smaller model, or give the VM more memory.")


def _assert_download_space(model: str, rep: LoadReporter) -> None:
    """Refuse a cold model fetch before torch, the Hub, or a file is opened."""
    from . import vram

    shortfall = vram.model_download_shortfall(model)
    if shortfall is None:
        return
    required, free = shortfall
    reserve = vram.DISK_RESERVE_BYTES
    rep.stage("resolving", f"checking free disk for {short_name(model)}")
    raise RuntimeError(
        f"Not enough free disk to start downloading {short_name(model)}: "
        f"{free / 1024 ** 3:.1f} GB is free, but at least "
        f"{(required - reserve) / 1024 ** 3:.0f} GB plus a "
        f"{reserve / 1024 ** 3:.0f} GB safety reserve is required. "
        "Free space in the Hugging Face cache volume, then retry.")


def _prefetch_model(model: str, rep: LoadReporter, *, force_base: bool = False) -> bool:
    """Cache exactly the files the planned pipeline load will consume.

    This runs before ``GPU_LOCK``. ``DiffusionPipeline.download`` applies the
    same component filtering as ``from_pretrained``; using ``snapshot_download``
    directly would fetch every precision and format in some 30+ GB repositories.

    Returns True when a configured Nunchaku load must use the ordinary 4-bit
    transformer instead (missing checkpoint, or a prior materialization OOM).
    """
    if model in _STORE.assemblies:
        return force_base
    with _DOWNLOAD_LOCK:
        if model in _STORE.assemblies:
            return force_base

        from . import quant as q
        from . import variants

        if ((variant := variants.by_repo(model))
                and (reason := variants.access_reason(variant.name))):
            raise RuntimeError(reason)
        setup_hf_env()
        _assert_download_space(model, rep)
        base_cls, _img2img, _inpaint = resolve_classes(model)
        resolved_quant = q.resolve_backend(model)
        use_base = force_base and resolved_quant == "nunchaku"
        passed_components: dict[str, object] = {}

        if resolved_quant == "nunchaku" and not use_base:
            rep.stage("downloading", f"SVDQuant transformer for {short_name(model)}",
                      hint="first use of a model downloads several GB")
            try:
                q.download_transformer(model)
            except Exception as e:
                if not _is_missing_checkpoint(e):
                    raise
                logger.warning("no Nunchaku checkpoint for %s; prefetching 4-bit base", model)
                use_base = True
            else:
                # Tells Diffusers not to fetch the repository's full transformer:
                # Nunchaku supplies that component from its separate checkpoint.
                passed_components["transformer"] = object()

        rep.stage("downloading", f"pipeline files for {short_name(model)}",
                  hint="first use of a model downloads several GB")
        base_cls.download(
            model,
            cache_dir=str(settings.hf_hub_path),
            token=settings.hf_token or None,
            revision=revision_for(model),
            **_pipeline_policy(base_cls),
            **passed_components,
        )
        return use_base


@contextlib.contextmanager
def _model_locked(model: str, rep: LoadReporter, *, working: int = 0,
                  extra: dict[ComponentKey, int] | None = None):
    """Yield the model's components and classes while holding the device, never during download."""
    force_base = False
    while True:
        force_base = _prefetch_model(model, rep, force_base=force_base)
        GPU_LOCK.acquire()
        try:
            components_, classes = _get(
                model, rep, working=working, local_files_only=True, force_base=force_base,
                **({"extra": extra} if extra else {}))
        except _BasePrefetchRequired:
            GPU_LOCK.release()
            force_base = True
            continue
        except BaseException:
            GPU_LOCK.release()
            raise
        try:
            yield components_, classes
        finally:
            GPU_LOCK.release()
        return


def _snapshot(model: str, *, local_files_only: bool = False) -> Path:
    """The cached snapshot directory of `model` at its pinned revision."""
    return Path(hf_hub_download(
        model, "model_index.json", token=settings.hf_token or None,
        cache_dir=settings.hf_hub_path, local_files_only=local_files_only,
        revision=revision_for(model))).parent


def _quantized_roles(model: str) -> frozenset[str]:
    """The components a quantisation applies to: the denoiser and the large text encoder."""
    spec = for_model(model).spec
    return frozenset(spec.quantizable if spec else ("transformer", "text_encoder"))


def _fingerprints() -> Path:
    return settings.quantized_path / "fingerprints.json"


def _layout(model: str, quant: str, *, local_files_only: bool) -> components.Layout:
    if quant != "nunchaku":
        return components.layout(model, _snapshot(model, local_files_only=local_files_only),
                                 _quantized_roles(model), quant, fingerprints=_fingerprints())
    from . import quant as q
    from . import vram

    spec = for_model(model).spec
    encoder_roles = frozenset({spec.large_text_encoder} if spec else {"text_encoder"})
    lay = components.layout(model, _snapshot(model, local_files_only=local_files_only),
                            encoder_roles, "4bit", fingerprints=_fingerprints())
    repo = q.NUNCHAKU_REPOS[model]
    estimate = vram.snapshot_weight_bytes(
        repo, filename_glob=q.checkpoint_pattern(model), largest_match_only=True) or 0
    transformer = components.Part(
        role="transformer", library="nunchaku", class_name="NunchakuZImageTransformer2DModel",
        directory=lay.snapshot / "transformer",
        key=ComponentKey(repo, "transformer", f"r{q.DEFAULT_RANK}", "nunchaku"),
        quant="nunchaku", estimate=estimate, transit=estimate)
    parts = (*(p for p in lay.parts if p.role != "transformer"), transformer)
    aux = {k: v for k, v in lay.aux.items() if k != "transformer"}
    return replace(lay, parts=parts, aux=aux)


def _planned_bytes(part: components.Part) -> int:
    """A component's device bytes: measured when it has been loaded, else from its headers."""
    return _STORE.measured.get(part.key) or part.estimate


def _get(
    model: str,
    report: LoadReporter | None = None,
    *,
    working: int = 0,
    local_files_only: bool = False,
    force_base: bool = False,
    extra: dict[ComponentKey, int] | None = None,
) -> tuple[dict, tuple]:
    """Make `model` runnable for a request needing `working` bytes, and return its parts.

    Plans first (what to keep, evict and load, and where), then evicts and loads
    only what the plan names. A model already assembled whose plan loads nothing
    of its own returns at once, after any evictions its request needs room for.
    `extra` names components the caller loads itself (the ControlNet), so the
    plan keeps them if resident and makes room for them if not.
    """
    from . import quant as q
    from . import vram

    rep = report or LoadReporter(None)
    with _LOAD_LOCK:
        claim_device("store")
        resolved = q.resolve_backend(model)
        quant = "4bit" if force_base and resolved == "nunchaku" else resolved
        lay = _layout(model, quant, local_files_only=local_files_only)
        needed = {**(extra or {}), **{p.key: _planned_bytes(p) for p in lay.parts}}
        mode = OffloadMode.OFF if quant == "nunchaku" else settings.local_offload
        try:
            plan = residency.plan(needed, _STORE.residents(), free=vram.free_vram_bytes(),
                                  working=working, mode=mode, label=short_name(model))
        except residency.DoesNotFit:
            if quant == "nunchaku":
                raise _BasePrefetchRequired("the SVDQuant transformer does not fit") from None
            raise
        if plan.evict:
            dropped = _STORE.evict(plan.evict)
            gone = [short_name(m) for m in dropped if m != model] or ["unused components"]
            logger.info("evicting %s for %s", ", ".join(gone), model)
            rep.stage("swapping", f"freeing {', '.join(gone)} for {short_name(model)}")
            _free()
        if model in _STORE.assemblies and not set(plan.load) & {p.key for p in lay.parts}:
            _STORE.touch(model)
            return _STORE.components(model), _STORE.assemblies[model].classes

        rep.stage("resolving", model)
        _await_host_ram(model, _host_need(lay, plan), rep)
        if plan.placement is Placement.OFFLOAD:
            logger.warning("offloading %s to the CPU: %s", model, plan.reason)
            rep.stage("placing", f"CPU offload for {short_name(model)}: {plan.reason}")
        for part in lay.parts:
            if part.key in plan.load:
                module, size = _load_part(model, part, plan.placement, rep,
                                          local_files_only=local_files_only)
                _STORE.add(part.key, module, size, plan.placement)
        classes = resolve_classes(model, local_files_only=True)
        aux = _load_aux(lay)
        assembly = Assembly(
            model=model, keys={p.role: p.key for p in lay.parts}, aux=aux, classes=classes,
            init_config=lay.init_config, placement=plan.placement,
            shared=frozenset(p.role for p in lay.parts if p.shared),
            offload_reason=plan.reason if plan.placement is Placement.OFFLOAD else "")
        _STORE.assemble(assembly)
        if plan.placement is Placement.OFFLOAD:
            offload.enable_for_pipeline(_pipeline(classes[0], _STORE.components(model), model))
        how = ", ".join(sorted({p.quant for p in lay.parts}))
        rep.stage("ready", f"{model} [{how}, {plan.placement}]")
        logger.info("loaded %s [%s, %s] (%s)", model, how, plan.placement, lay.pipeline_class)
        return _STORE.components(model), classes


def _bnb_settings(quant: str) -> dict[str, str]:
    if quant == "4bit":
        return {"backend": "bitsandbytes", "load_in_4bit": "true", "quant_type": "nf4",
                "compute_dtype": "bfloat16"}
    return {"backend": "bitsandbytes", "load_in_8bit": "true"}


def _bnb_config(library: str, quant: str) -> Any:
    import torch

    kwargs: dict[str, Any] = (
        {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
         "bnb_4bit_compute_dtype": torch.bfloat16}
        if quant == "4bit" else {"load_in_8bit": True})
    if library == "diffusers":
        from diffusers import BitsAndBytesConfig as DiffusersConfig

        return DiffusersConfig(**kwargs)
    from transformers import BitsAndBytesConfig as TransformersConfig

    return TransformersConfig(**kwargs)


def _load_part(model: str, part: components.Part, placement: Placement, rep: LoadReporter,
               *, local_files_only: bool) -> tuple[Any, int]:
    """Load one component onto the GPU, from its pre-quantised artifact when there is one.

    Returns the module and the device bytes it measured. Under offload the
    module ends on the CPU, so the plan's peak is one component at a time.
    """
    import importlib

    import torch

    from . import quant as q
    from . import quantcache, vram

    before = vram.allocated_bytes()
    fields: dict[str, Any] | None = None
    module: Any = None
    if part.quant == "nunchaku":
        rep.stage("quantizing", "SVDQuant transformer")
        try:
            module = q.load_transformer(model, local_files_only=local_files_only)
        except Exception as e:
            if not is_oom(e) and not _is_missing_checkpoint(e):
                raise
            logger.warning("nunchaku unavailable (%s); falling back to 4bit.", e)
            _free()
            raise _BasePrefetchRequired(str(e)) from e
    else:
        cls = getattr(importlib.import_module(part.library), part.class_name)
        device = {"": torch.cuda.current_device()}
        if part.quant in ("4bit", "fp8"):
            fields = _artifact(model, part)
            found = quantcache.lookup(fields)
            if found is not None:
                rep.stage("loading", f"pre-quantised {part.role} for {short_name(model)}")
                try:
                    module = cls.from_pretrained(found[0], torch_dtype=torch.bfloat16,
                                                 device_map=device)
                    fields = None
                except Exception as e:
                    if is_oom(e):
                        raise
                    logger.warning("pre-quantised %s unreadable (%s); quantising again",
                                   part.role, e)
                    quantcache.discard(found[0])
                    module = None
                    _free()
            if module is None:
                if placement is Placement.GPU:
                    _await_host_ram(model, int(part.transit * vram.HOST_SAFETY), rep)
                rep.stage("quantizing", f"bitsandbytes {part.quant} {part.role}")
                module = cls.from_pretrained(
                    part.directory, torch_dtype=torch.bfloat16,
                    quantization_config=_bnb_config(part.library, part.quant), device_map=device)
        else:
            rep.stage("loading", f"{part.role} for {short_name(model)}")
            module = cls.from_pretrained(part.directory, torch_dtype=torch.bfloat16)
            if placement is Placement.GPU:
                module.to("cuda")
        module.eval()
        if part.role == "vae":
            with contextlib.suppress(Exception):
                module.enable_slicing()
            with contextlib.suppress(Exception):
                module.to(memory_format=torch.channels_last)
        if part.role == "transformer" and settings.fbcache_threshold > 0:
            try:
                from diffusers.hooks import FirstBlockCacheConfig

                module.enable_cache(FirstBlockCacheConfig(threshold=settings.fbcache_threshold))
            except Exception as e:  # noqa: BLE001 — cache is a bonus, never fatal
                logger.warning("fbcache skipped: %s", e)
    size = (vram.allocated_bytes() - before) or part.estimate
    if fields is not None:
        rep.stage("caching", f"writing pre-quantised {part.role} for the next load",
                  hint="once per model and library version")
        quantcache.write(module, fields, size)
    if placement is Placement.OFFLOAD:
        module.to("cpu")
        _free()
    return module, size


def _load_aux(lay: components.Layout) -> dict[str, Any]:
    """Tokenizers, schedulers and declared-absent parts: host-only, loaded per assembly."""
    import importlib

    out: dict[str, Any] = {}
    for role, declared in lay.aux.items():
        if declared is None:
            out[role] = None
            continue
        library, class_name = declared
        cls = getattr(importlib.import_module(library), class_name)
        out[role] = cls.from_pretrained(lay.snapshot / role)
    return out


def _pipeline(cls: type, components_: dict, model: str) -> Any:
    """A pipeline of `cls` over the resident components: no weights are copied or cast."""
    assembly = _STORE.assemblies.get(model)
    declared = {**(assembly.init_config if assembly else {}), **_pipeline_policy(cls)}
    try:
        accepted = set(inspect.signature(cls).parameters)
    except (TypeError, ValueError):
        accepted = set()
    extra = {name: value for name, value in declared.items()
             if name in accepted and name not in components_}
    return cls(**components_, **extra)


def _pipeline_policy(cls: type) -> dict[str, object]:
    """Keep model safety defaults while making watermark behavior deterministic.

    A repository-provided safety component must remain enabled. The optional
    invisible watermarker is disabled only when the pipeline exposes that
    constructor argument, keeping identical seeds byte-stable across installs.
    """
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return {}
    return {"add_watermarker": False} if "add_watermarker" in params else {}


def _supported_call_kwargs(pipe: Any, values: dict[str, Any]) -> dict[str, Any]:
    """Do not send a model-specific keyword to a pipeline that lacks it."""
    try:
        parameters = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        return values
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return values
    return {name: value for name, value in values.items() if name in parameters}


def _cfg_call_kwargs(pipe: Any, guidance: float, negative_prompt: str,
                     mode: Guidance | None = None) -> dict[str, Any]:
    """Wire CFG as the model family takes it.

    Flux-style pipelines have two distinct controls: ``guidance_scale`` is the
    model's distilled guidance embedding, while ``true_cfg_scale`` enables the
    conditional/unconditional branch that actually encodes ``negative_prompt``.
    A known family says which it is; for an unknown one the latter is added only
    when the explicit pipeline signature supports it.
    """
    values: dict[str, Any] = {"guidance_scale": guidance}
    if not negative_prompt:
        # A true-CFG pipeline runs its unconditional branch only when it is given
        # a negative prompt; the family's reference recipe sends a single space.
        if mode is Guidance.TRUE_CFG and guidance > 1:
            values.update(true_cfg_scale=guidance, negative_prompt=" ")
        return values
    if mode is not None:
        if mode in (Guidance.EMBEDDED_WITH_TRUE_CFG, Guidance.TRUE_CFG):
            values["true_cfg_scale"] = guidance
        return values
    try:
        parameters = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        return values
    if "true_cfg_scale" in parameters:
        values["true_cfg_scale"] = guidance
    return values


def _apply_negative(kwargs: dict[str, Any], negative_prompt: str, guidance: float,
                    spec: FamilySpec | None, warnings: list[str] | None) -> None:
    """Pass the negative prompt where the family reads it, and say when it cannot act."""
    if not negative_prompt:
        return
    mode = spec.guidance if spec else None
    if mode is Guidance.CFG_EMPTY_NEGATIVE:
        if warnings is not None:
            warnings.append("This model takes no negative prompt; it was ignored.")
        return
    kwargs["negative_prompt"] = negative_prompt
    if spec is None:
        scale, floor = float(kwargs.get("true_cfg_scale", 2.0)), 1.0
    elif mode is Guidance.CFG:
        scale, floor = guidance, spec.cfg_above
    else:
        scale, floor = float(kwargs.get("true_cfg_scale", 1.0)), 1.0
    if scale <= floor and warnings is not None:
        warnings.append(
            f"This model needs Guidance above {floor:g} for a negative prompt to take effect; "
            "the negative prompt was ignored at the selected value."
        )


class LoraResult(NamedTuple):
    """What actually happened when adapters were applied.

    `skipped` is the point of this type. Every failure below is per-file and
    non-fatal — a missing adapter, a corrupt one, a set the pipeline refuses —
    and the job still produces images. Swallowing that into a log line means the
    user gets output that quietly ignored the style they asked for, with nothing
    on screen to explain why it looks wrong. The list travels out so the caller
    can say so.
    """

    desc: str
    skipped: list[str]


def _lora_activation_weights(
    pipe: Any,
    names: list[str],
    weights: list[float],
    text_weights: list[float],
    target_family: str,
) -> list[Any]:
    """Per-component SDXL weights; ordinary adapters keep the scalar path."""
    if target_family != "sdxl" or weights == text_weights:
        return list(weights)
    try:
        listed = pipe.get_list_adapters()
    except (AttributeError, TypeError):
        listed = {}
    modules = list(getattr(
        pipe, "_lora_loadable_modules", ("unet", "text_encoder", "text_encoder_2")))
    out: list[Any] = []
    for name, weight, text_weight in zip(names, weights, text_weights, strict=True):
        present = [
            module for module, adapters in listed.items()
            if isinstance(adapters, (list, tuple, set)) and name in adapters
        ]
        components = present or modules
        out.append({
            component: text_weight if component.startswith("text_encoder") else weight
            for component in components
        })
    return out


def _apply_loras(pipe, model: str, loras: list[dict]) -> LoraResult:
    """Activate `loras` on the resident pipeline. Returns a description for the
    log plus the adapters that were requested and did not apply.

    Adapters attach to the resident components every pipeline of this model is
    built over, so they persist between generations and MUST be reset every
    call — otherwise the next prompt silently inherits the previous one's style.
    The bookkeeping lives on the model's assembly, and the store evicts the
    components carrying adapters together with it. A component another model
    may share must never carry an adapter, so a pipeline that would load one
    into a shared component is refused before anything is loaded.
    """
    from .. import loras as lora_lib
    from ..modelprobe import compatible
    from . import loraconv, variants

    assembly = _STORE.assemblies.get(model)
    if assembly is None:
        raise RuntimeError("resident model state vanished before LoRAs could be applied")
    roles = set(getattr(pipe, "_lora_loadable_modules", None) or ())
    if loras and (crossing := sorted(roles & assembly.shared)):
        raise RuntimeError(
            f"LoRAs for {short_name(model)} would attach to its shared "
            f"{', '.join(crossing)}, which other models use; adapters are refused here.")
    entry = assembly.lora
    loaded: dict[str, tuple[str, int, int]] = entry.setdefault("loras", {})
    target_family = family_key(model)

    prepared = []
    for item in loras:
        rel = item["path"]
        path = lora_lib.resolve_path(rel)
        signature: tuple[str, int, int]
        if path is None:
            signature = (rel, -1, -1)
        else:
            try:
                stat = path.stat()
                signature = (rel, stat.st_mtime_ns, stat.st_size)
            except OSError:
                path = None
                signature = (rel, -1, -1)
        prepared.append((item, path, signature))

    # What is currently active on the shared transformer, recorded on the state
    # entry rather than inferred. A batch of eight, or a grid sweeping seeds,
    # requests the same adapter set every item; without this we disable, re-set
    # and re-enable on all of them. Storing applied state makes the repeat a
    # no-op, which is SD.Next's `applied_tome` pattern.
    wanted = tuple((signature, float(item["weight"]),
                    float(item.get("te_weight", item["weight"])))
                   for item, _path, signature in prepared)
    if entry.get("applied_loras") == wanted:
        # The skipped list is cached with the desc on purpose: a batch of eight
        # applies once and reuses the result seven times, so a warning that
        # lived only on the first pass would be reported for one image out of
        # eight that all equally ignored the adapter.
        return LoraResult(entry.get("applied_loras_desc", ""),
                          list(entry.get("applied_loras_skipped", [])))

    # Anything else means the set changed: start from a clean slate. Adapters
    # attach to the shared transformer that `_pipe_for` hands out, so a stale one
    # would silently style the next prompt.
    if loaded:
        try:
            pipe.disable_lora()
        except Exception as e:
            # Continuing would let the prior prompt's style contaminate the
            # new one. Fail this item and let the queue evict the poisoned
            # resident pipeline instead of silently returning the wrong image.
            entry["applied_loras"] = None
            raise RuntimeError(f"could not disable prior LoRAs: {_why(e)}") from e

    # Then drop the adapters that are not wanted any more. A registered adapter
    # keeps its weights on the transformer, so leaving every LoRA ever selected
    # attached leaks VRAM for the rest of the session.
    #
    # Two things this must not do, both of which a single blanket
    # `delete_adapters(list(loaded))` inside the suppress() above did:
    #   - share a suppress() with `disable_lora()`, because then a raising
    #     delete skips the disable and a stale adapter silently styles the next
    #     prompt, which is the exact failure this reset exists to prevent;
    #   - drop `loaded` bookkeeping for an adapter that is still attached, or
    #     keep it for one that is gone. Either way the reload below is skipped
    #     and `set_adapters` is handed a name the pipeline does not have — which
    #     is what re-running the same LoRA at a different weight does.
    # So: per adapter, and `loaded` follows only a delete that actually worked.
    keep = {lora_lib.adapter_name(item["path"]) for item in loras}
    for name in [n for n in loaded if n not in keep]:
        if not hasattr(pipe, "delete_adapters"):
            break
        try:
            pipe.delete_adapters([name])
        except Exception:  # an undeletable adapter is inert, not fatal
            logger.debug("could not drop stale adapter %s", name, exc_info=True)
            continue
        loaded.pop(name, None)
    if not loaded:
        entry.pop("roles", None)
    entry["applied_loras"] = None
    if not loras:
        entry["applied_loras"] = wanted
        entry["applied_loras_desc"] = ""
        entry["applied_loras_skipped"] = []
        return LoraResult("", [])

    names, weights, text_weights, skipped = [], [], [], []
    for item, path, signature in prepared:
        rel, weight = item["path"], float(item["weight"])
        text_weight = float(item.get("te_weight", weight))
        name = lora_lib.adapter_name(rel)
        if path is None:
            logger.warning("LoRA %r vanished since it was queued — skipping", rel)
            skipped.append(f"{_lora_label(rel)} (file is gone)")
            continue
        # Two different questions, and the family one cannot answer the second.
        # Family says "this is a Z-Image adapter"; it cannot say WHICH Z-Image,
        # and Turbo and base are different checkpoints whose tensors line up
        # exactly. An adapter trained on the distilled Turbo, loaded into base
        # and amplified by its CFG 4.0, renders near-black or as noise — with no
        # error anywhere, because nothing was structurally wrong.
        pins = lora_lib.pinned_variants(path)
        if pins and (this := variants.name_of_repo(model)) and this not in pins:
            logger.warning("skipping LoRA %r: pinned to %s, this model is %r",
                           rel, "/".join(sorted(pins)), this)
            skipped.append(f"{_lora_label(rel)} (for the {'/'.join(sorted(pins))} model)")
            continue
        try:
            probe = lora_lib.probe_cached(path)
            if not compatible(probe.family, target_family):
                logger.warning("skipping incompatible LoRA %r for model family %s (%s)",
                               rel, target_family, probe.family)
                skipped.append(f"{_lora_label(rel)} (for {probe.family} model)")
                continue
        except Exception:  # noqa: BLE001
            pass
        if loaded.get(name) != signature:
            try:
                # Never let a historical queued job or a local file swap route a
                # pickle-backed adapter into diffusers' in-process loader.
                if path.suffix.lower() != ".safetensors":
                    logger.warning("skipping unsafe non-safetensors LoRA %r", rel)
                    skipped.append(f"{_lora_label(rel)} (only safetensors is accepted)")
                    continue
                # Drop a stale adapter registered under the same name first.
                if name in loaded:
                    try:
                        pipe.delete_adapters([name])
                    except Exception as e:  # noqa: BLE001 — one stale adapter is per-file
                        logger.warning("LoRA %r changed but its old weights could not be "
                                       "removed (%s) — skipping", rel, e)
                        skipped.append(f"{_lora_label(rel)} (updated file could not replace old weights)")
                        continue
                    loaded.pop(name, None)
                # Adapters that diffusers accepts as-is keep taking the file
                # path; only the ones it would reject get rewritten first.
                fixed = loraconv.state_dict_for(path)
                entry["roles"] = sorted(roles - assembly.shared)
                if fixed is None:
                    pipe.load_lora_weights(str(path.parent), weight_name=path.name,
                                           adapter_name=name)
                else:
                    pipe.load_lora_weights(fixed, adapter_name=name)
                loaded[name] = signature
            except Exception as e:  # noqa: BLE001 — one bad file must not fail the job
                logger.warning("LoRA %r failed to load (%s) — skipping", rel, e)
                skipped.append(f"{_lora_label(rel)} ({_why(e)})")
                continue
        names.append(name)
        weights.append(weight)
        text_weights.append(text_weight)

    if not names:
        # Nothing loaded, but the request is still fully described by `wanted`,
        # so cache it: retrying the same broken set on every image of a batch
        # would re-read every missing file eight times to reach the same answer.
        entry["applied_loras"] = wanted
        entry["applied_loras_desc"] = ""
        entry["applied_loras_skipped"] = skipped
        return LoraResult("", skipped)
    try:
        activation_weights = _lora_activation_weights(
            pipe, names, weights, text_weights, target_family)
        pipe.set_adapters(names, adapter_weights=activation_weights)
        pipe.enable_lora()
    except Exception as e:  # noqa: BLE001
        logger.warning("could not activate LoRAs %s (%s)", names, e)
        with contextlib.suppress(Exception):
            pipe.disable_lora()
        # Leave applied state unknown so the next call re-attempts rather than
        # assuming the failed set is live.
        entry["applied_loras"] = None
        return LoraResult("", [f"{', '.join(names)} ({_why(e)})"])
    desc = ", ".join(
        f"{name}@{weight:g}"
        + (f" (text {text_weight:g})" if text_weight != weight else "")
        for name, weight, text_weight in zip(names, weights, text_weights, strict=True)
    )
    # Only recorded once the adapters are genuinely active. If some files were
    # skipped, `wanted` still describes the request, which is the right key:
    # re-requesting the same (partly broken) set should stay a no-op.
    entry["applied_loras"] = wanted
    entry["applied_loras_desc"] = desc
    entry["applied_loras_skipped"] = skipped
    return LoraResult(desc, skipped)


def _lora_label(rel: str) -> str:
    """The adapter's filename, which is what the picker showed the user."""
    return rel.rsplit("/", 1)[-1].rsplit(".", 1)[0] or rel


def _why(e: BaseException) -> str:
    """A one-line reason, short enough to sit inside a warning sentence."""
    return str(e).strip().splitlines()[0][:120] or type(e).__name__


def _warn_degenerate_output(image: Image.Image, warnings: list[str] | None) -> None:
    """Surface the common precision/adapter failure that decodes to one color."""
    if warnings is None:
        return
    try:
        extrema = image.convert("RGB").getextrema()
    except Exception:  # noqa: BLE001 — output diagnostics never fail a valid image
        return
    channels = [channel for channel in extrema if isinstance(channel, tuple)]
    if len(channels) == 3 and all(low == high for low, high in channels):
        warnings.append(
            "The model returned a single flat color. This can indicate an incompatible LoRA "
            "or a precision failure; inspect the result before reusing it.")


def _sequence_limit(pipe: Any, tokenizer: Any) -> int:
    """The token count the pipeline encodes: its `max_sequence_length` default,
    else the tokenizer's own fixed length (CLIP's 77)."""
    try:
        parameter = inspect.signature(pipe.__call__).parameters.get("max_sequence_length")
    except (AttributeError, TypeError, ValueError):
        parameter = None
    if parameter is not None and isinstance(parameter.default, int) and parameter.default > 0:
        return parameter.default
    limit = int(getattr(tokenizer, "model_max_length", 0) or 0)
    # Tokenizers use very large sentinels when they have no fixed limit.
    return limit if 0 < limit <= 1_000_000 else 0


def _as_encoded(tokenizer: Any, text: str) -> str:
    """The text as the pipeline hands it to the tokenizer: chat-templated when it has a template."""
    if not getattr(tokenizer, "chat_template", None):
        return text
    try:
        return str(tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True))
    except Exception:  # noqa: BLE001 — fall back to the raw text
        return text


def _warn_prompt_truncation(
    pipe: Any, prompt: str, negative_prompt: str, warnings: list[str] | None,
    spec: FamilySpec | None = None,
) -> None:
    """Surface truncation by the encoder that carries the prompt.

    That is the family's large text encoder (T5 for FLUX.1, not its 77-token
    CLIP), read at the pipeline's `max_sequence_length`, since a Qwen3
    tokenizer reports no limit of its own while the pipeline cuts at 512.
    """
    if warnings is None:
        return
    name = spec.large_text_encoder.replace("text_encoder", "tokenizer") if spec else "tokenizer"
    tokenizer = getattr(pipe, name, None) or getattr(pipe, "tokenizer", None)
    if tokenizer is None:
        return
    limit = _sequence_limit(pipe, tokenizer)
    if limit <= 0:
        return
    for label, text in (("Prompt", prompt), ("Negative prompt", negative_prompt)):
        if not text.strip():
            continue
        try:
            encoded = tokenizer(_as_encoded(tokenizer, text), truncation=False,
                                add_special_tokens=True)
            ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
            if hasattr(ids, "shape"):
                length = int(ids.shape[-1])
            else:
                if ids and isinstance(ids[0], (list, tuple)):
                    ids = ids[0]
                length = len(ids)
        except Exception:  # noqa: BLE001 — a diagnostic must not break a render
            continue
        if length > limit:
            warnings.append(
                f"{label} is {length} tokens, but this model reads only {limit}; "
                "the remaining text was ignored. Shorten it or move the most important words first."
            )


def _merge_metrics(target: dict[str, float] | None, measured: dict[str, float]) -> None:
    """Keep the high-water mark when one job runs several GPU stages."""
    if target is None:
        return
    for name, value in measured.items():
        target[name] = max(float(target.get(name, 0.0)), float(value))


def warm_up() -> None:
    """Load and run one tiny forward so the first real job is genuinely warm."""
    try:
        generate(
            mode="txt2img", prompt="warm-up", steps=1, guidance=0.0, seed=0,
            width=256, height=256, model=settings.local_image_model,
            sampler="default", loras=[], warnings=[],
        )
    except Exception as e:  # noqa: BLE001 — warm-up is best-effort
        logger.warning("warm-up skipped: %s", e)


# ---- ControlNet (Z-Image Fun Union; experimental, ENABLE_CONTROLNET) -------
CONTROLNET_WEIGHT_FILE = "Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors"


def _prefetch_controlnet(rep: LoadReporter) -> None:
    """Cache ControlNet bytes before entering the shared device section."""
    if _controlnet_key() in _STORE.entries:
        return
    with _DOWNLOAD_LOCK:
        if _controlnet_key() in _STORE.entries:
            return
        rep.stage("downloading", f"ControlNet union weights ({CONTROLNET_WEIGHT_FILE})")
        hf_hub_download(
            settings.controlnet_model,
            CONTROLNET_WEIGHT_FILE,
            token=settings.hf_token or None,
            cache_dir=settings.hf_hub_path,
            revision=revision_for(settings.controlnet_model),
        )


def _get_controlnet(report: LoadReporter | None = None, *, local_files_only: bool = False):
    """The ControlNet, held in the store like any component so a plan can evict it."""
    key = _controlnet_key()
    if key not in _STORE.entries:
        import torch
        from diffusers import ZImageControlNetModel

        rep = report or LoadReporter(None)
        rep.stage("downloading", f"ControlNet union weights ({CONTROLNET_WEIGHT_FILE})")
        path = hf_hub_download(
            settings.controlnet_model,
            CONTROLNET_WEIGHT_FILE,
            token=settings.hf_token or None,
            cache_dir=settings.hf_hub_path,
            local_files_only=local_files_only,
            revision=revision_for(settings.controlnet_model),
        )
        logger.info("loading ControlNet %s", CONTROLNET_WEIGHT_FILE)
        rep.stage("loading", "ControlNet union weights")
        module = ZImageControlNetModel.from_single_file(path, torch_dtype=torch.bfloat16)
        _STORE.add(key, module, _controlnet_bytes(), Placement.GPU)
        rep.stage("ready", "ControlNet union weights")
    _STORE.entries[key].last_used = _STORE.tick()
    return _STORE.entries[key].module


def generate_control(
    *, prompt: str, negative_prompt: str = "", steps: int = 8, guidance: float = 1.0,
    seed: int, width: int, height: int, control_image: Image.Image,
    control_weight: float = 0.7,
    progress_cb: Callable[..., None] | None = None,
    metrics: dict[str, float] | None = None,
    report: LoadReporter | None = None,
) -> Image.Image:
    """Txt2img guided by a control map (canny/depth/pose). Local GPU, Turbo model.

    ControlNet cannot run beside CPU offload: accelerate's hooks move the
    transformer in and out while the ControlNet stays resident, and the
    mismatch trips a CUDA illegal memory access that poisons the context for
    the whole process. It cannot be caught, only not attempted, so the real
    placement decides: refused before anything loads under LOCAL_OFFLOAD=on,
    and after planning when the plan offloaded the model.
    CONTROLNET_OFFLOAD=rehook is the experimental path that reconciles the two.
    """
    rehook = settings.controlnet_offload.strip().lower() == "rehook"
    if settings.local_offload is OffloadMode.ON and not rehook:
        raise RuntimeError(_controlnet_refusal("LOCAL_OFFLOAD=on forces CPU offload"))

    from . import vram

    model = settings.local_image_model
    if progress_cb:
        progress_cb(0.0, f"loading local model {model} (first run may download weights)")
    with (report or LoadReporter(None)) as rep:
        _prefetch_controlnet(rep)
        working = vram.working_bytes(width, height)
        controlnet = {_controlnet_key(): _controlnet_bytes()}
        with _model_locked(model, rep, working=working, extra=controlnet) as loaded:
            comp, _classes = loaded
            assembly = _STORE.assemblies[model]
            offloaded = assembly.placement is Placement.OFFLOAD
            if offloaded and not rehook:
                raise RuntimeError(_controlnet_refusal(
                    f"{short_name(model)} is CPU-offloaded because {assembly.offload_reason}"))
            import torch
            from diffusers import ZImageControlNetPipeline

            cn = _get_controlnet(rep, local_files_only=True)
            pipe: Any
            pipe, how = offload.prepare_controlnet_pipeline(
                comp, cn, ZImageControlNetPipeline, offload=offloaded)
            logger.info("controlnet pipeline: %s", how)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            kwargs: dict = {
                "prompt": prompt, "num_inference_steps": steps, "guidance_scale": guidance,
                "width": width, "height": height, "generator": gen,
                "control_image": fit_image(control_image, width, height),
                "controlnet_conditioning_scale": float(control_weight),
                "callback_on_step_end": _callback(progress_cb, steps, width, height, model),
            }
            if negative_prompt:
                kwargs["negative_prompt"] = negative_prompt
            if progress_cb:
                progress_cb(0.0, "starting denoising")

            vram.reset_peak_vram()
            try:
                out = pipe(**_supported_call_kwargs(pipe, kwargs))
            except Exception:
                _merge_metrics(metrics, vram.peak_vram())
                # The rehook path stripped the borrowed components' accelerate
                # hooks. Kept resident, they would hand the next generation a
                # pipeline that believes it is offloaded and is not, so the model
                # and the ControlNet, hooked and on the CPU, are evicted and reload
                # clean.
                if offloaded:
                    _STORE.evict({*assembly.keys.values(), _controlnet_key()})
                _free()
                raise
            _merge_metrics(metrics, vram.peak_vram())
            if offloaded:
                _STORE.evict({*assembly.keys.values(), _controlnet_key()})
            _soft_free_if_pressure()
            return out.images[0]


def _controlnet_refusal(why: str) -> str:
    return (f"ControlNet cannot run with CPU offload: {why}. The offload hooks and the "
            "resident ControlNet disagree about device placement and CUDA aborts the "
            "process. Set LOCAL_OFFLOAD=auto (or off) so the model stays on the GPU, free "
            "GPU memory, or set CONTROLNET_OFFLOAD=rehook to use the experimental path "
            "that reconciles the two.")


def _controlnet_key() -> ComponentKey:
    return ComponentKey(settings.controlnet_model, CONTROLNET_WEIGHT_FILE,
                        revision_for(settings.controlnet_model) or "main", "none")


def _controlnet_bytes() -> int:
    """Device bytes the ControlNet occupies, from its header."""
    from ..engine import weights

    try:
        path = hf_hub_download(
            settings.controlnet_model, CONTROLNET_WEIGHT_FILE, token=settings.hf_token or None,
            cache_dir=settings.hf_hub_path, local_files_only=True,
            revision=revision_for(settings.controlnet_model))
        return weights.device_bytes(weights.read_header(Path(path)), "none")
    except Exception:  # noqa: BLE001 — the margin absorbs an unknown size
        return 0


def _set_vae_tiling(pipe: Any, width: int, height: int) -> None:
    """Turn VAE tiling on only when the decode would not otherwise fit.

    Tiling used to be unconditional, which meant every generation paid for seam
    artefacts and extra passes to survive the largest case. The peak is
    predictable from the output area (see generators/vram.py), so it can be a
    decision instead of a default.

    Entirely best-effort: a pipeline without these methods, or a card we cannot
    query, keeps whatever it had.
    """
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    from . import vram

    want_tiling = vram.should_tile_decode(width, height)
    method = "enable_tiling" if want_tiling else "disable_tiling"
    with contextlib.suppress(Exception):
        if want_tiling:
            # Match the estimator's exact sample-space tile. Diffusers derives
            # its latent tile from the VAE compression ratio; setting all three
            # attributes prevents a repo's arbitrary sample_size default from
            # invalidating the memory calculation.
            compression = max(1, int(getattr(pipe, "vae_scale_factor", 8) or 8))
            if hasattr(vae, "tile_sample_min_size"):
                vae.tile_sample_min_size = vram.VAE_TILE_SIZE
            if hasattr(vae, "tile_latent_min_size"):
                vae.tile_latent_min_size = max(1, vram.VAE_TILE_SIZE // compression)
            if hasattr(vae, "tile_overlap_factor"):
                vae.tile_overlap_factor = vram.VAE_TILE_OVERLAP
        getattr(vae, method)()


def _callback(progress_cb: Callable[..., None] | None, steps: int, width: int,
              height: int, model: str | None = None):
    if progress_cb is None:
        return None
    every = max(0, int(settings.preview_every))

    def cb(pipe, step, timestep, kw):
        prev = None
        if every and (step + 1) % every == 0 and (step + 1) < steps:
            # Preview conversion performs a device→host sync while GPU_LOCK is
            # held. With the UI closed there is nobody to receive the JPEG, so
            # consult the hub before paying for it. Progress itself still emits.
            from ..queue import hub

            if hub.has_subscribers:
                from . import preview as pv

                prev = pv.latents_to_jpeg(pipe, kw.get("latents"), width=width,
                                          height=height, model=model)
        progress_cb((step + 1) / max(1, steps), f"step {step + 1}/{steps}", preview=prev)
        return kw

    return cb


def effective_step_count(mode: str, steps: int, strength: float, model: str | None = None) -> int:
    """How many denoise callbacks diffusers will actually execute.

    Partial-denoise pipelines truncate the schedule by strength. SDXL floors
    `steps * strength`; the flow-family pipelines shipped here subtract an
    integer start index, which is equivalent to a ceiling. A latent-start
    family's image-to-image rounds to the nearest step (`latent_start`). Keep
    this pure and explicit so metadata, progress, and tests share one answer.
    """
    requested = max(1, int(steps))
    if mode in ("txt2img", "reference_edit"):
        return requested
    family = family_key(model or "")
    spec = by_id(family)
    if mode == "img2img" and spec is not None and spec.latent_start:
        from .latent_start import kept_steps

        return kept_steps(requested, max(1e-6, min(float(strength), 1.0)))
    scaled = requested * max(0.0, min(float(strength), 1.0))
    if family == "sdxl":
        return max(1, min(requested, int(scaled)))
    return max(1, min(requested, math.ceil(scaled)))


_MODE_OPERATION = {
    "txt2img": Operation.TEXT_TO_IMAGE,
    "img2img": Operation.IMAGE_TO_IMAGE,
    "inpaint": Operation.INPAINT,
    "reference_edit": Operation.REFERENCE_EDIT,
}


# What each mode cannot run without. Stated as data so the check and the message
# cannot drift apart.
_REQUIRED_INPUTS: dict[str, tuple[str, ...]] = {
    "txt2img": (),
    "img2img": ("image",),
    "inpaint": ("image", "mask"),
    "reference_edit": ("references",),
}

QUALITY_TIERS = ("Draft", "Standard", "High", "Ultra")

# Flux2KleinPipeline.__call__ resizes any reference above this area to it, keeping
# its aspect, before flooring both sides to the latent patch multiple.
REFERENCE_MAX_AREA = 1024 * 1024


class ReferenceInput(NamedTuple):
    """A reference as the pipeline will encode it."""

    width: int
    height: int
    downscaled: bool

    def tokens(self, multiple: int) -> int:
        return (self.width // multiple) * (self.height // multiple)


def reference_inputs(images: list[Image.Image], multiple: int) -> list[ReferenceInput]:
    """The size each reference reaches the VAE at, and whether it was shrunk to get there."""
    out = []
    for image in images:
        width, height = image.size
        downscaled = width * height > REFERENCE_MAX_AREA
        if downscaled:
            scale = math.sqrt(REFERENCE_MAX_AREA / (width * height))
            width, height = int(width * scale), int(height * scale)
        out.append(ReferenceInput(width // multiple * multiple,
                                  height // multiple * multiple, downscaled))
    return out


def _check_references(identified: Any, references: list[Image.Image]) -> None:
    """Refuse what the family's reference-edit pipeline cannot take, before any load."""
    spec = identified.spec
    if spec is None or spec.class_for(Operation.REFERENCE_EDIT) is None:
        raise ValueError(refusal(identified, Operation.REFERENCE_EDIT))
    limit = spec.max_reference_images
    if limit is not None and len(references) > limit:
        raise ValueError(
            f"{spec.label} takes at most {limit} reference images and {len(references)} "
            f"were given. Remove {len(references) - limit}; none is dropped automatically.")


def _reference_class(identified: Any, base_cls: type) -> type:
    """The family's reference-edit class; the loaded base class itself when they match."""
    name = identified.spec.class_for(Operation.REFERENCE_EDIT)
    if base_cls.__name__ == name:
        return base_cls
    import diffusers

    cls = getattr(diffusers, name, None)
    if cls is None:
        raise RuntimeError(f"{name} is not available in this diffusers build")
    return cls


def _prepare_reference_call(
    pipe: Any, references: list[Image.Image], width: int, height: int,
    warnings: list[str] | None, metrics: dict[str, float] | None,
) -> tuple[int, int]:
    """Check the pipeline takes references, and report what it will do to them.

    Returns the output size the pipeline will actually render: it floors each
    side to its latent patch multiple, so a size that is not one is floored here
    and said so.
    """
    try:
        parameters = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"cannot read {type(pipe).__name__}'s call signature") from e
    if "image" not in parameters:
        raise RuntimeError(f"{type(pipe).__name__} takes no reference images")
    multiple = 2 * int(getattr(pipe, "vae_scale_factor", 8) or 8)
    snapped = (max(multiple, width // multiple * multiple),
               max(multiple, height // multiple * multiple))
    if snapped != (width, height) and warnings is not None:
        warnings.append(f"Output size {width}×{height} is not a multiple of {multiple}; "
                        f"it was rounded down to {snapped[0]}×{snapped[1]}.")
    planned = reference_inputs(references, multiple)
    for number, (image, ref) in enumerate(zip(references, planned, strict=True), start=1):
        if ref.downscaled and warnings is not None:
            warnings.append(
                f"Reference {number} ({image.width}×{image.height}) is above the model's "
                f"{REFERENCE_MAX_AREA / 1e6:.2f} MP reference limit and was downscaled to "
                f"{ref.width}×{ref.height}.")
    _merge_metrics(metrics, {
        "reference_images": float(len(references)),
        "reference_tokens": float(sum(ref.tokens(multiple) for ref in planned)),
        "output_tokens": float((snapped[0] // multiple) * (snapped[1] // multiple)),
    })
    return snapped


def _reference_size(
    references: list[Image.Image], width: int, height: int, quality: str, family: str,
) -> tuple[int, int]:
    """Explicit dimensions win; otherwise the base image's aspect at the tier's area."""
    if width and height:
        return width, height
    if quality not in QUALITY_TIERS:
        raise ValueError(f"unknown quality {quality!r}; expected one of {', '.join(QUALITY_TIERS)}")
    base = references[0]
    return dims_for_ratio(base.width, base.height, tier=quality, device="local", family=family)


def _missing_message(mode: str, missing: list[str]) -> str:
    """The one place the wording lives, so the two checks below cannot diverge."""
    needs = " and ".join(_REQUIRED_INPUTS.get(mode, ())) or "no inputs"
    named = " and ".join(missing)
    was = "was" if len(missing) == 1 else "were"
    return (f"{mode} needs {needs}, but {named} {was} not attached. "
            "If this is a rerun, the original upload may have been swept.")


def _require_inputs(mode: str, image: Image.Image | None,
                    mask: Image.Image | None,
                    references: list[Image.Image] | None = None) -> None:
    """Refuse a request whose required inputs are missing, before anything costly.

    A real exception rather than an `assert`, for two reasons. `python -O` strips
    asserts, which would turn a missing image into an AttributeError somewhere
    inside diffusers in exactly the build where a clear message matters most. And
    an AssertionError is not something a user can act on: this names the input,
    and names the likeliest cause, which is a rerun whose original upload was
    swept by the orphan sweeper.

    Checked before the GPU lock is taken, so a bad request never waits behind a
    90-second model load only to be told it was never going to run.
    """
    have = {"image": image, "mask": mask, "references": references or None}
    missing = [name for name in _REQUIRED_INPUTS.get(mode, ())
               if have.get(name) is None]
    if missing:
        raise ValueError(_missing_message(mode, missing))
    if mode == "reference_edit" and (image is not None or mask is not None):
        raise ValueError("reference_edit takes its base image as the first of `references`; "
                         "`image` and `mask` are not used by this mode.")
    if references and mode not in ("reference_edit", "img2img"):
        raise ValueError(f"{mode} does not use reference images; use mode reference_edit.")


def _need(value: Image.Image | None, what: str, mode: str) -> Image.Image:
    """The same guarantee at the point of use, where the type checker can see it.

    `_require_inputs` has already run, so this never fires. It exists because a
    guarantee established thirty lines earlier is invisible to mypy, and the
    honest way to close that gap is to check again rather than to cast or assert
    the checker into silence. The message comes from the same function, so the
    two can never disagree.
    """
    if value is None:
        raise ValueError(_missing_message(mode, [what]))
    return value


def generate(
    *, mode: str, prompt: str, negative_prompt: str = "", steps: int = 8, guidance: float = 1.0,
    seed: int, width: int = 0, height: int = 0, resolution: str = "720p", orientation: str = "portrait",
    image: Image.Image | None = None, mask: Image.Image | None = None, strength: float = 0.6,
    model: str | None = None, loras: list[dict] | None = None, sampler: str = "default",
    references: list[Image.Image] | None = None, quality: str = "Standard",
    progress_cb: Callable[..., None] | None = None,
    report: LoadReporter | None = None, warnings: list[str] | None = None,
    metrics: dict[str, float] | None = None,
) -> Image.Image:
    """Run one local image generation. Serialized by the shared GPU lock.

    `report`, when given, narrates a model load — the 60-120 second stall that
    happens when this job needs a model the GPU is not currently holding.

    `warnings`, when given, collects things that went wrong without failing the
    job — an adapter that could not be applied, so far. The images still exist,
    which is exactly why this cannot be an exception, and exactly why it must
    not be only a log line either.

    `mode="reference_edit"` runs the family's reference-edit pipeline with
    `references` passed in order as its `image` argument. The first is the base:
    without explicit `width`/`height` the output takes its aspect at `quality`'s
    area. The output is denoised from noise with every reference as conditioning;
    no source pixels are kept, and the pipeline has no strength or per-reference
    weight, so neither is offered. A reference the pipeline will shrink is named
    in `warnings`; reference and output token counts go to `metrics`.

    `mode="img2img"` on a latent-start family (FLUX.2 klein) runs its
    text-to-image pipeline from `image` encoded and noised to `strength`'s
    point on the model's own schedule (`latent_start`), with any `references`
    as conditioning images. Strength runs whole steps; what ran goes to
    `metrics`, and a strength that was rounded is named in `warnings`.
    """
    _require_inputs(mode, image, mask, references)
    model = model or settings.local_image_model
    identified = for_model(model)
    if not identified.allows(_MODE_OPERATION[mode]):
        raise ValueError(refusal(identified, _MODE_OPERATION[mode]))
    refs = list(references or [])
    latent_start = (mode == "img2img" and identified.spec is not None
                    and identified.spec.latent_start)
    if mode == "reference_edit":
        _check_references(identified, refs)
        width, height = _reference_size(refs, width, height, quality, identified.family)
    elif refs and not latent_start:
        raise ValueError(f"{short_name(model)} image-to-image takes no reference images; "
                         "only a model that runs it from latents with reference conditioning "
                         "(FLUX.2 klein) does.")
    elif refs:
        _check_references(identified, refs)

    import torch

    if not width or not height:
        width, height = res_for(resolution, orientation)

    from . import vram

    reference_pixels = max((min(r.width * r.height, REFERENCE_MAX_AREA) for r in refs), default=0)
    working = vram.working_bytes(width, height, reference_pixels)
    if progress_cb:
        progress_cb(0.0, f"loading local model {model} (first run may download weights)")
    with (report or LoadReporter(None)) as rep, \
            _model_locked(model, rep, working=working) as loaded:
        comp, (base_cls, img2img_cls, inpaint_cls) = loaded
        assembly = _STORE.assemblies[model]
        if assembly.placement is Placement.OFFLOAD and warnings is not None:
            warnings.append(f"{short_name(model)} ran with CPU offload, which is slower, "
                            f"because {assembly.offload_reason}.")
        if mode == "reference_edit":
            cls = _reference_class(identified, base_cls)
        else:
            cls = {"txt2img": base_cls, "img2img": img2img_cls, "inpaint": inpaint_cls}[mode]
        if cls is None:
            raise RuntimeError(f"{model} has no pipeline for {mode}")
        pipe = _pipeline(cls, comp, model)
        if refs:
            width, height = _prepare_reference_call(pipe, refs, width, height, warnings, metrics)
        if (guidance > 1 and warnings is not None
                and getattr(getattr(pipe, "config", None), "is_distilled", False)):
            warnings.append("This checkpoint is step-distilled and ignores Guidance; "
                            f"{guidance:g} had no effect.")
        # Scheduler is per-call: _pipeline builds a fresh pipeline object each
        # time, so this cannot leak into the next generation the way an adapter
        # would. Raises on an unusable choice rather than silently ignoring it.
        from . import schedulers
        schedulers.apply(pipe, sampler, model=model)
        applied = _apply_loras(pipe, model, loras or [])
        if applied.desc:
            logger.info("LoRAs active: %s", applied.desc)
        if applied.skipped and warnings is not None:
            warnings.append("These LoRAs were not applied: "
                            + "; ".join(applied.skipped))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        actual_steps = effective_step_count(mode, steps, strength, model)
        kwargs: dict = {
            "prompt": prompt, "num_inference_steps": steps,
            "generator": gen,
            "callback_on_step_end": _callback(progress_cb, actual_steps, width, height, model),
        }
        guidance_mode = identified.spec.guidance if identified.spec else None
        kwargs.update(_cfg_call_kwargs(pipe, guidance, negative_prompt, guidance_mode))
        from . import variants

        if ((variant := variants.by_repo(model))
                and variant.cfg_truncation < 1.0 and guidance > 0):
            kwargs["cfg_truncation"] = variant.cfg_truncation
        _apply_negative(kwargs, negative_prompt, guidance, identified.spec, warnings)
        _warn_prompt_truncation(pipe, prompt, str(kwargs.get("negative_prompt") or ""),
                                warnings, identified.spec)
        if mode == "txt2img":
            kwargs.update(width=width, height=height)
        elif mode == "reference_edit":
            kwargs.update(image=refs, width=width, height=height)
        elif latent_start:
            if refs:
                kwargs["image"] = refs
        elif mode == "img2img":
            # Cover-fit (scale + center-crop) — never stretch the input's aspect.
            kwargs.update(image=fit_image(_need(image, "image", mode), width, height),
                          strength=strength, width=width, height=height)
        elif mode == "inpaint":
            # Image and mask share dimensions, so the identical cover-fit keeps them aligned.
            kwargs.update(
                image=fit_image(_need(image, "image", mode), width, height),
                mask_image=fit_image(_need(mask, "mask", mode), width, height).convert("L"),
                strength=strength, width=width, height=height)

        if progress_cb:
            progress_cb(0.0, "starting denoising")
        # Take the free-memory reading as late as the pipeline API permits,
        # after scheduler and adapter setup. The decode happens inside __call__,
        # so there is no safe hook between denoising and VAE decode.
        _set_vae_tiling(pipe, width, height)
        vram.reset_peak_vram()
        try:
            if latent_start:
                start_kwargs, start = _latent_start(
                    pipe, fit_image(_need(image, "image", mode), width, height),
                    width=width, height=height, steps=steps, strength=strength,
                    generator=gen)
                kwargs.update(start_kwargs)
                _merge_metrics(metrics, {"start_sigma": round(start.start_sigma, 4),
                                         "strength_effective": start.effective_strength})
                if start.effective_strength != strength and warnings is not None:
                    warnings.append(
                        f"Strength {strength:g} ran as {start.effective_strength:g}: "
                        f"{short_name(model)} keeps whole steps of its {start.steps}-step "
                        f"schedule, so it ran {start.kept} from noise level "
                        f"{start.start_sigma:.2f}.")
            out = pipe(**_supported_call_kwargs(pipe, kwargs))
        except Exception:
            _merge_metrics(metrics, vram.peak_vram())
            # Cancellation and failed kernels may leave live temporaries. The
            # heavy path is justified here; successful items keep reusable
            # allocator blocks unless `_soft_free_if_pressure` sees real hoarding.
            _free()
            raise
        _merge_metrics(metrics, vram.peak_vram())
        _soft_free_if_pressure()
        image_out = out.images[0]
        _warn_degenerate_output(image_out, warnings)
        return image_out
