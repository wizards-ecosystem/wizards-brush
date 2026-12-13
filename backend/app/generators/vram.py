"""Estimating VRAM before spending it.

Our out-of-memory handling is a recovery path: catch it, free the pipelines, tell
the user to lower the tier. That is the right behaviour once it has happened, and
it is a bad substitute for not hitting it.

The peak of a generation is not the weights — those are known and resident — it
is the VAE decode at the end, which allocates activations proportional to the
output area. That allocation is predictable, so the decision to tile it can be
made before the run rather than after the failure.

The constant is measured, not derived: bytes of peak working memory per output
pixel per element. It will be wrong for a VAE nobody has measured; `SAFETY`
exists to absorb that, and the whole thing degrades to "do not tile" rather
than to a crash. The same estimate is the working memory the loader's plan
reserves for a request, so a plan that fits never needs a tiled decode.

Adapted in design from InvokeAI's `backend/util/vae_working_memory.py`
(Apache-2.0).
"""
from __future__ import annotations

import shutil

from .. import log

logger = log.get("vram")

# Bytes of peak working memory per output pixel, per byte of element size.
# Measured 2026-12-12 on an RTX 4070 Ti SUPER: the bf16 decode of Z-Image's
# AutoencoderKL peaked at 1216-1217 from 768x768 to 1280x1280, and a whole
# Z-Image generation's working memory was the decode's to within 0.1%.
# InvokeAI's 2200, kept until then, overstated it by 1.8x and tiled decodes
# that fitted.
DECODE_PER_PIXEL = 1220

# Everything not accounted for: fragmentation, the allocator's own reserve,
# whatever else is resident. A generous margin is cheap; an OOM is not.
SAFETY = 1.35

# Tiling costs quality at the seams and time in overlap. Only worth it when a
# single-pass decode genuinely will not fit.
TILE_THRESHOLD = 0.9

# The exact geometry installed on Diffusers VAEs by local_image._set_vae_tiling.
# Keeping it here makes the memory estimate and the decoder consume one value.
VAE_TILE_SIZE = 512
VAE_TILE_OVERLAP = 0.25


def decode_bytes(width: int, height: int, *, fp32: bool = False,
                 tile_size: int | None = None) -> int:
    """Estimated peak working memory for a VAE decode, in bytes.

    With `tile_size`, the estimate is for one tile plus 25% for overlap and
    per-tile overhead — which is what makes "would tiling fit?" answerable.
    """
    element = 4 if fp32 else 2
    if tile_size:
        pixels = tile_size * tile_size
        return int(pixels * element * DECODE_PER_PIXEL * SAFETY * 1.25)
    return int(width * height * element * DECODE_PER_PIXEL * SAFETY)


def working_bytes(width: int, height: int, reference_pixels: int = 0) -> int:
    """Activation memory a generation needs beyond its weights.

    Measured 2026-12-12: a Z-Image or FLUX.2 klein generation peaked at its
    VAE decode, and a klein reference edit at the larger of that decode and the
    encode of its largest reference (1.63 GB for a 768x768 output from 1024x1024
    references, against 1.44 GB to decode 768x768). Sizing by the larger of the
    two areas covers both with the decode's margin.
    """
    return decode_bytes(1, max(width * height, reference_pixels))


def allocated_bytes() -> int:
    """Live CUDA allocations now; 0 off CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        torch.cuda.synchronize()
        return int(torch.cuda.memory_allocated())
    except Exception:  # noqa: BLE001 — a measurement must never raise
        return 0


def free_vram_bytes() -> int | None:
    """Free VRAM right now, or None if that cannot be determined.

    None is a real answer and every caller must treat it as "do not make a
    decision" rather than as zero — guessing that nothing is free would make us
    tile everything.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, _total = torch.cuda.mem_get_info()
        stats = torch.cuda.memory_stats()
        return _free_plus_reclaimable(
            int(free),
            int(stats.get("reserved_bytes.all.current", 0)),
            int(stats.get("active_bytes.all.current", 0)),
        )
    except Exception:  # noqa: BLE001 — an estimate must never raise
        return None


def _free_plus_reclaimable(driver_free: int, reserved: int, active: int) -> int:
    """Driver-free memory plus unused blocks held by PyTorch's allocator."""
    return max(0, int(driver_free)) + max(0, int(reserved) - int(active))


def reset_peak_vram() -> None:
    """Start a per-item CUDA high-water measurement; a no-op off CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 — diagnostics never fail generation
        return


def peak_vram() -> dict[str, float]:
    """Peak live and allocator-reserved CUDA memory since the last reset."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "peak_vram_gb": round(int(torch.cuda.max_memory_allocated()) / 1024 ** 3, 3),
            "peak_reserved_vram_gb": round(int(torch.cuda.max_memory_reserved()) / 1024 ** 3, 3),
        }
    except Exception:  # noqa: BLE001 — diagnostics never fail generation
        return {}


def should_tile_decode(width: int, height: int, *, fp32: bool = False) -> bool:
    """Whether a full-frame decode is likely to run out of memory.

    False when free VRAM is unknown: tiling on a guess would cost quality and
    time on every generation for a problem that may not exist.
    """
    free = free_vram_bytes()
    if free is None:
        return False
    needed = decode_bytes(width, height, fp32=fp32)
    tile = needed > free * TILE_THRESHOLD
    if tile:
        tiled_needed = decode_bytes(
            width, height, fp32=fp32, tile_size=VAE_TILE_SIZE)
        logger.info(
            "decode of %dx%d needs ~%.1f GB and %.1f GB is free — tiling at %d px "
            "(~%.1f GB per tile)",
            width, height, needed / 1024 ** 3, free / 1024 ** 3,
            VAE_TILE_SIZE, tiled_needed / 1024 ** 3)
        if tiled_needed > free * TILE_THRESHOLD:
            logger.warning(
                "even one %d px VAE tile is estimated at %.1f GB against %.1f GB free; "
                "tiling is still the lowest-memory path but this decode may fail",
                VAE_TILE_SIZE, tiled_needed / 1024 ** 3, free / 1024 ** 3)
    return tile


def describe(width: int, height: int, *, fp32: bool = False) -> dict:
    """The numbers behind the decision, for logs and diagnostics."""
    free = free_vram_bytes()
    needed = decode_bytes(width, height, fp32=fp32)
    return {
        "output": f"{width}x{height}",
        "decode_estimate_gb": round(needed / 1024 ** 3, 2),
        "tile_size": VAE_TILE_SIZE,
        "tile_estimate_gb": round(
            decode_bytes(width, height, fp32=fp32, tile_size=VAE_TILE_SIZE) / 1024 ** 3, 2),
        "free_vram_gb": round(free / 1024 ** 3, 2) if free is not None else None,
        "would_tile": should_tile_decode(width, height, fp32=fp32),
    }


# ---- host RAM ------------------------------------------------------------
# The same idea one level out, for a failure that is much worse than an OOM.
# Asking a 20 GB VM for more than it has does not raise: the kernel OOM killer
# fires and, under WSL, takes the VM with it. The loader therefore sizes what a
# load will hold in host memory before starting it (see local_image._host_need).

# Weights are not the whole host footprint: the allocator, the CUDA context and
# the loader's staging buffers sit alongside them.
HOST_SAFETY = 1.15

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pth", ".ckpt")

# A model fetch is not allowed to consume the filesystem's last gigabyte. The
# size of an arbitrary Diffusers repo is not reliably knowable without asking
# the Hub (and whole-repo totals overcount alternate weight formats), so this is
# a deliberately modest hard floor rather than a fabricated per-model number.
# It catches the dangerous case — beginning a multi-GB fetch on an already-full
# volume — while unknown measurements and healthy caches remain permissive.
DISK_RESERVE_BYTES = 1 * 1024 ** 3
MIN_MODEL_FETCH_BYTES = 8 * 1024 ** 3


def free_model_disk_bytes() -> int | None:
    """Free bytes on the filesystem that actually holds the HF cache."""
    from ..config import settings

    try:
        # ensure_dirs creates the cache in normal startup. Walking to an
        # existing parent keeps this probe usable in scripts before that point.
        path = settings.hf_hub_path
        while not path.exists() and path != path.parent:
            path = path.parent
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def model_download_shortfall(model: str) -> tuple[int, int] | None:
    """(required free bytes, actual free bytes) before a cold/partial fetch.

    A ready snapshot needs no download headroom. Unknown disk capacity permits
    the load: a false refusal is worse than proceeding when the OS cannot report
    the filesystem. Partial caches still get the floor because a one-byte
    fragment is every bit as incomplete as a nearly finished transfer.
    """
    from ..backends.local import _cache_status

    if _cache_status(model)[0] == "ready":
        return None
    free = free_model_disk_bytes()
    if free is None:
        return None
    required = MIN_MODEL_FETCH_BYTES + DISK_RESERVE_BYTES
    return (required, free) if free < required else None


def free_host_ram_bytes() -> int | None:
    """Host RAM genuinely available right now, or None if it cannot be read.

    MemAvailable on Linux, ullAvailPhys on Windows: the operating system's own
    estimate of what a new allocation can get without paging, which already
    counts reclaimable cache. A raw "free" figure would read as almost nothing
    on a warm machine and make us refuse every load. See utils/hostmem.py.
    """
    from ..utils.hostmem import probe

    return probe().available_bytes


def snapshot_weight_bytes(
    model: str,
    *,
    filename_glob: str | None = None,
    largest_match_only: bool = False,
) -> int | None:
    """Weight bytes in the newest cached snapshot, optionally of matching files only.

    ``largest_match_only`` is for mutually exclusive checkpoint variants (for
    example Nunchaku INT4 versus NVFP4) that may both remain in the cache even
    though a load selects exactly one.
    Bytes are read from the cache rather than the Hub so this costs no network
    and works offline. None when the model has not been fetched yet is the
    honest answer, and callers treat it as "cannot decide", never as zero.

    Blob symlinks are resolved before stat: a snapshot directory is largely
    symlinks into `blobs/`, so an unresolved stat reports the size of the link.
    """
    from ..config import settings

    snapshots = settings.hf_hub_path / f"models--{model.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return None
    try:
        snaps = sorted((p for p in snapshots.iterdir() if p.is_dir()),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    if not snaps:
        return None
    sizes: list[int] = []
    for p in snaps[0].rglob("*"):
        if filename_glob is not None and not p.match(filename_glob):
            continue
        if p.suffix.lower() not in WEIGHT_SUFFIXES:
            continue
        try:
            sizes.append(p.resolve().stat().st_size)
        except OSError:  # a dangling symlink is a partial download
            continue
    if not sizes:
        return None
    return max(sizes) if largest_match_only else sum(sizes)


def model_weight_bytes(model: str) -> int | None:
    """Bytes of all weight files in the newest cached model snapshot."""
    return snapshot_weight_bytes(model)
