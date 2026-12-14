"""The guard that stops a CUDA OOM from becoming a machine-killing host OOM.

Asking a 20 GB VM for more memory than it has does not raise: the kernel OOM
killer fires and takes the process, and under WSL the VM goes with it. So a
load asks first, for what its planned placement holds in host memory: the
largest shard in transit while loading, plus every component when the plan
offloads them to the CPU. These tests pin that arithmetic, and that the guard
waits for memory before it gives up.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.engine.residency import ComponentKey, Placement, Plan
from backend.app.generators import components, local_image, vram

GIB = 1024 ** 3


def _part(role: str, estimate: int, transit: int, quant: str = "4bit") -> components.Part:
    key = ComponentKey("acme/model", role, "abc", quant)
    return components.Part(role=role, library="diffusers", class_name="X",
                           directory=Path("/nowhere") / role, key=key, quant=quant,
                           estimate=estimate, transit=transit)


def _layout(*parts: components.Part) -> components.Layout:
    return components.Layout("acme/model", Path("/nowhere"), "XPipeline", None, parts, {}, {})


def _plan(placement: Placement, load: tuple[ComponentKey, ...]) -> Plan:
    return Plan(placement, (), load, (), 0, None, "")


def test_a_gpu_load_holds_its_largest_shard_in_transit():
    transformer = _part("transformer", 3 * GIB, 5 * GIB)
    encoder = _part("text_encoder", 2 * GIB, 4 * GIB)
    lay = _layout(transformer, encoder)
    need = local_image._host_need(lay, _plan(Placement.GPU, (transformer.key, encoder.key)))
    assert need == int(5 * GIB * vram.HOST_SAFETY)


def test_a_cached_gpu_load_only_streams_the_quantized_shard(monkeypatch):
    from backend.app.generators import quantcache

    part = _part("transformer", 3 * GIB, 8 * GIB)
    lay = _layout(part)
    monkeypatch.setattr(quantcache, "transit_bytes", lambda fields: 2 * GIB)
    assert local_image._host_need(lay, _plan(Placement.GPU, (part.key,))) == int(
        2 * GIB * vram.HOST_SAFETY)
    assert local_image._host_need(lay, _plan(Placement.OFFLOAD, (part.key,))) == int(
        11 * GIB * vram.HOST_SAFETY)


def test_a_cache_miss_rechecks_the_source_shard_before_quantizing(monkeypatch):
    import sys
    from types import SimpleNamespace

    from backend.app.generators import quantcache

    _quiet(monkeypatch)
    part = _part("transformer", 3 * GIB, 8 * GIB)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        current_device=lambda: 0)))
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(X=object))
    monkeypatch.setattr(quantcache, "lookup", lambda fields: None)
    monkeypatch.setattr(vram, "free_host_ram_bytes", lambda: 4 * GIB)
    rep = SimpleNamespace(stage=lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="system RAM"):
        local_image._load_part("acme/model", part, Placement.GPU, rep, local_files_only=True)


def test_an_unquantised_gpu_load_holds_all_of_itself_in_transit():
    transformer = _part("transformer", 3 * GIB, 5 * GIB)
    vae = _part("vae", 8 * GIB, 2 * GIB, quant="none")
    lay = _layout(transformer, vae)
    need = local_image._host_need(lay, _plan(Placement.GPU, (transformer.key, vae.key)))
    assert need == int(8 * GIB * vram.HOST_SAFETY)


def test_only_components_still_to_load_count():
    transformer = _part("transformer", 3 * GIB, 5 * GIB)
    encoder = _part("text_encoder", 2 * GIB, 4 * GIB)
    lay = _layout(transformer, encoder)
    assert local_image._host_need(lay, _plan(Placement.GPU, (encoder.key,))) == int(
        4 * GIB * vram.HOST_SAFETY)
    assert local_image._host_need(lay, _plan(Placement.GPU, ())) == 0


def test_an_offloaded_model_lives_in_host_memory():
    transformer = _part("transformer", 23 * GIB, 10 * GIB)
    encoder = _part("text_encoder", 9 * GIB, 5 * GIB)
    lay = _layout(transformer, encoder)
    need = local_image._host_need(lay, _plan(Placement.OFFLOAD, (transformer.key, encoder.key)))
    assert need == int((10 + 23 + 9) * GIB * vram.HOST_SAFETY)
    assert need > 20 * GIB, "a bf16 12B model offloaded cannot be backed by a 20 GB VM"


def test_weight_bytes_follows_the_blob_symlinks(monkeypatch, tmp_path):
    """A HF snapshot directory is all symlinks into blobs/. Stat'ing the link
    instead of the target reports a few bytes and would make every model look
    like it fits."""
    from backend.app.config import settings

    repo = tmp_path / "models--acme--big" / "snapshots" / "abc123"
    blobs = tmp_path / "models--acme--big" / "blobs"
    repo.mkdir(parents=True)
    blobs.mkdir(parents=True)
    blob = blobs / "deadbeef"
    blob.write_bytes(b"0" * 4096)
    (repo / "model.safetensors").symlink_to(blob)
    (repo / "config.json").write_text("{}")      # not a weight file

    monkeypatch.setattr(type(settings), "hf_hub_path", property(lambda self: tmp_path))
    assert vram.model_weight_bytes("acme/big") == 4096


def _quiet(monkeypatch):
    monkeypatch.setattr(local_image, "_free", lambda: None)
    monkeypatch.setattr(local_image, "_RAM_WAIT_SECONDS", 0.0)


def test_it_waits_for_memory_instead_of_failing_the_job(monkeypatch):
    """Being short of RAM is a moment, not a verdict.

    An eviction frees gigabytes a moment later, so a job that merely arrived
    early would be marked failed forever for a condition that had already
    passed. It has to retry before it gives up.
    """
    readings = iter([4 * GIB, 4 * GIB, 16 * GIB])
    monkeypatch.setattr(vram, "free_host_ram_bytes", lambda: next(readings))
    _quiet(monkeypatch)
    stages: list[tuple] = []
    rep = type("R", (), {"stage": lambda self, *a, **k: stages.append(a)})()
    local_image._await_host_ram("some/model", 13 * GIB, rep)
    assert len(stages) == 2, "it should have re-checked until memory came free"


def test_it_still_gives_up_rather_than_stalling_the_queue_forever(monkeypatch):
    """The reason has to name the numbers."""
    monkeypatch.setattr(vram, "free_host_ram_bytes", lambda: 4 * GIB)
    _quiet(monkeypatch)
    rep = type("R", (), {"stage": lambda self, *a, **k: None})()
    with pytest.raises(RuntimeError, match=r"13\.0 GB"):
        local_image._await_host_ram("some/model", 13 * GIB, rep)


def test_an_unreadable_host_never_grounds_a_load(monkeypatch):
    monkeypatch.setattr(vram, "free_host_ram_bytes", lambda: None)
    _quiet(monkeypatch)
    rep = type("R", (), {"stage": lambda self, *a, **k: pytest.fail("waited")})()
    local_image._await_host_ram("some/model", 99 * GIB, rep)
