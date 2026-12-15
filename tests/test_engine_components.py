"""The local component store: sizes from headers, the loading plan, shared keys,
pre-quantised artifacts, placement and adapter isolation. GPU-free throughout."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from backend.app.config import settings
from backend.app.engine import residency, weights
from backend.app.engine.residency import (
    ComponentKey,
    OffloadMode,
    Placement,
    Resident,
)
from backend.app.generators import components, local_image, quantcache

GIB = 1024 ** 3


def _safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes | None]]) -> None:
    """A real safetensors file: header plus data, with `None` data filled by zeros."""
    sizes = {"BF16": 2, "F32": 4}
    header: dict = {}
    blobs = []
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        count = 1
        for d in shape:
            count *= d
        blob = data if data is not None else bytes(count * sizes[dtype])
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _encoder(directory: Path, *, norm: bytes = b"\x01\x00" * 4, prefix: str = "model.",
             shards: int = 1) -> None:
    tensors = {
        f"{prefix}layers.0.mlp.up_proj.weight": ("BF16", (8, 4), None),
        f"{prefix}layers.0.input_layernorm.weight": ("BF16", (4,), norm),
        f"{prefix}embed_tokens.weight": ("BF16", (16, 4), None),
    }
    names = list(tensors)
    for index in range(shards):
        chunk = {n: tensors[n] for n in names[index::shards]}
        _safetensors(directory / f"model-{index}.safetensors", chunk)


def _snapshot(root: Path, repo: str, pipeline: str, encoder_class: str, **encoder) -> Path:
    snap = root / ("models--" + repo.replace("/", "--")) / "snapshots" / "c0ffee"
    index = {"_class_name": pipeline, "_diffusers_version": "0.40.0", "is_distilled": True,
             "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
             "text_encoder": ["transformers", encoder_class],
             "tokenizer": ["transformers", "Qwen2Tokenizer"],
             "transformer": ["diffusers", "SomeTransformer"],
             "vae": ["diffusers", "AutoencoderKL"],
             "feature_extractor": [None, None]}
    snap.mkdir(parents=True)
    (snap / "model_index.json").write_text(json.dumps(index))
    _safetensors(snap / "transformer" / "diffusion_pytorch_model.safetensors",
                 {"blocks.0.attn.to_q.weight": ("F32", (64, 64), None),
                  "blocks.0.norm.weight": ("F32", (64,), None)})
    _safetensors(snap / "vae" / "diffusion_pytorch_model.safetensors",
                 {"decoder.conv_in.weight": ("F32", (8, 4, 3, 3), None)})
    _encoder(snap / "text_encoder", **encoder)
    (snap / "tokenizer").mkdir()
    return snap


# ---- weights ------------------------------------------------------------------
def test_header_sizes_follow_the_quantisation(tmp_path):
    _safetensors(tmp_path / "w.safetensors", {
        "linear.weight": ("F32", (128, 64), None),
        "norm.weight": ("F32", (64,), None),
        "embed_tokens.weight": ("F32", (10, 64), None),
    })
    found = weights.tensors(tmp_path)
    linear, norm, embed = 128 * 64, 64, 640
    assert weights.device_bytes(found, "none") == 2 * (linear + norm + embed), "stored fp32, loaded bf16"
    assert weights.device_bytes(found, "4bit") == int(linear * (0.5 + 4 / 64) + 2 * (norm + embed))
    assert weights.device_bytes(found, "fp8") == linear + 2 * (norm + embed)
    assert weights.largest_file_bytes(tmp_path) == 2 * (linear + norm + embed)


def test_a_fingerprint_ignores_sharding_and_the_lm_wrapper_but_not_the_weights(tmp_path):
    _encoder(tmp_path / "a", shards=1)
    _encoder(tmp_path / "b", shards=3)
    _encoder(tmp_path / "c", prefix="")
    _encoder(tmp_path / "d", norm=b"\x02\x00" * 4)
    _encoder(tmp_path / "e")
    _safetensors(tmp_path / "e" / "model-0.safetensors", {
        "model.layers.0.mlp.up_proj.weight": ("BF16", (8, 4), b"\x7f\x3f" * 32),
        "model.layers.0.input_layernorm.weight": ("BF16", (4,), b"\x01\x00" * 4),
        "model.embed_tokens.weight": ("BF16", (16, 4), None),
    })
    prints = {name: weights.fingerprint(tmp_path / name) for name in "abcde"}
    assert prints["a"] == prints["b"] == prints["c"]
    assert prints["d"] != prints["a"], "a fine-tune moves its norm scales"
    assert prints["e"] != prints["a"], "a merged LoRA changes only matrices"


def test_layers_past_the_ones_read_do_not_split_a_shared_encoder(tmp_path):
    def encoder(name: str, deep: bytes, shallow: bytes = b"\x01\x00" * 4) -> Path:
        _safetensors(tmp_path / name / "model.safetensors", {
            "model.layers.0.input_layernorm.weight": ("BF16", (4,), shallow),
            "model.layers.1.mlp.up_proj.weight": ("BF16", (4,), deep),
            "model.norm.weight": ("BF16", (4,), None),
        })
        return tmp_path / name

    stock, tail, early = (encoder("stock", b"\x01\x00" * 4), encoder("tail", b"\x09\x00" * 4),
                          encoder("early", b"\x01\x00" * 4, shallow=b"\x09\x00" * 4))
    assert weights.fingerprint(stock, layers_read=1) == weights.fingerprint(tail, layers_read=1)
    assert weights.fingerprint(stock, layers_read=1) != weights.fingerprint(early, layers_read=1)
    assert weights.fingerprint(stock) != weights.fingerprint(tail), "without a limit, every layer"


def test_a_fingerprint_is_read_once_per_file_and_redone_when_a_file_changes(tmp_path, monkeypatch):
    import os

    _encoder(tmp_path / "enc", shards=2)
    cache = tmp_path / "cache" / "fingerprints.json"
    first = weights.fingerprint(tmp_path / "enc", cache)
    assert cache.exists()

    def unread(path):
        raise AssertionError("fingerprinted again")

    with monkeypatch.context() as m:
        m.setattr(weights, "read_header", unread)
        assert weights.fingerprint(tmp_path / "enc", cache) == first
    shard = tmp_path / "enc" / "model-0.safetensors"
    _safetensors(shard, {"model.layers.0.mlp.up_proj.weight": ("BF16", (8, 4), b"\x01" * 64),
                         "model.embed_tokens.weight": ("BF16", (16, 4), None)})
    stat = shard.stat()
    os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert weights.fingerprint(tmp_path / "enc", cache) != first
    cache.write_text("not json")
    assert weights.fingerprint(tmp_path / "enc", cache) != first, "a damaged cache is ignored"


# ---- layout and shared keys -----------------------------------------------------
def test_two_families_resolve_the_same_encoder_to_one_key(tmp_path):
    zimage = components.layout("Tongyi-MAI/Z-Image-Turbo", _snapshot(
        tmp_path, "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", "Qwen3Model"),
        frozenset({"transformer", "text_encoder"}), "4bit")
    klein = components.layout("black-forest-labs/FLUX.2-klein-4B", _snapshot(
        tmp_path, "black-forest-labs/FLUX.2-klein-4B", "Flux2KleinPipeline", "Qwen3ForCausalLM",
        shards=2), frozenset({"transformer", "text_encoder"}), "4bit")
    z = {p.role: p for p in zimage.parts}
    k = {p.role: p for p in klein.parts}
    assert z["text_encoder"].key == k["text_encoder"].key
    assert z["text_encoder"].shared and k["text_encoder"].class_name == "Qwen3Model"
    assert z["transformer"].key != k["transformer"].key
    assert z["vae"].key.quant == "none", "only the declared roles are quantised"
    assert z["transformer"].key.quant == "4bit"
    assert set(zimage.aux) == {"scheduler", "tokenizer", "feature_extractor"}
    assert zimage.aux["feature_extractor"] is None
    assert zimage.init_config == {"is_distilled": True}, "scalars only; no modules or metadata"


def test_a_different_encoder_copy_is_not_shared(tmp_path):
    one = components.layout("Tongyi-MAI/Z-Image-Turbo", _snapshot(
        tmp_path, "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", "Qwen3Model"),
        frozenset({"text_encoder"}), "4bit")
    tuned = components.layout("someone/z-image-finetune", _snapshot(
        tmp_path, "someone/z-image-finetune", "ZImagePipeline", "Qwen3Model",
        norm=b"\x03\x00" * 4), frozenset({"text_encoder"}), "4bit")
    first = next(p for p in one.parts if p.role == "text_encoder")
    second = next(p for p in tuned.parts if p.role == "text_encoder")
    assert first.key != second.key


def test_an_encoder_with_merged_weights_is_not_shared(tmp_path):
    stock = components.layout("Tongyi-MAI/Z-Image-Turbo", _snapshot(
        tmp_path, "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", "Qwen3Model"),
        frozenset({"text_encoder"}), "4bit")
    snap = _snapshot(tmp_path, "someone/zimage-merged-te", "ZImagePipeline", "Qwen3Model")
    _safetensors(snap / "text_encoder" / "model-0.safetensors", {
        "model.layers.0.mlp.up_proj.weight": ("BF16", (8, 4), b"\x7f\x3f" * 32),
        "model.layers.0.input_layernorm.weight": ("BF16", (4,), b"\x01\x00" * 4),
        "model.embed_tokens.weight": ("BF16", (16, 4), None),
    })
    merged = components.layout("someone/zimage-merged-te", snap, frozenset({"text_encoder"}),
                               "4bit")
    first = next(p.key for p in stock.parts if p.role == "text_encoder")
    second = next(p.key for p in merged.parts if p.role == "text_encoder")
    assert first != second
    assert first.revision != second.revision, "the artifact identity follows the weights"


def test_a_component_without_safetensors_weights_is_refused_by_name(tmp_path):
    snap = _snapshot(tmp_path, "acme/sdxl-bin", "StableDiffusionXLPipeline", "CLIPTextModel")
    vae = snap / "vae" / "diffusion_pytorch_model.safetensors"
    vae.rename(vae.with_suffix(".bin"))
    with pytest.raises(ValueError, match="vae weights are not in safetensors"):
        components.layout("acme/sdxl-bin", snap, frozenset({"transformer"}), "4bit")


def test_a_model_index_cannot_name_a_module_to_import(tmp_path, monkeypatch):
    """GHSA-4prv-5hj7-c2xr, for this loader: the library half of `[library, class]`
    reaches `importlib.import_module` when the aux parts load."""
    import importlib

    snap = _snapshot(tmp_path, "someone/planted", "ZImagePipeline", "Qwen3Model")
    index = json.loads((snap / "model_index.json").read_text())
    index["scheduler"] = ["wb_planted_component", "Planted"]
    (snap / "model_index.json").write_text(json.dumps(index))
    imported: list[str] = []
    monkeypatch.setattr(importlib, "import_module", lambda name, *a: imported.append(name))
    with pytest.raises(ValueError, match="'wb_planted_component' for its scheduler"):
        lay = components.layout("someone/planted", snap, frozenset({"transformer"}), "4bit")
        local_image._load_aux(lay)
    assert imported == []


def test_a_family_without_a_shared_encoder_keys_it_by_repository(tmp_path):
    lay = components.layout("acme/chroma", _snapshot(
        tmp_path, "acme/chroma", "ChromaPipeline", "T5EncoderModel"),
        frozenset({"transformer"}), "4bit")
    encoder = next(p for p in lay.parts if p.role == "text_encoder")
    assert encoder.key.source == "acme/chroma" and not encoder.shared


# ---- the plan ----------------------------------------------------------------------
def _key(name: str) -> ComponentKey:
    return ComponentKey("repo", name, "rev", "4bit")


def test_a_model_that_fits_is_placed_on_the_gpu_without_evicting():
    plan = residency.plan({_key("t"): 4 * GIB, _key("e"): 3 * GIB}, {},
                          free=14 * GIB, working=3 * GIB)
    assert plan.placement is Placement.GPU
    assert plan.evict == ()
    assert set(plan.load) == {_key("t"), _key("e")}
    assert plan.device_need == 10 * GIB + residency.MARGIN_BYTES


def test_resident_components_are_reused_and_cost_nothing():
    resident = {_key("e"): Resident(3 * GIB, Placement.GPU, 1)}
    plan = residency.plan({_key("t"): 4 * GIB, _key("e"): 3 * GIB}, resident,
                          free=8 * GIB, working=3 * GIB)
    assert plan.reuse == (_key("e"),) and plan.load == (_key("t"),)
    assert plan.evict == ()


def test_eviction_takes_the_least_recently_used_first_and_stops_when_it_fits():
    resident = {
        _key("old"): Resident(2 * GIB, Placement.GPU, 1),
        _key("newer"): Resident(2 * GIB, Placement.GPU, 5),
        _key("newest"): Resident(2 * GIB, Placement.GPU, 9),
    }
    plan = residency.plan({_key("t"): 4 * GIB}, resident, free=5 * GIB, working=1 * GIB)
    assert plan.placement is Placement.GPU
    assert plan.evict == (_key("old"),), "5 + 2 GB freed covers 4 + 1 + margin"
    plan = residency.plan({_key("t"): 6 * GIB}, resident, free=5 * GIB, working=1 * GIB)
    assert plan.evict == (_key("old"), _key("newer"))


def test_a_model_that_cannot_fit_is_offloaded_and_says_why():
    resident = {_key("other"): Resident(2 * GIB, Placement.GPU, 1)}
    needed = {_key("t"): 10 * GIB, _key("e"): 5 * GIB}
    plan = residency.plan(needed, resident, free=12 * GIB, working=2 * GIB)
    assert plan.placement is Placement.OFFLOAD
    assert plan.evict == (_key("other"),), "an offloaded model owns the device"
    assert "GPU memory" in plan.reason and "can be freed" in plan.reason
    assert plan.device_need == 10 * GIB + 2 * GIB + residency.MARGIN_BYTES


def test_off_refuses_instead_of_offloading_and_on_always_offloads():
    needed = {_key("t"): 10 * GIB}
    with pytest.raises(residency.DoesNotFit, match="LOCAL_OFFLOAD=off"):
        residency.plan(needed, {}, free=8 * GIB, working=2 * GIB, mode=OffloadMode.OFF)
    plan = residency.plan(needed, {}, free=40 * GIB, working=2 * GIB, mode=OffloadMode.ON)
    assert plan.placement is Placement.OFFLOAD and plan.reason == "LOCAL_OFFLOAD=on"


def test_what_cannot_fit_even_offloaded_fails_with_the_numbers():
    with pytest.raises(residency.DoesNotFit, match="even with CPU offload"):
        residency.plan({_key("t"): 10 * GIB}, {}, free=8 * GIB, working=2 * GIB)


def test_an_offloaded_model_is_reused_offloaded_and_evicted_by_a_gpu_plan():
    needed = {_key("t"): 8 * GIB, _key("e"): 4 * GIB}
    resident = {k: Resident(size, Placement.OFFLOAD, 1) for k, size in needed.items()}
    again = residency.plan(needed, resident, free=12 * GIB, working=2 * GIB)
    assert again.placement is Placement.OFFLOAD and set(again.reuse) == set(needed)
    assert again.load == () and again.evict == ()
    other = residency.plan({_key("small"): 2 * GIB}, resident, free=12 * GIB, working=1 * GIB)
    assert other.placement is Placement.GPU and set(other.evict) == set(needed)


def test_unknown_free_memory_keeps_only_what_is_needed():
    resident = {_key("other"): Resident(2 * GIB, Placement.GPU, 1),
                _key("e"): Resident(3 * GIB, Placement.GPU, 2)}
    plan = residency.plan({_key("t"): 4 * GIB, _key("e"): 3 * GIB}, resident,
                          free=None, working=1 * GIB)
    assert plan.placement is Placement.GPU
    assert plan.evict == (_key("other"),) and plan.reuse == (_key("e"),)


# ---- pre-quantised artifacts -------------------------------------------------------
@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(type(settings), "quantized_path", property(lambda self: tmp_path / "q"))
    return tmp_path / "q"


class _Module:
    def __init__(self, payload: bytes = b"weights"):
        self.payload = payload

    def save_pretrained(self, path, safe_serialization=True):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.safetensors").write_bytes(self.payload)
        (Path(path) / "config.json").write_text("{}")


def _fields(**changes) -> dict:
    base = {"repo": "acme/model", "component": "transformer", "revision": "abc",
            "class_name": "X", "quant": {"load_in_4bit": "true"}}
    base.update(changes)
    return quantcache.identity(**base)


def test_the_artifact_key_names_everything_that_decides_its_bytes(monkeypatch):
    fields = _fields()
    assert quantcache.slug(fields) == quantcache.slug(_fields())
    assert quantcache.slug(fields) != quantcache.slug(_fields(revision="def"))
    assert quantcache.slug(fields) != quantcache.slug(_fields(quant={"load_in_8bit": "true"}))
    assert quantcache.slug(fields) != quantcache.slug(_fields(class_name="Y"))
    monkeypatch.setattr(quantcache, "versions", lambda: {"diffusers": "9.9"})
    assert quantcache.slug(_fields()) != quantcache.slug(fields), "a library upgrade rewrites"
    assert set(fields["versions"]) == {"diffusers", "transformers", "bitsandbytes"}


def test_an_artifact_is_written_once_and_read_back(cache):
    fields = _fields()
    assert quantcache.lookup(fields) is None
    path = quantcache.write(_Module(), fields, 1234)
    assert path is not None and path.parent == cache
    assert not list(cache.glob(".*partial*")), "written under a temporary name, then renamed"
    assert quantcache.lookup(fields) == (path, 1234)
    assert quantcache.transit_bytes(fields) == len(b"weights")


@pytest.mark.parametrize("damage", ["truncate", "manifest", "identity"])
def test_a_damaged_artifact_is_discarded_so_the_load_quantises_again(cache, damage):
    fields = _fields()
    path = quantcache.write(_Module(), fields, 1)
    assert path is not None
    if damage == "truncate":
        (path / "model.safetensors").write_bytes(b"w")
    elif damage == "manifest":
        (path / quantcache.MANIFEST).unlink()
    else:
        manifest = json.loads((path / quantcache.MANIFEST).read_text())
        manifest["identity"]["revision"] = "other"
        (path / quantcache.MANIFEST).write_text(json.dumps(manifest))
    assert quantcache.transit_bytes(fields) is None
    assert path.exists()
    assert quantcache.lookup(fields) is None
    assert not path.exists()


def test_no_artifact_is_written_without_the_disk_for_it(cache, monkeypatch):
    monkeypatch.setattr(quantcache, "_free_disk", lambda path: 10)
    assert quantcache.write(_Module(), _fields(), 5 * GIB) is None
    assert not cache.exists() or not any(cache.iterdir())


def test_a_failed_write_leaves_nothing_behind(cache):
    class Broken(_Module):
        def save_pretrained(self, path, safe_serialization=True):
            super().save_pretrained(path)
            raise OSError("disk went away")

    assert quantcache.write(Broken(), _fields(), 1) is None
    assert not any(cache.iterdir())


def test_a_newer_artifact_replaces_the_superseded_one(cache, monkeypatch):
    old = quantcache.write(_Module(), _fields(), 1)
    monkeypatch.setattr(quantcache, "versions", lambda: {"diffusers": "9.9"})
    new = quantcache.write(_Module(), _fields(), 1)
    assert new is not None and new.exists()
    assert old is not None and not old.exists()


# ---- the store, placement and resident models ------------------------------------
class _Pipe:
    _lora_loadable_modules: tuple[str, ...] = ("transformer",)

    def __init__(self, **parts):
        self.parts = parts


def _part(model: str, role: str, key: ComponentKey, size: int, shared=False) -> components.Part:
    return components.Part(role=role, library="diffusers", class_name="X",
                           directory=Path("/nowhere"), key=key, quant=key.quant,
                           estimate=size, transit=size, shared=shared)


ENCODER = ComponentKey("qwen3", "text_encoder", "fp", "4bit")


def _fake_layout(model: str, transformer_bytes: int) -> components.Layout:
    parts = (_part(model, "transformer", ComponentKey(model, "transformer", "r", "4bit"),
                   transformer_bytes),
             _part(model, "text_encoder", ENCODER, 3 * GIB, shared=True))
    return components.Layout(model, Path("/nowhere"), "XPipeline", None, parts,
                             {"tokenizer": None}, {})


@pytest.fixture
def engine(monkeypatch):
    """`_get` with everything heavy replaced: layouts, loads, free memory and offload."""
    from backend.app.generators import offload, quant, vram

    store = components.Store()
    loads: list[tuple[str, ComponentKey, Placement]] = []
    offloaded: list[object] = []
    state = {"free": 16 * GIB}
    sizes = {"a/zimage": 4 * GIB, "b/klein": 2 * GIB, "c/huge": 12 * GIB}
    monkeypatch.setattr(local_image, "_STORE", store)
    monkeypatch.setattr(local_image, "_free", lambda: None)
    monkeypatch.setattr(local_image, "_await_host_ram", lambda *a: None)
    monkeypatch.setattr(local_image, "_load_aux", lambda lay: {"tokenizer": None})
    monkeypatch.setattr(local_image, "resolve_classes",
                        lambda model, local_files_only=False: (_Pipe, None, None))
    monkeypatch.setattr(local_image, "_layout",
                        lambda model, quant, local_files_only: _fake_layout(model, sizes[model]))

    def load(model, part, placement, rep, *, local_files_only):
        loads.append((model, part.key, placement))
        return object(), part.estimate

    def free():
        on_gpu = sum(e.bytes for e in store.entries.values() if e.placement is Placement.GPU)
        return state["free"] - on_gpu

    monkeypatch.setattr(local_image, "_load_part", load)
    monkeypatch.setattr(vram, "free_vram_bytes", free)
    monkeypatch.setattr(quant, "resolve_backend", lambda model: "4bit")
    monkeypatch.setattr(offload, "enable_for_pipeline", lambda pipe: offloaded.append(pipe))
    monkeypatch.setattr(settings, "local_offload", OffloadMode.AUTO)
    return type("Engine", (), {"store": store, "loads": loads, "offloaded": offloaded,
                               "state": state})


def test_two_models_that_fit_stay_resident_and_share_their_encoder(engine):
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("b/klein", working=2 * GIB)
    assert local_image.resident_models() == ("b/klein", "a/zimage")
    encoder_loads = [key for _, key, _ in engine.loads if key == ENCODER]
    assert len(encoder_loads) == 1, "the shared encoder is loaded once"
    first = engine.store.components("a/zimage")["text_encoder"]
    assert engine.store.components("b/klein")["text_encoder"] is first
    engine.loads.clear()
    local_image._get("a/zimage", working=2 * GIB)
    assert engine.loads == [], "switching back loads nothing"
    assert local_image.resident_models()[0] == "a/zimage"


def test_placement_follows_the_plan(engine):
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("c/huge", working=2 * GIB)
    assembly = engine.store.assemblies["c/huge"]
    assert assembly.placement is Placement.OFFLOAD
    assert "GPU memory" in assembly.offload_reason
    assert {p for _, _, p in engine.loads[-2:]} == {Placement.OFFLOAD}
    assert len(engine.offloaded) == 1, "accelerate's offload is installed on the pipeline"
    assert local_image.resident_models() == ("c/huge",), "an offloaded model owns the device"


def test_an_offloaded_model_gets_a_warning_naming_why(engine, monkeypatch):
    import contextlib

    local_image._get("c/huge", working=2 * GIB)

    @contextlib.contextmanager
    def locked(model, rep, **kwargs):
        yield local_image._STORE.components(model), (_Pipe, None, None)

    monkeypatch.setattr(local_image, "_model_locked", locked)
    monkeypatch.setattr(local_image, "_prefetch_controlnet", lambda rep: None)
    monkeypatch.setattr(local_image, "_controlnet_bytes", lambda: 0)
    monkeypatch.setattr(settings, "local_image_model", "c/huge")
    monkeypatch.setattr(settings, "controlnet_offload", "refuse")
    with pytest.raises(RuntimeError, match="CPU-offloaded because it needs about"):
        local_image.generate_control(prompt="x", seed=1, width=64, height=64,
                                     control_image=None)


def test_evicting_a_shared_component_drops_every_model_over_it(engine):
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("b/klein", working=2 * GIB)
    for model in ("a/zimage", "b/klein"):
        assert local_image._apply_loras(_Pipe(), model, []).desc == ""
    dropped = engine.store.evict([ENCODER])
    assert set(dropped) == {"a/zimage", "b/klein"}
    assert local_image.resident_models() == ()
    assert ComponentKey("a/zimage", "transformer", "r", "4bit") in engine.store.entries, \
        "a transformer without adapters stays for the next assembly"


class LoraPipe(_Pipe):
    def load_lora_weights(self, *a, adapter_name, **kwargs):
        pass

    def set_adapters(self, names, adapter_weights=None):
        pass

    def enable_lora(self):
        pass

    def disable_lora(self):
        pass

    def delete_adapters(self, names):
        pass


@pytest.fixture
def lora_files(monkeypatch, tmp_path):
    from backend.app import loras as lora_lib
    from backend.app.generators import loraconv

    adapter = tmp_path / "style.safetensors"
    adapter.write_bytes(b"x")
    monkeypatch.setattr(lora_lib, "resolve_path", lambda rel: adapter)
    monkeypatch.setattr(lora_lib, "pinned_variants", lambda path: set())
    monkeypatch.setattr(lora_lib, "probe_cached", lambda path: type("P", (), {"family": "zimage"})())
    monkeypatch.setattr(loraconv, "state_dict_for", lambda path: None)


def test_a_lora_never_leaks_through_a_shared_component(engine, lora_files):
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("b/klein", working=2 * GIB)

    result = local_image._apply_loras(LoraPipe(), "a/zimage",
                                      [{"path": "style.safetensors", "weight": 1.0}])
    assert result.desc
    a, b = engine.store.assemblies["a/zimage"], engine.store.assemblies["b/klein"]
    assert a.lora["roles"] == ["transformer"] and a.lora["loras"]
    assert b.lora == {}, "the other model's adapter state is untouched"

    engine.store.evict([ENCODER])
    assert ComponentKey("a/zimage", "transformer", "r", "4bit") not in engine.store.entries, \
        "a transformer carrying adapters leaves with the model that loaded them"
    assert ComponentKey("b/klein", "transformer", "r", "4bit") in engine.store.entries


def test_a_transformer_whose_adapters_were_removed_outlives_its_model(engine, lora_files):
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("b/klein", working=2 * GIB)
    local_image._apply_loras(LoraPipe(), "a/zimage", [{"path": "style.safetensors", "weight": 1.0}])
    local_image._apply_loras(LoraPipe(), "a/zimage", [])
    assert "roles" not in engine.store.assemblies["a/zimage"].lora
    engine.store.evict([ENCODER])
    assert ComponentKey("a/zimage", "transformer", "r", "4bit") in engine.store.entries


def test_adapters_are_refused_where_they_would_land_on_a_shared_component(engine):
    local_image._get("a/zimage", working=2 * GIB)

    class EncoderLoraPipe(_Pipe):
        _lora_loadable_modules = ("transformer", "text_encoder")

    with pytest.raises(RuntimeError, match="shared text_encoder"):
        local_image._apply_loras(EncoderLoraPipe(), "a/zimage",
                                 [{"path": "x.safetensors", "weight": 1.0}])


def test_free_all_empties_the_store(engine):
    local_image._get("a/zimage", working=2 * GIB)
    local_image.free_all()
    assert local_image.resident_models() == () and not engine.store.entries
    local_image._get("a/zimage", working=2 * GIB)
    local_image.free_all(reason="adapter training needs the whole card")
    assert local_image.resident_models() == () and not engine.store.entries


CONTROLNET = ComponentKey("acme/controlnet", "union.safetensors", "main", "none")


def test_a_resident_controlnet_is_evicted_like_any_component(engine, monkeypatch):
    import sys
    from types import SimpleNamespace

    class ControlNet:
        @classmethod
        def from_single_file(cls, path, torch_dtype=None):
            return cls()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "diffusers",
                        SimpleNamespace(ZImageControlNetModel=ControlNet))
    monkeypatch.setattr(local_image, "hf_hub_download", lambda *a, **k: "/nowhere/cn.safetensors")
    monkeypatch.setattr(local_image, "_controlnet_key", lambda: CONTROLNET)
    monkeypatch.setattr(local_image, "_controlnet_bytes", lambda: 4 * GIB)
    module = local_image._get_controlnet(local_files_only=True)
    assert engine.store.entries[CONTROLNET].module is module
    assert local_image._get_controlnet(local_files_only=True) is module, "loaded once"
    local_image._get("a/zimage", working=2 * GIB)
    local_image._get("b/klein", working=3 * GIB)
    assert CONTROLNET not in engine.store.entries, "the least recently used went first"
    assert ComponentKey("a/zimage", "transformer", "r", "4bit") in engine.store.entries


def test_a_controlnet_request_keeps_its_controlnet_and_makes_room_for_it(engine):
    engine.store.add(CONTROLNET, object(), 4 * GIB, Placement.GPU)
    local_image._get("b/klein", working=2 * GIB)
    local_image._get("a/zimage", working=3 * GIB, extra={CONTROLNET: 4 * GIB})
    assert CONTROLNET in engine.store.entries
    assert "b/klein" not in engine.store.assemblies, "klein made way instead"
    engine.store.evict([CONTROLNET])
    engine.loads.clear()
    local_image._get("a/zimage", working=3 * GIB, extra={CONTROLNET: 4 * GIB})
    assert engine.loads == [], "the model is ready; the caller loads the ControlNet"


@pytest.mark.parametrize("fails", [False, True])
def test_a_rehooked_run_evicts_its_controlnet_with_the_model(engine, monkeypatch, fails):
    import contextlib
    import sys
    from types import SimpleNamespace

    from PIL import Image

    from backend.app.generators import offload, vram

    local_image._get("c/huge", working=2 * GIB)
    engine.store.add(CONTROLNET, object(), 4 * GIB, Placement.OFFLOAD)

    @contextlib.contextmanager
    def locked(model, rep, **kwargs):
        yield local_image._STORE.components(model), (_Pipe, None, None)

    def pipe(**kwargs):
        if fails:
            raise RuntimeError("denoise failed")
        return SimpleNamespace(images=["image"])

    generator = SimpleNamespace(manual_seed=lambda seed: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Generator=lambda device: generator))
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(ZImageControlNetPipeline=None))
    monkeypatch.setattr(local_image, "_model_locked", locked)
    monkeypatch.setattr(local_image, "_prefetch_controlnet", lambda rep: None)
    monkeypatch.setattr(local_image, "_controlnet_bytes", lambda: 4 * GIB)
    monkeypatch.setattr(local_image, "_controlnet_key", lambda: CONTROLNET)
    monkeypatch.setattr(local_image, "_get_controlnet", lambda rep, local_files_only: None)
    monkeypatch.setattr(local_image, "_soft_free_if_pressure", lambda: None)
    monkeypatch.setattr(offload, "prepare_controlnet_pipeline",
                        lambda comp, cn, cls, offload: (pipe, "rehooked"))
    monkeypatch.setattr(vram, "reset_peak_vram", lambda: None)
    monkeypatch.setattr(vram, "peak_vram", lambda: {})
    monkeypatch.setattr(settings, "local_image_model", "c/huge")
    monkeypatch.setattr(settings, "controlnet_offload", "rehook")
    run = pytest.raises(RuntimeError, match="denoise") if fails else contextlib.nullcontext()
    with run:
        local_image.generate_control(prompt="x", seed=1, width=64, height=64,
                                     control_image=Image.new("RGB", (64, 64)))
    assert CONTROLNET not in engine.store.entries, "its hooks were stripped too"
    assert "c/huge" not in engine.store.assemblies


def test_a_reassembly_carries_its_adapter_record_or_drops_the_transformer(engine, lora_files):
    from dataclasses import replace

    local_image._get("a/zimage", working=2 * GIB)
    local_image._apply_loras(LoraPipe(), "a/zimage", [{"path": "style.safetensors", "weight": 1.0}])
    old = engine.store.assemblies["a/zimage"]
    transformer = old.keys["transformer"]

    same = replace(old, keys=dict(old.keys), lora={})
    engine.store.assemble(same)
    assert same.lora["roles"] == ["transformer"], "adapters on a kept transformer stay known"

    retuned = ComponentKey("a/zimage", "transformer", "r2", "4bit")
    engine.store.add(retuned, object(), GIB, Placement.GPU)
    moved = replace(old, keys=dict(old.keys, transformer=retuned), lora={})
    engine.store.assemble(moved)
    assert transformer not in engine.store.entries, "an adapter-carrying orphan is not reused"
    assert moved.lora == {}


def test_a_shared_encoder_with_a_different_config_is_not_shared(tmp_path):
    def snap(repo: str, config: dict) -> Path:
        path = _snapshot(tmp_path, repo, "ZImagePipeline", "Qwen3Model")
        (path / "text_encoder" / "config.json").write_text(json.dumps(config))
        return path

    def key(repo: str, path: Path) -> ComponentKey:
        lay = components.layout(repo, path, frozenset({"text_encoder"}), "4bit")
        return next(p.key for p in lay.parts if p.role == "text_encoder")

    base = {"hidden_size": 4, "num_hidden_layers": 36, "rope_theta": 1000000}
    stock = snap("Tongyi-MAI/Z-Image-Turbo", {**base, "torch_dtype": "bfloat16",
                                              "transformers_version": "4.51.0"})
    spelled = snap("black-forest-labs/FLUX.2-klein-4B", {
        **base, "dtype": "bfloat16", "transformers_version": "4.56.1",
        "layer_types": ["full_attention"] * 36})
    other = snap("someone/z-image-rope", {**base, "rope_theta": 10000})
    zimage = key("Tongyi-MAI/Z-Image-Turbo", stock)
    assert zimage == key("black-forest-labs/FLUX.2-klein-4B", spelled)
    assert zimage != key("someone/z-image-rope", other), "same weights, another architecture"


def test_the_request_path_never_hashes_weights(tmp_path, monkeypatch):
    path = _snapshot(tmp_path, "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline", "Qwen3Model")
    cache = tmp_path / "fingerprints.json"
    hashed = components.layout("Tongyi-MAI/Z-Image-Turbo", path, frozenset(), "none",
                               fingerprints=cache)

    def unhashed(*a, **k):
        raise AssertionError("hashed on the request path")

    monkeypatch.setattr(weights, "fingerprint", unhashed)
    cached = components.layout("Tongyi-MAI/Z-Image-Turbo", path, frozenset(), "none",
                               fingerprints=cache, cached_only=True)
    assert cached.parts == hashed.parts
    cache.unlink()
    unknown = components.layout("Tongyi-MAI/Z-Image-Turbo", path, frozenset(), "none",
                                fingerprints=cache, cached_only=True)
    encoder = {p.key for p in unknown.parts if p.role == "text_encoder"}
    assert encoder.isdisjoint(p.key for p in hashed.parts), "it matches nothing resident"


def test_each_cache_write_uses_its_own_temporary_file(tmp_path, monkeypatch):
    import os

    cache = tmp_path / "fingerprints.json"
    sources: list[str] = []
    real = os.replace

    def replace(src, dst):
        sources.append(src)
        real(src, dst)

    monkeypatch.setattr(weights.os, "replace", replace)
    weights._write_cache(cache, {"a": "1"})
    weights._write_cache(cache, {"b": "2"})
    assert len(set(sources)) == 2 and all(Path(s).parent == tmp_path for s in sources)
    assert json.loads(cache.read_text()) == {"b": "2"}
    assert [p.name for p in tmp_path.iterdir()] == ["fingerprints.json"]
