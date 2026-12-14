"""The large-model pipelines: sizing, placement, device ownership and the
guarantees measured on real GPUs. No torch: pipelines are fakes and the device
is described by numbers."""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from PIL import Image

from backend.app.config import settings
from backend.app.generators import base, pipelines
from backend.app.generators.pipelines import GIB, Device, DoesNotFit, Weights

SRC = Path(pipelines.__file__).read_text(encoding="utf-8")

# Measured sizes at bf16: Qwen-Image-2512 is ~57.7 GB on disk, its transformer
# ~40.9 GB of it; Wan 2.2 TI2V-5B's largest component is its ~11 GB text encoder.
QWEN = Weights({"transformer": int(40.9 * GIB), "text_encoder": int(15.4 * GIB),
                "vae": int(0.25 * GIB)}, 0)
THIS_MACHINE = Device(cuda=True, vram=15 * GIB, host_ram=18 * GIB, disk=400 * GIB)
A100 = Device(cuda=True, vram=79 * GIB, host_ram=200 * GIB, disk=400 * GIB)
L4 = Device(cuda=True, vram=22 * GIB, host_ram=50 * GIB, disk=100 * GIB)


@pytest.fixture(autouse=True)
def _auto_offload(monkeypatch):
    monkeypatch.setattr(settings, "local_offload", "auto")
    yield
    pipelines._PIPES.update(image=None, image_variant=None, edit=None, edit_inpaint=None,
                            video=None, video_mode=None, video_engine=None, edit_warnings=[],
                            edit_quantization="none", edit_resident_bytes=0)


@pytest.mark.parametrize("supports_types, has_processor", [(True, True), (False, True), (True, False)])
def test_edit_multimodal_type_bridge_is_guarded_shared_and_preserves_upstream_values(
        supports_types, has_processor):
    from types import SimpleNamespace

    class Tokens:
        def new_tensor(self, values):
            return values

    class Encoder:
        def __init__(self):
            self.hooks: list = []
            self.forward = self.current if supports_types else self.legacy

        def current(self, input_ids=None, mm_token_type_ids=None):
            pass

        def legacy(self, input_ids=None):
            pass

        def register_forward_pre_hook(self, hook, *, with_kwargs):
            assert with_kwargs
            self.hooks.append(hook)
            return object()

    reconstructed = [[0, 1, 1, 0]]
    seen = []

    def create_types(ids):
        seen.append(ids)
        return reconstructed

    encoder = Encoder()
    processor = (SimpleNamespace(create_mm_token_type_ids=create_types)
                 if has_processor else SimpleNamespace())
    plus = SimpleNamespace(text_encoder=encoder, processor=processor)
    inpaint = SimpleNamespace(text_encoder=encoder, processor=processor)
    pipelines._forward_multimodal_types(plus)
    pipelines._forward_multimodal_types(inpaint)
    if not supports_types or not has_processor:
        assert encoder.hooks == []
        return
    assert len(encoder.hooks) == 1
    hook = encoder.hooks[0]
    ids = Tokens()
    args, forwarded = hook(encoder, (), {"input_ids": ids, "image_grid_thw": object()})
    assert args == () and forwarded["mm_token_type_ids"] is reconstructed
    assert seen == [ids]
    supplied = object()
    _, forwarded = hook(encoder, (), {"input_ids": ids, "image_grid_thw": object(),
                                     "mm_token_type_ids": supplied})
    assert forwarded["mm_token_type_ids"] is supplied and seen == [ids]
    _, text_only = hook(encoder, (), {"input_ids": ids})
    assert "mm_token_type_ids" not in text_only and seen == [ids]
    _, video = hook(encoder, (), {"input_ids": ids, "video_grid_thw": object()})
    assert video["mm_token_type_ids"] is reconstructed


# ---- fit ------------------------------------------------------------------------------
def test_qwen_image_is_refused_on_a_16_gb_card_with_20_gb_of_ram_naming_both():
    with pytest.raises(DoesNotFit) as refused:
        pipelines.plan("Qwen/Qwen-Image-2512", working=2 * GIB, sizes=QWEN,
                       device=THIS_MACHINE)
    message = str(refused.value)
    assert "Qwen/Qwen-Image-2512 needs 59.5 GiB of GPU memory" in message
    assert "43.9 GiB of GPU memory and 65.0 GiB of host RAM offloaded" in message
    assert "this device has 15.0 GiB of GPU memory and 18.0 GiB of host RAM" in message


def test_a_model_that_fits_loads_on_the_gpu():
    decided = pipelines.plan("Qwen/Qwen-Image-2512", working=2 * GIB, sizes=QWEN, device=A100)
    assert decided.placement == "gpu" and decided.warnings == []
    assert decided.resident_bytes == QWEN.total


def test_quantized_edit_sizes_keep_embeddings_heads_and_download_bytes(monkeypatch, tmp_path):
    import json
    import struct

    from backend.app.engine.weights import device_bytes, read_header

    snap = tmp_path / "snapshot"
    snap.mkdir()
    index = {part: ["diffusers", "Model"] for part in ("transformer", "text_encoder", "vae")}
    (snap / "model_index.json").write_text(json.dumps(index))
    for part in index:
        folder = snap / part
        folder.mkdir()
        (folder / "config.json").write_text("{}")
        tensors = {
            "linear.weight": {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 8192]},
            "embed_tokens.weight": {"dtype": "BF16", "shape": [64, 64],
                                    "data_offsets": [8192, 16384]},
            "lm_head.weight": {"dtype": "BF16", "shape": [64, 64],
                               "data_offsets": [16384, 24576]},
        }
        if part == "transformer":
            for slot, name in enumerate(("proj_out", "transformer_blocks.0.img_mod.1",
                                         "transformer_blocks.1.img_mod.1"), 3):
                tensors[f"{name}.weight"] = {"dtype": "BF16", "shape": [64, 64],
                                             "data_offsets": [slot * 8192, (slot + 1) * 8192]}
        header = json.dumps(tensors).encode()
        (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    monkeypatch.setattr(pipelines, "_local_snapshot", lambda repo: snap)
    found = pipelines._quantized_edit_weights("Qwen/edit")
    expected = int(4096 * (0.5 + 4 / 64) + 2 * 8192)
    assert found.components == {"transformer": expected * 2, "text_encoder": expected,
                                "vae": 24576}
    assert found.download == 0
    assert found.host_peak == found.total + 6 * 8192
    assert found.load_peak == found.total + 8192
    all_tensors = read_header(snap / "text_encoder/model.safetensors")
    assert found.components["text_encoder"] > device_bytes(all_tensors, "4bit")


def test_edit_falls_back_to_sized_nf4_only_when_bf16_cannot_fit(monkeypatch):
    quantized = Weights({"transformer": 11 * GIB, "text_encoder": 5 * GIB,
                        "vae": GIB // 4}, 57 * GIB, host_peak=22 * GIB,
                       load_peak=18 * GIB)
    monkeypatch.setattr(settings, "local_quant", "4bit")
    monkeypatch.setattr(pipelines, "weights", lambda repo: QWEN)
    calls: list[str] = []

    def quantized_weights(repo: str) -> Weights:
        calls.append(repo)
        return quantized

    monkeypatch.setattr(pipelines, "_quantized_edit_weights", quantized_weights)
    monkeypatch.setattr(pipelines, "device_memory", lambda: A100)
    native = pipelines._edit_plan("Qwen/edit", working=9 * GIB)
    assert native.placement == "gpu" and native.quantization == "none" and calls == []
    monkeypatch.setattr(pipelines, "device_memory", lambda: L4)
    decided = pipelines._edit_plan("Qwen/edit", working=9 * GIB)
    assert decided.placement == "offload" and decided.quantization == "4bit"
    assert decided.resident_bytes == 11 * GIB + GIB // 4
    assert any("NF4" in warning and "transformer" in warning for warning in decided.warnings)
    assert calls == ["Qwen/edit"]
    with pytest.raises(DoesNotFit, match="offloaded"):
        pipelines._edit_plan("Qwen/edit", working=10 * GIB)
    monkeypatch.setattr(settings, "local_quant", "none")
    with pytest.raises(DoesNotFit):
        pipelines._edit_plan("Qwen/edit", working=9 * GIB)
    assert calls == ["Qwen/edit"] * 2


def test_quantized_pipeline_loading_peak_must_fit_before_offload():
    sizes = Weights({"transformer": 11 * GIB, "text_encoder": 5 * GIB}, 0,
                    host_peak=22 * GIB, load_peak=23 * GIB)
    with pytest.raises(DoesNotFit, match="while loading"):
        pipelines.plan("Qwen/edit", working=9 * GIB, sizes=sizes, device=L4)


def test_quantized_edit_refuses_unreadable_headers_instead_of_estimating_a_ratio(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, QWEN_FILES, calls)
    monkeypatch.setattr(pipelines, "_local_snapshot", lambda repo: None)
    with pytest.raises(DoesNotFit, match="could not be sized for NF4 from safetensors headers"):
        pipelines._quantized_edit_weights("Qwen/edit")


def test_quantized_edit_uses_hub_tensor_headers_and_counts_full_download(monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    files = {"transformer/model.safetensors": 10 * GIB,
             "text_encoder/model.safetensors": 4 * GIB,
             "vae/model.safetensors": GIB}

    class Hub:
        def __init__(self, **kwargs):
            pass

        def model_info(self, *args, **kwargs):
            return SimpleNamespace(siblings=[_Sibling(name, size) for name, size in files.items()])

        def parse_safetensors_file_metadata(self, repo, name, **kwargs):
            size = files[name]
            return SimpleNamespace(tensors={"linear.weight": SimpleNamespace(
                dtype="BF16", shape=(size // 128, 64), data_offsets=(0, size))})

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    monkeypatch.setattr(pipelines, "_local_snapshot", lambda repo: None)
    sized = pipelines._quantized_edit_weights("Qwen/edit")
    assert sized.download == 15 * GIB
    assert sized.components["vae"] == GIB
    assert sized.components["transformer"] == int(10 * GIB * (0.5 + 4 / 64) / 2)
    assert sized.host_peak == sized.total + 10 * GIB
    tight = Device(cuda=True, vram=80 * GIB, host_ram=200 * GIB, disk=14 * GIB)
    with pytest.raises(DoesNotFit, match="disk to download"):
        pipelines.plan("Qwen/edit", working=0, sizes=sized, device=tight)


@pytest.mark.parametrize("quantization,placement", [("none", "gpu"), ("4bit", "offload")])
def test_edit_loader_forwards_component_quantization_and_repeats_provenance(
        monkeypatch, quantization, placement):
    import sys
    from types import SimpleNamespace

    from backend.app.generators import local_image, vram

    calls = []
    notes = [f"precision={quantization}; placement={placement}"]
    decided = pipelines.Plan(placement, notes, quantization, (16 if placement == "gpu" else 8) * GIB)
    allocated = 16 * GIB if placement == "gpu" else 0
    monkeypatch.setattr(vram, "allocated_bytes", lambda: allocated)
    monkeypatch.setattr(vram, "free_vram_bytes", lambda: 22 * GIB - allocated)
    monkeypatch.setattr(settings, "edit_lightning_lora", "lightx2v/Qwen-Image-Edit-2511-Lightning")
    monkeypatch.setattr(pipelines, "_edit_plan", lambda *args, **kwargs: decided)
    monkeypatch.setattr(base, "claim_device", lambda owner: calls.append(("claim", owner)))
    monkeypatch.setattr(pipelines, "setup_hf_env", lambda: None)
    monkeypatch.setattr(pipelines, "_vram_line", lambda stage: None)
    def lightning(pipe, repo, kind) -> bool:
        calls.append(("lightning", kind))
        return True

    monkeypatch.setattr(pipelines, "_try_lightning", lightning)
    monkeypatch.setattr(pipelines, "_forward_multimodal_types",
                        lambda pipe: calls.append(("multimodal_types",)))
    monkeypatch.setattr(pipelines, "_try_fbcache", lambda pipe: None)
    monkeypatch.setattr(pipelines, "_try_sage", lambda pipe: None)
    monkeypatch.setattr(local_image, "_bnb_config",
                        lambda library, quant: SimpleNamespace(library=library, quant=quant))

    class Pipe:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            calls.append(("load", kwargs))
            return cls()

        def to(self, device):
            calls.append(("to", device))

        def enable_model_cpu_offload(self):
            calls.append(("offload",))

    with monkeypatch.context() as fake:
        fake.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16"))
        fake.setitem(sys.modules, "diffusers", SimpleNamespace(
            QwenImageEditPlusPipeline=Pipe, PipelineQuantizationConfig=SimpleNamespace))
        warnings: list[str] = []
        pipe = pipelines.get_edit_pipe(working=2 * GIB, warnings=warnings)
        later: list[str] = []
        assert pipelines.get_edit_pipe(working=2 * GIB, warnings=later) is pipe
        if placement == "gpu":
            assert pipelines._resident_edit_fits(5 * GIB)
            allocated += GIB
            assert not pipelines._resident_edit_fits(5 * GIB)

            def refuse(repo, *, working):
                assert working == 12 * GIB
                raise DoesNotFit("larger request")

            fake.setattr(pipelines, "_edit_plan", refuse)
            with pytest.raises(DoesNotFit, match="larger request"):
                pipelines.get_edit_pipe(working=12 * GIB)
            assert pipelines.get_edit_pipe(working=2 * GIB) is pipe
        else:
            assert pipelines.get_edit_pipe(working=12 * GIB) is pipe
            assert calls.count(("offload",)) == 1
    assert warnings == later == notes
    assert [item[0] for item in calls].count("load") == 1
    stages = [item[0] for item in calls]
    assert stages.count("multimodal_types") == 1
    assert stages.index("load") < stages.index("multimodal_types") < stages.index(
        "offload" if quantization == "4bit" else "to")
    kwargs = next(item[1] for item in calls if item[0] == "load")
    assert kwargs["torch_dtype"] == "bf16" and "device_map" not in kwargs
    if quantization == "4bit":
        mapping = kwargs["quantization_config"].quant_mapping
        assert mapping["transformer"].library == "diffusers"
        assert set(mapping["transformer"].llm_int8_skip_modules) == {
            "img_in", "txt_in", "time_text_embed", "transformer_blocks.0.img_mod",
            "norm_out", "proj_out"}
        assert mapping["text_encoder"].library == "transformers"
        assert mapping["text_encoder"].llm_int8_skip_modules == ["lm_head"]
        assert kwargs["low_cpu_mem_usage"] is True and ("offload",) in calls
        assert ("lightning", "edit") not in calls and not pipelines._PIPES["edit_speed"]
        assert any("Lightning" in warning for warning in warnings)
        with pytest.raises(pipelines.DoesNotFit, match="NF4 edit fallback"):
            pipelines._require_speed("edit")
    else:
        assert "quantization_config" not in kwargs and ("to", "cuda") in calls
        assert ("lightning", "edit") in calls and pipelines._PIPES["edit_speed"]


@pytest.mark.parametrize("inpaint", [False, True])
def test_nf4_edit_speed_refuses_before_claiming_or_loading(monkeypatch, inpaint):
    monkeypatch.setattr(pipelines, "_edit_plan",
                        lambda *args, **kwargs: pipelines.Plan("offload", quantization="4bit"))
    monkeypatch.setattr(settings, "edit_lightning_lora", "lightx2v/Qwen-Image-Edit-2511-Lightning")

    def never(*args, **kwargs):
        raise AssertionError("an unsupported speed request must not claim or load the device")

    monkeypatch.setattr(pipelines, "_claim", never)
    image = Image.new("RGB", (64, 64))
    with pytest.raises(DoesNotFit, match="NF4 edit fallback"):
        if inpaint:
            pipelines.inpaint_image(image, Image.new("L", image.size), prompt="a scarf",
                                    negative="", seed=1, steps=4, guidance=1.0, strength=0.5,
                                    speed=True, cb=never)
        else:
            pipelines.edit_image([image], prompt="a scarf", negative="", seed=1, steps=4,
                                 guidance=1.0, speed=True, cb=never)


def test_a_model_that_fits_only_offloaded_says_so():
    card = Device(cuda=True, vram=48 * GIB, host_ram=128 * GIB, disk=None)
    decided = pipelines.plan("Qwen/Qwen-Image-2512", working=2 * GIB, sizes=QWEN, device=card)
    assert decided.placement == "offload"
    assert "ran with model offload" in decided.warnings[0]
    with pytest.raises(DoesNotFit):
        pipelines.plan("HiDream", working=2 * GIB, sizes=QWEN, device=card, offloadable=False)


def test_local_offload_forces_or_forbids_offload(monkeypatch):
    monkeypatch.setattr(settings, "local_offload", "on")
    assert pipelines.plan("m", working=0, sizes=QWEN, device=A100).placement == "offload"
    monkeypatch.setattr(settings, "local_offload", "off")
    card = Device(cuda=True, vram=48 * GIB, host_ram=128 * GIB, disk=None)
    with pytest.raises(DoesNotFit, match=r"needs 59\.5 GiB of GPU memory;"):
        pipelines.plan("m", working=2 * GIB, sizes=QWEN, device=card)


def test_a_download_that_cannot_finish_is_refused_before_it_starts():
    cold = Weights(QWEN.components, int(57.7 * GIB))
    tight = Device(cuda=True, vram=79 * GIB, host_ram=200 * GIB, disk=40 * GIB)
    with pytest.raises(DoesNotFit, match=r"57\.7 GiB of disk to download and this device has 40\.0"):
        pipelines.plan("Qwen/Qwen-Image-2512", working=0, sizes=cold, device=tight)


def test_no_cuda_and_unknown_sizes(monkeypatch):
    monkeypatch.setattr(pipelines, "weights", lambda repo: None)
    with pytest.raises(DoesNotFit, match="needs a CUDA GPU"):
        pipelines.plan("m", working=0, sizes=QWEN,
                       device=Device(cuda=False, vram=None, host_ram=None, disk=None))
    unsized = pipelines.plan("m", working=0, sizes=None, device=A100)
    assert unsized.placement == "gpu" and "without a fit check" in unsized.warnings[0]


def test_ltx_refuses_below_its_disk_floor_even_unsized():
    with pytest.raises(DoesNotFit, match="LTX-2 checkpoints are 150-200 GB"):
        pipelines._ltx_disk_check(int(30e9))
    pipelines._ltx_disk_check(int(120e9))
    pipelines._ltx_disk_check(None)


def test_sizing_reads_the_files_a_bf16_load_reads():
    names = ["transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
             "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
             "transformer/diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
             "text_encoder/model.safetensors", "text_encoder/pytorch_model.bin",
             "vae/diffusion_pytorch_model.fp16.safetensors", "README.md"]
    assert sorted(pipelines._chosen(names)) == sorted([
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "text_encoder/model.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors"])
    assert pipelines._load_bytes({"F32": 10, "BF16": 10, "I64": 1}) == 48


def test_a_cached_snapshot_is_sized_from_its_headers(tmp_path):
    import json
    import struct

    def write(path: Path, tensors: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        header = json.dumps(tensors).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header)

    snap = tmp_path / "models--org--m" / "snapshots" / "abc"
    write(snap / "transformer" / "a.safetensors",
          {"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}})
    write(snap / "vae" / "b.safetensors",
          {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}})
    found = pipelines._cached_weights(snap)
    assert found is not None and dict(found.components) == {"transformer": 32, "vae": 4}


# ---- an uncached model is sized before anything downloads ---------------------------
class _Sibling:
    def __init__(self, name: str, size: int) -> None:
        self.rfilename, self.size = name, size


def _hub(monkeypatch, files: dict[str, int] | None, calls: list[str]) -> None:
    """The Hub as `HfApi` sees it: `files` by path, or None for offline. Any
    download fails the test."""
    import huggingface_hub
    from huggingface_hub.errors import OfflineModeIsEnabled

    class FakeApi:
        def __init__(self, token=None) -> None:
            pass

        def model_info(self, repo, revision=None, files_metadata=False):
            calls.append(f"model_info {repo} {files_metadata}")
            if files is None:
                raise OfflineModeIsEnabled("Cannot reach https://huggingface.co: offline mode "
                                           "is enabled.\nTo disable it, unset HF_HUB_OFFLINE.")
            return type("Info", (), {"siblings": [_Sibling(n, z) for n, z in files.items()]})

        def parse_safetensors_file_metadata(self, *args, **kwargs):
            raise RuntimeError("headers are not part of this fake")

    def download(*args, **kwargs):
        raise AssertionError("a download started")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)


QWEN_FILES = {"model_index.json": 400, "transformer/diffusion_pytorch_model.safetensors":
              int(40.9 * GIB), "text_encoder/model.safetensors": int(15.4 * GIB),
              "vae/diffusion_pytorch_model.safetensors": int(0.25 * GIB),
              "transformer/diffusion_pytorch_model.fp16.safetensors": int(40.9 * GIB)}


def test_an_uncached_model_too_big_for_the_device_is_refused_before_any_download(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, QWEN_FILES, calls)
    monkeypatch.setattr(pipelines, "device_memory", lambda: THIS_MACHINE)
    monkeypatch.setattr(base, "claim_device", lambda owner: calls.append("claim"))
    with pytest.raises(DoesNotFit) as refused:
        pipelines._claim("Qwen/Qwen-Image-2512", working=2 * GIB)
    assert "needs 59.5 GiB of GPU memory" in str(refused.value)
    assert "this device has 15.0 GiB of GPU memory" in str(refused.value)
    assert calls == ["model_info Qwen/Qwen-Image-2512 True"]


def test_an_uncached_model_that_fits_proceeds_with_its_download_counted(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, QWEN_FILES, calls)
    found = pipelines.weights("Qwen/Qwen-Image-2512")
    assert found is not None and found.download == int(40.9 * GIB) + int(15.4 * GIB) + int(
        0.25 * GIB)
    assert set(found.components) == {"transformer", "text_encoder", "vae"}
    decided = pipelines.plan("Qwen/Qwen-Image-2512", working=2 * GIB, device=A100)
    assert decided.placement == "gpu" and decided.warnings == []


def test_an_uncached_model_with_the_hub_unreachable_is_refused_in_one_line(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, None, calls)
    snap = settings.hf_hub_path / "models--org--partial" / "snapshots" / "abc"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "model_index.json").write_text('{"transformer": ["diffusers", "X"]}')
    for repo in ("org/absent", "org/partial"):
        with pytest.raises(DoesNotFit) as refused:
            pipelines.plan(repo, working=0, device=A100)
        message = str(refused.value)
        assert message == (f"{repo} is not in the model cache and the Hub could not be reached "
                           "to size it (Cannot reach https://huggingface.co: offline mode is "
                           "enabled.), so it was not downloaded.")
        assert getattr(refused.value, "refusal", False)


def test_a_whole_cached_model_without_readable_sizes_still_loads_with_a_warning(monkeypatch):
    calls: list[str] = []
    _hub(monkeypatch, None, calls)
    snap = settings.hf_hub_path / "models--org--whole" / "snapshots" / "abc"
    (snap / "transformer").mkdir(parents=True, exist_ok=True)
    (snap / "model_index.json").write_text('{"transformer": ["diffusers", "X"]}')
    (snap / "transformer" / "config.json").write_text("{}")
    (snap / "transformer" / "w.safetensors").write_bytes(
        (10).to_bytes(8, "little") + b"{not json}")
    assert pipelines._complete(snap)
    decided = pipelines.plan("org/whole", working=0, device=A100)
    assert decided.placement == "gpu" and "could not be sized" in decided.warnings[0]


# ---- one manager owns the card ----------------------------------------------------------
def test_a_refused_load_frees_nothing(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(base, "claim_device", lambda owner: calls.append(owner))
    monkeypatch.setattr(pipelines, "evict", lambda: calls.append("evict"))
    monkeypatch.setattr(pipelines, "weights", lambda repo: QWEN)
    monkeypatch.setattr(pipelines, "device_memory", lambda: THIS_MACHINE)
    with pytest.raises(DoesNotFit):
        pipelines._claim("Qwen/Qwen-Image-2512", working=0)
    assert calls == []
    monkeypatch.setattr(pipelines, "device_memory", lambda: A100)
    monkeypatch.setattr(pipelines, "setup_hf_env", lambda: None)
    assert pipelines._claim("Qwen/Qwen-Image-2512", working=0) == "gpu"
    assert calls == ["pipelines", "evict"]


def test_each_manager_claims_the_device_from_the_other(monkeypatch):
    from backend.app.generators import local_image

    calls: list[str] = []
    monkeypatch.setattr(pipelines, "evict", lambda: calls.append("pipelines evicted"))
    monkeypatch.setattr(local_image, "release_store", lambda: calls.append("store released"))
    base.claim_device("store")
    base.claim_device("pipelines")
    assert calls == ["pipelines evicted", "store released"]
    assert "claim_device(\"store\")" in Path(local_image.__file__).read_text()


def test_evicting_nothing_imports_nothing():
    pipelines.evict()


# ---- measured guarantees --------------------------------------------------------------
def test_edit_inpaint_shares_modules_without_from_pipe():
    """Measured on an A100, 2026-10-11: `from_pipe` without an explicit dtype
    resolves float32 and casts the shared bf16 modules in place, so the inpaint
    pipeline meant to reuse the 54 GiB edit model converted it toward 108 GiB
    and every edit died of OOM in the text encoder. It is built from the Plus
    pipeline's component objects, and only when an inpaint job asks for it."""
    assert "from_pipe(" not in SRC

    class Plus:
        def __init__(self):
            self.components = {"transformer": object(), "vae": object(),
                               "scheduler": object(), "feature_extractor": object()}

    class Inpaint:
        def __init__(self, transformer, vae, scheduler):
            self.parts = (transformer, vae, scheduler)

    plus = Plus()
    pipelines._PIPES["edit_inpaint"] = None
    original = pipelines._edit_inpaint_cls
    try:
        pipelines._edit_inpaint_cls = lambda: Inpaint
        pipelines._ensure_edit_inpaint(plus)
    finally:
        pipelines._edit_inpaint_cls = original
    built = pipelines._PIPES["edit_inpaint"]
    assert isinstance(built, Inpaint)
    assert built.parts == (plus.components["transformer"], plus.components["vae"],
                           plus.components["scheduler"])
    assert "_ensure_edit_inpaint" not in inspect.getsource(pipelines.get_edit_pipe)


class _Pipe:
    """A diffusers-shaped pipeline: steps call the callback, `_interrupt` stops."""

    def __init__(self, *, true_cfg: bool = False, interrupt_at: int | None = None):
        self.calls: list[dict] = []
        self.interrupt_at = interrupt_at
        self._interrupt = False
        self.true_cfg = true_cfg

    def __call__(self, prompt, num_inference_steps, width=64, height=64, generator=None,
                 callback_on_step_end=None, negative_prompt=None, guidance_scale=1.0,
                 true_cfg_scale=None, **kw):
        self.calls.append({"prompt": prompt, "negative_prompt": negative_prompt,
                           "guidance_scale": guidance_scale, "true_cfg_scale": true_cfg_scale})
        for step in range(num_inference_steps):
            if self.interrupt_at == step:
                self._interrupt = True
                break
            callback_on_step_end(self, step, None, {})
        return type("Out", (), {"images": [Image.new("RGB", (width, height), "gray")]})()

    def disable_lora(self):
        return None


def _resident(monkeypatch, pipe):
    monkeypatch.setattr(pipelines, "get_image_pipe", lambda variant, **kw: pipe)
    monkeypatch.setattr(pipelines, "_generator", lambda seed: None)
    monkeypatch.setattr(pipelines, "free_memory", lambda: None)
    monkeypatch.setattr(pipelines, "_latent_preview", lambda *a: b"jpeg")


def test_a_canceled_run_never_returns_its_partial_image(monkeypatch):
    """Diffusers' `_interrupt` makes the pipeline return, not raise, holding a
    partly denoised image; that is cancellation, never a success."""
    from backend.app.queue import CancelledJob

    _resident(monkeypatch, _Pipe(interrupt_at=2))
    with pytest.raises(CancelledJob):
        pipelines.generate_image("quality", prompt="p", negative="", seed=1, steps=4,
                                 guidance=4.0, width=64, height=64, speed=False,
                                 cb=lambda *a, **k: None)

    def cancel(frac, message="", *, preview=None):
        if frac > 0.5:
            raise CancelledJob()

    _resident(monkeypatch, _Pipe())
    with pytest.raises(CancelledJob):
        pipelines.generate_image("quality", prompt="p", negative="", seed=1, steps=4,
                                 guidance=4.0, width=64, height=64, speed=False, cb=cancel)


def test_progress_spans_the_batch_and_cfg_reaches_the_pipeline(monkeypatch):
    pipe = _Pipe()
    _resident(monkeypatch, pipe)
    seen: list[float] = []
    image = pipelines.generate_image("quality", prompt="p", negative="n", seed=1, steps=4,
                                     guidance=4.0, width=32, height=16, speed=False,
                                     cb=lambda f, m="", *, preview=None: seen.append(f),
                                     index=1, count=2)
    assert image.size == (32, 16)
    assert seen == [0.625, 0.75, 0.875, 1.0]
    assert pipe.calls[0]["negative_prompt"] == "n"


def test_qwen_cfg_goes_to_true_cfg_scale():
    call: dict = {}
    pipelines._cfg_call({"true_cfg_scale": None, "negative_prompt": None}, call, 4.0, "n")
    assert call == {"negative_prompt": "n", "true_cfg_scale": 4.0, "guidance_scale": 1.0}
    call = {}
    pipelines._cfg_call({}, call, 3.5, "n")
    assert call == {"guidance_scale": 3.5}
    call = {}
    pipelines._cfg_call({"true_cfg_scale": None, "negative_prompt": None}, call, 4.0, "")
    assert call == {"negative_prompt": "", "true_cfg_scale": 4.0, "guidance_scale": 1.0}
    call = {}
    pipelines._cfg_call({"true_cfg_scale": None, "negative_prompt": None}, call, 1.0, "")
    assert call == {"true_cfg_scale": 1.0, "guidance_scale": 1.0}


def test_a_speed_request_without_a_loaded_lightning_lora_is_refused():
    pipelines._PIPES["image_speed"] = False
    with pytest.raises(RuntimeError, match="IMAGE_LIGHTNING_LORA"):
        pipelines._require_speed("image")
    pipelines._PIPES["image_speed"] = True
    pipelines._require_speed("image")


def test_only_sdxl_gets_its_scheduler_swapped():
    """Qwen-Image, Flux and Wan ship flow-matching schedulers that are part of
    how they were trained; only SDXL checkpoints are retuned (DPM++ 2M SDE Karras)."""
    class QwenImagePipeline:
        scheduler = "flow"

    pipe = QwenImagePipeline()
    pipelines._tune_scheduler(pipe)
    assert pipe.scheduler == "flow"
    assert "StableDiffusionXL" in inspect.getsource(pipelines._tune_scheduler)


def test_a_last_frame_the_model_would_ignore_is_refused(monkeypatch):
    """Wan 2.2 TI2V-5B accepts `last_image` and discards it: measured
    pixel-identical video with and without one."""
    monkeypatch.setattr(pipelines, "supports_flf2v", lambda model: False)
    frame = Image.new("RGB", (64, 64))
    with pytest.raises(RuntimeError, match="no image_encoder"):
        pipelines.generate_video("i2v", engine="wan", prompt="p", negative="", seed=1,
                                 num_frames=9, steps=2, guidance=5.0, fps=8,
                                 resolution="480p", orientation="portrait",
                                 out=Path("unused.mp4"), cb=lambda *a, **k: None,
                                 image=frame, last_image=frame)


# ---- Lightning adapters -----------------------------------------------------------------
_LIGHTNING_FILES = [
    "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors",
    "qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors",
    "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors",
    "Qwen-Image-2512-Lightning-4steps-V1.0-fp32.safetensors",
    "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
    "qwen_image_2512_fp8_e4m3fn_scaled.safetensors",
    "README.md",
]


def test_lightning_weights_match_their_pipeline():
    """load_lora_weights() without a weight_name once gave the base pipeline the
    Edit adapter, and the repos also hold ~20 GB fp8 full checkpoints that are
    not LoRAs. Speed requests are clamped to 4 steps and bf16 is half the
    download, so those win; a repo with nothing recognisable answers None."""
    pick = pipelines.pick_lightning_weight
    assert pick(_LIGHTNING_FILES, "image") == \
        "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"
    assert pick(_LIGHTNING_FILES, "edit") == \
        "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
    for kind in ("image", "edit"):
        assert "fp8_e4m3fn_scaled" not in (pick(_LIGHTNING_FILES, kind) or "")
    assert pick(["model.safetensors", "README.md"], "image") is None


# ---- HiDream ----------------------------------------------------------------------------
def test_hidream_is_offered_only_where_it_can_run(monkeypatch):
    """HiDream-O1's pinned runner runs on a window of the stack: torch 2.8 was
    too old (measured 2026-09-26) and transformers 5 removed the rotary init it
    looks up (`KeyError: 'default'`, measured 2026-10-11)."""
    ok = pipelines.hidream_stack_ok
    assert not pipelines.torch_at_least("2.8.0+cu128", (2, 10))
    assert pipelines.torch_at_least("2.10.0+cu130", (2, 10))
    assert not pipelines.torch_at_least("garbage", (2, 10))
    assert not ok("2.8.0+cu128", "4.57.1")
    assert not ok("2.11.0+cu128", "5.16.1")
    assert ok("2.11.0+cu128", "4.57.6")
    assert not ok("2.11.0", "garbage")
    monkeypatch.setattr(settings, "a100_image_model_hidream", "HiDream-ai/HiDream-O1-Image")
    versions = {"torch": "2.11.0", "transformers": "4.57.6"}
    monkeypatch.setattr(pipelines, "_installed", lambda name: versions[name])
    assert "image_hidream" in pipelines.features()
    versions["transformers"] = "5.1.0"
    assert "image_hidream" not in pipelines.features()
    # Refuse before cloning third-party code that could never run here.
    loader = inspect.getsource(pipelines._load_hidream)
    assert loader.index("hidream_stack_ok(") < loader.index("_prepare_hidream()")


def test_features_follow_this_installs_settings(monkeypatch):
    for name, value in (("image_lightning_lora", ""), ("edit_lightning_lora", "x/edit"),
                        ("video_lightning_lora", ""), ("hunyuan_video_model", ""),
                        ("ltx_video_model", "Lightricks/LTX-2"),
                        ("a100_image_model_alt", ""), ("a100_image_model_hidream", "")):
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(pipelines, "supports_flf2v", lambda model: False)
    assert pipelines.features() == ["edit_inpaint", "speed_edit", "ltx"]


def test_a_model_that_fits_the_gpu_but_not_host_ram_is_refused_naming_ram(monkeypatch):
    """Measured on a 12 GB Colab host: a load larger than host RAM did not fail,
    it sat for 25 minutes at 240 MB free. A pipeline is built in host RAM first."""
    monkeypatch.setattr(settings, "local_offload", "auto")
    card = Device(cuda=True, vram=80 * GIB, host_ram=12 * GIB, disk=None)
    with pytest.raises(DoesNotFit, match=r"loads through host RAM and needs .* of it; "
                                         r"this device has 12\.0 GiB of host RAM"):
        pipelines.plan("Qwen/Qwen-Image-2512", working=2 * GIB, sizes=QWEN, device=card)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("source_sizes, resized_pixels, native_output", [
    ([(1254, 1254), (836, 1881)], 2080768, (672, 1536)),
    ([(600, 600), (400, 900)], 2080768, (672, 1536)),
    ([(1254, 1254), (836, 1881), (1254, 1254)], 3129344, (1024, 1024)),
])
def test_edit_geometry_sizes_memory_and_previews_without_changing_legacy_calls(
        monkeypatch, explicit, source_sizes, resized_pixels, native_output):
    from types import SimpleNamespace

    from backend.app.generators.vram import working_bytes

    sources = [Image.new("RGB", size) for size in source_sizes]
    expected: tuple[int, int] = (768, 1152) if explicit else native_output
    calls: list[dict] = []
    claims: list[dict] = []
    previews: list[tuple[int, int]] = []

    class Edit:
        def __call__(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(images=[Image.new("RGB", expected)])

    def get_pipe(**kwargs):
        claims.append(kwargs)
        return Edit()

    def callback(cb, steps, width, height):
        previews.append((width, height))
        return

    monkeypatch.setattr(pipelines, "get_edit_pipe", get_pipe)
    monkeypatch.setattr(pipelines, "_step_callback", callback)
    monkeypatch.setattr(pipelines, "_generator", lambda seed: None)
    monkeypatch.setattr(pipelines, "free_memory", lambda: None)
    result = pipelines.edit_image(sources, prompt="a coat", negative="", seed=1, steps=20,
                                 guidance=4, speed=False, cb=lambda *a, **kw: None,
                                 width=expected[0] if explicit else None,
                                 height=expected[1] if explicit else None)
    assert result.size == expected
    assert previews == [expected]
    assert claims[0]["working"] == working_bytes(expected[0], expected[1], resized_pixels)
    if explicit:
        assert (calls[0]["width"], calls[0]["height"]) == expected
    else:
        assert "width" not in calls[0] and "height" not in calls[0]
    assert pipelines.edit_dimensions(836, 1881) == (672, 1536)
