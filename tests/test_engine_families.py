"""Model families come from what a model declares, not what its repository is called."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.config import settings
from backend.app.engine import identify
from backend.app.engine.families import (
    FAMILIES,
    Operation,
    by_class,
    by_id,
)
from backend.app.engine.identify import Evidence, for_model
from backend.app.generators import local_image, schedulers

KLEIN = "black-forest-labs/FLUX.2-klein-4B"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hugging Face cache holding only the `model_index.json` files a test writes."""
    monkeypatch.setattr(identify, "settings", SimpleNamespace(hf_hub_path=tmp_path))
    identify.clear_cache()

    def cache(repo: str, class_name: str) -> None:
        root = tmp_path / ("models--" + repo.replace("/", "--"))
        snapshot = root / "snapshots" / ("a" * 40)
        snapshot.mkdir(parents=True)
        (snapshot / "model_index.json").write_text(json.dumps({"_class_name": class_name}))
        (root / "refs").mkdir()
        (root / "refs" / "main").write_text("a" * 40)

    yield cache
    identify.clear_cache()


def _diffusers_exports() -> str:
    spec = importlib.util.find_spec("diffusers")
    if spec is None or spec.origin is None:
        pytest.skip("diffusers is not installed in this environment")
    return Path(spec.origin).read_text(encoding="utf-8")


def test_every_class_the_registry_names_is_exported_by_the_installed_diffusers():
    exports = _diffusers_exports()
    named = {c for f in FAMILIES for c in (*f.pipeline_classes, *f.operations.values())}
    missing = sorted(c for c in named if f'"{c}"' not in exports)
    assert not missing, f"not exported by diffusers: {missing}"
    assert "diffusers" not in sys.modules


def test_every_family_keeps_an_existing_family_key():
    from backend.app.modelprobe import _COMPATIBLE

    for family in FAMILIES:
        assert family.id in _COMPATIBLE
        assert family.adapter_family in _COMPATIBLE
        assert by_class(family.pipeline_classes[0]) is family
        assert by_id(family.id) is family


def test_an_invalid_family_cannot_be_declared():
    zimage = by_id("zimage")
    assert zimage is not None
    with pytest.raises(ValueError):
        replace(zimage, operations={Operation.INPAINT: "ZImageInpaintPipeline"})
    with pytest.raises(ValueError):
        replace(zimage, max_reference_images=2)
    with pytest.raises(ValueError):
        replace(zimage, large_text_encoder="text_encoder_2")
    with pytest.raises(ValueError):
        replace(zimage, pipeline_classes=())
    with pytest.raises(ValueError):
        Operation("upscale")


def test_klein_runs_image_to_image_from_latents_and_can_edit_from_references():
    klein = by_class("Flux2KleinPipeline")
    assert klein is not None and klein.id == "flux2"
    assert klein.latent_start
    assert klein.class_for(Operation.IMAGE_TO_IMAGE) == "Flux2KleinPipeline"
    assert klein.class_for(Operation.INPAINT) == "Flux2KleinInpaintPipeline"
    assert klein.class_for(Operation.REFERENCE_EDIT) == "Flux2KleinPipeline"
    assert klein.max_reference_images == 4
    with pytest.raises(ValueError, match="latent-start"):
        replace(klein, operations={Operation.TEXT_TO_IMAGE: "Flux2KleinPipeline",
                                   Operation.REFERENCE_EDIT: "Flux2KleinPipeline"})


@pytest.mark.parametrize(("class_name", "components"), [
    ("ZImagePipeline", ("transformer", "text_encoder")),
    ("Flux2KleinPipeline", ("transformer", "text_encoder")),
    ("ChromaPipeline", ("transformer", "text_encoder")),
    ("QwenImagePipeline", ("transformer", "text_encoder")),
    ("FluxPipeline", ("transformer", "text_encoder_2")),
    ("StableDiffusionXLPipeline", ("unet", "text_encoder_2")),
])
def test_each_family_quantises_its_denoiser_and_large_text_encoder(class_name, components):
    spec = by_class(class_name)
    assert spec is not None
    assert spec.quantizable == components


def test_flux1_quantises_t5_not_clip(hub):
    hub("black-forest-labs/FLUX.1-dev", "FluxPipeline")
    assert local_image._quantized_roles("black-forest-labs/FLUX.1-dev") == {
        "transformer", "text_encoder_2"}


def test_a_community_sdxl_checkpoint_is_sdxl_whatever_it_is_called(hub):
    hub("someone/RealVisXL-v5", "StableDiffusionXLPipeline")
    identified = for_model("someone/RealVisXL-v5")
    assert (identified.family, identified.evidence) == ("sdxl", Evidence.CLASS_NAME)
    assert local_image._quantized_roles("someone/RealVisXL-v5") == {"unet", "text_encoder_2"}
    assert local_image.effective_step_count("img2img", 9, 0.65, "someone/RealVisXL-v5") == 5


def test_the_declared_class_beats_a_misleading_repository_name(hub):
    hub("someone/flux-dev-sdxl-merge", "ChromaPipeline")
    identified = for_model("someone/flux-dev-sdxl-merge")
    assert identified.family == "chroma"
    assert identified.evidence is Evidence.CLASS_NAME
    assert identified.pipeline_class == "ChromaPipeline"


@pytest.mark.parametrize("class_name", ["QwenImageEditPipeline", "QwenImageEditPlusPipeline"])
def test_cached_qwen_edit_keeps_family_specific_reference_labels(hub, class_name):
    from backend.app.edit_prompt import compose

    hub("someone/editor", class_name)
    identified = for_model("someone/editor")
    assert (identified.family, identified.evidence) == ("qwen", Evidence.CLASS_NAME)
    references = [{"role": "identity", "index": 1}, {"role": "identity", "index": 2}]
    assert compose("new scene", references, {}, identified.family) == (
        "new scene. Use the person from Pictures 1 and 2.")
    text_model = by_class("QwenImagePipeline")
    assert text_model is not None and not text_model.can(Operation.REFERENCE_EDIT)


def test_the_name_is_only_a_fallback_and_says_so(hub):
    guessed = for_model("org/my-sdxl-model")
    assert (guessed.family, guessed.evidence) == ("sdxl", Evidence.NAME_GUESS)
    nothing = for_model("some/unheard-of-model")
    assert (nothing.family, nothing.evidence, nothing.spec) == ("unknown", Evidence.UNKNOWN, None)


def test_an_unregistered_class_is_unknown_and_restricts_nothing(hub):
    hub("someone/sdxl-named-video", "WanPipeline")
    identified = for_model("someone/sdxl-named-video")
    assert (identified.family, identified.evidence) == ("unknown", Evidence.UNKNOWN)
    assert identified.pipeline_class == "WanPipeline"
    assert all(identified.allows(op) for op in Operation)


def test_an_unregistered_class_keeps_the_key_of_a_family_with_no_specification(hub):
    hub("someone/wan-finetune", "WanPipeline")
    identified = for_model("someone/wan-finetune")
    assert (identified.family, identified.evidence, identified.spec) == (
        "wan", Evidence.NAME_GUESS, None)
    assert identified.pipeline_class == "WanPipeline"


def _fake_diffusers(monkeypatch, tmp_path, class_name: str, **classes: type) -> None:
    index = tmp_path / "model_index.json"
    index.write_text(json.dumps({"_class_name": class_name}))
    monkeypatch.setattr(local_image, "hf_hub_download", lambda *a, **k: str(index))
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(**classes))


def test_a_model_index_cannot_make_the_loader_import_a_module(tmp_path):
    """GHSA-4prv-5hj7-c2xr: the library half of a component's `[library, class]`
    pair reached `importlib.import_module`, so a repository could run any module
    importable from `sys.path`, which here includes the checkout and its `models/`."""
    _diffusers_exports()
    planted = tmp_path / "importable"
    planted.mkdir()
    marker = tmp_path / "imported"
    (planted / "wb_planted_component.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "class Planted:\n    pass\n")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model_index.json").write_text(json.dumps({
        "_class_name": "ZImagePipeline",
        "_diffusers_version": "0.40.0",
        "scheduler": ["wb_planted_component", "Planted"],
    }))
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(planted)!r})
        from backend.app.generators import local_image
        local_image.hf_hub_download = lambda *a, **k: {str(model / "model_index.json")!r}
        base, _img2img, _inpaint = local_image.resolve_classes("someone/planted")
        try:
            base.from_pretrained({str(model)!r}, local_files_only=True)
        except Exception as e:
            print(type(e).__name__, e)
    """)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    run = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                         env=env, capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    assert not marker.exists(), f"model_index.json imported a module: {run.stdout}"


def test_klein_task_classes_come_from_its_family(monkeypatch, tmp_path):
    names = ("Flux2KleinPipeline", "Flux2KleinInpaintPipeline", "Flux2KleinImg2ImgPipeline")
    classes = {n: type(n, (), {}) for n in names}
    _fake_diffusers(monkeypatch, tmp_path, "Flux2KleinPipeline", **classes)
    base, img2img, inpaint = local_image.resolve_classes(KLEIN)
    sys.modules.pop("diffusers", None)
    assert base is classes["Flux2KleinPipeline"]
    assert img2img is classes["Flux2KleinPipeline"]
    assert inpaint is classes["Flux2KleinInpaintPipeline"]


def test_an_unknown_family_keeps_the_derived_task_classes(monkeypatch, tmp_path):
    names = ("FooPipeline", "FooImg2ImgPipeline", "FooInpaintPipeline")
    classes = {n: type(n, (), {}) for n in names}
    _fake_diffusers(monkeypatch, tmp_path, "FooPipeline", **classes)
    base, img2img, inpaint = local_image.resolve_classes("someone/foo")
    sys.modules.pop("diffusers", None)
    assert (base, img2img, inpaint) == tuple(classes[n] for n in names)


@pytest.fixture
def klein_slot(monkeypatch):
    monkeypatch.setattr(settings, "local_image_model_klein", KLEIN)


def _entry(kind: str) -> dict:
    from backend.app.generators.registry import registry

    return next(e for e in registry() if e["kind"] == kind)


def _options(kind: str) -> list[str]:
    control = next(c for c in _entry(kind)["controls"] if c["name"] == "model_variant")
    return control["options"]


def test_klein_is_offered_for_image_to_image(klein_slot):
    assert "klein" in _options("image_local")
    assert "klein" in _options("inpaint")
    assert "klein" in _options("outpaint")
    assert "klein" in _options("img2img")


def test_a_request_naming_klein_for_image_to_image_is_built(klein_slot):
    from backend.app.routers.images import common_params

    params = common_params({"prompt": "a cup", "model_variant": "klein"}, "img2img")
    assert params["model_variant"] == "klein"


def test_references_reach_only_a_latent_start_image_to_image(klein_slot, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(local_image, "_model_locked", lambda *a, **k: pytest.fail("loaded"))
    image = Image.new("RGB", (8, 8))
    with pytest.raises(ValueError, match="takes no reference images"):
        local_image.generate(mode="img2img", prompt="a cup", seed=1, model="org/custom-sdxl",
                             image=image, references=[image])
    with pytest.raises(ValueError, match="at most 4 reference images"):
        local_image.generate(mode="img2img", prompt="a cup", seed=1, model=KLEIN,
                             image=image, references=[image] * 5)
    with pytest.raises(ValueError, match="does not use reference images"):
        local_image.generate(mode="inpaint", prompt="a cup", seed=1, model=KLEIN,
                             image=image, mask=image.convert("L"), references=[image])


def test_flow_samplers_are_refused_for_sdxl(hub):
    hub("someone/RealVisXL-v5", "StableDiffusionXLPipeline")
    pipe = SimpleNamespace(scheduler=SimpleNamespace(config={}))
    with pytest.raises(ValueError, match="flow-matching"):
        schedulers.apply(pipe, "euler", model="someone/RealVisXL-v5")
    assert set(schedulers.SAMPLER_KIND) == set(schedulers.SAMPLERS) - {"default"}


def test_the_sampler_picker_follows_the_models_scheduler_kind(monkeypatch):
    from backend.app.routers.images import common_params

    monkeypatch.setattr(settings, "local_image_model_sdxl", "org/custom-sdxl")
    sampler = next(c for c in _entry("image_local")["controls"] if c["name"] == "sampler")
    assert "sdxl" not in sampler["show_if"]["equals"]
    assert "turbo" in sampler["show_if"]["equals"]
    assert common_params({"model_variant": "sdxl", "sampler": "lcm"}, "image_local")[
        "sampler"] == "default"
    assert common_params({"model_variant": "turbo", "sampler": "lcm"}, "image_local")[
        "sampler"] == "lcm"


def test_a_studio_plan_routes_klein_image_to_image_locally():
    from backend.app.studio.resolver import Slot, _serves

    slot = Slot(target="local", role="image", variant="klein", repo=KLEIN)
    ctx = SimpleNamespace(resource_for_repo=lambda repo: "hf:" + repo)
    model_id = "hf:" + KLEIN
    assert _serves(slot, "inpaint", "local", model_id, ctx)
    assert _serves(slot, "image_to_image", "local", model_id, ctx)
