"""Local reference editing: FLUX.2 klein's pipeline with reference images, GPU-free."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.app.backends import local as local_backend
from backend.app.engine.families import Operation, by_id
from backend.app.engine.residency import Placement
from backend.app.generators import components, local_image
from backend.app.generators.base import dims_for_ratio

KLEIN = "black-forest-labs/FLUX.2-klein-4B"


def _klein_source() -> str:
    spec = importlib.util.find_spec("diffusers")
    if spec is None or spec.origin is None:
        pytest.skip("diffusers is not installed in this environment")
    path = Path(spec.origin).parent / "pipelines" / "flux2" / "pipeline_flux2_klein.py"
    return path.read_text(encoding="utf-8")


def _real_call_arguments() -> set[str]:
    tree = ast.parse(_klein_source())
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "Flux2KleinPipeline")
    call = next(n for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    return {a.arg for a in call.args.args + call.args.kwonlyargs} - {"self"}


def _picture(width: int, height: int) -> Image.Image:
    return Image.linear_gradient("L").convert("RGB").resize((width, height))


@pytest.fixture
def klein(monkeypatch):
    """A resident klein whose pipeline records every construction and call."""
    built: list = []
    calls: list[dict] = []
    transformer = object()

    class Flux2KleinPipeline:
        vae_scale_factor = 8

        def __init__(self, transformer=None, is_distilled=False):
            self.transformer = transformer
            self.config = SimpleNamespace(is_distilled=is_distilled)
            built.append(self)

        def __call__(self, image=None, **kwargs):
            kwargs["image"] = image
            calls.append(kwargs)
            callback = kwargs.get("callback_on_step_end")
            if callback is not None:
                callback(self, 0, 0, {"latents": None})
            return SimpleNamespace(images=[_picture(kwargs["width"], kwargs["height"])])

    @contextlib.contextmanager
    def locked(model, rep, **kwargs):
        yield {"transformer": transformer}, (Flux2KleinPipeline, None, None)

    class Generator:
        def __init__(self, device="cpu"):
            pass

        def manual_seed(self, seed):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        Generator=Generator, cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(local_backend, "_DEVICE", ("test GPU", 16.0))
    monkeypatch.setattr(local_image, "_model_locked", locked)
    store = components.Store()
    store.assemblies[KLEIN] = components.Assembly(
        model=KLEIN, keys={}, aux={}, classes=(), init_config={"is_distilled": True},
        placement=Placement.GPU)
    monkeypatch.setattr(local_image, "_STORE", store)
    return SimpleNamespace(built=built, calls=calls, transformer=transformer)


def _edit(**overrides):
    values: dict = {"mode": "reference_edit", "prompt": "the same person in a red coat",
                    "seed": 7, "steps": 4, "guidance": 1.0, "model": KLEIN,
                    "references": [_picture(768, 1024)], "warnings": [], "metrics": {}}
    values.update(overrides)
    return local_image.generate(**values), values


def _no_load(monkeypatch):
    monkeypatch.setattr(local_image, "_model_locked", lambda *a, **k: pytest.fail("loaded"))


def test_reference_edit_needs_references(monkeypatch):
    _no_load(monkeypatch)
    assert local_image._REQUIRED_INPUTS["reference_edit"] == ("references",)
    missing: list[Image.Image] | None
    for missing in (None, []):
        with pytest.raises(ValueError, match="reference_edit needs references"):
            local_image.generate(mode="reference_edit", prompt="x", seed=1, model=KLEIN,
                                 references=missing)


def test_image_and_references_are_not_interchangeable(monkeypatch):
    _no_load(monkeypatch)
    with pytest.raises(ValueError, match="first of `references`"):
        local_image.generate(mode="reference_edit", prompt="x", seed=1, model=KLEIN,
                             references=[_picture(64, 64)], image=_picture(64, 64))
    with pytest.raises(ValueError, match="does not use reference images"):
        local_image.generate(mode="txt2img", prompt="x", seed=1, model=KLEIN,
                             references=[_picture(64, 64)])


def test_a_family_without_reference_editing_is_refused_before_loading(monkeypatch):
    _no_load(monkeypatch)
    with pytest.raises(ValueError, match="no reference editing pipeline for Z-Image"):
        local_image.generate(mode="reference_edit", prompt="x", seed=1,
                             model="Tongyi-MAI/Z-Image-Turbo", references=[_picture(64, 64)])


def test_more_references_than_the_family_takes_are_refused_by_count(monkeypatch):
    _no_load(monkeypatch)
    limit = by_id("flux2").max_reference_images
    assert limit == 4
    with pytest.raises(ValueError, match=r"at most 4 reference images and 5 were given"):
        local_image.generate(mode="reference_edit", prompt="x", seed=1, model=KLEIN,
                             references=[_picture(64, 64)] * (limit + 1))


def test_references_reach_the_pipeline_in_order_under_its_real_argument(klein):
    refs = [_picture(768, 1024), _picture(512, 512), _picture(640, 480)]
    _edit(references=refs)
    (call,) = klein.calls
    real = _real_call_arguments()
    assert "image" in real
    assert call["image"] == refs
    assert all(a is b for a, b in zip(call["image"], refs, strict=True))
    assert set(call) <= real, sorted(set(call) - real)


def test_the_resident_components_are_reused_and_the_distilled_flag_survives(klein):
    _, values = _edit(guidance=3.0)
    (pipe,) = klein.built
    assert pipe.transformer is klein.transformer
    assert pipe.config.is_distilled is True
    assert any("step-distilled" in w for w in values["warnings"])


def test_output_keeps_the_base_images_aspect_at_the_quality_area(klein):
    image, _ = _edit(references=[_picture(1600, 900), _picture(512, 512)], quality="High")
    (call,) = klein.calls
    expected = dims_for_ratio(1600, 900, tier="High", device="local", family="flux2")
    assert (call["width"], call["height"]) == expected == image.size
    assert abs(expected[0] / expected[1] - 1600 / 900) < 0.03


def test_explicit_dimensions_win_and_are_floored_to_the_patch_multiple(klein):
    _, values = _edit(width=1000, height=700)
    (call,) = klein.calls
    assert (call["width"], call["height"]) == (992, 688)
    assert any("rounded down to 992×688" in w for w in values["warnings"])


def test_an_oversized_reference_is_reported_not_silently_shrunk(klein):
    _, values = _edit(references=[_picture(1024, 1024), _picture(2048, 2048)],
                      width=1024, height=1024)
    assert any(w.startswith("Reference 2 (2048×2048)") and "1024×1024" in w
               for w in values["warnings"])
    assert not any(w.startswith("Reference 1") for w in values["warnings"])
    assert values["metrics"]["reference_images"] == 2
    assert values["metrics"]["reference_tokens"] == 2 * 64 * 64
    assert values["metrics"]["output_tokens"] == 64 * 64


def test_no_negative_prompt_reaches_a_family_that_takes_none(klein):
    _, values = _edit(negative_prompt="blurry")
    (call,) = klein.calls
    assert "negative_prompt" not in call
    assert "negative_prompt" not in _real_call_arguments()
    assert any("takes no negative prompt" in w for w in values["warnings"])


def test_cancellation_from_the_step_callback_stops_the_edit(klein, monkeypatch):
    class Cancelled(Exception):
        pass

    def progress(frac, message="", **_):
        if message.startswith("step"):
            raise Cancelled

    monkeypatch.setattr(local_image, "_free", lambda: None)
    with pytest.raises(Cancelled):
        _edit(progress_cb=progress)


def test_an_offloaded_model_runs_and_the_job_is_told_why(klein):
    assembly = local_image._STORE.assemblies[KLEIN]
    assembly.placement = Placement.OFFLOAD
    assembly.offload_reason = "it needs about 13.0 GB of GPU memory and at most 9.0 can be freed"
    _, values = _edit()
    assert len(klein.calls) == 1
    assert any(w.startswith("FLUX.2-klein-4B ran with CPU offload")
               and "at most 9.0 can be freed" in w for w in values["warnings"])
    assembly.placement = Placement.GPU
    _, values = _edit()
    assert not any("CPU offload" in w for w in values["warnings"])


def test_the_full_schedule_runs(klein):
    assert local_image.effective_step_count("reference_edit", 4, 0.3, KLEIN) == 4


def test_the_mirrored_reference_rules_match_the_installed_pipeline():
    source = _klein_source()
    assert "_resize_to_target_area(img, 1024 * 1024)" in source
    assert local_image.REFERENCE_MAX_AREA == 1024 * 1024
    assert "multiple_of = self.vae_scale_factor * 2" in source
    assert "strength" not in _real_call_arguments()
    assert local_image.reference_inputs([_picture(3000, 2000)], 16) == [
        local_image.ReferenceInput(1248, 832, True)]


def test_reference_editing_never_builds_a_pipeline_with_from_pipe():
    assert "from_pipe(" not in Path(local_image.__file__).read_text(encoding="utf-8")
    assert by_id("flux2").class_for(Operation.REFERENCE_EDIT) == "Flux2KleinPipeline"
