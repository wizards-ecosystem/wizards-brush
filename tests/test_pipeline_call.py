"""Registry growth must not leak unsupported kwargs into model-specific APIs."""
from __future__ import annotations

import pytest
from PIL import Image

from backend.app.generators import local_image


def test_pipeline_call_filters_unknown_model_specific_keywords():
    class Pipe:
        def __call__(self, prompt, width=512):
            return None

    got = local_image._supported_call_kwargs(
        Pipe(), {"prompt": "x", "width": 768, "cfg_truncation": 0.8}
    )
    assert got == {"prompt": "x", "width": 768}


def test_pipeline_call_preserves_everything_for_kwargs_aware_pipelines():
    class Pipe:
        def __call__(self, prompt, **kwargs):
            return None

    values = {"prompt": "x", "future_option": True}
    assert local_image._supported_call_kwargs(Pipe(), values) == values


def test_flux_style_pipeline_gets_both_embedded_and_true_cfg_for_a_negative():
    class Pipe:
        def __call__(
            self, prompt, negative_prompt=None, guidance_scale=3.5, true_cfg_scale=1.0,
        ):
            return None

    assert local_image._cfg_call_kwargs(Pipe(), 3.5, "blur") == {
        "guidance_scale": 3.5,
        "true_cfg_scale": 3.5,
    }


def test_conventional_pipeline_is_not_given_true_cfg():
    class Pipe:
        def __call__(self, prompt, negative_prompt=None, guidance_scale=3.5):
            return None

    assert local_image._cfg_call_kwargs(Pipe(), 4.0, "blur") == {"guidance_scale": 4.0}


def test_sdxl_quantizes_its_real_component_names():
    assert local_image._quantized_roles("stabilityai/stable-diffusion-xl-base-1.0") == {
        "unet", "text_encoder_2"}
    assert local_image._quantized_roles("Tongyi-MAI/Z-Image-Turbo") == {
        "transformer", "text_encoder"}


def test_sdxl_default_installs_dpmpp_sde_karras(monkeypatch):
    import sys
    from types import SimpleNamespace

    from backend.app.generators import schedulers

    seen: dict[str, object] = {}

    class DPM:
        @classmethod
        def from_config(cls, config, **kwargs):
            seen.update(config=config, **kwargs)
            return "tuned"

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(DPMSolverMultistepScheduler=DPM))
    pipe = SimpleNamespace(scheduler=SimpleNamespace(config={"beta": 1}))
    effective = schedulers.apply(pipe, "default", model="custom/sdxl-checkpoint")
    assert effective == "dpmpp_2m_sde_karras"
    assert pipe.scheduler == "tuned"
    assert seen == {
        "config": {"beta": 1},
        "algorithm_type": "sde-dpmsolver++",
        "use_karras_sigmas": True,
    }


def test_flow_model_default_scheduler_is_untouched():
    from types import SimpleNamespace

    from backend.app.generators import schedulers

    original = SimpleNamespace(config={})
    pipe = SimpleNamespace(scheduler=original)
    assert schedulers.apply(pipe, "default", model="Tongyi-MAI/Z-Image-Turbo") == "default"
    assert pipe.scheduler is original


def test_a_true_cfg_family_runs_cfg_with_a_blank_negative():
    """Qwen-Image enables true CFG only when a negative prompt is passed; its
    reference recipe sends a single space. Without one, Guidance did nothing."""
    from backend.app.engine.families import Guidance

    class Pipe:
        def __call__(self, prompt, negative_prompt=None, guidance_scale=None,
                     true_cfg_scale=4.0):
            return None

    assert local_image._cfg_call_kwargs(Pipe(), 4.0, "", Guidance.TRUE_CFG) == {
        "guidance_scale": 4.0, "true_cfg_scale": 4.0, "negative_prompt": " ",
    }
    assert local_image._cfg_call_kwargs(Pipe(), 1.0, "", Guidance.TRUE_CFG) == {
        "guidance_scale": 1.0,
    }


@pytest.fixture
def family_pipe(monkeypatch):
    """Run `local_image.generate` against a recording pipeline of a named family."""
    import contextlib
    import sys
    from types import SimpleNamespace

    from backend.app.engine import identify
    from backend.app.engine.families import by_id
    from backend.app.engine.residency import Placement
    from backend.app.generators import components

    calls: list[dict] = []

    class Tokenizer:
        model_max_length = 131072

        def __call__(self, text, **_kw):
            return {"input_ids": text.split()}

    class Pipe:
        tokenizer = Tokenizer()
        tokenizer_2 = None

        def __init__(self, **_components):
            self.config = SimpleNamespace(is_distilled=False)

        def __call__(self, prompt, negative_prompt=None, guidance_scale=1.0,
                     num_inference_steps=8, width=64, height=64, generator=None,
                     callback_on_step_end=None, max_sequence_length=512):
            calls.append({"prompt": prompt, "negative_prompt": negative_prompt,
                          "guidance_scale": guidance_scale})
            return SimpleNamespace(images=[Image.new("RGB", (width, height), "white")])

    class Generator:
        def __init__(self, device="cpu"):
            pass

        def manual_seed(self, _seed):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        Generator=Generator, cuda=SimpleNamespace(is_available=lambda: False)))

    @contextlib.contextmanager
    def locked(model, rep, **kwargs):
        yield {}, (Pipe, Pipe, Pipe)

    monkeypatch.setattr(local_image, "_model_locked", locked)
    monkeypatch.setattr(local_image, "_set_vae_tiling", lambda *a: None)
    from backend.app.generators import schedulers

    monkeypatch.setattr(schedulers, "apply", lambda *a, **k: "default")

    def run(family: str, **overrides):
        model = f"test/{family}"
        monkeypatch.setattr(local_image, "for_model", lambda m: identify.Identification(
            m, family, identify.Evidence.CLASS_NAME, by_id(family), "Pipe"))
        store = components.Store()
        store.assemblies[model] = components.Assembly(
            model=model, keys={}, aux={}, classes=(), init_config={}, placement=Placement.GPU)
        monkeypatch.setattr(local_image, "_STORE", store)
        warnings: list[str] = []
        values = {"mode": "txt2img", "prompt": "a lighthouse", "seed": 1, "steps": 8,
                  "guidance": 1.0, "width": 64, "height": 64, "model": model,
                  "loras": [], "warnings": warnings}
        values.update(overrides)
        local_image.generate(**values)
        return calls[-1], warnings

    return SimpleNamespace(run=run, pipe=Pipe)


def test_z_image_at_guidance_zero_says_the_negative_prompt_was_ignored(family_pipe):
    _call, warnings = family_pipe.run("zimage", guidance=0.0, negative_prompt="fog")
    assert any("negative prompt was ignored" in w for w in warnings)
    _call, warnings = family_pipe.run("zimage", guidance=0.5, negative_prompt="fog")
    assert not any("negative prompt" in w for w in warnings)


def test_sdxl_at_guidance_one_says_the_negative_prompt_was_ignored(family_pipe):
    _call, warnings = family_pipe.run("sdxl", guidance=1.0, negative_prompt="fog")
    assert any("negative prompt was ignored" in w for w in warnings)
    _call, warnings = family_pipe.run("sdxl", guidance=3.5, negative_prompt="fog")
    assert not any("negative prompt" in w for w in warnings)


def test_a_prompt_past_the_encoders_sequence_limit_is_reported(family_pipe):
    words = " ".join(["word"] * 600)
    _call, warnings = family_pipe.run("zimage", prompt=words)
    assert any("reads only 512" in w for w in warnings)


def test_flux_measures_the_prompt_with_t5_not_clip(family_pipe, monkeypatch):
    class Clip:
        model_max_length = 77

        def __call__(self, text, **_kw):
            return {"input_ids": text.split()}

    monkeypatch.setattr(family_pipe.pipe, "tokenizer", Clip())
    monkeypatch.setattr(family_pipe.pipe, "tokenizer_2", Clip())
    _call, warnings = family_pipe.run("flux", prompt=" ".join(["word"] * 200), guidance=3.5)
    assert not any("tokens" in w for w in warnings)
