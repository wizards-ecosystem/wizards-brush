"""Exercise a generation handler end-to-end with the heavy generator mocked out,
so the shared item_seed_prompt / image_meta helpers and asset persistence are
covered without torch or a GPU."""
from __future__ import annotations

import pytest
from PIL import Image

from backend.app import db
from backend.app.routers.common import derivative_meta, item_seed_prompts
from backend.app.routers.images import _local_handler
from backend.app.utils.io import fit_image


def test_item_seed_prompts_expands_both_fields_with_the_same_semantics():
    params = {
        "prompt": "a {red|blue} (cat:1.2)",
        "negative_prompt": "{blur|noise}, [artifact]",
        "prompt_syntax": "a1111",
        "seed": 10,
    }
    assert item_seed_prompts(params, 1) == (11, "a blue cat", "noise, artifact")


def test_legacy_item_prompt_defaults_to_literal_punctuation():
    assert item_seed_prompts({
        "prompt": "(literal:1.2)", "negative_prompt": "[also literal]", "seed": 2,
    }, 0) == (2, "(literal:1.2)", "[also literal]")


def test_derivative_meta_appends_history_and_drops_ancestor_diagnostics():
    first = derivative_meta(
        {
            "prompt": "x", "width": 512, "height": 768,
            "warnings": ["ancestor warning"], "ignored_params": ["old_control"],
        },
        operations="upscale", input_size=(512, 768), output_size=(1024, 1536),
        details={"scale": 2, "source_asset_id": 7},
    )
    second = derivative_meta(
        first, operations="face_restore", input_size=(1024, 1536),
        output_size=(1024, 1536), details={"source_asset_id": 8},
    )

    assert "warnings" not in second and "ignored_params" not in second
    assert (second["generation_width"], second["generation_height"]) == (512, 768)
    assert (second["width"], second["height"]) == (1024, 1536)
    assert [step["operation"] for step in second["post"]] == ["upscale", "face_restore"]
    assert second["post"][0]["output_size"] == {"width": 1024, "height": 1536}
    assert second["post"][1]["source_asset_id"] == 8


def test_local_handler_persists_batch_with_correct_meta(client, no_queue, monkeypatch):
    from backend.app.generators import local_image

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "test-model")
    monkeypatch.setattr(local_image, "generate", lambda **kw: Image.new("RGB", (64, 48), "blue"))

    job = db.create_job("image_local", {})
    params = {
        "prompt": "a cat", "negative_prompt": "blurry", "seed": 100,
        "seed_mode": "increment", "batch": 2, "steps": 9, "guidance": 1.0,
        "quality": "Standard", "aspect": "1:1",
    }
    frames: list[float] = []
    handler = _local_handler("txt2img")
    result = handler(job.id, params, lambda frac, msg="", *, preview=None: frames.append(frac))

    assert len(result["asset_ids"]) == 2
    assert frames  # progress callback was wired through

    a0 = db.get_asset(result["asset_ids"][0])
    a1 = db.get_asset(result["asset_ids"][1])
    assert (a0.width, a0.height) == (64, 48)
    # image_meta shared keys
    assert a0.meta["prompt"] == "a cat"
    assert a0.meta["negative_prompt"] == "blurry"
    assert a0.meta["quality"] == "Standard"
    assert a0.meta["steps"] == 9
    # handler extras
    assert a0.meta["mode"] == "txt2img"
    assert a0.meta["model"] == "test-model"
    # item_seed_prompt: increment mode advances the seed per batch item
    assert a0.meta["seed"] == 100
    assert a1.meta["seed"] == 101


def test_local_handler_records_measured_peak_vram(client, no_queue, monkeypatch):
    from backend.app.generators import local_image

    monkeypatch.setattr(local_image, "resolve_model", lambda _v: "test-model")

    def generate(**kwargs):
        kwargs["metrics"].update(peak_vram_gb=7.25, peak_reserved_vram_gb=8.0)
        return Image.new("RGB", (32, 32))

    monkeypatch.setattr(local_image, "generate", generate)
    job = db.create_job("image_local", {})
    result = _local_handler("txt2img")(
        job.id, {"prompt": "x", "seed": 1, "batch": 1}, lambda *a, **k: None)
    meta = db.get_asset(result["asset_ids"][0]).meta
    assert meta["peak_vram_gb"] == 7.25
    assert meta["peak_reserved_vram_gb"] == 8.0


def test_local_handler_skips_item_on_skipitem(client, no_queue, monkeypatch):
    from backend.app.generators import local_image
    from backend.app.queue import SkipItem

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")

    def gen(**kw):
        raise SkipItem()

    monkeypatch.setattr(local_image, "generate", gen)

    job = db.create_job("image_local", {})
    params = {"prompt": "x", "seed": 1, "batch": 3, "steps": 9, "guidance": 1.0}
    result = _local_handler("txt2img")(job.id, params, lambda *a, **k: None)
    assert result["asset_ids"] == []  # every item skipped, none persisted


# --- LoRA plumbing ---------------------------------------------------------
def test_local_handler_passes_loras_through_and_records_them(client, no_queue, monkeypatch):
    """Adapters must reach generate() AND land in meta — meta is what "reuse all"
    and rerun replay, so dropping it there silently loses the style."""
    from backend.app.generators import local_image

    seen = {}

    def gen(**kw):
        seen["loras"] = kw.get("loras")
        return Image.new("RGB", (32, 32), "green")

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate", gen)

    job = db.create_job("image_local", {})
    sel = [{"path": "style.safetensors", "weight": 0.75}]
    params = {"prompt": "x", "seed": 1, "batch": 1, "steps": 9, "guidance": 1.0, "loras": sel}
    result = _local_handler("txt2img")(job.id, params, lambda *a, **k: None)

    assert seen["loras"] == sel
    assert db.get_asset(result["asset_ids"][0]).meta["loras"] == sel


def test_local_handler_sends_an_empty_list_when_none_selected(client, no_queue, monkeypatch):
    """generate() must always receive a list — None would mean 'leave whatever
    adapters are already active on the shared pipeline', which leaks style."""
    from backend.app.generators import local_image

    seen: dict = {}
    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate",
                        lambda **kw: (seen.update(loras=kw.get("loras")),
                                      Image.new("RGB", (32, 32)))[1])

    job = db.create_job("image_local", {})
    _local_handler("txt2img")(job.id, {"prompt": "x", "seed": 1, "batch": 1}, lambda *a, **k: None)
    assert seen["loras"] == []


def test_local_handler_coerces_none_steps_and_guidance(client, no_queue, monkeypatch):
    """Persisted legacy jobs may carry None values; the handler must coerce them to safe defaults."""
    from backend.app.generators import local_image

    seen: dict = {}

    def gen(**kw):
        seen["steps"] = kw["steps"]
        seen["guidance"] = kw["guidance"]
        seen["loras"] = kw.get("loras")
        return Image.new("RGB", (32, 32), "green")

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate", gen)

    job = db.create_job("image_local", {})
    params = {
        "prompt": "x",
        "seed": 1,
        "batch": 1,
        "steps": None,
        "guidance": None,
        "model_variant": "turbo",
        "loras": [],
        "sampler": "default",
        "quality": "Standard",
        "aspect": "1:1",
    }

    _local_handler("txt2img")(job.id, params, lambda *a, **k: None)

    assert seen["steps"] == 9
    assert seen["guidance"] == 1.0
    assert seen["loras"] == []


def test_controlnet_refuses_to_run_under_cpu_offload(monkeypatch):
    """Not a preference — with offload on, the offload hooks and the resident
    ControlNet disagree about device placement and CUDA raises an illegal memory
    access, which poisons the context for the whole process. Raising here is the
    only outcome the backend survives."""
    import pytest
    from PIL import Image as _Image

    from backend.app.engine.residency import OffloadMode
    from backend.app.generators import local_image

    monkeypatch.setattr(local_image.settings, "local_offload", OffloadMode.ON)
    with pytest.raises(RuntimeError, match="LOCAL_OFFLOAD=on"):
        local_image.generate_control(
            prompt="x", seed=1, width=512, height=512,
            control_image=_Image.new("RGB", (512, 512)),
        )


# --- post-processing metadata ----------------------------------------------
def test_meta_records_generation_size_not_the_upscaled_size(client, no_queue, monkeypatch):
    """Found by reading real job params: every upscaled asset stored its POST
    dimensions as width/height, so "reuse all" fed 2688x3584 back in as
    generation dims — asking the model for an image 16x the area of the one it
    actually made."""
    from backend.app.generators import local_image
    from backend.app.routers import common, images

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate",
                        lambda **kw: Image.new("RGB", (512, 640), "blue"))
    # stand in for Real-ESRGAN x4
    monkeypatch.setattr(images, "apply_image_post",
                        lambda img, params, cb, **kw: (
                            img.resize((img.width * 4, img.height * 4)), ["upscaled_x4"]))

    job = db.create_job("image_local", {})
    result = _local_handler("txt2img")(
        job.id, {"prompt": "x", "seed": 1, "batch": 1, "post_upscale": True},
        lambda *a, **k: None)

    a = db.get_asset(result["asset_ids"][0])
    assert (a.width, a.height) == (2048, 2560), "the FILE should be the upscaled size"
    assert a.meta["width"] == 2048 and a.meta["height"] == 2560
    assert a.meta["generation_width"] == 512
    assert a.meta["generation_height"] == 640
    assert a.meta["post"] == [{
        "operation": "upscale",
        "scale": 4,
        "input_size": {"width": 512, "height": 640},
        "output_size": {"width": 2048, "height": 2560},
    }]
    assert common is not None


def test_meta_records_no_post_steps_when_none_ran(client, no_queue, monkeypatch):
    from backend.app.generators import local_image

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate", lambda **kw: Image.new("RGB", (64, 64)))

    job = db.create_job("image_local", {})
    r = _local_handler("txt2img")(job.id, {"prompt": "x", "seed": 1, "batch": 1},
                                 lambda *a, **k: None)
    assert db.get_asset(r["asset_ids"][0]).meta["post"] == []


def test_a_failed_post_step_does_not_claim_credit(client, no_queue, monkeypatch):
    """`applied` lists steps that SUCCEEDED. A step that degraded to a warning
    must not appear, or the gallery would say an image was upscaled when it was
    silently left alone."""
    from backend.app.routers.common import apply_image_post

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    import backend.app.generators.postprocess as pp

    monkeypatch.setattr(pp, "upscale_image", boom)
    img = Image.new("RGB", (32, 32))
    out, applied = apply_image_post(img, {"post_upscale": True, "post_scale": "4"},
                                    lambda *a, **k: None)
    assert applied == []
    assert out.size == (32, 32)


def test_a_failed_preset_step_is_reported_in_warnings(monkeypatch):
    from backend.app.routers.common import apply_image_post

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    import backend.app.generators.postprocess as pp

    monkeypatch.setattr(pp, "upscale_image", boom)
    monkeypatch.setattr(pp, "restore_faces", boom)
    warnings: list[str] = []
    apply_image_post(Image.new("RGB", (32, 32)),
                     {"post_upscale": True, "post_face": True, "post_scale": 4},
                     lambda *a, **k: None, warnings=warnings)
    assert warnings == [
        "Face restore did not run: CUDA out of memory.",
        "Upscale did not run: CUDA out of memory.",
    ]


def test_an_upscale_held_under_the_size_ceiling_says_so(monkeypatch):
    import backend.app.generators.postprocess as pp
    from backend.app.routers.common import apply_image_post

    monkeypatch.setattr(pp, "upscale_image", lambda img, **k: img.resize((4096, 2048)))
    warnings: list[str] = []
    apply_image_post(Image.new("RGB", (2048, 1024)),
                     {"post_upscale": True, "post_scale": 4},
                     lambda *a, **k: None, warnings=warnings)
    assert warnings == ["Upscale ×4 was limited to 4096×2048 by the 4096 px size ceiling."]


def test_the_detail_pass_uses_the_items_seed_model_and_adapters(monkeypatch):
    """A batch item must be reproducible alone from its recorded seed, and the
    detail pass must re-render faces with the adapters the image was made with."""
    from backend.app.generators import detailer
    from backend.app.routers.common import apply_image_post

    seen: dict = {}

    def refine(img, **kw):
        seen.update(kw)
        return detailer.Detail(img, refined=2, detected=3, skipped_large=1)

    monkeypatch.setattr(detailer, "refine", refine)
    loras = [{"path": "character.safetensors", "weight": 0.8}]
    warnings: list[str] = []
    _img, applied = apply_image_post(
        Image.new("RGB", (64, 64)),
        {"post_detail": True, "seed": 100, "loras": loras, "sampler": "euler",
         "model_variant": "quality"},
        lambda *a, **k: None, warnings=warnings, seed=103, model="local/model")
    assert seen["seed"] == 103
    assert seen["model"] == "local/model"
    assert seen["loras"] == loras
    assert seen["sampler"] == "euler"
    assert seen["warnings"] is warnings
    assert seen["faces"] == "all"
    assert applied == [{"operation": "detail", "model": "local/model", "regions": 2,
                        "detected": 3, "skipped_large": 1, "references": 0, "faces": "all",
                        "seed": 103, "steps": seen["steps"], "guidance": seen["guidance"],
                        "adapters": ["character.safetensors"]}]


def test_a_remote_images_detail_pass_names_the_local_model_it_used(monkeypatch):
    """A Remote GPU variant name means nothing on the local lane: "quality" there
    is a different model. The pass runs the local default and says so."""
    from backend.app.generators import detailer, local_image
    from backend.app.routers.common import apply_image_post

    seen: dict = {}
    monkeypatch.setattr(detailer, "refine", lambda img, **kw: (
        seen.update(kw), detailer.Detail(img, refined=1, detected=1))[1])
    monkeypatch.setattr(local_image, "resolve_model",
                        lambda v: "local/default" if v is None else f"local/{v}")
    warnings: list[str] = []
    _img, applied = apply_image_post(
        Image.new("RGB", (64, 64)),
        {"post_detail": True, "seed": 5, "model_variant": "quality", "loras": []},
        lambda *a, **k: None, warnings=warnings)
    assert seen["model"] == "local/default"
    assert seen["loras"] == []
    assert applied[0]["model"] == "local/default"
    assert "the model that made this image does not run here" in warnings[0]


def test_a_remote_characters_face_is_never_detailed_by_another_model(monkeypatch):
    """Re-rendering a face made from identity references on the local default
    would replace the character with a stranger: the step is refused instead."""
    from backend.app.generators import detailer
    from backend.app.routers.common import apply_image_post

    monkeypatch.setattr(detailer, "refine", lambda *a, **k: pytest.fail("refined"))
    warnings: list[str] = []
    source = Image.new("RGB", (64, 64))
    img, applied = apply_image_post(
        source, {"post_detail": True, "seed": 5, "identity_ref": {"reference_set": 3}},
        lambda *a, **k: None, warnings=warnings)
    assert img is source and applied == []
    assert warnings[0].startswith("Auto-detail did not run: the model that made this image")


def _stripes(width: int, height: int) -> Image.Image:
    """Soft diagonal stripes: a shift along either axis shows, resampling does not."""
    from PIL import ImageFilter

    row = bytes(255 if (x // 8) % 2 else 0 for x in range(width + 2 * height))
    data = b"".join(row[y:y + width] for y in range(height))
    return (Image.frombytes("L", (width, height), data)
            .filter(ImageFilter.GaussianBlur(2)).convert("RGB"))


def _masked_drift(out: Image.Image, source: Image.Image, box: tuple[int, int, int, int]) -> float:
    from PIL import ImageChops, ImageStat

    diff = ImageChops.difference(out.crop(box), source.crop(box)).convert("L")
    return ImageStat.Stat(diff).mean[0]


def test_an_inpaint_that_changes_nothing_returns_the_source(client, no_queue, monkeypatch,
                                                           tmp_path):
    """A model that returns its input must give back the source: the working
    canvas is mapped back exactly, not cover-cropped a few pixels off and then
    composited over the original."""
    from backend.app.generators import local_image

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate",
                        lambda **kw: fit_image(kw["image"], kw["width"], kw["height"]))
    source = _stripes(300, 200)
    src_path, mask_path = tmp_path / "src.png", tmp_path / "mask.png"
    source.save(src_path)
    mask = Image.new("L", source.size, 0)
    mask.paste(255, (60, 40, 240, 160))
    mask.save(mask_path)
    job = db.create_job("inpaint", {})
    result = _local_handler("inpaint")(job.id, {
        "prompt": "x", "seed": 1, "batch": 1, "steps": 8, "guidance": 1.0,
        "image_path": str(src_path), "mask_path": str(mask_path), "aspect": "Match input",
        "quality": "Standard", "inpaint_area": "whole image", "mask_grow": 0,
        "mask_padding": 0, "mask_blur": 0,
    }, lambda *a, **k: None)
    with Image.open(db.get_asset(result["asset_ids"][0]).path) as out:
        assert _masked_drift(out.convert("RGB"), source, (60, 40, 240, 160)) < 2


def test_an_outpaint_keeps_its_invented_border_aligned(client, no_queue, monkeypatch, tmp_path):
    from backend.app.generators import local_image
    from backend.app.outpaint import plan
    from backend.app.routers.images import _outpaint_handler

    seen: dict = {}

    def generate(**kw):
        seen["canvas"] = kw["image"]
        return fit_image(kw["image"], kw["width"], kw["height"])

    from backend.app import outpaint

    monkeypatch.setattr(local_image, "resolve_model", lambda v: "m")
    monkeypatch.setattr(local_image, "generate", generate)
    monkeypatch.setattr(outpaint, "refine_priming",
                        lambda canvas, p: _stripes(canvas.width, canvas.height))
    source = _stripes(1500, 1000)
    src_path = tmp_path / "src.png"
    source.save(src_path)
    job = db.create_job("outpaint", {})
    result = _outpaint_handler(job.id, {
        "prompt": "x", "seed": 1, "batch": 1, "steps": 8, "guidance": 1.0,
        "image_path": str(src_path), "direction": "right", "expand_pct": 25,
        "quality": "Standard",
    }, lambda *a, **k: None)
    p = plan(1500, 1000, "right", 25)
    canvas = seen["canvas"].resize((p.canvas_w, p.canvas_h), Image.Resampling.LANCZOS)
    with Image.open(db.get_asset(result["asset_ids"][0]).path) as out:
        band = (p.paste_x + 1500 + 30, 100, p.canvas_w - 30, 900)
        assert _masked_drift(out.convert("RGB"), canvas, band) < 2


def test_the_detail_tool_records_the_model_it_ran(client, no_queue, monkeypatch, tmp_path):
    from backend.app.generators import detailer
    from backend.app.routers.tools import _detail_handler

    seen: dict = {}
    monkeypatch.setattr(detailer, "refine", lambda img, **kw: (
        seen.update(kw), detailer.Detail(img, refined=1, detected=1))[1])
    source = tmp_path / "remote.png"
    Image.new("RGB", (64, 64)).save(source)
    job = db.create_job("detail", {})
    result = _detail_handler(job.id, {
        "src_path": str(source),
        "src_meta": {"model": "Qwen/Qwen-Image-2512", "seed": 9, "loras": []},
    }, lambda *a, **k: None)
    meta = db.get_asset(result["asset_ids"][0]).meta
    assert seen["model"] == meta["post"][-1]["model"] != "Qwen/Qwen-Image-2512"
    assert seen["loras"] == []
    assert "does not run here" in meta["warnings"][0]

    seen.clear()
    with pytest.raises(detailer.ModelSwitchRefused, match="character adapter"):
        _detail_handler(job.id, {
            "src_path": str(source),
            "src_meta": {"model": "Qwen/Qwen-Image-2512", "seed": 9,
                         "loras": [{"path": "x.safetensors", "weight": 1.0}]},
        }, lambda *a, **k: None)
    assert seen == {}
