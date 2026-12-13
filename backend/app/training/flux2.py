"""FLUX.2 klein conditioning for training: latents, prompt embeddings and the loss.

Follows Diffusers' `examples/dreambooth/train_dreambooth_lora_flux2_klein.py`
(Apache-2.0, see NOTICE): latents are the VAE mode, patchified and normalised
by the VAE's batch-norm statistics; prompts are the stacked Qwen3 hidden states
the pipeline itself reads (layers 9, 18 and 27, padded to 512 tokens, so the
training and inference conditioning are the same tensors); the target is the
flow-matching velocity `noise - latents` at a uniformly sampled timestep.

The VAE and text encoder are loaded from the model the adapter is applied to:
for klein 4B they are byte-identical to the base repository's. Torch and
Diffusers are imported inside the functions.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PIL import Image

from ..config import settings

TEXT_LAYERS = (9, 18, 27)
MAX_TOKENS = 512


def _from(repo: str, revision: str | None) -> dict[str, Any]:
    return {"cache_dir": str(settings.hf_hub_path), "revision": revision,
            "local_files_only": True}


def encode_images(repo: str, revision: str | None, images: list[Image.Image],
                  tick: Callable[[int], object] = lambda done: None) -> list[Any]:
    """Normalised, patchified latents (1, 128, h/16, w/16) per image, on the CPU."""
    import numpy as np
    import torch
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae", torch_dtype=torch.bfloat16,
                                             **_from(repo, revision)).to("cuda").eval()
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to("cuda", torch.float32)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(
        "cuda", torch.float32)
    out = []
    try:
        with torch.no_grad():
            for image in images:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
                tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].to("cuda", torch.bfloat16)
                latents = vae.encode(tensor).latent_dist.mode().float()
                b, c, h, w = latents.shape
                latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
                latents = latents.reshape(b, c * 4, h // 2, w // 2)
                out.append(((latents - mean) / std).to(torch.bfloat16).cpu())
                tick(len(out))
    finally:
        del vae
    return out


def encode_prompts(repo: str, revision: str | None, prompts: list[str],
                   tick: Callable[[int], object] = lambda done: None) -> list[Any]:
    """Prompt embeddings (1, 512, 7680) per prompt, on the CPU."""
    import torch
    from diffusers import Flux2KleinPipeline
    from transformers import Qwen2Tokenizer, Qwen3ForCausalLM

    tokenizer = Qwen2Tokenizer.from_pretrained(repo, subfolder="tokenizer", **_from(repo, revision))
    encoder = Qwen3ForCausalLM.from_pretrained(repo, subfolder="text_encoder",
                                               dtype=torch.bfloat16, device_map="cuda",
                                               **_from(repo, revision)).eval()
    out = []
    try:
        with torch.no_grad():
            for prompt in prompts:
                embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                    encoder, tokenizer, prompt, dtype=torch.bfloat16, device=torch.device("cuda"),
                    max_sequence_length=MAX_TOKENS, hidden_states_layers=list(TEXT_LAYERS))
                out.append(embeds.cpu())
                tick(len(out))
    finally:
        del encoder
    return out


def load_denoiser(repo: str, revision: str | None) -> Any:
    """The base transformer in bf16 on the GPU, frozen, with gradient checkpointing."""
    import torch
    from diffusers import Flux2Transformer2DModel

    model = Flux2Transformer2DModel.from_pretrained(
        repo, subfolder="transformer", torch_dtype=torch.bfloat16, device_map="cuda",
        **_from(repo, revision))
    model.requires_grad_(False)
    model.enable_gradient_checkpointing()
    return model


def _latent_ids(latents: Any) -> Any:
    from diffusers import Flux2KleinPipeline

    return Flux2KleinPipeline._prepare_latent_ids(latents)


def _text_ids(embeds: Any) -> Any:
    from diffusers import Flux2KleinPipeline

    return Flux2KleinPipeline._prepare_text_ids(embeds)


def loss(model: Any, latents: Any, embeds: Any, generator: Any) -> Any:
    """Flow-matching loss for one sample at a uniformly drawn timestep."""
    import torch
    from diffusers import Flux2KleinPipeline

    latents = latents.to("cuda", torch.bfloat16)
    embeds = embeds.to("cuda", torch.bfloat16)
    noise = torch.randn(latents.shape, generator=generator, dtype=torch.float32).to(
        "cuda", torch.bfloat16)
    index = int(torch.randint(0, 1000, (1,), generator=generator).item())
    sigma = 1.0 - index / 1000.0
    timestep = torch.full((1,), sigma, device="cuda", dtype=torch.float32)
    noisy = (1.0 - sigma) * latents + sigma * noise
    packed = Flux2KleinPipeline._pack_latents(noisy)
    image_ids = _latent_ids(latents).to("cuda")
    pred = model(hidden_states=packed, timestep=timestep, guidance=None,
                 encoder_hidden_states=embeds, txt_ids=_text_ids(embeds).to("cuda"),
                 img_ids=image_ids, return_dict=False)[0]
    pred = pred[:, :packed.size(1)]
    pred = Flux2KleinPipeline._unpack_latents_with_ids(pred, image_ids)
    target = (noise - latents).float()
    return torch.mean((pred.float() - target) ** 2)


def save_adapter(model: Any, path: Any, metadata: dict[str, str]) -> None:
    """The adapter in the Diffusers LoRA format `load_lora_weights` reads."""
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    state = get_peft_model_state_dict(model)
    tensors = {f"transformer.{name}": tensor.detach().to("cpu").contiguous()
               for name, tensor in state.items()}
    save_file(tensors, str(path), metadata=metadata)
