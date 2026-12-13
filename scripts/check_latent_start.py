"""Check latent-start image-to-image against the installed diffusers, on the CPU.

The test suite cannot import torch, so this holds `generators/latent_start.py`
to diffusers itself: the kept sigmas equal both what FlowMatchEulerDiscreteScheduler
makes of the tail it is given and the tail of the full schedule the pipeline
would run, and the start latents equal the scheduler's own `scale_noise`. Needs
torch and diffusers only; no model weights, no GPU.

    .venv/bin/python scripts/check_latent_start.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KLEIN_SCHEDULER = {
    "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False,
    "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000,
    "shift": 3.0, "shift_terminal": None, "stochastic_sampling": False,
    "time_shift_type": "exponential", "use_beta_sigmas": False,
    "use_dynamic_shifting": True, "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


def main() -> int:
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    from backend.app.generators import latent_start

    failures = 0
    for steps in (4, 8, 28):
        for side in (512, 768, 1024, 1536):
            seq = latent_start.image_seq_len(side, side)
            mu = compute_empirical_mu(image_seq_len=seq, num_steps=steps)
            full = FlowMatchEulerDiscreteScheduler.from_config(KLEIN_SCHEDULER)
            full.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
            for strength in (0.1, 0.25, 0.35, 0.5, 0.75, 1.0):
                start = latent_start.plan(steps, strength, side, side)
                tail = FlowMatchEulerDiscreteScheduler.from_config(KLEIN_SCHEDULER)
                tail.set_timesteps(sigmas=list(start.unshifted), mu=mu)
                ours = torch.tensor(start.sigmas)
                if not (torch.allclose(ours, tail.sigmas[:-1], atol=1e-5)
                        and torch.allclose(ours, full.sigmas[steps - start.kept:-1], atol=1e-5)):
                    failures += 1
                    print(f"FAIL steps={steps} side={side} strength={strength}: "
                          f"{start.sigmas} vs {tail.sigmas.tolist()}")
            print(f"steps {steps} at {side}px: "
                  + "; ".join(latent_start.describe(latent_start.plan(steps, s, side, side))
                              for s in (0.35, 0.5)))

    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn((1, 128, 4, 4), generator=generator)
    noise = torch.randn((1, 128, 4, 4), generator=generator)
    sched = FlowMatchEulerDiscreteScheduler.from_config(KLEIN_SCHEDULER)
    start = latent_start.plan(4, 0.35, 768, 768)
    sched.set_timesteps(sigmas=list(start.unshifted), mu=compute_empirical_mu(2304, 4))
    sigma = float(sched.sigmas[0])
    ours = (1.0 - sigma) * x0 + sigma * noise
    theirs = sched.scale_noise(x0, sched.timesteps[:1], noise)
    if not torch.allclose(ours, theirs, atol=1e-5):
        failures += 1
        print("FAIL start latents differ from scheduler.scale_noise")
    print("ok" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
