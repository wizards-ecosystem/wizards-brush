# Running a session host on RunPod

> Built-in RunPod provisioning was retired. These are v0.5.0 notes for recovery only.
> See [current remote setup and recovery](remote-gpu.md#retired-cloud-rentals).

[The remote session](remote-gpu.md) is a second install of The Wizard's Brush running
as a session host. This guide covers one way to get the hardware for it: renting it from
RunPod by the second.

Nothing here is required. The image is provider-neutral and any GPU machine that can run
the app works. This is the path for people who want the 80 GB-class models without owning
an 80 GB card.

You are renting the machine, so you are the operator: the account, the spend, the network
exposure, the model licences and applicable law are yours.

## Why a container here

On your own hardware, installing dependencies at startup is merely slow. On rented
hardware it is the worst possible moment: a network call, a dependency resolver and an ABI
negotiation, each able to fail minutes into a metered session. The image's lock is a set
of CPython 3.12 manylinux wheel hashes for the app's own dependencies.

`docker/remote-gpu/Dockerfile` moves all of that to your machine, once. The image picks
its own interpreter, so the 3.12 requirement is satisfied by construction.

## 1. Pick a GPU

The shipped model profile is sized for an 80 GB card: one image model is resident at a
time and they run 35–58 GB. Prices and stock below were read from RunPod's catalog on
**2026-09-19** — re-read them before you commit, they move.

| GPU | VRAM | $/hr | Stock | CUDA offered |
|---|---|---|---|---|
| **A100 SXM** | 80 GB | **1.39** | High | 12.8, 13.0–13.2 |
| RTX PRO 6000 (Server Ed.) | 96 GB | 1.69 | High | **13.0+ only** |
| H100 SXM | 80 GB | 2.69 | High | 12.8, 13.0, 13.2 |
| H200 SXM | 141 GB | 3.59 | High | 12.8–13.2 |
| A100 PCIe | 80 GB | 1.19 | Low | 12.8, 13.0, 13.2 |
| H100 PCIe | 80 GB | 1.99 | Low | 13.0 only |
| A40 | 48 GB | 0.35 | High | 12.8, 13.0, 13.2 |

**A100 SXM is the sensible default.** A100 PCIe is $0.20 cheaper and frequently out of
stock, which costs more than it saves.

Cards under 80 GB cannot hold Qwen-Image at bf16. A 48 GB A40 still runs Wan 2.2 TI2V-5B
and SDXL-class models, and is the cheapest way to smoke-test the image.

The RTX PRO 6000 is the interesting one — 96 GB of Blackwell for $0.30 over an H100 PCIe
— but RunPod lists **no CUDA 12.8 hosts for it at all**, so it needs a CUDA 13 image (see
below). Benchmark it against an A100 before committing; at these rates a card twice as
fast for 1.7× the price is the cheaper card.

## 2. Get the image

**Use the published one.** Each release pushes the session host image to GHCR,
tagged with the app's build id and built from the shipped model slots:

```
ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu:<build-id>
```

`python -c "from backend.app.version import build_id; print(build_id())"` prints the tag
that matches your checkout, and the app's Start GPU control uses exactly that
tag when `RUNPOD_IMAGE` is empty. Nothing to build, no registry of your own.

**Build your own** when you have changed the app (the build id changes with
it, and no release published that tag) or want model slots other than the
defaults baked in. From the repo root, with Docker running:

```bash
make remote-gpu-image       # model slots as the image's .env, uv.lock as its
                            # requirements, then builds and tags with the build id
```

Then push it somewhere RunPod can pull from:

```bash
docker tag wizards-brush-remote-gpu:<build-id> <your-registry>/wizards-brush-remote-gpu:<build-id>
docker push <your-registry>/wizards-brush-remote-gpu:<build-id>
```

For a private registry, add credentials in RunPod's Console under Settings → Container
Registry and select them on the pod.

For a Blackwell card, override the CUDA line:

```bash
docker build --platform=linux/amd64 -f docker/remote-gpu/Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 \
  --build-arg TORCH_VERSION=<a torch built for cu130> \
  --build-arg TORCHVISION_VERSION=<its matching torchvision> \
  -t wizards-brush-remote-gpu:<build-id>-cu130 .
```

The worker image was about **12 GB** (measured 2026-09-26). The session host image adds
the app's other dependencies and is 4.8 GB compressed in the registry (0.4.0, measured
2026-12-13). The worker image was 19.1 GB until the
`nvidia/cuda` base went:
torch's cu128 wheels already pull `nvidia-cudnn-cu12` and friends, so the base
was carrying a second copy of CUDA for ~7 GB. A plain `python:3.12-slim` base
keeps only what the host cannot supply — the driver comes from the container
runtime, never from an image.

Two rules that are not style preferences:

- **`--platform=linux/amd64`.** RunPod hosts are x86_64. An arm64 image built on Apple
  Silicon fails with `exec format error` after the push, not before it.
- **Never tag `latest`.** Hosts cache images per machine, so a mutable tag silently
  serves stale code, the exact failure the host health's `build` exists to catch.
  Tag with the build id, which `make remote-gpu-image` does for you.

## 3. Decide where the weights live

The image keeps every mutable path under `/app/data`: the HuggingFace cache, the HiDream
checkout, the database and the host's uploads and outputs, realistically 150-250 GB if
you enable image, edit and video. Where `/app/data` lives is the single most
consequential choice.

| Choice | Mount it at | Rate | Survives |
|---|---|---|---|
| Container disk | nothing | $0.10/GB/mo, running only | nothing |
| Pod volume disk | `/app/data` | $0.10 running, **$0.20 stopped** | stop, not terminate |
| Network volume | `/app/data` | $0.07/GB/mo | everything |

The counter-intuitive part: a 250 GB container disk costs about **$0.04/hr**, so a
four-hour session pays $0.16 in storage and maybe $0.20 of GPU time re-pulling weights.
A 200 GB network volume is $14/month flat. **Terminate-and-redownload is cheaper until
you are using it roughly 25+ sessions a month.**

What a network volume actually buys is *waiting less*: switching image → edit → video in
one session is three cold downloads without it. It also pins every pod to one data
center, which narrows GPU availability — check your card is stocked there first.

Do not stop a pod expecting to resume it. Stopping releases the GPU, and RunPod makes no
promise it is there when you come back; a network volume plus terminate is the reliable
pattern.

## 4. Create the pod

- **Image:** the published tag for your build, or the one you pushed.
- **Expose HTTP Ports:** `8000`.
- **Container disk:** large enough for the models you enable, if you are not mounting a
  volume.
- **Environment:**

| Variable | Value |
|---|---|
| `API_TOKEN` | a real secret: `openssl rand -hex 32` |
| `HF_TOKEN` | a HuggingFace token, read-only scope is enough |

Mount a volume at `/app/data` if you attached one. The host refuses to start without
`API_TOKEN`.

**The secret is not optional.** The pod proxy URL is public and RunPod adds no
authentication in front of it; the token is the only thing between this GPU and anyone
who finds the hostname.

## 5. Connect the app

The pod's URL is:

```
https://<pod-id>-8000.proxy.runpod.net
```

Paste it into **Models and hardware -> Connection**, with the token as the secret. The pod id is stable
across stop/start, so this URL is worth saving.

The app's Diagnosis page should then report the GPU, host RAM, the kinds the host runs,
queue depth, free disk, and whether the host runs another build than your checkout.

## Measured, 2026-09-20

One A100-SXM4-80GB (Secure, $1.59/hr — the $1.39 in the table above is the
community price), Qwen-Image-2512, end to end through the app: submit, queue,
remote lane, proxy, render, transfer, persist. Wall clock, not GPU time.

| Quality | Steps | Resolution | Warm |
|---|---|---|---|
| Draft | 20 | 736² | **8.0 s** |
| Standard | 30 | 1024² | **19.6 s** |
| High | 50 | 1296² | **41.0 s** |

Cold start on a fresh pod, in the order you wait for it:

| Phase | Time |
|---|---|
| Pod create → container running (14.7 GB image pull) | ~7 min |
| Qwen-Image download, ~58 GB | ~6–8 min |
| Load into VRAM + first render | 82 s |

So **click to first image is ~15 minutes cold**, and roughly two-thirds of it is
re-downloading what the last session already had. That is what a network volume
buys back, and the only thing it buys.

## Measured, 2026-09-26: the published image

Same card and rate, started from the app's **Start GPU** with `RUNPOD_IMAGE`
empty, so the pod pulled the release's published image
(`…/wizards-brush-remote-gpu:af61b4ac6657`) and reported that exact build.

| Phase | Time |
|---|---|
| Start → worker answering (11.9 GB image pull + boot) | **2 min 9 s** |
| First Qwen-Image job: ~58 GB download, load, 2 images at 50 steps, 768×1024 | 303 s |
| Qwen Lightning, 2 images at 4 steps, 768×1024 | **11–13 s** |
| Whole session, start to terminate | 9 min 35 s, **$0.25** |

The image pull that took ~7 minutes on 2026-09-20 took about two once the
redundant CUDA base was gone. The model download is now most of a cold start.
The same run found that HiDream-O1 needs torch 2.10 while the image ships 2.8,
so the worker no longer advertises that slot unless its torch can run it.

Note `quality` sets the step count *and* the resolution on this lane, and it
overrides an explicit `steps` in the job params. A sweep that varies `steps`
alone returns byte-identical images.

## Measured, 2026-10-11: the 0.1.7 worker

One A100-SXM4-80GB (Secure, $1.79/hr), fresh container disk, no HF token,
driven over the worker protocol. Wall clock from submit to result, so each
model's first job includes its download.

| Job | Wall clock | What it includes |
|---|---|---|
| Wan 2.2 T2V, 25 frames, 480p, 25 steps | 170 s | ~22 GB download, load |
| Qwen-Image-Edit-2511, one reference, 20 steps | **356 s** | ~58 GB download, load, Lightning LoRA fetch |
| Qwen-Image-2512, 1024², 20 steps | 359 s | ~58 GB download, load |
| Edit, two references, 20 steps | 183 s | model switch from image (cached on disk) |
| Masked inpaint, 20 steps | **22 s** | shares the resident edit weights: no load at all |
| Qwen Lightning, 4 steps, 1024² | 141 s | model switch back from edit |

VRAM, from the worker's own `vram after <stage>` lines: evict **0.0 GiB** every
time; Wan 22.5 GiB; the edit model 53.7 GiB on device and 54.5 GiB with its
Lightning LoRA; Qwen-Image 54.6 GiB resident. Before the 0.1.7 fix the line
after the edit LoRA read 78.7 GiB and the job died: that was the inpaint
pipeline being `from_pipe`d, which casts the shared weights to float32.

## Measured, 2026-12-13: the 0.4.0 session host image

One A100-SXM4-80GB (Secure, $2.19/hr), fresh container disk, started from the app's
**Start GPU** with `RUNPOD_IMAGE` empty, so the pod pulled the release's published
image (`…/wizards-brush-remote-gpu:62af682320b7`) and reported that build. Jobs were
sent through the job API at the shipped default model slots. Wall clock from submit
to the output saved in the library here, so each model's first job includes its
download.

| Phase | Time |
|---|---|
| Start → session host connected (image pull + boot) | **2 min 29 s** |
| Z-Image Turbo sent with `device: "remote"`, 768², 9 steps: download, 4-bit quantise, load | 126 s |
| Qwen-Image-2512, 1024², 30 steps: ~58 GB download, load | 239 s |
| Qwen-Image-2512 again, model resident | **18.5 s** |
| Qwen-Image-Edit-2511, one image, 30 steps: download, model switch | 205 s |
| Whole session, start to terminate | 12 min 38 s, about **$0.46** |

Stop terminated the pod, and Runpod then answered 404 for it. The same run found the
image reporting its version as `0.0.0+unknown` (its build id was right): the image did
not hold `pyproject.toml`. It does from 0.4.1.

## Letting the app do it for you

Everything above is the manual path: you create the pod, you stop it. The app can
also do both, which is the difference between "a lane for people who own an A100"
and "a lane anyone can use".

Set it up once in `.env`:

```bash
REMOTE_GPU_PROVISIONER=runpod
RUNPOD_API_KEY=rpa_...          # console.runpod.io/user/settings; prefer a scoped key
RUNPOD_GPU_TYPE=NVIDIA A100-SXM4-80GB
```

`RUNPOD_IMAGE` is optional: empty runs the published image for your checkout's
build id. Before creating anything, Start checks that tag exists on GHCR and
refuses if it does not: an edited app has a build id no release
published, and a pod that cannot pull its image bills while it tries. Set
`RUNPOD_IMAGE` to your own push in that case.

A **Start GPU** control then appears in the workshop panel, showing the hourly
rate before you press it and the running spend while it is up. Starting writes
the pod's URL into settings for you; stopping terminates the pod and clears it.

**Your model slots travel with the pod.** The published image bakes the shipped
defaults, but the app hands your `.env`'s model slots and knobs (every local and
remote image slot, `QWEN_EDIT_MODEL`, the video models, the Lightning LoRAs,
`PREVIEW_EVERY`, ...) to the pod as environment, which beats the baked `.env`.
A host refuses a job whose model it resolves differently, so this is what keeps
the two machines agreeing. Start also refuses before renting anything when no
Remote GPU secret is set: the pod gets it as `API_TOKEN`, and a host without
one does not start. The reviewed revision pins exist only for the shipped
defaults; a slot you point at another repository follows its current revision.

The pod is placed on a host whose driver is at least `RUNPOD_MIN_CUDA` (default
`12.8`, the published image's torch build). Leave it empty only for an image
you built against another CUDA line.

**Nothing provisions on its own.** There is no timer, no start-on-launch, and no
"rent a GPU because a job was queued". The only thing that creates a pod is you
pressing the button.

### Stopping it is your job

Press **Stop**, or quit the app cleanly and it terminates the pod for you
(`REMOTE_GPU_STOP_ON_EXIT`, on by default).

**That is the whole of it.** There is no idle timer and no self-destruct: a pod
that nothing stops keeps billing until something does. A crash, an OOM kill or a
closed laptop runs no shutdown code, so in those cases the pod survives you.

This is a deliberate choice of visibility over automation. The control shows the
running cost the entire time a pod is up, and if the app restarts while one is
still running it says so at startup with the elapsed time and the spend so far —
because the alternative is finding out from an invoice. Watch the number.

**A stop is done only when Runpod confirms it.** If the terminate request times
out, or Runpod refuses it (a revoked key, a 403, a server error), the app keeps
the session and shows it as *stop not confirmed* or *stop failed*, with the
error and the possible ongoing cost. Press **Stop** again: it first asks Runpod
whether the pod still exists, so a termination that landed without its answer
is recognised rather than repeated. The session survives a restart in that
state, and **Start GPU** refuses while it is unresolved, so an uncertain stop
cannot turn into two pods. If you have confirmed in the Runpod console that the
pod is gone, **Forget** drops the record; after that the app can no longer stop
that pod. Canceling a job stops the generation, never the rental.

### Keeping the model cache

By default a terminated pod takes its container disk with it, so the next start
re-downloads the weights. Set `RUNPOD_NETWORK_VOLUME_ID` and the volume is mounted
at `/app/data`, where the image keeps everything, which survives termination, at
roughly $0.07/GB/month and
the cost of pinning every pod to that volume's data centre. The arithmetic in the
storage section above still applies: this is buying time, not money.

### Using a different provider

`REMOTE_GPU_PROVISIONER=manual` is the default and always available. Adding
another provider is a module in `backend/app/provisioners/` implementing
`configured`/`start`/`status`/`stop`/`adopt`/`forget`, plus a row in that package's
registry and its own `.env` block. The rest of the app only ever learns a base
URL, so nothing else needs to know the provider exists.

Only Runpod has been built, so the interface has not yet been proved against a
provider that does things differently. What a second one would run into:

- **Vast.ai** runs a Docker image with env vars, like Runpod, but exposes a
  plain `IP:port` rather than a ready HTTPS proxy URL. The app leaves HTTPS
  to the platform, so that provisioner would have to supply it.
- **Lambda** rents VMs, not containers. `start()` would have to SSH in and run
  the image, which is a much larger shape than a single create call.

Both are deferred, not declined.

**The two credentials are not independent.** Pod env is readable back through
Runpod's API, so anyone holding `RUNPOD_API_KEY` can read the pod's
`API_TOKEN` from a running pod. That is normal for platform env
vars; it means rotating one does not protect you from a leak of the other.

## What it actually costs

Worked from the measured timings above, at A100 SXM Secure ($1.59/hr — the $1.39
in the GPU table is the community price).

**Two five-hour sessions a month — 10 GPU-hours:**

| | |
|---|---|
| Compute, 10 hrs | $15.90 |
| Container disk, 150 GB for 10 hrs | $0.21 |
| Network volume | $0.00 (none) |
| **Total** | **≈ $16/month**, $0 when idle |

At the Standard tier (30 steps, 1024², 19.6 s) a five-hour session is roughly 875
images, so **just under a cent each**. High (50 steps, 1296², 41 s) is about $0.019.

**Long sessions change what matters.** The ~15-minute cold start is 5% of a
five-hour session rather than half of a twenty-minute one, so startup stops being
worth optimising and the hourly rate becomes the whole bill. The gap between an
A100 and an H100 SXM at 10 hrs/month is $13 — more than doubling the total.

### Why not a network volume

It loses on cost at any realistic usage. A volume saves only the model *download*
(the image pull is untouched), worth ~3–5 minutes of billed time per session, or
about **$0.09**. Break-even against the smallest useful volume (80 GB, $5.60/mo)
is roughly **65 sessions a month**; at 200 GB it is ~130.

Buy one to stop *waiting*, not to save money — and size it to the models you
actually keep resident, not to the default 200 GB.

## 6. Cost guard

Pods bill per second, for as long as they exist — running *or* stopped-with-disk. When
you are done, **terminate**; stopping keeps charging for the volume at double the running
rate and does not hold your GPU anyway.

RunPod's default spend cap is $80/hour across all resources, which is not a safety net at
this scale. Set a lower one.

## Troubleshooting

**Requests die at ~100 seconds with a 524.** The pod proxy runs through Cloudflare, which
caps connection time at 100s. The client already handles this: a submit returns a job id
at once and the client polls `/api/host/jobs/{id}`, so if you see this, something is
calling the host directly rather than through the app.

**"Running" but nothing answers.** Green means the container object exists, not that the
service is up. A pod has reported `RUNNING` with `runtime: null` for ~7 minutes while it
pulled the image, and `ssh` answered `container not found` the whole time. The app shows
this as "pulling the image" and reports the provisioner's state separately from
whether the session host answers. Check the pod logs.

**SSH into the pod does not work.** Runpod's SSH proxy never registered on either pod this
was tested with, and it needs a PTY, which breaks `scp`. Use the **direct TCP** endpoint
from the pod's `runtime.ports` instead; it appears only once the container is up.

**`pip install` fails with "externally-managed-environment" on a `runpod/pytorch` base.**
That is PEP 668; it wants `--break-system-packages`. The Dockerfile avoids it by not using
that base, which is one more reason to run the image rather than install onto a pod.

**Your code changes did nothing.** You are on a cached image tag. Rebuild with a new
build id and recreate the pod; the host reports `build` so the app's Diagnosis page will
tell you when it runs other code than your checkout.

**Zero GPU pods on restart** ("not enough free GPUs on the host machine"). You stopped a
pod and someone else rented the card; with no volume, the container disk is gone too. Either
wait, or terminate and redeploy — and use a network volume so the data does not care.

**HiDream is not in the model picker.** HiDream-O1's pinned runner runs on a
window of the stack: torch 2.10 or newer *and* transformers 4. The published
image meets the torch floor since 2026-10-11 but ships transformers 5, on which
the runner fails in its rotary-embedding setup (`KeyError: 'default'`,
measured on an A100), so a host leaves `image_hidream` out of its features and
the app does not offer it. Offering HiDream again means
re-pinning the runner to a commit that supports transformers 5 and testing it
on a pod.

**An edit fails with CUDA out of memory while text-to-image works.** Read the
host log: every load step prints `vram after <stage>` and an eviction that
leaves memory behind says so by name. On a 0.1.x worker the line after
`edit lightning LoRA` jumped from 54 GiB to the whole card: the masked-inpaint
pipeline that shares the edit weights was built with `from_pipe`, which casts
the shared modules to float32. The app never uses `from_pipe`.

**LTX-2 is refused for disk.** Its checkpoints are 150-200 GB, and the fit check refuses
before starting a download that cannot finish. Unlike a fixed-disk notebook, here
you can simply provision a bigger disk — up to 4 TB.

## Model licences

The model slots baked into your config come from your local `.env`, and renting hardware
does not change what those licences permit. HunyuanVideo's community licence excludes the
EU, UK and South Korea and adds hosted-service conditions; BRIA RMBG weights are
non-commercial. If you share an image you built, its baked config travels with it. See
[the model-licence inventory](model-licenses.md).
