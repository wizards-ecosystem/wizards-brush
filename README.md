<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brush-logo-dark.png">
    <img src="docs/assets/brush-logo.png" alt="The Wizard's Brush" width="420">
  </picture>
</h1>

<p align="center">
  <strong>A local studio for images and short video clips.</strong><br>
  Pick a supported model, describe what you want, and keep the result.
</p>

<p align="center">
  <a href="https://github.com/wizards-ecosystem/wizards-brush/actions/workflows/ci.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/wizards-ecosystem/wizards-brush/ci.yml?branch=main&amp;style=flat-square&amp;label=build&amp;color=35633b"></a>
  <a href="https://github.com/wizards-ecosystem/wizards-brush/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/wizards-ecosystem/wizards-brush?display_name=tag&amp;sort=semver&amp;style=flat-square&amp;color=994d34"></a>
  <a href="LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/license-Apache--2.0-272522?style=flat-square"></a>
  <a href="CONTRIBUTING.md"><img alt="Contributions welcome" src="https://img.shields.io/badge/contributions-welcome-85621d?style=flat-square"></a>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="Node.js 22" src="https://img.shields.io/badge/Node.js-22-339933?style=flat-square&amp;logo=nodedotjs&amp;logoColor=white">
  <img alt="NVIDIA CUDA" src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?style=flat-square&amp;logo=nvidia&amp;logoColor=white">
  <img alt="Linux and WSL2" src="https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-a5a69d?style=flat-square&amp;logo=linux&amp;logoColor=white">
  <img alt="Local-first" src="https://img.shields.io/badge/design-local--first-285e63?style=flat-square">
</p>

<p align="center">
  <a href="#quick-start">Install</a> ·
  <a href="#the-whole-creative-loop">Features</a> ·
  <a href="#from-prompt-to-library">Workflow</a> ·
  <a href="docs/user-guide.md">User guide</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="docs/remote-gpu.md">Remote GPU</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

Brush creates one image or clip at a time on your computer. Choose **Image**
or **Video** from **Create**, pick a model, write a prompt, then optionally add
a reference image or starting frame. Review the result below the composer,
download it or use the Library to group related outputs.

The model picker won't silently substitute a different model or send work to a
remote worker. For local short clips, enable the Wan 2.2 TI2V 5B Diffusers slot;
[local clips](docs/local-studio-upgrade.md#local-clips) covers setup, the first
download and hardware. Use ComfyUI for node graphs and elaborate pipelines.
Existing work is available through **Workspaces**.

> [!IMPORTANT]
> The application source is FOSS under Apache-2.0. Model weights, adapters, the
> NVIDIA driver, and CUDA runtime components have separate terms. Read the
> [model and weight license inventory](docs/model-licenses.md) before use.

## The whole creative loop

| | Built for |
| --- | --- |
| **Create and transform** | Text-to-image, img2img, inpaint, outpaint, ControlNet, instruction editing, image-to-video, text-to-video, and finishing |
| **Use the right controls** | Each generator publishes its real capabilities, defaults, and limits; the interface adapts to the selected model |
| **Keep work moving** | Durable queues, live previews, restart recovery, cancellation, and independent local and remote lanes |
| **Keep older work** | Read and export saved Variant Sets, open past grids and reuse existing adapters |
| **Script the studio** | HTTP and MCP for individual jobs, asset imports, results and archive exports |
| **Build a real library** | Search, captions, tags, collections, favorites, ratings, comparison, soft delete, and portable export |
| **Reproduce with confidence** | Seeds, effective parameters, adapters, model identity, lineage, and finishing operations stay with each asset |
| **Own the workspace** | Localhost defaults, project-contained storage, optional API authentication, and metadata controls |

Finishing uses tiled Real-ESRGAN upscaling and GFPGAN face restoration, with
optional auto-detailing, RIFE frame interpolation, exact resizing and background
removal to a real PNG alpha channel. These are explicit, recorded steps rather
than invisible changes to the generated file.

## Quick start

### Requirements

- Linux or WSL2 on x86-64.
- An NVIDIA CUDA GPU; 16 GB VRAM is the release-tested local baseline.
- Git, GNU Make, Bash, curl, tar/xz, `sha256sum`, and `realpath`.
- About 40 GB free for the starter profile. Optional local models can raise the
  cache requirement above 90 GB.

Python and Node are not host prerequisites. The installer downloads pinned
copies under `.runtime/` and keeps package caches inside the checkout.

### Standalone release - recommended

Download the `linux-x86_64.tar.xz` asset and its adjacent checksum from the
[latest release](https://github.com/wizards-ecosystem/wizards-brush/releases/latest),
verify and extract them, then run:

```bash
sha256sum -c wizards-brush-*.tar.xz.sha256
tar -xJf wizards-brush-*.tar.xz
cd wizards-brush-*-linux-x86_64
cp .env.example .env
./install.sh --with-models
./start.sh
```

The standalone archive contains a prebuilt frontend, so it needs neither Git,
Make, Node, nor the repository's tests and contributor files.

### Source checkout

Use the source path when contributing, changing the frontend, or following the
latest development branch:

```bash
git clone https://github.com/wizards-ecosystem/wizards-brush.git
cd wizards-brush
cp .env.example .env
make install     # tools, locked dependencies, frontend; no model weights
make models      # the enabled starter model + curated adapters
make start
```

Open <http://127.0.0.1:8000>, then visit **Models and hardware -> Diagnosis** before the first large
render. A first load can take several minutes even after the model is cached.

> [!TIP]
> After reviewing `.env`, `make setup` combines `make install` and `make models`.
> The starter model is ungated, so `HF_TOKEN` can remain empty unless you choose
> a gated or private repository.

See the complete [getting-started guide](docs/getting-started.md) for WSL,
trusted-LAN access, backups, updates, troubleshooting, cleaning, and removal.
For any listener beyond localhost, read [network security](docs/network-security.md)
before changing `HOST`.

## From prompt to library

```text
describe or supply media
          |
          v
 choose a process --> Simple controls --> durable local/remote queue
                                                |
                                                v
                                   preview --> result --> gallery
                                                            |
                         reuse settings <--> compare <--> export
```

The default Studio has one composer and result. Saved conversations, presets
and advanced controls still open under **Workspaces**. Use the Library to
reuse, compare and export results, or to group them into projects.

The interface is a client of the same [HTTP API](docs/api.md) that scripts use.
An agent can use MCP; [Agents](docs/agents.md) covers setup and supported operations.

## Local and remote compute

The local lane ships with an intentionally small public profile:

- **Z-Image-Turbo** enabled as the Apache-2.0 starter checkpoint.
- Z-Image base, FLUX.2 Klein 4B, SDXL, Chroma, and FLUX.1 slots available as
  explicit `.env` opt-ins.
- Several resident models when they fit, sharing common components, with
  model-aware quantization, planned CPU offload only when a model does not fit,
  VRAM guards, and visible load stages.

The optional Remote GPU lane supports large image, editing, and video models on
a machine you own or are explicitly authorized to expose, and you run the host
yourself. Secrets are never baked into the session host image; they arrive as
environment variables when the host starts. The host reports a build
fingerprint, so a stale one is visible.

A session host is this app started with `SESSION_HOST=true`, from the
container image or a checkout on a compatible Linux GPU runtime. Any model or
tool runs here or on a connected host, chosen per job with `params.device`. Read
[the Remote GPU guide](docs/remote-gpu.md) before deploying it.

## Your work stays yours

```text
.runtime/              pinned tools, caches, temp, contained browser profile
.venv/                 project Python environment
frontend/node_modules/ locked frontend dependencies
models/                 downloaded checkpoints, tool weights, local LoRAs
output/                 SQLite, generated media, thumbnails, uploads, settings
wildcards/              editable prompt lists
.env                    local configuration and secrets
```

`make doctor` proves that every active writable path resolves inside the
checkout. Back up `output/`, `wildcards/`, `models/loras/`, and the private
`.env`; the rest can be recreated. See the [user guide](docs/user-guide.md) for
queue, gallery, prompt, adapter, finishing, and export behavior.

## Shape the studio

Every supported setting is explained in [.env.example](.env.example). Common
groups are:

| Settings | Purpose |
| --- | --- |
| `LOCAL_IMAGE_MODEL*`, `LOCAL_QUANT`, `LOCAL_OFFLOAD` | Local model slots and memory strategy |
| `ENABLE_LOCAL_VIDEO`, `VIDEO_MODEL` | The local short-clip slot |
| `A100_IMAGE_MODEL*`, `QWEN_EDIT_MODEL`, `VIDEO_MODEL` | Optional Remote GPU model catalogue |
| `REMOTE_GPU_BASE_URL`, `REMOTE_GPU_SHARED_SECRET` | Remote endpoint and authentication |
| `HOST`, `PORT`, `API_TOKEN`, `CORS_ORIGINS` | Browser/API exposure |
| `EMBED_METADATA`, `EMBED_PROVENANCE` | Replay metadata and AI-origin declaration |
| `OUTPUT_DIR`, `HF_HOME`, `LORA_DIR`, `RUNTIME_DIR` | Project-contained storage paths |

Fresh installs bind to `127.0.0.1`. To use a trusted LAN, set `HOST=0.0.0.0`
and a long `API_TOKEN`, restart, and enter the token in the browser's Settings
page. Do not expose the bare development or application server to the internet.
Startup refuses a non-loopback host without that token; the network guide covers
TLS termination and the narrowly scoped WSL firewall helper.

## Build, run, and verify

| Command | Purpose |
| --- | --- |
| `make install` | Install locked tools/dependencies and build; skip model weights |
| `make setup` | Install everything, including enabled local models |
| `make models` / `make models-status` | Download or audit the configured model profile |
| `make install-nunchaku` | Install an explicitly URL- and SHA-pinned native wheel (advanced) |
| `make start` / `make stop` | Serve the built app on the configured host and port |
| `make dev` / `make browser-dev` | Run reload servers / open the contained browser profile |
| `make doctor` | Verify the project-contained runtime boundary |
| `make check` | Backend lint, types, tests plus frontend lint, format, tests, build |
| `make release-check` | Full local release gate including containment and dependency checks |
| `make release-bundle` | Build and verify the minimal checksummed Linux archive |
| `make remote-gpu-config` | Write the non-secret model config the image bakes in |
| `make remote-gpu-image` | Build the session host container image |
| `make clean-build` / `make clean-cache` / `make clean-runtime` | Remove increasingly broad rebuildable state |

Run `make help` for the complete list.

## Open source, with clear boundaries

The application is licensed under the [Apache License 2.0](LICENSE). The
[NOTICE](NOTICE) records permissively reused material and the clean-room
boundary around GPL/AGPL projects that were studied but never copied.
[Third-party notices](THIRD_PARTY_NOTICES.md) cover bundled browser libraries
and fonts, while release SBOMs inventory both locked dependency graphs. The
[exploration ledger](docs/exploration-mining-ledger.md) preserves the reasoning
behind upstream-derived ideas.

Before contributing, read [CONTRIBUTING.md](CONTRIBUTING.md),
[GOVERNANCE.md](GOVERNANCE.md), and the [Code of Conduct](CODE_OF_CONDUCT.md).
Ordinary problems follow [SUPPORT.md](SUPPORT.md); vulnerabilities follow
[SECURITY.md](SECURITY.md) and must not be posted publicly.

Review [CHANGELOG.md](CHANGELOG.md) for release-facing
changes, [the distribution design](docs/distribution.md) for artifact contents,
and [the release checklist](docs/release-checklist.md) for the maintainer gate.
