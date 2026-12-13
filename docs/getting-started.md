# Getting started

The Wizard's Brush keeps its interpreter, Node runtime, packages, caches,
models, database, and generated media inside the checkout. You do not need a
system Python or Node installation, and deleting the checkout removes the app.

## Fastest path: standalone release

The release page provides a small Linux x86-64 runtime archive with the web
interface already built. It does not require Git, Make, Node, tests, or frontend
source. Download its `.tar.xz` and adjacent `.sha256` file, then:

```bash
sha256sum -c wizards-brush-*.tar.xz.sha256
tar -xJf wizards-brush-*.tar.xz
cd wizards-brush-*-linux-x86_64
cp .env.example .env
./install.sh --with-models
./start.sh
```

Use the source-checkout path below when contributing or changing the frontend.
See [Distribution](distribution.md) for the exact artifact contents, provenance,
upgrade, and rollback contract.

## Requirements

The supported local-generation path is Linux or WSL2 on x86-64 with an NVIDIA
CUDA GPU. The starter profile targets a 16 GB card. Smaller cards may work with
reduced dimensions and offload, but are not the release-tested baseline.

Have these host tools available:

- Git, GNU Make, Bash, curl, tar with xz support, `sha256sum`, and `realpath`.
- A working NVIDIA driver visible through `nvidia-smi`.
- At least 40 GB free for the starter model and dependencies. Allow roughly
  100 GB if you enable the optional local quality and comparison models.
- Enough host RAM for model loading and CPU offload. The app checks before a
  large load and reports a useful refusal instead of risking a machine-wide OOM.

macOS, AMD ROCm, Apple Metal, and CPU-only generation are not currently
supported. A machine without a local NVIDIA GPU can run the web/API shell and
connect to an operator-controlled Remote GPU, but that is an advanced
deployment rather than the beginner path. Native Windows is in progress; the
next section says exactly what works today.

## Native Windows (preview)

A source checkout runs on Windows 10/11 x64 without WSL, administrator rights
or a developer shell. Everything stays inside the checkout, as on Linux:
`scripts\project-env.ps1` points every cache, temp and profile directory
(including `USERPROFILE`, `APPDATA` and `LOCALAPPDATA`) there for the app's
own processes only, and refuses a junction or link that leads outside it.
Nothing is added to your PATH or the registry. From a checkout at a short path
such as `C:\wb`:

```
wizards-brush.cmd setup -Deps test -SkipModels   # app, API, tests; no torch
wizards-brush.cmd start                          # background; opens Edge in a contained profile
wizards-brush.cmd stop                           # graceful: the app's shutdown runs
```

`wizards-brush.cmd` also takes `restart`, `status`, `dev` (backend reload plus
Vite), `browser`, `doctor` and `test`. It runs the PowerShell 5.1 scripts in
`scripts\` with the execution policy bypassed for that one process.

- **Tools.** uv and Node come from their official zips, checked against the
  SHA-256 pins in `scripts/tool-versions.env` before they are unpacked.
- **One instance.** `scripts/serve.py` records the running server. A second
  start is refused; a record left by a crash or a reboot is recognised as
  stale and replaced, and queued jobs resume as on Linux.
- **Stopping.** Stop asks the server to shut down through the app, waits, and
  only then ends that one recorded process after checking it is still this
  checkout's interpreter. No process is ever stopped by name. The server runs
  in a kill-on-close job object, so a child it started cannot outlive it.
- **Credentials.** `.env` and `output\runtime_settings.json` get an owner-only
  access list (the Windows form of `chmod 600`); the doctor checks it.
- **Paths.** Spaces and non-ASCII characters in the checkout path are meant to
  work. Model caches nest deeply, so keep the checkout short or have an
  administrator enable long paths; the doctor warns when a deep cache could
  pass 260 characters.

**Verified on real Windows** (Windows 11 build 26200, x64, PowerShell 5.1,
2026-10-24), in a checkout whose path holds a space and an accented letter,
by `scripts\windows-smoke.ps1`: the pinned uv and Node bootstrap, `setup -Deps
test`, the whole backend test suite run natively, start, an API answer, a
refused second start, a graceful stop leaving no process of the checkout
behind, and the doctor (every writable path inside the checkout, `.env`
owner-only). That first run found and fixed four Windows-only bugs: native
command output decoded in the wrong code page, `icacls` output decoded as
UTF-8, Win32 handles passed to ctypes without declared types, and path
redaction that missed `/` after a Windows root and read the redirected
profile instead of the real one. CI runs the same script on `windows-latest`.

**Not verified yet:** `-Deps full` (the CUDA torch stack and optional
processors from Windows wheels), local GPU generation, bitsandbytes and
Nunchaku quantization, matting, face restoration, FFmpeg video and a release
bundle. Until those pass, use WSL2 for local generation.

## Install

```bash
git clone https://github.com/wizards-ecosystem/wizards-brush.git
cd wizards-brush
cp .env.example .env
make install
```

`make install` downloads pinned project-owned versions of Python, uv, and Node;
installs locked dependencies; and builds the frontend. It does not download
model weights. Review `.env`, then install the enabled starter profile:

```bash
make models
make doctor
make start
```

Open <http://127.0.0.1:8000>. The first model load can take several minutes even
after the model is cached. Open **Models and hardware -> Diagnosis** to see the active hardware profile,
model readiness, and any actionable warning.

For a single command after reviewing `.env`, `make setup` performs both
`make install` and `make models`.

## Configuration choices before downloading

The default profile enables one Apache-2.0 local checkpoint,
`Tongyi-MAI/Z-Image-Turbo`. Optional model slots stay empty so a clean install
does not silently fetch an evaluation suite. Add model IDs to `.env` before
`make models` if you want those choices installed eagerly.

`HF_TOKEN` is only required for gated or private Hugging Face repositories. The
starter model is ungated. Read [model licenses](model-licenses.md) before adding
or enabling any checkpoint; model terms are independent from the application's
Apache-2.0 license.

## Local GPU memory and speed, measured 2026-12-12

`LOCAL_OFFLOAD=auto` (the default) keeps a model on the GPU when its weights and
the request's working memory fit, and offloads it to the CPU only when they do
not. Several models can stay loaded at once, and Z-Image-Turbo and FLUX.2 klein
4B share one copy of their Qwen3 text encoder. The first load of a model
quantises it and writes the result to `models/quantized`; later loads read that
copy. `on` offloads every model, which was the old default, and `off` refuses a
model that does not fit instead of offloading it.

Measured on an RTX 4070 Ti SUPER (16 GB) under WSL2 with `LOCAL_QUANT=4bit`,
through `scripts/bench_engine.py`. Z-Image-Turbo images are 1024x1024 at 9 steps;
klein reference edits are 768x768 at 4 steps from one 1024x1024 reference.
"Ready" is the time from the request to the loaded model.

| Z-Image-Turbo | Offload on (old default) | Auto |
|---|---|---|
| Ready, first start (quantising) | 38.9 s | 38.5 s |
| Ready, later start (cached copy) | no cache: quantises every start | 8.3 s |
| Image after the model is loaded | 17.1 s | 9.2 s |
| Peak GPU memory allocated | 3.9 GB | 7.8 GB |
| Peak host memory of the process | 12.4 GB | 1.5 GB (3.8 GB while quantising) |

Images at the same seed were pixel-identical between the two settings.

Switching in one process with `auto`: Z-Image ready in 7.7 s, then a klein
reference edit that loaded and cached klein's transformer in 8.5 s (12.9 s for
the whole edit, reusing the loaded text encoder), then Z-Image again with no
load (9.4 s for the image) and klein again with no load (4.2 s). Peak GPU memory
across the four was 10.0 GB allocated and peak host memory 3.5 GB. The same
sequence with offload on could not be measured: it refused to reload Z-Image
after klein because it wanted 15.1 GB of free host memory and the machine had
about 12 GB.

Deciding whether two repositories' text encoders are the same reads every
weight once, about 8 s per 8 GB copy; the answer is cached by file and costs
nothing afterwards.

## Localhost and LAN access

The safe default is `HOST=127.0.0.1`, so only this machine can reach the app.
For access from a trusted LAN, set both values in `.env`:

```dotenv
HOST=0.0.0.0
API_TOKEN=replace-with-a-long-random-value
```

Restart with `make start`, then open `http://<machine-ip>:8000` from the other
device and enter the same API token in **Settings -> API access**. Startup
refuses this non-loopback listener if the token is empty. You may also need an
operating-system firewall rule. Do not port-forward this service to the public
internet. Follow the [network security guide](network-security.md) for HTTPS,
exact browser origins, and the reversible WSL2 firewall helper.

## Development

```bash
make dev
make browser-dev
```

The backend runs on port 8000 with reload and Vite runs on port 5173. The second
command opens a browser profile contained under `.runtime/`. Run `make check`
before proposing a change.

## Updating

Stop the app and back up `output/` before a significant update. Then:

```bash
git pull --ff-only
make install
make start
```

Database migrations run at startup and create a backup before the first
unapplied migration. Run `make models` only when the model configuration or
download requirements changed.

## Backing up your work

Back up these paths while the app is stopped:

- `output/` - SQLite database, generated media, thumbnails, uploads, and runtime settings.
- `wildcards/` - editable prompt lists.
- `models/loras/` - user-supplied adapters and their sidecars.
- `.env` - local configuration and secrets; store it in a private secret manager or encrypted backup.

The model cache under `models/huggingface/` is large but reproducible and can be
downloaded again.

## Troubleshooting

- **A command is missing:** install the host tools listed above, then rerun the command.
- **`nvidia-smi` fails:** repair the host or WSL NVIDIA driver before debugging the app.
- **A model download is unauthorized:** accept the model's upstream terms when required and set a valid `HF_TOKEN`.
- **A model download is refused for disk:** free space inside the checkout's filesystem; the guard preserves a safety reserve.
- **The page says the frontend is not built:** run `make install` or `make build`.
- **The API port is busy:** stop the other process or change `PORT` in `.env`.
- **A second app instance refuses to start:** one process owns the SQLite queue by design; use `make stop` first.
- **ControlNet refuses to run:** it needs the model on the GPU. Set `LOCAL_OFFLOAD=auto` (or `off`) in `.env`; the unsafe placement combination is blocked deliberately.
- **You want Nunchaku:** it is deliberately not auto-installed. Obtain a wheel
  matching the exact Python/torch/CUDA stack from its official release, verify
  the publisher's digest, then run `make install-nunchaku` with
  `NUNCHAKU_WHEEL_URL` and `NUNCHAKU_WHEEL_SHA256` set.

If the issue remains, follow [SUPPORT.md](../SUPPORT.md) and include the
non-secret Diagnosis report.

## Cleaning and removal

`make clean-build` removes rebuildable frontend output. `make clean-cache`
removes project caches while preserving models and generated work.
`make clean-runtime` removes the local toolchain, environment, Node packages,
and build output; rerun `make install` to recreate them.

To uninstall completely, run `make stop`, preserve any backup you want, and
remove the checkout. No global Python or Node package was installed by the
project setup path.
