# AGENTS.md

## Direction

- The product is an image tool suite for AI agents, used over MCP (`docs/agents.md`).
  The web UI is for viewing results, testing and plain prompt-to-image; it is not
  where new capability goes first.
- Local and single user. No multi-user, accounts, scale or hosted-deployment work,
  and no performance studies at library sizes nobody has.
- Every model and tool runs on this machine, and any of them can be sent to a
  connected remote session. Never add a kind only one side can run.
- Inbound remote access (tunnels, exposing the app to the internet) is personal
  tooling and never ships.
- The quality bar is character consistency: an image of a saved character that keeps
  the face, hair colour and length, and build in a new outfit, setting and pose.
  Reference photos of real people, adapters trained on them and their evaluation
  images never enter this repository. A session without that private material
  cannot judge likeness of a real person and must say so.
  References anchor identity, not the quality ceiling. Review anatomy, texture,
  lighting and prompt adherence separately from likeness; a face score cannot
  qualify the whole image. A redesigned identity needs reviewed face and body
  references before it replaces an existing character or trains an adapter.
- Converge: finish and release what is in flight before starting anything new.
  Open work is the "Not yet qualified" list in the latest release's notes.
- Hardware is shared and at its limit. Run targeted tests locally, let CI be the
  full gate, and do at most one GPU run per branch. Renting hardware or spending
  Colab units needs the maintainer's yes each time.
- Checked work reaches `main` through a squash-merged pull request, and releases
  follow `docs/release-checklist.md`. Never force push, never move a pushed tag, and
  put no AI attribution in commits or pull requests.

## Commands

- `make dev` - backend :8000 (uvicorn --reload) + Vite :5173; `make start` - single-port serve
- `make bootstrap` installs pinned uv + Node under `.runtime/tools`; setup, build,
  test, and runtime targets source `scripts/project-env.sh`, which makes the
  checkout the HOME/cache/temp boundary
- `make doctor` must show every active writable path inside the checkout
- `make test` - backend pytest (`.venv/bin/python -m pytest tests -q`)
- single test: `.venv/bin/python -m pytest tests/test_db.py -k name -q`
- `make lint` - ruff over `backend tests scripts`. The rule set is pinned
  explicitly in `pyproject.toml` (`[tool.ruff.lint] select`) - relying on ruff's defaults
  turned the tree red on a version bump alone. `E402` stays ignored (lazy heavy imports);
  ruff's version comes from `uv.lock`, so CI and local cannot disagree
- `make typecheck` - mypy (pydantic plugin; `generators/pipelines.py` has no runtime
  coverage in CI, so the type checker is what stands between a refactor and a broken
  GPU run)
- frontend: `source scripts/project-env.sh && cd frontend && npm run lint && npm run format:check && npm run test && npm run build`
  (build runs strict `tsc -b`)
- `make remote-gpu-config` / `make remote-gpu-requirements` / `make remote-gpu-image` - the
  session host image: write the **non-secret** model config (`host_config.deploy_env()`,
  as `remote-gpu-config.env`, the image's `.env`), export `uv.lock` with hashes as
  `requirements.txt` (both gitignored), and build `docker/remote-gpu/Dockerfile`, which runs this app with
  `SESSION_HOST=true` and its mutable paths under `/app/data`. An image must be publishable, so secrets
  arrive as deploy-time env instead of being injected into the file. See `docs/runpod.md`.
  Releases publish that image to GHCR tagged by build id (`.github/workflows/worker-image.yml`,
  run after the approved publish; an existing tag is never overwritten), and the Runpod
  provisioner runs `ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu:<local_build_id()>`
  when `RUNPOD_IMAGE` is empty - after checking the tag exists, so an edited backend
  refuses instead of renting a pod that can never pull. The pod mounts its volume at
  `/app/data` and gets `API_TOKEN` from the Remote GPU secret, refusing before renting
  when there is none

## Architecture map

- `backend/app/main.py` - app factory, lifespan (init_db → reconcile_orphans → lanes →
  **resume_queued** → warm/sweep thread). `reconcile_orphans` cancels only *running* jobs  -
  their handler died with the old process. Jobs still **queued** never started, so they
  survive the restart and `resume_queued()` puts them back on their lanes by
  `operations.handler(kind)`; a kind with no executor is canceled with a reason rather
  than left pending forever. Cancelling the whole queue on restart used to throw away work
  the user had deliberately lined up, opt-in API_TOKEN middleware, per-subdir static mounts (never the output root - gen.db/runtime_settings.json must stay unreachable)
- `backend/app/config.py` - pydantic-settings from root `.env`; mutable paths are
  confined to the repo; runtime overrides in `output/runtime_settings.json` beat `.env`
  for the Remote GPU URL/secret
- `backend/app/db.py` - SQLite via SQLModel; schema changes go in `backend/app/migrations/`
  as a new **append-only** module registered in `MIGRATIONS` (SQLModel never ALTERs an
  existing table). Never reorder or edit one that has shipped; an id the build does not
  know is fatal, and a backup is taken before the first unapplied one. Asset, job and
  collection ids are **never reused** (AUTOINCREMENT, `0025`): session state, intents and
  corrections hold them by value. A table whose ids are stored elsewhere and whose rows are
  deleted needs `sqlite_autoincrement`; an existing one gets `ops.make_autoincrement`
- `backend/app/operations.py` - **one executor row per persisted job kind**: `operation`
  (what it does) x `backend` (`local` | `remote`, which is the queue lane), plus its input
  contract, output, category (image / video / tool), sizing profile, handler (a dotted path
  imported on first use) and the flags the rest of the app asks about (`model_keyed`,
  `model_access`, `fans_out`, `gridable`, `composite`, `set_note`). Lanes, model keys,
  `/api/jobs/kinds`, the resolver's `executor_for(operation, backend)`, error hints, IPTC
  labels, grids and Variant Set operations are all queries on it, never their own tables.
  Torch-free. `tests/test_operations.py` holds every surface to it. **Where a job runs is
  `operations.device(kind, params)`**: `params.device` (`local` | `remote`) for any
  kind, else the row's backend, so a job stored without it replays as before.
  `device: "remote"` runs on the session host (a row's `host_refusal` would exclude it;
  none does now); a row's `host_handler` replaces the generic `remote.client.run` for a
  kind whose work is not image or video outputs (`adapter_train`);
  `job_api.with_device` stores it only when it differs from the row's backend
- `backend/app/queue.py` - two lanes, chosen by the job's device (`lane_of(job)`), not its kind: `local` (DB-priority-ordered, serialized) and `remote` (Remote GPU, network-bound; a local kind sent to a session host runs here through `remote.client.run` instead of its handler); `GPU_LOCK` in `generators/base.py` serializes ALL local GPU ops; cooperative cancel + skip via sets checked in `progress_cb`; `progress_cb(frac, msg, preview=...)` takes raw JPEG **bytes** and fans them out as a binary WebSocket frame only (never the DB, never base64 - see `app/wsframe.py`, which must stay in step with `frontend/src/lib/wsframe.ts`)
- `backend/app/generators/registry.py` - **single source of truth for UI controls**; the frontend renders `GET /api/models` dynamically - never hardcode generator controls in React. New generator = registry entry + `JobKind` + an executor row in `operations.py` naming its module-level handler (that's what makes rerun and restart work) + route. Another backend for an existing operation is the same list with the same `operation`; `studio/contracts.Operation` grows only for a new operation. Controls carry `tier`: `"basic"` ones make up the **Simple form** (the default), everything else appears only under "Full controls". Hiding a control never changes the request - its default still ships - so every non-basic control must have a sane `default`, and a test asserts every generator's Simple form at least has a prompt
- `backend/app/generators/variants.py` - **the model catalogue for BOTH lanes**, keyed by
  `lane` ("local" | the legacy internal key `"colab"`): which models each `model_variant` picker offers and each one's
  step tier + CFG. Local = Z-Image Turbo/base, an SDXL slot, Chroma, FLUX.1-dev; Remote GPU =
  a primary model and a second `alt` slot. Slots whose `.env` setting is empty are simply
  not offered, so the shipped defaults stay minimal and each install configures its own.
  **Every lookup is lane-scoped** - the
  lanes deliberately share the name "quality", and an unscoped `get()` would send a job to
  the other device's model. `resolve_model`, the registry's options and guidance `defaults_by`, and
  `_common_params` all read it, so adding a model is one row rather than four edits that
  drift. A variant is offered only when its `.env` setting names a repo. **Variant names are
  persisted in job params and replayed on rerun - they are API, never rename one.**
- `backend/app/engine/` - torch-free model **families** as data (`families.py` `FamilySpec`):
  pipeline classes, the diffusers class per operation (absent = cannot), denoiser, text encoders, quantised components,
  scheduler kind, guidance semantics, adapter key. `identify.for_model()` identifies a model
  by the `_class_name` in its **cached** `model_index.json` and falls back to the repo name
  only when none is readable, reporting which (`Evidence`); it never downloads. Ask it, not
  the repo name, about a model: `modelprobe` matches names only for an adapter's declared
  base-model string. Family ids are the persisted keys (`zimage`, `flux2`, `sdxl`, ...) -
  never rename one. The registry offers a model only for operations its family has, and
  `common_params` / `local_image.generate` refuse the rest by name. A `latent_start`
  family (FLUX.2 klein, which diffusers gives no image-to-image pipeline) runs
  image-to-image as its text-to-image class from the VAE-encoded source noised to the
  first kept sigma (`generators/latent_start.py`), references still conditioning:
  strength keeps the nearest whole number of the model's own steps, never zero, and
  `scripts/check_latent_start.py` holds the schedule to diffusers' scheduler (CPU)
- `backend/app/generators/detailer.py` - the detail pass (`post_detail`, the `detail`
  tool). A face is a square crop 2.6 face sides across, image-to-image at low strength
  with the image's own model, `loras` and identity references, pasted back through a
  feathered mask from its five YuNet landmarks (no hair or shoulders): pixels outside
  it are the source's, bit for bit. `detail_faces: small` skips faces at or above
  `SMALL_FACE_FRACTION` (measured on klein); absent means every face, as stored jobs
  ran. `choose_model` never swaps in another model when the image has adapters or
  identity references: it refuses. klein's detail runs its 4-step schedule, so
  denoise 0.35 is one step from sigma ~0.74
- `backend/app/generators/local_image.py` - model-agnostic local pipeline (task classes from
  the model's family; derived from the class name only for an unknown family). Several
  models stay resident as **components** in one store (`generators/components.py`), keyed
  by what they are (`engine.residency.ComponentKey`: repo, role, snapshot, quantisation);
  equal keys are one loaded module. A family's `shared_encoder` keys its large text encoder
  by encoder model + weight fingerprint instead, so Z-Image and FLUX.2 klein hold one Qwen3
  (bit-exact embeddings for both, measured 2026-12-12). The fingerprint hashes **every byte**
  of every tensor that can reach a hidden state the sharing pipelines read
  (`EncoderModel.layers_read`): the two repos' copies differ in layer 35's MLP, which
  neither reads, so a full-file hash would never share them, while hashing only the layout
  would share a merged-LoRA encoder. It costs ~8 s per 8 GB copy once and is cached in
  `models/quantized/fingerprints.json` by path, size and mtime. A role whose weights are not
  safetensors is refused, never loaded unplaced. The ControlNet is a store component too,
  so plans can evict it. `_get()` asks
  `engine.residency.plan` first: weights to load + `vram.working_bytes` for the request +
  1 GiB must fit the device's free memory after LRU eviction, else the model is **offloaded**
  (and owns the device alone), reported as a stage and a job warning; `LOCAL_OFFLOAD`
  is auto/on/off. Sizes come from safetensors headers, then from what loads measured.
  Quantised components are written once to `models/quantized` (`quantcache.py`) and read
  from there after. LoRA adapters are applied per generation and **always reset first**;
  their bookkeeping lives on the model's assembly, adapters are refused on a shared
  component, and evicting a model evicts the components carrying its adapters
- `backend/app/generators/quant.py` - `LOCAL_QUANT` backends: `nunchaku` (SVDQuant INT4,
  behind a **subprocess preflight** - a kernel mismatch SIGABRTs and cannot be caught
  in-process), `4bit`/`fp8` (bitsandbytes), `none`. **Measured 2026-08-29: the installed
  nunchaku wheel fails its preflight on this diffusers build** (`gemm_w4a4_launch_impl.cuh`
  assertion), so `nunchaku` silently resolves to `4bit`. Keep `LOCAL_QUANT=4bit` until a
  matching wheel lands - setting `nunchaku` buys nothing and costs a preflight per process
- **Adapter identity comes from tensor names, not metadata.** `modelprobe` fingerprints the
  weights first and only falls back to a declared `ss_base_model_version`: trainers stamp
  stale defaults (a real Flux LoRA here declares `sd_1.5`). Fingerprints must cover BOTH
  namings per family - diffusers (`single_transformer_blocks`, `layers.N.attention`) and the
  original BFL/ComfyUI (`double_blocks`, `vector_in`) - because an unrecognised family makes
  `compatible()` answer "no judgement" (True), so every adapter is offered for every model.
- **`tests/conftest.py` redirects `LORA_DIR`** into the session temp root. `test_loras_catalog`
  writes fixtures into `settings.loras_dir` and unlinks them, so without the redirect
  `make test` deletes the developer's real (multi-GB) LoRA library. It did, once.
  It also redirects `MODELS_DIR`, `WEIGHTS_DIR` and every `HF_*` cache there and sets
  `HF_HUB_OFFLINE=1`: a test once loaded real weights onto the GPU and downloaded a
  ControlNet. A test that needs weights builds its own fixture files.
- `backend/app/loras.py` - LoRA catalogue over project-local `models/loras`. `sanitize()` runs at the
  **router**, not the handler: `loras` is user-supplied, persisted into job params and
  replayed verbatim on rerun, so a traversal path accepted once is replayed forever
- `backend/app/outpaint.py` - pure outpaint geometry (plan/build/composite), no torch
- `backend/app/remote/` - **session host**: another install of this app with `SESSION_HOST=true`
  (refuses to start without `API_TOKEN`) runs local kinds sent with `device: "remote"`.
  The one Remote GPU URL is probed at `/api/host/health` (with `X-API-Token`); anything
  else is "not a Brush session host", which is what a 0.3.x worker gets. Health reports
  device, VRAM, host RAM, disk, resident models, features, the variants that merge
  adapters (`lora_variants`) and `build`, and gates remote kinds and controls
  (`registry._device_has`, `backends/remote_gpu`). `files.py` is the one rule for params that carry files (names
  ending `_path`/`_paths`, adapters in `loras` and `src_meta.loras`). `host.py` +
  `routers/host.py` take content-addressed uploads, rewrite exactly those params to host
  copies, refuse any other absolute path, refuse a different resolved model (409), and run
  an ordinary job; `ack` and a 6 h TTL delete its outputs and uploads. `client.py` uploads,
  submits under the job's `remote_client_id` (retried, bounded, with the same id, so a
  lost answer is one job), relays progress, previews and load stages, and saves each
  output through `persist_image` as it lands (`meta.ran_on`). LoRA files are placed by
  temp file + rename under a per-name lock and compared by cached sha. A client that
  stops polling loses its jobs: `host.run_sweeper` cancels them after a 10 min lease, and
  a client whose submit failed cancels its id at once. Host jobs skip enrichment,
  evaluation and prompt history; they belong to the client. Identity checks against a
  reference set run on the client after download. Tests run host and client in one process
  (`tests/test_session_host.py`)
- `backend/app/remote_gpu_client.py` - the connection (URL + secret), the cached host
  health (`remote_gpu_status()`), bounded reads and retry, **secret redaction on every
  surfaced error**. Every request stays short (Cloudflare ~100 s limit), so long work is
  submit + poll. A Colab runtime allows one SSH connection at a time: nothing may assume a
  second channel
- `backend/app/provisioners/` - who makes a session host exist (`REMOTE_GPU_PROVISIONER`):
  `manual` (default, spends nothing), `runpod`, `colab`; routes in `routers/remote_gpu.py`,
  the session record in runtime settings. `colab.py` drives the Colab CLI (`COLAB_CLI`, a
  Windows `colab.exe` under WSL gets paths from `agent.files.windows_path` and its own
  folder as cwd): `colab new`, a tar of the tree's files (git tracked + untracked, never
  `.env`/`output/`, always the `build_id()` inputs, so the host reports this build), `colab
  upload`, then **one** SSH invocation whose stdin carries the setup script and a fresh
  `API_TOKEN` (never argv), then an `ssh -N -L` forward on a loopback port with the app's
  own key under `.runtime/colab`. Start creates synchronously (a refusal is a 400) and
  finishes on a thread whose stages are the session's `detail`; a failed fresh start stops
  the session. Stop runs `colab stop -s` only when the listed id is the recorded one.
  The idle guard stops it after `COLAB_IDLE_STOP_MINUTES` with no remote-lane job.
  Tests drive fake `colab`/`ssh` executables (`tests/test_colab_provisioner.py`)
- `backend/app/generators/pipelines.py` - the large pipelines (Qwen-Image and its edit
  models, HiDream, Wan, LTX) in the app, run by the ordinary handlers under `GPU_LOCK` on
  whichever device the job is on. **One large model resident at a time**; `claim_device`
  in `generators/base.py` frees the component store before one loads and vice versa.
  `plan()` is the fit check: weights from safetensors headers, plus working memory and
  headroom, must fit VRAM (or offload) **and** host RAM (`HOST_SAFETY`), and disk for the
  download; otherwise `DoesNotFit` names repo, need and what the device has (Qwen-Image on
  15 GiB VRAM / 18 GiB RAM is refused, a test). A model counts as cached only when its
  whole pipeline is (`_complete`); otherwise it is sized from Hub file metadata **before
  any download**, and refused in one line when the Hub cannot be reached. Only a cached
  model with unreadable sizes loads unsized, with a warning. `DoesNotFit` is a `refusal`,
  so the job error is its message without a traceback. Qwen edit can fall back to
  NF4 when bf16 does not fit and `LOCAL_QUANT` permits 4-bit loading; exact tensor
  headers size the loading peaks and resident weights, with full download bytes
  retained. NF4 skips Lightning and refuses speed mode before loading. Qwen true
  CFG requires an explicitly supplied negative prompt, including an empty one.
  The shared edit/inpaint encoder fills missing multimodal token types through
  its processor's public helper: diffusers 0.43 drops them, but Transformers 5
  needs them for image positions ([upstream issue](https://github.com/huggingface/diffusers/issues/14194)).
  The scoped hook preserves any IDs already supplied by the pipeline.
  Config comes from `Settings`
- `backend/app/version.py` `build_id()` - hashes `backend/app/**/*.py`, `uv.lock`, the
  image's requirement scripts and the Dockerfile; host health reports it and the client compares it with its own,
  so both must hash the same files the same way
- `backend/app/enrichment.py` - async post-save worker (Florence-2 captions/auto-tags on CPU); never blocks generation
- `backend/app/variant_sets/` - Variant Sets: named axes x one template over shared sources.
  **No new job kind and no new job status**: children are ordinary jobs of existing kinds,
  built by `routers.images.build_params` and created by `routers.common.submit_group` (the
  one fan-out primitive, also behind grids and combinatorial prompts) under the set's
  `vset-<uuid>` `group_id`. Pending/blocked/validation state lives on `variantitem`; a job
  exists only once an item can run. Child request ids are scoped by that random group id,
  never by row ids alone (a deleted set's ids were once recycled and its jobs adopted), and
  the three tables are AUTOINCREMENT. Completion is a compare-and-set on the finishing job;
  `queue.on_job_terminal` is an optimisation and `reconcile_set` (startup + every read) is
  the truth. The recipe snapshot on a set is immutable; retry reuses an item's stored
  effective params. Nothing in the package may know what an axis *means*
- `backend/app/finishing.py` + `backend/app/validators/` - named finishing processors behind
  the `finish_steps` registry control (type `finishing`; `registry()` attaches the processor
  catalogue to it; runs after the unchanged `finish` preset; a failed step keeps the prior
  image and goes to `warnings`, never to `post`), and Pillow-only output checks. A Variant
  Set stage has its own `finishing` list, so `finish_steps` is in `SET_CONTROLLED`. Background removal is BiRefNet-lite ONNX (MIT, pinned + SHA-256, in NOTICE);
  BRIA RMBG weights are non-commercial and must not be used
- `backend/app/evaluations.py` + `backend/app/corrections.py` + `validators/technical.py` -
  one table of evaluation rows (`evaluation`, migration `0022`), appended per check run and
  read as the latest per `measured_by`, so a changed method never mixes with old numbers.
  **There is one check framework**: a check registers with `tier` (`objective` |
  `estimate`), `measures` and a versioned `method`; `default=True` checks (faces,
  sharpness, exposure, near_duplicate, identity) run in the post-save pass on the
  **enrichment worker** (`EVALUATE_OUTPUTS`, CPU, never under `GPU_LOCK`) and in a spec run
  only when the spec names them, so a Variant Set verdict never shifts when one is added.
  Variant Set `_judge` records its results too. Corrections are proposals run on request
  (`FIXES` maps objective findings to an existing tool), at most `MAX_ATTEMPTS` per finding
  counted from the root asset, confirmed by the same check on the output. Hands, anatomy,
  skin texture and text are `NOT_ASSESSED` and say so; never add a learned score as
  pass/fail. `summaries()` is the one per-page summary on asset views (counts, worst, and
  `findings` by check, issue and tier); `has_findings` filters the list by the same latest
  rows. conftest turns the pass off; tests inject `identity.detect`
- `backend/app/spritesheet.py` + `variant_sets/sprites.py` + `backend/app/artifacts.py` -
  grid sheets and shelf-packed atlases from a set's final stage (Pillow only, never under
  `GPU_LOCK`), validated by cutting every frame back out of the **written** PNG, then
  published as an **artifact** (table `artifact`, migration `0018_artifacts`): managed
  storage under `output/artifacts/<token>/`, MIME + SHA-256, a 7-day expiry swept at
  startup, downloaded through authenticated `/api/artifacts/{id}/file`. An artifact is
  not a gallery asset, and a frame never shifts index when an earlier one is missing
- `backend/app/training/` + `routers/training.py` - character adapter (LoRA) training
  (table `trainingrun`, migration `0026_training_runs`; guide `docs/training.md`). One
  `adapter_train` job per run, under `GPU_LOCK` after `free_all` on the device that
  trains. The run row is the state: every phase skips what its row and files say is
  done, so a rerun of the job resumes (optimizer + step in `state.pt`) and never starts
  over. `job.execute` is the phases, with where images and face embeddings come from
  passed in. **`device: "remote"`** (`training/remote.py` here, `training/hosted.py` on
  the host): the run row here stays the run; the host keeps its own run row keyed by
  this run's token (`runs.HOSTED_PREFIX`, never listed), runs `execute` on uploaded
  images with embeddings it makes itself (no vector ever travels; the tests walk every
  payload), and its state is mirrored into the row here on every poll through
  `remote.client.Exchange`. The chosen checkpoint is downloaded, the host run
  released (files, uploads and the plan in its job params deleted; 6 h TTL otherwise),
  and attaching happens here. State never moves between devices: `metrics.state_on`
  names the holder and `job.move_state` clears and records a restart when it changes
  or the host lost it. A new host job for a run takes over one still live
  (`host.live_for`), so a dropped connection loses nothing within the lease.
  `families.py` is the data row per trainable family (base repo pinned by revision, the
  variant the adapter is applied to, measured memory/pace) plus a conditioning module
  (`flux2.py`); trained on `FLUX.2-klein-base-4B`, applied to the distilled klein.
  Checkpoints are chosen by held-out face likeness of probes rendered through
  `local_image.generate`, against a no-adapter baseline, **never by loss**; an adapter
  that does not beat the baseline on fresh confirmation seeds is not attached. Start,
  resume and delete are `service.start/resume/remove`, shared by the routes and the MCP
  `training` tool. Run files live in `TRAINING_DIR`
  and `models/loras/.training/` (hidden from the LoRA picker), the attached adapter in
  `models/loras/trained/`: all personal data, all gitignored (a test checks).
  The intent compiler applies an attached adapter when identity is that character
  (`intents._apply_adapters`, facts from `adapters.attached` and
  `images.local_model_for`): only when the job's model fits it, never by switching
  models, with a `compiled.decisions` line either way; `state.settings.character_adapters:
  false` is the off switch. The adapter lands in `params.loras`, so rerun replays it.
  An applied adapter also turns on small-face detail (`_detail_small_faces`, a
  `face_detail_*` decision); `state.settings.face_detail: false` is its off switch
- `backend/app/canvas.py` + `routers/canvas.py` - canvas projects (migration `0019`):
  a layered document over gallery assets with **append-only revisions** behind a
  `base_revision` compare-and-set. Layers only reference assets - deleting a project
  never deletes one, and a trashed source is a placeholder listed under `missing`.
  `render()` is the one Pillow renderer (transform: scale, then top-left at x/y, then
  rotate clockwise about the box centre, as CSS); flatten writes a new `canvas` asset
  with lineage. Editing a layer goes through the ordinary job API - no canvas job kind
- `backend/app/generators/identity.py` + `backend/app/identity_eval.py` - face identity.
  SFace only means anything on a face warped onto its five-point template and fed
  as 0-255 RGB, so every embedding goes through `FaceRecognizerSF.alignCrop` on
  YuNet landmarks; a face with no landmarks is never scored. `identity_eval` is the
  pure statistics (reference agreement, outliers, near-copies, a threshold only
  from supplied impostors) behind `scripts/identity_report.py`
- `backend/app/sessions.py` + `routers/sessions.py` - sessions (migration `0020`, tables
  `worksession` and `turn`): a conversation as a **tree of turns**; going back is a new
  turn whose parent is an earlier one, and only a turn's `selected_json` changes after its
  jobs are submitted. A turn's jobs are `POST /api/jobs` kind-form bodies judged by
  `job_api.prepare_job`, **all before any is created**, then created by `submit_group`
  under the turn's `turn-<uuid>` group id with request ids scoped by it; `jobs_json`
  keeps the built params so a retried `request_id` completes an interrupted submission
  instead of duplicating it. Jobs and outputs are found through the group id (no columns
  on `job`/`asset`; `prune_job_history` keeps turn jobs). State is carried per role and
  per settings key: absent inherits, a value replaces, `null` clears, and a role in
  `intent.keep` may not also be replaced. A turn sent with `compile: true` has its jobs
  derived by `backend/app/intents.py`: one pure `compile(intent, state, context)` over the
  turn's **resulting** state, with what it asks the app (availability, controls, the
  target's prompt) passed in as `Context` so every rule is testable without a database.
  No language model and no reading of free text; the kind comes from
  `operations.executor_for`, never a hardcoded name per backend. `state.settings.backend`
  is the device: any kind of the operation that can run there is used, its own default
  kind first, with `params.device` and a `device_local`/`device_remote` decision when it
  moves; the fit check on that device refuses what cannot load. A kind whose model takes
  the identity character's attached adapter comes before one that does not
  (`_adapter_kinds`): on a session host both edit kinds run, and without this a remote
  turn chose Qwen edit and dropped the adapter (found on a Colab L4, 2026-12-13). Its account (`jobs`,
  `backend_reason`, `decisions`, `unused`, `reference_plan`) is stored once in
  `turn.compiled_json` (migration `0024`) and never recomputed, so a retried `request_id`
  or a read months later returns the same answer. Anything the chosen kind cannot take is
  listed in `unused`; what cannot be honoured is refused naming the intent or state field.
  Without `compile`, `intent` is recorded and not interpreted
- `backend/app/references.py` kinds + `backend/app/profiles.py` - character profiles are
  reference sets with a `kind` (migration `0021`), never a parallel store. `generic` keeps
  free-form roles and stores and digests exactly what it did before kinds; profile kinds take
  only `references.ROLES`, and a character holds `identity` but never `outfit`.
  `definition.profile` adapters are **resource ids**, never paths, and a missing one is a
  view status, not an error. `profiles` scans faces through `generators.identity`, caches one
  embedding per (asset, `MODEL_ID`) in `faceembedding` (purge deletes rows, trash keeps them)
  and reports statistics from `identity_eval`. **Embeddings never leave the database**: no
  route, export, manifest or image metadata carries one, and tests assert no numeric vector
  appears in identity responses. Routes run it via `asyncio.to_thread`; tests inject
  `profiles._scan`
- `backend/app/edit_references.py` + `backend/app/edit_prompt.py` - references by role for
  the two edit kinds (`image_edit`, `image_edit_local`), from `inputs.references` on the job
  API and the preset resolver alike. `allocate()` is the one rule: the base image takes a
  slot, each role present one, spare slots go to `identity`, and a request that does not
  fit is `400 over_capacity`, never trimmed. Capacity is the family spec's
  `max_reference_images` locally and the executor row remotely. `compose()` is pure data
  per family ("image N" for FLUX.2, "Picture N" for Qwen) plus profile prompts verbatim.
  The job stores `reference_plan`, `model_prompt` and `identity_ref`, and handlers must
  read all three (`_honest_meta` drops unread params) so rerun replays the same plan.
  Every output with an `identity` reference is scored by `profiles.judge` in the queue
  thread after `GPU_LOCK` is released; a failed score is a warning, never an error
- `backend/app/exports.py` - the single ZIP writer for gallery and Variant Set exports; the
  `embed_metadata` privacy setting governs manifests, and server paths never enter one
- `backend/app/routers/job_api.py` - **the one submission path** (guide: `docs/api.md`).
  The UI forms, tools, MCP, recipes and corrections all submit through it;
  a browser upload is imported as a gallery asset first. `POST /api/jobs` takes `{kind, params,
  inputs: {images, mask, last_frame}, request_id}` with gallery asset ids, validates params
  **strictly** via `controls.py` (unknown name or out-of-range value = 400 naming it), refuses
  a value its builder would change (an off-grid Wan frame count, a Custom size the model
  snaps, a batch the card cannot run, a LoRA it would drop) with the runnable value in
  `suggestions`, then builds through `images.build_params` / `videos.build_params` / `TOOLS`
  and the one `submit` path. The builders still clamp, because stored jobs replay through
  them on rerun. `GET /api/jobs/kinds` publishes inputs + a JSON Schema derived from the same
  controls. Its router is included **before** `jobs.router` (`/jobs/kinds` vs
  `/jobs/{job_id}`). Inputs come from the kind's executor row, and every kind must appear
  in `docs/api.md` - a test. `scripts/api_example.py` is run by the
  suite through the real queue, so a breaking API change fails it. The remote device is
  gated on the live host via `remote_gpu_client.remote_gpu_status()` (re-checks its health
  when the answer is older than 15 s): unavailable in `/kinds`, 503 on submit, a preview
  warning and a refused Variant Set create. The suite treats a host as connected
  (conftest `_remote_gpu_answers`); request `remote_gpu_offline` to test the opposite
- `backend/app/discovery.py` - public, **data-free** self-description outside `/api`:
  `/llms.txt` (a guide addressed to the live base URL, then `docs/api.md` with its relative
  links made absolute) and `/openapi.json` (FastAPI's document plus the `X-API-Token`
  `securitySchemes` and a per-request absolute `servers` URL, which OpenAPI-importing tools
  and agents require), with `/docs` and `/redoc` over it. FastAPI's own routes are disabled
  (`openapi_url=None`); the router is included **before** the SPA catch-all. Never serve
  library data or anything from `output/` here - it answers without the token
- `backend/app/agent/` - the agent surface (guide: `docs/agents.md`). `core.py` is the
  one adapter: arguments are checked by the routes' own pydantic models and passed to the
  services the routes call (`sessions`, `reruns`, `gallery`, `evaluations`, `corrections`,
  `recipes`, `variant_sets/requests`, ...), never to router functions - when only a route
  holds the logic, extract a service first. `mcp_server.py` registers **19 tools** and one
  resource (`brush://assets/{id}`); a test holds the `tools/list` payload under a ceiling
  and the `docs/agents.md` table to the registered names, so a new tool is a deliberate
  cost - prefer an `action` on an existing one when the arguments are shared. `_tool(title,
  effect)` sets the MCP annotations from the tool's most consequential action, and
  `tests/test_mcp_studio.py` `_EFFECTS` classifies every action: a new action must be
  classified, and every `read` one is called against the database to prove it writes
  nothing. Every refusal,
  including the SDK's own argument errors, is the API's problem object as structured
  content. No tool rents hardware, changes routing, secrets or exposure, or returns an
  embedding or an absolute path.
- `backend/app/recipes.py` + `routers/recipes.py` - a saved generation recipe
  (table `recipe`, migration `0010_recipes`, `defaulted_json` in `0011`): frozen
  kind settings plus the exposed fields as one JSON Schema. Values left at the
  kind's default are recorded in `defaulted_json` and recomputed when a run
  changes their source
  (`guidance` follows `model_variant`). `POST /api/recipes/{key}/run` checks
  setting values against the live kind — the published schema stays a
  save-time snapshot — and calls `create_job`. Not a Variant Set recipe
  (`variantrecipe`)
- `backend/app/studio/` - revisioned **presets** and the resolver. A preset is a creative
  setup that points at resources: a generator `Operation`, a model by resource id, settings,
  styles and reference roles, resolved per request into a stored execution plan. The
  resolver's `MANAGED` values (prompt, negative prompt, seed, LoRAs, `model_variant`,
  `engine`, `finish_steps`) come from the request and are refused as preset settings.
  **A recipe is a different thing and the two do not merge as they stand**: a recipe
  freezes a whole job of any kind, tools included, with stored input assets, a seed and a
  model named by slot, and runs only the fields it exposed. Folding recipes into presets
  would need tool operations with no model, install-local asset ids and a seed inside a
  hashed preset definition (examined 2026-12-12 and declined)
- `backend/app/controls.py` - registry controls as a validation contract and JSON Schema,
  shared by the job API and Variant Set recipes. A new control `type` must be handled here
  and rendered by `DynamicControls` (`tests/test_registry.py` `VALID_TYPES`)
- `backend/app/routers/tools.py` `TOOLS` - one catalogue of tool forms (title, controls,
  params builder, availability) read by the job API. A new tool = a
  `TOOLS` entry + `JobKind` + an executor row (`category="tool"`, its input asset kind,
  output, backend, handler, `composite` if it keeps source pixels) + frontend
  `LOCAL_TOOL_KINDS` if local.
  `matte` (BiRefNet-lite) writes `matte:cutout` or a `mask` asset
- `backend/app/asset_paging.py` - the gallery sort orders and their keyset cursor.
  Every order ends in `id DESC`; a cursor is the opaque (sort, raw stored sort value,
  id) of the last row, so it survives inserts and trashing where OFFSET repeats or
  skips. The value is compared as SQLite stores it, never re-serialised from Python.
  The page query spells "not trashed" as `+asset.deleted_at IS NULL` so the planner
  walks the sort column's index instead of sorting the library per page.
  `db.page_assets` is the query; `total` is counted only on a first page
- `frontend/src/lib/assetFeed.ts` + `components/AssetBrowser.tsx` - **the one asset
  grid**. `useAssetFeed(query)` pages by cursor, drops responses for a stale query or
  cursor, and on `assetRevision` rereads the head into `pending` (shown at once when
  the reader is at the top, else offered as "Show N new") instead of resetting; loaded
  assets the reread returned are replaced in place (how a tile learns its checks landed).
  `AssetBrowser` windows square tiles (only rows near the viewport are mounted), loads
  the next page near the end, keeps one roving tab stop, and has none/single/multiple
  selection. The Gallery, Trash, Tools and every `GalleryPicker` use it; pickers search
  the whole library server-side (`masks` maps to `generator`/`exclude_generator`).
  The store's 300-newest `assets` snapshot is only for the dashboard, the queue,
  session results and id lookups - never a picker
- `frontend/src/lib/evaluations.ts` + `components/AssetChecks.tsx` + `AssetCorrections.tsx` -
  checks and fixes in the Library. **Every sentence about a check comes from
  `lib/evaluations.ts`**; components never word raw statuses, a pass is never worded as a
  judgement of the image, and Measured, Estimated and Not assessed stay separate groups
  (Not assessed always shown when open). Tiles mark findings only from the list's
  `evaluation.findings` (never a request per tile): nothing when clean, one mark for
  measured findings, a separate one for estimates. `useAssetChecks` rereads on
  `assetRevision` only while a just-saved image waits for its pass. A fix's progress is a
  `useJob` child, so the viewer never re-renders on job progress; estimates never get a
  fix button, and a 409 `correction_limit` is shown verbatim
- `frontend/src/lib/generators.ts` - GEN_TO_SPEC / laneOf / HIDE_KEYS shared maps; `lib/jobEvents.ts` - pure WS reducer (previews kept OUT of the jobs map)
- **The shell.** `components/shell/navigation.ts` `NAVIGATION` is the one list of
  destinations (Create, Library, Characters, Collections, Models and hardware, Settings);
  the desktop rail and the mobile bar both render it, and each section's tabs live beside
  it. URLs are built only through `routes/paths.ts` `paths`. A moved page adds a
  `LEGACY_REDIRECTS` row (query, hash and navigation state ride through; a classic form's
  prefill is state) and `App.test.tsx` lists every old URL by hand. Pages load through
  `routes/lazyPage`
- `frontend/src/pages/Characters.tsx` + `components/characters/` + `lib/characters.ts` -
  characters, outfits, styles and scenes over the reference-set API (profile kinds), with
  detail views in the query (`?id=7&outfit=11`). Saves are the API's compare-and-set on
  `revision`; a 409 never overwrites. Reference health is worded from the identity report
  with numbers behind a disclosure. `lib/characterHandoff.ts` is the one shape passed to
  Create in router state. Generic sets keep the older page at `/characters/sets`
- `frontend/src/pages/Create.tsx` + `components/create/` - the conversation workspace at
  `/` (the Studio moved to `/create/studio`; a Studio hand-over sent to `/` is passed on by
  `App.tsx` `CreateHome`). `lib/intent.ts` `assembleTurn` is **the one place** a turn's
  `{text, intent, state}` is built from composer state and the inherited state: only real
  changes are sent, clears as `null`, a replaced role leaves `keep`, and a variations turn's
  model text is `intent.prompt` (its `text` is never sent to the model). A planner fills the
  same `Composer`. Turns are created with `compile: true`; the dry run is debounced and
  aborted when stale, and `refusalSlot(field)` puts a refusal beside its control. The
  thread mounts the newest `THREAD_PAGE` turns, each reading its whole turn once through
  `useTurnView` (statuses as one string, so progress never re-renders a turn; tiles are
  reserved at the final shape so arrivals do not move the page). URLs: `?session=&turn=`
- **Subscribe narrowly.** A component that draws one job or one preview uses
  `store/selectors.ts` (`useJob`, `usePreview`, `useActiveJobIds`, `useJobsById`), never
  the whole `jobs` or `previews` map: both are replaced on every event and preview frame.
  `store/selectors.test.tsx` counts row renders while another job progresses
- Theme tokens are in `index.css` `@theme`: `fg`/`fg-muted`/`fg-subtle`/`fg-faint`,
  `on-accent`, `text-2xs`/`text-3xs`, `rounded-control`/`panel`/`sheet`, `rail`/`bar`/`tabs`
  spacing. New code uses them instead of arbitrary sizes and `white/NN` colours

## Licence boundary

The project is **Apache-2.0** (`LICENSE`, attribution in `NOTICE`). That makes the
boundary below a rule, not a preference:

| Upstream | Licence | What is allowed |
|---|---|---|
| SwarmUI, techjarves repository 1258932513, open-generative-ai | MIT | Copy with attribution |
| InvokeAI, SD.Next | Apache-2.0 | Copy with attribution - add it to `NOTICE` |
| ComfyUI, krita-ai-diffusion, Fooocus | **GPL-3.0** | **Read and reimplement. Never paste.** |
| stable-diffusion-webui, PurpleDoubleD repository 1191052193 | **AGPL-3.0** | **Read and reimplement. Never paste.** |

Reimplementing an idea, an algorithm or a wire format from a GPL project is fine
and is what the two existing cases did; copying its expression is not, and would
make this repository undistributable under its own licence. Record every reuse in
`NOTICE` at the time you make it - `tests/test_licensing.py` checks the file
exists and names the boundary, but only a human can notice that a new borrowing
went unrecorded.

Temporary upstream checkouts belong only under the gitignored `explorations/`
path and must be deleted when their audit closes. Nothing that ships may depend
on a file inside it. The retained decisions and evidence live in
`docs/exploration-mining-ledger.md`.

## Conventions

- **Lazy heavy imports**: torch/diffusers/transformers/imageio/numpy/cv2/timm only inside functions. The test suite asserts none of them get imported (`tests/conftest.py` `_HEAVY` guard) - this is what lets CI run without the CUDA/imaging stack. mypy's `warn_unused_ignores` is scoped OFF for `generators/*` + `utils/io` only (their ignores target optional deps and can't satisfy both the torch-free and full envs).
- JSON-in-TEXT columns (`params_json`/`meta_json`/`tags_json`) with `@property` accessors; schemaless per-generator params.
- The job API refuses out-of-range input; the builders behind it still sanitize what stored jobs replay (`MAX_PROMPT` in `routers/common.py`, seeds clamped to 2³²−1, batch ≤ 8, dims snapped /16 + capped per device).
- **API views never show where the app is installed.** Job params hold absolute input paths
  and errors hold tracebacks: return jobs through `JobRead` / history through
  `PromptHistoryRead`, or pass params through `redaction.redact`, which shows paths relative
  to the app folder (`~` for the rest of the home). Stored rows keep the real paths.
- Document a route's refusals with `error_responses(...)` from `routers/common.py`; every
  `/api` router already gets 401 from `main.py`.
- Logging via `backend/app/log.py` (`log.get("tag")` - tag becomes the `[name]` prefix); level comes from `Settings.log_level` (env var beats `.env`); no `print` in `backend/`; scripts keep print.
- Asset `generator` strings are persisted identifiers - renaming one needs a back-compat
  entry in `frontend/src/lib/generators.ts` GEN_TO_SPEC. The remote image generator is still
  `colab_a100` for exactly that reason: it names neither Colab nor necessarily an A100
  any more, but it is written into every remote asset ever made here, and a second name
  for one thing is a cost paid forever against a field users do not read. The **labels**
  were fixed instead - the lane is "Remote GPU" everywhere a person can see it, because
  a run on an A40 proved "A100" was a guess.
- **Deletes are soft.** `delete_assets` stamps `deleted_at`; only `purge_deleted` touches
  the filesystem. Every accessor (`get_asset`, `get_assets`, `search_assets`) hides trashed
  rows, so they cannot leak back into search, stats, exports or the remix pickers.
- **Adapters are a property of the selected model, not the app.** The LoRA picker carries
  `show_if` on `model_variant` listing the variants whose resolved backend can merge, because
  `resolve_backend` degrades to bitsandbytes per model - one global answer meant enabling
  nunchaku for Z-Image-Turbo also hid the picker for Chroma, Flux and SDXL. Its
  `equals_by` swaps in the session host's list when `device` is `remote`; `controls.visible`
  and `DynamicControls` read the rule, and the resolver blocks adapters it hides.
- **A model family can override a device's sizing.** `dims_for(..., family=)` prefers a
  `"<device>_<family>"` row over the plain device row. That is how SDXL gets its ~1.05 MP
  bucket on the A100 lane instead of Qwen-Image's 1.60 MP: SDXL is area-bucketed, and past
  its trained area it renders the subject *twice* rather than larger. Its High tier
  deliberately shares Standard's area and buys steps instead.
- Controls can declare `defaults_by` - a map from another field's value to this control's
  default. That is how guidance follows `model_variant` instead of silently running a CFG
  model at Turbo's CFG 1.0.
- Post-processing is asked as one **`finish`** preset (none / faces / upscale / faces +
  upscale / custom). `resolve_finish` in `routers/common.py` expands it into the
  `post_detail`/`post_face`/`post_upscale` flags, which remain the wire format and the
  stored record of what ran. **An absent `finish` key means "custom", not "none"** - jobs
  saved before the control existed carry only the flags, and rerunning them must not
  silently drop the steps they were queued with.

## Gotchas

- `tests/conftest.py` must set its project-local temporary `OUTPUT_DIR` env **before any backend import** (module-level engine binds at import).
- **Every test module's app runs live lanes.** The `client` fixture cancels rows earlier
  modules left `queued` (they stub the queue with `no_queue`) before its lifespan resumes the
  queue, and `JobQueue.start()` replaces a worker whose event loop has closed. A test that
  enqueues without `no_queue`/a patched `enqueue` therefore really executes the handler.
- The job WebSocket's connect-time snapshot events carry `snapshot: true`, and terminal job
  events carry `group_id`; clients must not announce snapshot outcomes, and Variant Set
  children are summarised by their set, not toasted one by one.
- Wan needs 4k+1 frames: the job API refuses another count (`strict_step` on the control, nearest counts in `suggestions`) and `_video_params` still snaps stored ones; the Wan-specific rule is skipped for other engines.
- Local models stay resident while they fit, so switching back is free; a model evicted
  to make room reloads on next use (a few seconds from its pre-quantised artifact, longer
  on its first load). That cost is why the model is an explicit control, not tied to the
  quality tier.
- **`_interrupt` makes a pipeline RETURN, not raise** - so `pipelines.py` checks the cancel
  flag afterwards and raises canceled rather than handing back the partially-denoised image
  as a success. A UI cancel of a remote job also cancels it on the host.
- A host request does **not** free its outputs on read. Reading used to `pop()` on the
  worker, so a dropped tunnel response turned every later poll into a 500. The client acks
  once it has the bytes; a TTL reclaims the rest.
- Never commit `.env`, `docker/remote-gpu/remote-gpu-config.env`, `output/runtime_settings.json`.
- **`mediapipe` is capped `<0.10.30`.** It dropped `mp.solutions` there, which breaks the
  auto-detailer's hands *and* `controlnet_aux` (which imports it at package scope, taking ControlNet
  depth/pose with it). A test guards the cap. Under the protobuf 5 override its **face**
  detector cannot parse its own graph (upb's `str()` leaves `"` unescaped in option bytes),
  so the detailer finds faces with YuNet through `identity.detect`, the identity checks'
  detector. An import proves nothing here: `make optional-check`
  (`scripts/check_optional_processors.py`) builds every optional detector and runs it once
  on a blank image, naming the files a check needs when they are not cached.
- **mediapipe 0.10.14 is the only release that fits, and PyPI's index no longer lists it.**
  Every later release under the cap requires `numpy<2`. `uv sync` still installs it
  because the lock holds the file's URL, but pip cannot find it by name, so
  `scripts/image_requirements.py` writes `OFF_INDEX` packages as their locked wheel URL
  and hash (found 2026-12-13, when the image build failed on it). If that file stops
  downloading, hands in the detailer and `controlnet_aux` need another source.
- **controlnet_aux cannot pin weights.** 0.0.10's `from_pretrained` takes no `revision`
  (passing one made depth and pose a `TypeError` in every release to 0.3.1), so
  `control_pre.annotator_dir` fetches `ANNOTATOR_FILES[mode]` at
  `revision_for("lllyasviel/Annotators")` into the app's Hugging Face cache and the
  detector is built from that folder.
- **Local CPU/GPU tools must not take the whole machine.** `upscale_image` runs Real-ESRGAN
  in 512px tiles: a single pass allocated activations proportional to the *output* area
  (a 1024² input meant 64-channel maps at 4096²), which fought the resident pipeline for
  VRAM and, on the CPU fallback, stalled the desktop for seconds. `_cpu_thread_cap()` caps
  torch's CPU pool for the same reason and restores it afterwards - the pool is global and
  the diffusion pipeline does want every core.
- **ControlNet requires the model on the GPU.** With offload, accelerate's hooks and the
  resident ControlNet disagree about placement and CUDA aborts the *process* - uncatchable, so
  `generate_control` refuses up front under `LOCAL_OFFLOAD=on` and after planning when the
  plan offloaded the model (the real placement, never the setting alone).
- A capability existing in a pipeline signature does not mean the model uses it. Wan 2.2
  TI2V-5B accepts `last_image` and discards it (no `image_encoder`), so FLF2V support is read
  from `model_index.json`, not from `inspect.signature`.
- **Keep session host weights on a persistent local disk.** Network-mounted storage is
  normally far slower than a direct Hub fetch. The image puts every mutable path
  (`MODELS_DIR`, `WEIGHTS_DIR`, `HF_HOME`, `OUTPUT_DIR`, ...) under `/app/data`; **a
  container must mount it**, or every start re-downloads tens of GB into a layer that is
  discarded on stop.
- Remote GPU runtime disk is the hard ceiling on which video models are usable. LTX-2
  checkpoints are 150-200 GB and will not fit alongside Qwen (57.7 GB) and Wan
  (~31 GB); the LTX load refuses rather than starting a download that cannot finish,
  and host health reports free disk so the UI can warn first.
- **SDXL checkpoints on Remote GPU need their scheduler set.** SDXL repos ship
  `EulerDiscreteScheduler`, but the community checkpoints are tuned on DPM++ 2M SDE Karras
  (they are routinely published at 30 steps, CFG 2.5-4.5). `_tune_scheduler` in `generators/pipelines.py`
  swaps it for SDXL only - Qwen/Flux/Wan ship flow-matching schedulers that are part of how
  they were trained, and swapping those breaks them.
- **A device holds one large model at a time.** They are 35-58 GB, so a switch is an evict
  plus a reload (plus a download on each model's first use in a session). `image_colab` jobs
  therefore carry a `model_key` and `_resident_for_lane()` reads the host's resident models
  from its health, so the queue groups by model instead of alternating. The picker is gated on the
  `image_alt` feature flag, not on local `.env`.
- **A batch is one job.** Assets must be announced as they are persisted
  (`_announce_asset` → a non-droppable `{"type": "asset"}` frame), or a client that refreshes
  only on the job's terminal event shows nothing until the last image of eight is done.
- Changing anything in `backend/app/` changes `build_id()`, so a session host needs
  `make remote-gpu-image`, a push, and a **new pod**: hosts cache images per machine, so a
  reused tag serves stale code. Never tag the image `latest`. Host health reports `build`
  so the app can tell when a host is behind.
- **Measured on an A100, 2026-09-20** (numbers in `docs/runpod.md`): Qwen-Image-2512 at
  1024² takes ~20 s warm end-to-end; a cold pod is ~15 min, two-thirds of it re-downloading
  weights. `quality` sets the step count **and** the resolution and overrides an explicit
  `steps`, so a sweep over `steps` alone returns byte-identical images.
- **Measured again 2026-09-26 on the published image:** Start → worker answering in 2 min 9 s
  (the 11.9 GB pull), so the ~58 GB Qwen download is now most of a cold start. The same run
  found **HiDream-O1 needs torch >= 2.10** while the image then shipped 2.8.0: a device
  advertises `image_hidream` only through `pipelines.hidream_supported()`, never on config
  alone. The image ships torch 2.11 (cu128) since 2026-10-11 - and that run found the
  runner's **other** edge: on transformers 5 its pinned `qwen3_vl_transformers.py` dies
  with `KeyError: 'default'` (`ROPE_INIT_FUNCTIONS`). `hidream_stack_ok()` is a window,
  torch >= 2.10 and transformers < 5, so the published image does not offer the slot.
  Moving the runner forward means re-pinning `HIDREAM_CODE_REV` and testing on a pod.
- **Never `from_pipe` a resident pipeline.** Measured on an A100, 2026-10-11, with
  `vram after <stage>` log lines: evict 0.0 GiB → edit model on device 53.7 →
  Lightning LoRA 54.5 → *inpaint pipeline 78.7 GiB and OOM*. `DiffusionPipeline.from_pipe`
  resolves `dtype` to float32 when none is passed and ends with `new_pipeline.to(dtype=…)`,
  which casts the **shared** bf16 modules in place. The inpaint pipeline that was meant to
  reuse the 2511 weights was converting them to 108 GiB instead, and every remote edit from
  2026-09-19 to 2026-10-11 died of it in the text encoder with nothing naming the cause.
  `_ensure_edit_inpaint` now builds `cls(**components)` from the Plus pipeline's own objects,
  lazily, and a test forbids `from_pipe(` in `generators/pipelines.py`.
- **The image installs `uv.lock` itself.** `scripts/image_requirements.py` exports it
  with hashes (extras as `setup.sh`), leaving out only torch's CUDA build (`torch`,
  `torchvision`, `triton`, `nvidia-*`, `cuda-*`): the Dockerfile installs the locked torch
  version from the **cu128** index, because the desktop's cu130 build needs driver >= 580
  and cu128 runs on >= 570. A separate worker lock once sat on diffusers 0.36 for a month
  while the app ran 0.40, which does not know Qwen-Image-Edit-2511's `zero_cond_t`.
  The build check is `scripts/check_dependencies.py`, not `pip check`: the lock's own
  overrides (setuptools 84.2.1 over torch's `<82`, protobuf 5 over mediapipe's `<5`) fail
  plain `pip check` by design
- **diffusers has a security floor of 0.42.1** (GHSA-4prv-5hj7-c2xr). Below it, the library
  named for a component in a repository's `model_index.json` is imported, so a model could run
  any module on `sys.path`, the checkout included. A test in `tests/test_engine_families.py`
  loads a planted `model_index.json` through `resolve_classes` and fails if the module runs.
- **`build_id()` hashes the sources, `uv.lock`, the two scripts that turn it into the
  image's install, and the Dockerfile** (`version.BUILD_FILES`). The Dockerfile copies
  each to the same path in `/app` so an image fingerprints itself from the same bytes as
  the checkout. Hashing the sources alone let a lock-only change keep its tag, which
  `worker-image.yml` then declined to rebuild as "already published".
- **A pod started from the app runs this install's model slots.** The published image bakes
  the shipped defaults; `RunpodProvisioner.start()` adds `host_config.deploy_env()` - the
  same payload `make remote-gpu-config` bakes - to the pod's environment, which `Settings`
  reads before the baked `.env`. Before this, `A100_IMAGE_MODEL_ALT` in a
  `.env` configured nothing a pod ever saw, and the model picker it gates never appeared.
  Revision pins exist only for the shipped defaults; a custom slot follows its repo's HEAD.
