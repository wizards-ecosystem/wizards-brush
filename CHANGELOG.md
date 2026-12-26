# Changelog

All notable changes to The Wizard's Brush are recorded here. The project follows
[Semantic Versioning](https://semver.org/) and keeps an Unreleased section so
contributors know which user-facing changes need release notes.

## Unreleased

## [0.6.0] - 2026-12-27

### Changed

- Studio uses one composer for one image or short clip, with a format picker,
  model-aware controls, optional reference or first frame, and saved playback.
- Saved presets keep exact-revision execution and draft export. Prior workspaces
  remain separate from the default Studio.

### Removed

- New Variant Sets, recipe authoring, X/Y sweeps and batch retries/reruns.
  Existing batches can finish or be canceled. Historical recipes, drafts,
  grids, assets and exports remain available.
- New character adapter training and resumption. Saved adapters still apply;
  archived runs and their files are preserved without automatic restart.
- Built-in RunPod and Colab rental management. Manually configured session
  hosts still work.

### Added

- Compiled HTTP and MCP turns can require their reviewed execution plan. If
  the model, prompt, references or other prepared settings change before
  queuing, Brush refuses the submit and returns the updated plan for review.
  Create uses this check when it has a current preview.

### Fixed

- Replacing a saved reference in Create preserves changes to its revision
  and selected image order. Reselecting the set resets inherited subsets to
  the selected revision's default views.
- A canvas save that fails is shown as failed, can be retried and blocks
  Flatten. It was reported as saved, and Flatten then used the older revision.
- Leaving a canvas right after an edit saves that edit, and reopening the canvas
  waits for it. Closing the tab with an unsaved edit asks first, and an edit
  another save overtook is reported even after you leave.
- Repeating a canvas save whose reply was lost returns the revision it wrote
  instead of a conflict.
- Canvas masks honor their own transparency when imported and when flattened. An
  unavailable mask no longer reveals the image it hides.
- Multiply and Screen layers over a transparent canvas preview the colors that
  Flatten writes. They were blended with the checkerboard.
- 16-bit grayscale imports keep their tones and transparent key.
- Gallery and Variant Set exports never overwrite a file, a sidecar or the
  manifest when names collide, and an interrupted download leaves no temporary
  archive behind.
- Retrying a preset job with its request id returns the original job even when
  the seed was random or a source has since been trashed.
- Queue estimates count every active job of a kind with usable history, not only
  the most recent ones, and are right in every timezone.
- A cached model counts as ready only when one snapshot, the one that will be
  loaded, holds its config and weights.
- A reopened session lists missing references picked from a reference set.
- A machine without a supported GPU says so instead of reporting a lost remote
  session.

### Security

- transformers moves to 5.25.1, which fixes GHSA-p9cj-vqc4-6qf6, with
  huggingface_hub 2.8.0 and peft 0.22.0, which it requires. Optional compiled
  kernels that this transformers release downloads by default stay off, and
  signed download addresses stay out of the logs.

## [0.5.0] - 2026-12-15

### Added

- Create can preview the resolved model, composed prompt and ordered references
  before submitting an existing conversation turn.
- MCP `run` and `turn` and their HTTP routes accept optional ordered
  `asset_ids` on a reference set binding. Choose views for generation while
  keeping the character's profile, adapter lookup and identity scoring.
- Qwen standard edits support an explicit output aspect or custom dimensions.
  MCP previews report the native output size when no dimensions are requested.
- `COLAB_QUANT=none` enables bf16 on a Colab host independently of desktop
  precision. The default remains `4bit`.

### Fixed

- The generator form sends the displayed Match input aspect for Qwen
  high-fidelity edits and remembers the last Standard aspect.
- Local image kinds sent to a session host use the host's sizing and batch
  limits. A smaller desktop can now request a larger host render. Devices
  reporting 22 GiB of usable VRAM qualify for the 24 GB profile.
- A remote character turn requesting `model_variant: "klein"` now uses klein
  when the host offers it, even without a character adapter.
- New klein edits with a base image use the same dimensions in the MCP
  preview, on the rendering device and in the saved metadata. Compiled
  turns report size settings left unused to preserve the target's framing.
  Direct jobs reject conflicting custom dimensions.
- Local GPU loads check host RAM against the cached quantized shards. A
  missing or unreadable cache triggers a fresh check for the larger source.
- Qwen edit memory checks account for resized reference images and larger
  requests on a warm pipeline. NF4 keeps the input and output projections
  and the first block's image modulation and timestep conditioning in bf16.
- Qwen edit and inpaint preserve multimodal positional information with
  Transformers 5, including when the installed pipeline omits token type IDs.
- Qwen's requested guidance stays active with an empty negative prompt. Cached
  Qwen edit checkpoints retain their family-specific reference labels.
- Colab connection setup retries a stale SSH slot after a forced reconnect is
  temporarily refused, with bounded, cancellable backoff.
- Face detection retries tilted views when the ordinary full-resolution and
  reduced-resolution passes find no face. Face detail and identity checks
  can now use those detections, with boxes and landmarks mapped back to the
  original image. Cached face scans and affected checks use new method
  versions; identity reports record the detector method.

### Changed

- Qwen editing can fall back to NF4 when bf16 does not fit and `LOCAL_QUANT`
  permits it. Tensor headers size loading and generation memory before downloading;
  job warnings report precision and placement. This fallback skips Lightning and
  refuses speed mode rather than loading unbudgeted adapter weights.
- Compiled turns expose the prepared execution plan, including the resolved
  model, dimensions, sampling and finishing settings. MCP dry-run estimates
  use every expanded job's prepared settings; stored plans remain unchanged
  when a turn is read or retried.
- The agent guide separates character consistency from overall image
  quality and describes reviewing a new character foundation before training.
  MCP instructions ask agents to inspect both before exporting a result.

## [0.4.1] - 2026-12-13

### Fixed

- A session host started from the container image reported its version as
  `0.0.0+unknown`, which was also written into `ran_on.host_version` of every
  image it made. The image now holds `pyproject.toml`. Its build id, which is
  what a client compares, was right.

### Changed

- `docs/runpod.md` records a run of the 0.4.0 image on a rented A100: 2 min
  29 s from Start to connected, Qwen-Image-2512 and Qwen-Image-Edit-2511 end
  to end, and a job sent from a local kind.

## [0.4.0] - 2026-12-13

Any model or tool now runs on this machine or on a connected remote session,
chosen per job.

### Added

- Every job kind takes `params.device` (`local` or `remote`). A kind's
  backend is only its default: Qwen-Image, its edit models and the video
  models can run here, and the local models and tools can run remotely.
  Variant Set stages, grids and compiled turns carry the device too: a turn
  that asks for a device uses any kind that can run there.
- A remote session is a session host: another install of this app started
  with `SESSION_HOST=true`. Its `/api/host/health` reports the device, VRAM,
  host RAM, disk, resident models and build.
- Before a large pipeline loads, it is checked against the device's VRAM,
  host RAM and disk, and refused with the numbers when it cannot fit. Qwen-Image
  on a 16 GB card with 20 GB of RAM is refused rather than run out of memory.
  A model that is not cached is sized from the Hub before anything downloads,
  and refused in one line when the Hub cannot be reached.
- A remote job shows its model's load stages.
- A Colab provisioner (`REMOTE_GPU_PROVISIONER=colab`) starts a session host
  on your own Google Colab account through the Colab CLI: it creates the
  session, uploads this install, starts it, connects over an SSH forward and
  stops it. The session control shows the rate and balance in compute units,
  reconnects a closed forward, and stops a session left idle
  (`COLAB_IDLE_STOP_MINUTES`). See `docs/colab.md`.
- FLUX.2 klein runs image-to-image: the source is encoded and noised to the
  strength's point on klein's own 4-step schedule, so strength runs whole
  steps (0.35 runs one, 0.5 two), and identity references still condition it.
- Face detail keeps the character. Each face is re-rendered from a crop around
  it by image-to-image with the image's own model, LoRAs and, on klein, its
  identity references, so pose and lighting stay, and is blended back through
  a mask from its landmarks that leaves hair, shoulders and everything else
  bit-identical. `detail_faces` (`small` or `all`) chooses which faces;
  generations default to small faces only, the `detail` tool to all. The
  output records regions refined and skipped, strength, mask, model, adapters
  and references.
- A compiled turn whose character adapter applies details small faces by
  itself; `state.settings.face_detail: false` turns it off.
- Character adapter training runs on a connected session host too
  (`device: "remote"` on the training routes and the MCP `training` tool).
  The run here mirrors the host's phase, checkpoints and evaluation, the
  chosen adapter is downloaded and attached here, and the host deletes the
  run's images and files once this install has the adapter, after 6 hours
  otherwise. No face embedding is sent; the host makes its own from the
  images.

### Changed

- The detail pass no longer re-renders a character's face with a different
  model: when the image's model does not run here and the image has an
  adapter or identity reference, it is refused instead.
- FLUX.2 klein's detail pass runs its 4-step schedule instead of 8 steps.
- Face restore (GFPGAN) in a finish preset is left out, with a warning, when
  the image's faces follow identity references or were rendered by the detail
  pass with the job's adapters: it lowered a character's likeness below where
  it started. The `face_restore` tool is unchanged.
- A turn sent to a session host uses the kind whose model takes the
  character's adapter, when the identity reference is a character with one.
- The large pipelines run in the app (`generators/pipelines.py`), under the
  GPU lock, on either device. The guarantees they had on the worker hold:
  one large model resident at a time, a cancel reports canceled, the SDXL-only
  scheduler swap, the HiDream torch and transformers window, and the LTX disk
  refusal.
- Adapters are refused only for a model whose pipeline does not take them
  (`adapters_unsupported_for_model`), on either device; a local model's LoRAs
  run on a session host too.
- The container image (`docker/remote-gpu/Dockerfile`) runs the app as a
  session host. It installs `uv.lock` itself, exported with hashes before each
  build, with torch's cu128 build (NVIDIA driver 570 or newer). Weights live under `/app/data`, which a Runpod pod mounts as
  its volume, and `API_TOKEN` comes from the environment.
- A submit to the session host is retried with the same request id, LoRA
  files are placed atomically, and a host cancels a client's jobs once the
  client stops polling them.
- The Linux bundle carries the files its build id is hashed from (the image's
  requirement scripts and Dockerfile), so an install from the bundle names the
  published session host image and can tell when a host runs another build.

### Fixed

- The auto-detailer found no faces on any install: mediapipe's face detector
  cannot parse its own graph under the protobuf 5 security override. Faces are
  now found by YuNet, the detector the identity checks already use, and
  `make optional-check` runs every optional detector on a blank image instead
  of only importing it.
- ControlNet depth and pose preprocessing never worked in any release: every
  attempt failed with a TypeError because controlnet_aux cannot take a pinned
  revision. The app now fetches the reviewed `lllyasviel/Annotators` files
  itself and builds the detectors from them; offline with nothing cached, it
  refuses naming the files it needs.

### Removed

- The Remote GPU worker (`worker/`), its protocol, and preparing resources
  on it (`/api/resources/{id}/prepare`).
- The image's separate dependency lock (`scripts/remote-gpu-requirements.*`)
  and `make remote-gpu-lock`.

### Upgrading

- A 0.3.x Remote GPU worker is not a session host. The app reports its URL as
  "not a Brush session host"; start a new session from this version.
- The image config is now `docker/remote-gpu/remote-gpu-config.env`
  (`make remote-gpu-config`), and `REMOTE_GPU_ROOT` is gone: set `MODELS_DIR`
  and `WEIGHTS_DIR` instead.

## [0.3.1] - 2026-12-13

0.3.0 was tagged but never published: its release build stopped at the
bundle's self-test. 0.3.1 is the first published release with everything
listed under 0.3.0.

### Fixed

- The release build's self-test ran the extracted bundle with the build
  checkout's `TRAINING_DIR`, which the bundle refuses as outside itself. The
  test now points every storage setting into the bundle, and a test holds it
  to the app's list of storage settings.

## [0.3.0] - 2026-12-13

Brush is now built to be driven by an AI agent over MCP, with the web UI as
a second way in. This release removes routes and renames MCP tools; see
**Upgrading** below.

### Security

- diffusers 0.43.0, with the floor raised to 0.42.1 (GHSA-4prv-5hj7-c2xr,
  high). Earlier releases imported whatever module a model repository's
  `model_index.json` named as a component's library, even with
  `trust_remote_code=False`, so loading a model could run any module
  importable from the app's `sys.path`, which includes the checkout and its
  `models/` folder. Loading now refuses a component library that diffusers
  does not load from and the process has not already imported, and a test
  checks that through the app's own class resolution. huggingface_hub moves to 1.33.0, which diffusers 0.42 requires.
  The Remote GPU worker's lock moves with the app, so its build id changes and
  a new worker image is needed.
- React Router 7.18.7 closes two high advisories (GHSA-2rq8-3rm6-2w8f,
  GHSA-qhgm-jj2j-75wj). React Router ships in the app bundle.
- filelock 4.5.3 closes its open advisories (low and medium), and
  opentelemetry-api 1.46.1 closes GHSA-mf5v-w3w3-f6cg (medium). Both are in
  the Remote GPU worker's lock, so its build id changes and a new worker image
  is needed.
- Development-only: cross-spawn 7.1.2 (GHSA-ghv9-86vm-4v8m, critical, and
  GHSA-w3gc-668g-rf8f and GHSA-m6qr-m48x-3xhh, high; all Windows only) and
  minimatch 11.0.13 (GHSA-c859-jr93-m5j4, GHSA-g3hv-75wg-m249) in the
  frontend toolchain, with eslint 10.17.0 and typescript-eslint 8.75.0.
  Neither ships in the app bundle.

### Added

- Sessions. A conversation is a tree of turns: going back is a new turn under
  an earlier one, and references by role and settings carry from turn to turn
  (absent inherits, a value replaces, `null` clears). A turn's jobs are checked
  together before any is created.
- Compiled turns. A turn sent with `compile: true` has its jobs derived from a
  structured intent and the turn's state by one pure function, with no
  language model and no reading of free text. Its account (jobs, backend and
  why, decisions, unused fields, the reference plan) is stored with the turn.
  `dry_run` previews it. "Six more, same character and outfit" is a variations
  intent with `count: 6` and `keep: [identity, outfit]`.
- Create is a conversation workspace at `/`: sessions, the thread of turns
  with their results, and a composer that shows the compiler's account before
  sending. The classic forms are at `/create/studio`.
- A Characters page for characters, outfits, styles and scenes, with a
  reference health report in words and a check of any library image against a
  character.
- Checks and fixes in the Library: tiles mark measured findings and estimates
  separately, the viewer groups Measured, Estimated and Not assessed, and a
  "Has findings" filter pages by the same results.
- MCP tools for working with files on the same machine. `import_asset` takes
  `paths` (several files per call; Windows paths are translated under WSL),
  `export` with `action: "files"` writes images into a folder, `view_assets`
  returns one downsized image or a labelled contact sheet, and
  `transform_asset` crops, resizes, rotates and flips without a model.
- A mask can be a shape. `intent.mask` and `run`'s `inputs.mask` take
  `{box | ellipse | polygon, feather, invert}` in fractions of the target; the
  server draws it and stores it as an ordinary mask asset.
- MCP tool annotations (read-only, additive or destructive, from each tool's
  most consequential action), `{limit, offset}` paging on every list, and time
  estimates on dry runs and unsettled jobs when history allows.
- `benchmarks/mcp` and `scripts/bench_mcp_score.py`: ten tasks that score
  whether an agent can get image work done through the tools alone, with
  `scripts/dev_scratch_app.py`, `scripts/dev_fake_worker.py` and
  `scripts/mcp_cli.py` for trying the surface without a GPU.
- Model families as data. A local model is identified by the pipeline class
  its repository declares, and offered only for the operations its family has.
  FLUX.2 klein 4B is on by default for local reference editing (Apache-2.0,
  downloaded on first use).

- Character adapter training on this machine (FLUX.2 klein 4B). A dry-run plan
  reports which references train, are held out or are rejected and why, the
  expected minutes and VRAM, and every reason it cannot run. A run trains on
  the base model, renders fixed probes through the ordinary local path,
  chooses a checkpoint by held-out face likeness (an automated estimate,
  never loss), confirms it on fresh seeds against the model without an
  adapter, and only then attaches it to the character. Runs cancel, resume
  from their last checkpoint and delete with their files. Over HTTP
  (`/api/reference-sets/{id}/training`, `/api/training-runs`) and the MCP
  `training` tool; see `docs/training.md`.
- Evaluations. Every new generated image is measured on the CPU after it is
  saved: faces (count, size, cropped heads), sharpness (Laplacian variance over
  the image and each face), clipped exposure, and near duplicates among the
  outputs of the same job or group. With an `identity_ref` in the job's params,
  face identity is scored as an estimate. Results are stored per check and
  method, read with `GET /api/assets/{id}/evaluations`, run again with `POST`,
  and summarised on every gallery asset. Hands, anatomy, skin texture and text
  legibility are not assessed, and every response says so. Variant Set
  validation results are recorded there too. `EVALUATE_OUTPUTS=false` turns
  the pass off.
- Bounded corrections. `GET /api/assets/{id}/corrections` proposes a fix only
  for an objective finding an existing tool addresses (a soft face, with the
  detail tool); `POST` runs it as an ordinary job, and the same check confirms
  or does not confirm the result on the new asset. At most two attempts run
  per finding per source asset.
- `scripts/identity_report.py` and `backend/app/identity_eval.py`: face
  detection results, a reference set's internal agreement and outliers, each
  candidate's similarity to the set and to its nearest reference (to tell a
  near-copy from identity agreement), and a decision threshold only when faces
  of other people are supplied to calibrate it.
- Character profiles. A reference set now has a kind (`generic`, the default
  and every existing set, or `character`, `outfit`, `style`, `scene`). Profile
  kinds use fixed roles (`identity`, `outfit`, `pose`, `scene`, `style`) and
  may carry a `profile`: a plain description, trained adapters by resource id,
  a character's own similarity bound, and the character an outfit belongs to.
  `GET /api/reference-sets/{id}/identity` reports whether a character's
  reference faces agree, and `POST /api/reference-sets/{id}/identity/score`
  scores other assets against them. Face embeddings are cached per asset in
  the local database only, and are never returned, exported or embedded.
  Validation can name a character with `face_identity_character`.
- Editing with references by role. `image_edit_local` edits on a local model
  that can take reference images (FLUX.2 klein, `LOCAL_IMAGE_MODEL_KLEIN`).
  Both edit kinds take `inputs.references`: asset ids or a reference set per
  role (`identity`, `outfit`, `pose`, `scene`, `style`), with or without an
  image to edit. The images are allocated to the model's slots by one rule and
  a request that does not fit is refused rather than trimmed. The prompt the
  model receives names each image by number and adds each set's profile
  description; the job keeps both the typed `prompt` and the `model_prompt`.
  Outputs that used an identity reference carry an `identity` score in their
  metadata, and a low score is a warning. Preset requests take references only
  for the `edit` operation.

### Fixed

- The stdio MCP bridge could not connect for clients on the current protocol:
  a session id from a refused first request was reused. `initialize` now
  starts a clean session.
- Local jobs that ran differently from the request now say so or run as
  asked: a failed finishing step is a warning; the detail pass uses the
  image's own seed, adapters and model; a negative prompt that cannot act is
  reported; prompt truncation is measured against the limit the pipeline
  uses; inpaint and outpaint results line up with the source; and `steps` or
  `width`/`height` sent without their selector are honoured as Custom.
- The host-memory guard refused Z-Image-Turbo whenever less than about 15 GB
  of memory was free, even when the model would fit. It now measures what the
  load needs.
- Asset, job and collection ids are never reused (migration `0025`), so a
  session or correction can no longer point at an unrelated image after a
  purge.
- Job status moves only through a compare-and-set, closing a cancel race on
  remote jobs.
- A `model_index.json` component whose library is not diffusers or
  transformers is refused by name before anything is imported.

- Face identity scores meant nothing: SFace was fed an unaligned box crop
  scaled to [-1, 1] instead of OpenCV's landmark-aligned crop in 0-255, so
  every face, and a plain grey square, scored around 0.9 against every other
  and the identity lock effectively could not fail. Faces are now aligned on
  YuNet's five landmarks and embedded through `FaceRecognizerSF`, close
  portraits YuNet missed at full resolution are found on a reduced copy, and
  the default `face_identity_min` is OpenCV's published SFace bound, 0.363
  (was 0.32). Identity now needs OpenCV; without it the check reports that it
  could not run. Scores recorded before this change are on the old scale.

### Changed

- The gallery scrolls through the whole library instead of loading 60 at a
  time behind a button, keeps its place when new work arrives (offering
  "Show N new" if you have scrolled away), and stays fast at tens of
  thousands of assets. Every image picker, the Trash and Tools use the same
  grid, so any image in the library can be searched for and chosen as a
  reference, not only the 300 newest.
- `GET /api/assets` and `GET /api/assets/trash` return `next_cursor`; send it
  back as `cursor` for the next page. `offset` still works. `total` is counted
  only on a page requested without a cursor.
- FastAPI 0.159.1 and setuptools 84.2.1 (the torch override is smoke-tested
  again). The Remote GPU worker's lock follows the app's.
- zustand 5.1.0, Vite 8.4.2, Vitest 5.1.2, jsdom 31, jest-dom 8 and the rest
  of the frontend tooling group; upload-artifact 7.0.2, download-artifact
  8.0.2 and CodeQL 4.39.5 in the workflows.
- The MCP server has 19 tools instead of 53, and its `tools/list` answer is
  under a third of the size (14.6k characters instead of 47k). `capabilities`
  is the one discovery call, `turn` sends a session turn compiled from an intent
  (a saved character and outfit, then "six more, same character and outfit",
  is two calls), and `run` and `job` cover direct jobs. New tools cover what MCP
  could not do before: `annotate_assets` (rating, tags, collections, trash),
  `evaluate` (evaluations and corrections), `references` `identity` and `score`,
  `session`, `training`, `view_assets` and `transform_asset`. `references
  save` accepts `{name, kind, description, images}`, a turn finds its session
  from `parent_id`, and refusals suggest calls an MCP client can make. Results are compact unless `full: true`, and every refusal,
  including an argument of the wrong type, is a problem object in the
  structured content. Old names were removed without aliases:

  | Old tool | Use instead |
  | --- | --- |
  | `list_kinds`, `describe_kind`, `list_targets`, `list_processors` | `capabilities` |
  | `generate`, `edit` | `turn`, or `run` |
  | `get_job`, `wait_job`, `cancel_job`, `replay_job`, `get_plan` | `job` |
  | `search_library` | `search_assets` |
  | `import_mask` | `import_asset` with `role: "mask"` |
  | `list_recipes`, `get_recipe`, `save_recipe` | `recipes` |
  | `run_recipe`, `resolve_preset`, `run_preset` | `run` |
  | `list_presets`, `get_preset`, `preset_revisions`, `save_preset`, `update_preset`, `clone_preset`, `archive_preset` | `presets` |
  | `list_reference_sets`, `get_reference_set`, `save_reference_set`, `update_reference_set`, `archive_reference_set` | `references` |
  | `preview_variant_set`, `create_variant_set`, `wait_variant_set`, `cancel_variant_set`, `retry_variant_set`, `rerun_variant_item` | `variant_set` |
  | `preview_sprite_export`, `create_sprite_export`, `get_artifact`, `fetch_artifact` | `export` |
  | `list_canvases`, `get_canvas`, `create_canvas`, `save_canvas`, `flatten_canvas`, `add_canvas_layer` | `canvas` |
  | `list_resources`, `get_resource`, `rescan_resources`, `prepare_resource_on_remote`, `resource_preparation_status` | HTTP only (`/api/resources`) |

  The resources `brush://kinds[/{kind}]`, `brush://jobs/{id}` and
  `brush://recipes[/{key}]` are gone; `brush://assets/{id}` stays. See
  [the agents guide](docs/agents.md).
- The generator forms and tools in the UI submit through `POST /api/jobs`. A
  file uploaded to a form is imported into the library first (a mask as a
  `mask` asset), so uploads now appear in the library, keep their transparency,
  and are imported once however often they are reused. A mask must match its
  image's size and must not be empty. A refused setting is shown beside its
  control.
- `POST /api/jobs` refuses a value the model would run differently instead of
  changing it: a Wan frame count that is not 4k+1, a Custom size the model
  would snap or cap, a batch above the card's limit, and a LoRA that would be
  dropped. The refusal names the field and suggests the value that would run.
  Seeds are checked against 0..2^32-1, with -1 meaning random. Speed mode
  still sets its steps, guidance and quality, and the stored params record them.
- Corrections run their tool through `POST /api/jobs`, so a proposal is
  validated like any other request.
- Local models load into a shared component store and stay on the GPU when
  they fit. `LOCAL_OFFLOAD` is now `auto` (the default), `on` or `off`; `auto`
  offloads a model to the CPU only when it cannot fit, and says why in the job.
  Several models can stay loaded at once, and Z-Image and FLUX.2 klein share one
  text encoder. Quantised weights are cached under `models/quantized` after the
  first load. Measured on an RTX 4070 Ti SUPER (16 GB), Z-Image-Turbo at
  1024x1024, 9 steps: a warm image took 9.2 s instead of 17.1 s, a second start
  was ready in 8.3 s instead of 38.9 s, and the process peaked at 1.5 GB of host
  memory instead of 12.4 GB. Images are pixel-identical to before.
- An existing `.env` that still says `LOCAL_OFFLOAD=true` (the old shipped
  default) is honoured as `on` and keeps offloading every model. Diagnosis, the
  Connection page and MCP `capabilities` say so; change it to `auto` to get the
  numbers above.

### Removed

- The OpenAI-compatible image routes (`/api/openai/v1`), the
  `OPENAI_COMPAT_TIMEOUT` setting and the "OpenAI SDK" entry under **Copy as**.
  Agents use MCP or `POST /api/jobs`. Jobs those routes created keep their
  `openai` client label.
- The multipart generate routes and the per-tool routes. Import a file with
  `POST /api/assets/import`, then queue the kind below with
  `POST /api/jobs` and the asset id in `inputs`. Jobs stored by the removed
  routes still rerun.

  | Removed route | `POST /api/jobs` |
  | --- | --- |
  | `POST /api/generate/image/local` | `kind: "image_local"` |
  | `POST /api/generate/image/img2img` | `kind: "img2img"`, `inputs.images: [id]` |
  | `POST /api/generate/image/inpaint` | `kind: "inpaint"`, `inputs.images: [id]`, `inputs.mask: id` |
  | `POST /api/generate/image/outpaint` | `kind: "outpaint"`, `inputs.images: [id]` |
  | `POST /api/generate/image/remote`, `POST /api/generate/image/colab` | `kind: "image_colab"` |
  | `POST /api/generate/image/edit` | `kind: "image_edit"`, `inputs.images`: one to three ids |
  | `POST /api/generate/image/edit-local` | `kind: "image_edit_local"`, `inputs.images: [id]` |
  | `POST /api/generate/image/inpaint-remote` | `kind: "inpaint_remote"` with `inputs.mask`; without a mask, `kind: "refine"` with a region, or `kind: "image_edit"` with `input_fidelity: "high"` |
  | `POST /api/generate/image/control` | `kind: "control_local"`, `inputs.images: [id]` |
  | `POST /api/generate/video/t2v` | `kind: "t2v"` |
  | `POST /api/generate/video/i2v` | `kind: "i2v"`, `inputs.images: [id]`, `inputs.last_frame: id` |
  | `POST /api/generate/video/long` | `kind: "long_video"` |
  | `POST /api/tools/upscale` | `kind: "upscale"`, `inputs.images: [id]` |
  | `POST /api/tools/face-restore` | `kind: "face_restore"`, `inputs.images: [id]` |
  | `POST /api/tools/detail` | `kind: "detail"`, `inputs.images: [id]` |
  | `POST /api/tools/interpolate` | `kind: "interpolate"`, `inputs.images: [id]` |
  | `POST /api/tools/extend-video` | `kind: "extend_video"`, `inputs.images: [id]` |
  | `POST /api/tools/matte` | `kind: "matte"`, `inputs.images: [id]` |
  | `POST /api/tools/region-mask` | `kind: "region_mask"`, `inputs.images: [id]` |

  The tool routes snapped `scale`, `factor` and frame counts and filtered
  targets; the job API names an invalid value instead. `/api/generate/grid` and
  `/api/tools/enrich-all` remain. `GET /api/models` entries no longer carry an
  `endpoint`.

### Upgrading

- Database migrations `0020` to `0026` apply at first start. A backup of the
  database is taken before the first one.
- After updating, run `make setup` (or `uv sync --frozen` and a frontend
  build): the UI and the server must match, because the forms now submit
  through `POST /api/jobs`.
- MCP clients must use the new tool names (table above). HTTP clients of the
  multipart generate routes, the per-tool routes or `/api/openai/v1` must move
  to `POST /api/jobs` (table above).
- `LOCAL_OFFLOAD=true` in an existing `.env` keeps offloading every model.
  Change it to `auto` to keep models on the GPU when they fit. The first load
  of each model after upgrading writes its quantised weights to
  `models/quantized` (a few GB per model).
- The Remote GPU worker's build id changed, so a pod must run the image
  published with this release.

## [0.2.1] - 2026-10-25

### Security

- certifi 2026.10.23: earlier bundles trusted emSign root CAs whose
  intermediate keys were compromised (GHSA-6q48-6c7w-9gw2, critical). Every
  release up to 0.2.0 shipped an affected certifi.
- Pillow 13.0.0 closes the open Pillow advisories (several critical and high);
  filelock 4.2.2 and setuptools 84.1.0 close theirs.
- Development-only: zod 4.6.7 (memory exhaustion, GHSA-mrhx-c7xc-m3w5) and
  undici 8.12.3 in the frontend toolchain. Neither ships in the app bundle.

### Changed

- Dependencies moved forward together: Pillow 13.0, FastAPI 0.146, Starlette
  1.9, tokenizers 0.23.3, filelock 4.2.2, imageio 2.38.1, certifi 2026.10.23,
  setuptools 84.1.0 (the torch override is smoke-tested again by
  `make optional-check`), React 19.3.1, the frontend tooling group and CodeQL
  4.39.1. The Remote GPU worker's lock is re-resolved from the app's, so the
  next release publishes a new worker image.
- The changelog no longer presents 0.1.8 as a release: it was prepared but
  never published, and its changes shipped in 0.2.0.

## [0.2.0] - 2026-10-25

### Added

- Canvas: layered documents over gallery images, saved as revisions. Layers
  have masks, position, scale, rotation, opacity, visibility, order and a
  blend mode; edits are bounded undo/redo separate from autosave, and a save
  from an old revision is refused instead of overwriting. Flatten renders a
  revision into a new gallery image with the server's renderer, a layer can be
  edited through an ordinary job and come back as a new layer, and a missing
  source stays as a placeholder. Over HTTP (`/api/canvas`) and MCP
  (`create_canvas`, `get_canvas`, `save_canvas`, `list_canvases`,
  `flatten_canvas`, `add_canvas_layer`).
- Saved recipes. A generation or edit setup can be saved under a name with a
  short list of exposed fields, then run from the Recipes page,
  `POST /api/recipes/{key}/run`, or the MCP tools `list_recipes`, `get_recipe`,
  `save_recipe` and `run_recipe`. One JSON Schema serves the form and agents.
  Guidance left at the model's default follows a different model, and a run
  checks settings against the live kind. See `docs/api.md` and `docs/agents.md`.
- Studio presets (`/api/studio/presets`): named, versioned creative setups
  that point at a model and adapters by resource id. Every save is an
  immutable revision made from a stated base revision; a stale save conflicts
  without losing either version, curated presets are never edited in place
  (an edit becomes a custom copy), and archiving keeps every revision readable.
- Hugging Face and Civitai imports (`/api/resource-imports`). Inspecting a
  link pins an exact commit or version and lists every file with its hash and
  whether it can be imported, without downloading; an import is an explicit
  durable task that resumes, checks the published sha256, runs the local
  intake checks, needs an acknowledgement for an unknown licence, and only
  fetches over https from public addresses with tokens kept to their provider.
- A resource catalogue (`/api/resources`). Configured models and the LoRA
  library are recorded by identity (`hf:<repo>@<commit>`, or `local:sha256:`
  for a file), with installs, licence and compatibility observations kept as
  separate facts. Local import uploads in resumable chunks and refuses
  pickle-based formats and archives, validates the safetensors structure,
  refuses a checkpoint offered as a LoRA, deduplicates by content and promotes
  atomically. A LoRA file that disappears stays listed as missing.
- Preset requests through `POST /api/jobs` (`preset_id` or `operation` and
  `model`, with overrides). A dry run returns the execution plan: the composed
  prompt, ordered adapters, each setting with its origin, the effective params
  the job will store and every value the builder normalized, inputs with
  hashes, readiness and three hashes. Submission queues an ordinary job of the
  plan's kind, refuses a plan that is not ready or went stale since its
  preview, rechecks the plan when the job starts and records the runtime that
  ran it. `POST /api/jobs/{id}/replay` replays exactly or refuses, and can run
  the latest preset revision instead.
- Targets and routing (`/api/targets`): capability reports for this machine
  and the Remote GPU, a capability revision (also on `/api/system`), and a
  routing policy that decides whether Auto may use a remote worker and whether
  inputs may be sent there. Plans report readiness as ready, needs resources,
  needs check or blocked; unmeasured hardware is never reported as ready, and
  a planned job's model affinity and lane follow its plan.
- Remote resource preparation (`POST /api/resources/{id}/prepare`): an imported
  adapter is copied to the Remote GPU worker by content, resumed at the
  worker's offset after an interruption, verified by sha256 before it counts,
  and recorded as a remote install. The worker stores it under its hash and
  never takes a path. Applying user adapters in remote jobs is not part of
  this release.
- MCP tools for presets, plans, targets, resources, masks and cancellation:
  `list_targets`, `list_presets` and the preset authoring tools,
  `resolve_preset` (the same hashes as the HTTP dry run), `run_preset`,
  `replay_job`, `get_plan`, `cancel_job` (which tells a requested cancel from a
  settled one), `import_mask`, `fetch_asset` (full-resolution bytes up to
  16 MB) and resource tools. Asset outcomes now name `mime_type`, `warnings`,
  `plan_id` and a video's `duration_s`. `docs/parity-matrix.md` lists what the
  UI, HTTP and MCP each support.

- A preset-first **Studio** is the home page: choose a preset, write the
  subject, see the effective setup (model, adapters, settings with where each
  came from, finishing and readiness) and run exactly the previewed plan. The
  **Preset library** (`/presets`) edits presets with revisions and conflict
  protection; the generator pages moved to **Processes**. On a phone the
  Studio splits into Compose and Results panes, and every failed job shows
  its reason.
- **Resources** (`/resources`): the model and adapter inventory with licence
  (an unknown one is flagged), state, verification and installs; local
  upload in resumable chunks; provider import that inspects a link first and
  installs only an explicit choice; and Prepare on Remote GPU for adapters.
- Settings gains **Routing**: whether the Remote GPU may be used, whether Auto
  may choose it, and whether inputs may be sent to it, with a summary of what
  each target can run.
- **Reference sets** (`/api/reference-sets`, `/references`): named, ordered
  references by role (a character, a product, a style) with per-entry masks
  and notes, saved as revisions. A preset role can bind a set and a request
  can fill a role from one; the plan pins the revision, a set that does not
  fit the role is refused rather than trimmed, and the Studio offers a set
  per role. Reference material only: no model is promised to keep an
  identity.
- Validators can be **required** or **optional**. A required check that cannot
  run (no source, no face, no transparency to measure) or did not run fails;
  an optional failure warns and the variant advances. A preset's validation
  policy carries into its plan and into Variant Set stages.
- **Preset Variant Set stages**: a stage can run a studio preset revision;
  the set pins the revision it resolved and keeps the expansion in its
  snapshot, and explicit stage settings override the preset's.
- **Sprite sheets and atlases** from a set's final stage: equal-cell grids or
  shelf-packed atlases with trimming, padding, edge extrusion, pixel-art
  scaling and several pages, a preview of pages and missing frames before
  anything is written, and a versioned manifest. Exports are validated
  against the written pages and published as **artifacts**
  (`/api/artifacts`) with a SHA-256 and a seven-day download window.
- MCP gains reference-set tools, Variant Set orchestration
  (`preview_variant_set`, `create_variant_set`, `wait_variant_set`,
  `cancel_variant_set`, `retry_variant_set`, `rerun_variant_item`), and sprite
  and artifact tools (`preview_sprite_export`, `create_sprite_export`,
  `get_artifact`, `fetch_artifact`).
- The API describes itself to programs and AI agents: `GET /llms.txt` is a
  plain-text guide addressed to the running server, and `GET /openapi.json`
  declares the `X-API-Token` security scheme and the server's own address, so
  API tools and agent frameworks can import it without editing. `/docs`
  gains an **Authorize** button for the token.

### Changed

- The Remote GPU control keeps polling a running pod, applies only the newest
  answer, and keeps a stop the provider did not confirm on screen as possibly
  billing, with Retry stop and a pod-id-confirmed Forget.

### Not yet qualified

- No curated presets ship: each needs real GPU runs, an evaluation pack and
  human review before it can be called curated (`studio/curated/LOCK.json`
  is empty on purpose).
- Native Windows: the source checkout was smoke-tested on Windows 11 build
  26200 (setup, start, single instance, stop, restart, no orphan processes,
  the backend suite). Local GPU generation on Windows, packaged installers and
  the cross-platform timing comparison are not qualified.
- Applying user adapters in Remote GPU jobs is not part of this release;
  preparing them on the worker is.

### Fixed

- A Runpod stop that is not confirmed no longer forgets the pod. A timeout, a
  refused key or a server error used to clear the only record of hardware that
  could still be billing. The session is now kept as *stop not confirmed* or
  *stop failed* through restarts, Stop checks with Runpod before it repeats the
  termination, Start refuses while the stop is unresolved, and
  `POST /api/remote-gpu/session/forget` drops the record only for the pod id it
  is given. Status polls keep the last provider answer (`observed_at`) and the
  reason the latest one failed.
- A saved recipe runs the prompt Generate sends. Style chips used to be dropped
  on save, so a recipe with the same subject produced a different prompt. The
  selected styles are now frozen with their text (`styles`) and composed onto
  the run's prompt the same way; `POST /api/jobs` accepts the same parts as
  `composition`, and the job keeps the subject and styles apart.
- Ordered finishing steps survive a draft, prompt history and reuse. They used
  to fall back to defaults with a stale-settings warning; a step whose
  processor is no longer offered is now dropped by name and the rest kept.
- Ctrl/Cmd+Enter submits only from the generator's own panel. It used to fire
  under the Save recipe dialog, the asset viewer and pickers.
- A newer source image can no longer be replaced by an older one that finished
  loading later, and replacing the source clears the mask painted on the old
  image at once instead of when the new picture decodes.
- All settings on an asset starts from the job that made it when that job
  still exists. Reuse from image metadata alone says it is partial and names
  what the file did not record.

### Added (native Windows preview)

- `wizards-brush.cmd` sets up, starts, stops, restarts and checks a source
  checkout on native Windows without administrator rights, with every cache
  and profile directory contained in the checkout and uv and Node verified by
  SHA-256. `scripts/serve.py` gives every platform one recorded server, stale
  record recovery after a crash, a graceful stop and, on Windows, a job object
  so no child process outlives the server. `.env` and runtime settings get an
  owner-only access list on Windows. The host-RAM guard reads Windows memory
  instead of reporting it unknown, and `/api/system` shows the probe with its
  reason when it cannot tell. Smoke-tested on Windows 11 build 26200; local GPU
  generation on Windows is not qualified. See `docs/getting-started.md`.

## 0.1.8 - not released

Prepared on 2026-10-21 but never tagged or published; these changes first
shipped in 0.2.0.

### Fixed

- A refused OpenAI image edit no longer saves the upload. The images are
  checked in memory and stored only after the request is accepted. Omitting
  `model` selects `brush-fast`. Copy as an MCP edit includes the generator
  kind, so a local inpaint is not sent as a remote image edit.
- `dry_run` no longer stores anything. An MCP `edit` dry run decodes a data
  URL in memory instead of importing it and starting captioning, and a refine
  dry run validates its mask without writing the mask file. A repeated
  `request_id` on `edit` is recognized before those images are imported. A
  dry run also validates while the Remote GPU worker is offline.
- Named region masks send float32 to their ONNX graphs. The mean and standard
  deviation were Python tuples, which promoted the pixels to float64, and both
  graphs rejected that.
- Remote inpaint keeps its padded crop and the lossless source overlay in the
  app. Asking the worker to crop again could fail after the image had rendered,
  because diffusers resizes the image and not the mask before its own overlay.

### Added

- OpenAI-compatible image endpoints at `/api/openai/v1`: list models, generate,
  and edit. Jobs are the same ones the form and `POST /api/jobs` create.
  See `docs/agents.md`.
- The generator's copy button is a menu: an API request, an MCP call, and an
  OpenAI SDK snippet for image kinds that map.
- An MCP server at `/api/mcp` (Streamable HTTP), plus `scripts/brush-mcp.sh`
  for clients that only speak stdio. Tools list kinds, describe their schema,
  generate, edit, wait, and search the gallery. See `docs/agents.md`.
- Job refusals include `code` and, when known, `field`, `valid_options` and
  short `suggestions`, on both `POST /api/jobs` and the MCP tools. `detail`
  stays a string. `dry_run` validates a generate or edit without queueing it.
- Jobs record the client that submitted them (`ui`, `mcp`, or the API token's
  name). The value is stored on the job, copied into output metadata, and
  returned on job and asset responses. Set `API_TOKEN_NAME` to label token
  clients. `Authorization: Bearer` is accepted alongside `X-API-Token`.

### Changed

- The database records the submitting client (migration `0009`). A backup of
  `output/gen.db` is written before it runs; 0.1.7 will not open the migrated
  database, so keep that backup to roll back.
- Python and frontend dependencies moved forward together, and the worker
  image's lock with them: FastAPI 0.142.4, uvicorn 0.54.0, peft 0.21.2,
  filelock 4.0.12, accelerate 1.15.0, React 19.3.0, Vite 8.3.3, Vitest 5.0.3.
  The frontend lock also takes undici 8.11.2, brace-expansion 5.0.12 and
  source-map-js 1.2.2. diffusers, transformers and torch are unchanged, but
  the lock change gives the worker image a new build id.

## [0.1.7] - 2026-10-11

### Fixed

- Remote image edits no longer fail with CUDA out of memory. The masked-inpaint
  pipeline that shares the edit model's weights was built with
  `DiffusionPipeline.from_pipe`, which casts the shared modules to float32 when
  no dtype is given - a 54 GiB model on its way to 108 GiB, failing 24 GiB in
  and taking every edit with it. It is now constructed from the loaded
  components directly, and only when an inpaint job asks for it.
- The worker's dependency closure is resolved from the app's own lock
  (diffusers 0.40, transformers 5.16, torch 2.11) and a test keeps the two from
  drifting again. The image ran diffusers 0.36, which does not know
  Qwen-Image-Edit-2511's `zero_cond_t` flag, so edits ran without it.
- A worker image is rebuilt when its dependency lock or Dockerfile changes, not
  only when `worker/*.py` does: the build id now covers all three, and the image
  carries them so it fingerprints itself from the same bytes as the checkout.
- Start GPU passes this install's model slots and knobs to the pod as
  environment, so a `.env` naming an alternate image model produces that
  model's picker on the published image instead of configuring nothing.
- Start GPU asks Runpod for a host whose CUDA driver can run the image's torch
  (`RUNPOD_MIN_CUDA`, default 12.8).
- The Diagnosis page no longer tells you to rebuild a single-file runner that
  no longer exists; the remedy for a stale worker is a new pod.

### Added

- The Remote GPU worker accounts for its memory: every model load step logs
  VRAM, an eviction that leaves memory behind says so, and `/health` reports
  VRAM in use plus the torch/diffusers/transformers versions a job runs on. The
  Diagnosis page shows VRAM in use for the remote lane.
- `make remote-gpu-lock` re-resolves the worker's hashed dependency closure
  against the app's pins.

### Known limitation

- HiDream-O1 stays out of the picker on the published image. Its torch floor
  is met now, but its pinned runner fails on transformers 5 (`KeyError:
  'default'` in its rotary-embedding setup, measured on an A100), so the
  worker advertises the slot only on torch >= 2.10 **and** transformers < 5.

## [0.1.6] - 2026-09-26

### Fixed

- The Remote GPU worker advertises HiDream-O1 only when its torch can run it
  (2.10 or newer). The published image ships 2.8, so the app no longer offers
  a model whose every job failed within a second.
- Start GPU with a private or missing published image says there is no public
  image for the build, instead of "could not check ... try again".

## [0.1.5] - 2026-09-26

### Added

- High-fidelity image edits that keep unmasked pixels as the photograph: a
  Remote GPU `inpaint_remote` kind on the same Qwen-Image-Edit-2511 weights,
  `input_fidelity=high` on edit paths (protect-face or a named SCHP region,
  never a full-frame Plus restyle), and Refine on any gallery image — one
  sentence, routed as an ordinary `inpaint_remote` or `image_edit` job, with a
  wand click or a hair / clothes / mouth region.
- Photoreal finishing (no GFPGAN), a native-transparent background option, and
  an A100 Ultra bucket toward a 2K long side. Lightning stays the interactive
  default; High is print.
- Face identity via OpenCV SFace and YuNet (Apache-2.0), an unmasked-pixel
  lock, and a named cutout profile (coverage and safe margin, not four
  transparent corners). Portrait pack and Product cutout ship as Variant Set
  recipes on first start.
- Variant Set previews include an ETA. The remote lane can overlap the next
  submit with local finishing. A restart completes a running job that already
  has assets instead of cancelling it.
- Local inpaint uses the selected family's InpaintPipeline (Klein included).
- The Remote GPU worker is a package, `worker/`, deployed as a container image
  (`make remote-gpu-config`, `make remote-gpu-image`). Config precedence is
  environment, then the baked image config, then defaults; secrets are
  environment only, so an image is publishable.
- Each release publishes that image to
  `ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu`, tagged with the worker
  build id and attested.
- Start GPU: with `REMOTE_GPU_PROVISIONER=runpod` and a Runpod API key, the app
  rents a pod, points the Remote GPU lane at it and terminates it on Stop or a
  clean exit. It shows the hourly rate before starting and the spend while
  running, refuses a second pod, and after a crash names a pod still running at
  startup. `RUNPOD_IMAGE` is optional; empty runs the published image matching
  the checkout, after checking it exists. See `docs/runpod.md`.

### Changed

- The remote lane is labelled "Remote GPU" everywhere a person reads it. The
  stored generator id `colab_a100` is unchanged.

### Removed

- The single-file `remote_gpu.py` worker, `make remote-gpu` and the notebook
  path. Build or pull the container image instead.

### Fixed

- 502/530 from a flaky tunnel is retried only while Remote GPU `/health` is up.
- The region wand maps a click onto the painted image pixels, including when
  the lightbox is letterboxed or zoomed.

## [0.1.4] - 2026-09-18

### Changed

- The Remote GPU worker's refusal to start on a runtime its hashed dependency
  lock does not cover now names the platform, architecture and Python version
  it found. The Remote GPU guide adds that managed runtimes can move to a newer
  default Python, so pin one that ships 3.12.

## [0.1.3] - 2026-09-18

### Changed

- Remote GPU kinds follow the worker's live state. `GET /api/jobs/kinds` marks
  them unavailable, with the reason, while the Remote GPU is not connected.
  `POST /api/jobs` answers them with 503 instead of queuing a job that could
  only fail, after checking the request so a malformed one still gets its 400.
  Variant Set previews warn, and creating a set that needs the offline worker is
  refused, as the editor already does.
- The OpenAPI document lists the error answers each route can give (400, 401,
  404, 409, 503) with their `{"detail": ...}` body.
- API responses no longer reveal where the app is installed. File paths in job
  records, job errors, prompt history and Variant Set item params are shown
  relative to the app folder, and as `~` for the rest of the home directory.
  Stored records are unchanged.

### Fixed

- The API guide's Variant Set naming example: `naming.prefix` is prepended
  exactly as written, so the example now ends it with `/`. The editor explains
  this under the Prefix field.
- The test suite no longer inherits `API_TOKEN` from a developer's `.env`, which
  turned every API test into a 401 on a machine with a token set.

## [0.1.2] - 2026-09-18

### Added

- Variant Sets: take approved source material, vary it along named axes, and
  run every combination as its own tracked job through the existing operations
  (image edit, img2img, inpaint, outpaint, ControlNet, text-to-image). Recipes
  are reusable definitions; each set keeps an immutable snapshot, per-variant
  state, validation and lineage, survives restarts, retries only failed and
  invalid variants, reruns one variant on purpose, and exports its successful
  outputs under deterministic names with a manifest. Optional ordered stages
  derive new variants from each successful output of the stage before.
- A configurable per-set cap, `VARIANT_MAX_COMBINATIONS` (default 1000), checked
  before anything is queued.
- Named finishing steps behind the existing finishing pipeline: exact resize,
  and optional background removal producing genuine PNG alpha (BiRefNet-lite,
  MIT, downloaded on first use at a pinned commit and checksum).
- Deterministic output validation: readable file, format, exact size, alpha
  required or forbidden, transparent corners and coverage, and safe margins.
- A first-class HTTP API, documented in `docs/api.md`: `POST /api/jobs` queues
  any generator or tool from JSON settings and gallery asset ids, validated
  strictly against the same controls the interface renders; `GET /api/jobs/kinds`
  publishes each kind's inputs and a JSON Schema; `GET /api/jobs/{id}/wait` and
  `GET /api/variant-sets/{id}/wait` long-poll for results;
  `POST /api/assets/import` brings images in with their transparency; and
  `GET /api/assets/{id}/file` serves files to token-authenticated scripts.
  `scripts/api_example.py` is a working client. OpenAPI now describes the
  responses of these routes and of Variant Sets.
- A background matte tool (BiRefNet-lite): cut the subject out to a
  transparent PNG, or save the subject or its surroundings as a reusable mask.
  The Variant Set editor uses it to make an inpaint mask in one click.
- Finishing steps (background removal, exact resize, upscale, face restore, in
  any order) are available to every image generator under Full controls.
- Any generation or variant set can be copied as a runnable API request.
- The Variant Set editor imports a source from disk and picks reference images
  for derived stages; the set page shows each derived variant's input, pages
  long stages, reruns a variant together with its dependents, and can
  duplicate, save as a recipe, or delete a set.

### Changed

- The database gains the Variant Set tables (migration `0008`). A backup of
  `output/gen.db` is written before it runs; 0.1.1 will not open the migrated
  database, so keep that backup to roll back.
- Gallery ZIP export and Variant Set export share one archive writer; the
  gallery export's contents are unchanged.
- Thumbnails of transparent images are laid on neutral grey instead of showing
  the pixels hidden under the transparency.
- Queue-page Retry of a failed Variant Set child retries its variant, so the
  set keeps tracking the new attempt.
- Reloading the app no longer re-announces the last twenty jobs' failures, and
  a Variant Set is announced once when it settles instead of once per failed
  child.
- Viewers show transparency on a checkerboard.

### Fixed

- A job lane restarted in the same process (a second app lifespan) stayed bound
  to its first, closed event loop, so nothing queued afterwards ran.

## [0.1.1] - 2026-09-06

### Changed

- Browser access now uses backend-issued, path-scoped session cookies and
  automatically migrates the previous browser profile setting.
- The API access form remains available before protected settings have loaded,
  including first-time sign-in and token-rotation recovery.
- Wildcard parsing now handles malformed delimiter-heavy prompts in linear time
  while preserving the existing prompt language.

### Security

- Browser session cookies are `HttpOnly`, `SameSite=Strict`, secure over HTTPS,
  and contain purpose-bound credentials instead of the reusable API token.
- API headers remain supported for command-line and custom clients, while
  browser credentials remain absent from URLs and script-readable persistence.

## [0.1.0] - 2026-09-05

### Added

- Public-release documentation, governance, citation metadata, and repository hygiene.
- A dependency-only installation path with `make install`.
- Model-license inventory and explicit software-versus-weight boundary.
- Safer GitHub dependency and code-scanning automation.
- A minimal, reproducible, checksummed standalone Linux bundle with a prebuilt
  frontend and tag-driven release automation.
- Deterministic CycloneDX SBOMs for the locked Python runtime and frontend build
  dependency graphs.

### Changed

- Fresh installs use a minimal one-checkpoint local profile; optional model slots remain available.
- The Remote GPU worker is provider-neutral and supports both shell and
  interactive-notebook execution from the generated single file.
- Local and development servers bind to localhost unless LAN access is explicitly configured.
- HunyuanVideo is opt-in because its community license has geographic and use restrictions.
- Generation-metadata opt-out covers video sidecars, static sidecar serving,
  and ZIP export manifests while retaining the private database record.
- The browser bundle's third-party notice covers its complete locked production
  JavaScript dependency closure as well as its bundled fonts.

### Security

- Added Host and Origin enforcement, URL-free WebSocket credentials, pre-parser
  request limits, decoded-image limits, and finite Remote GPU queues.
- Prevented framing and rejected cross-site browser requests before protected
  API routes can perform work.
- Bounded every Remote GPU response and media decode, validated image/video
  dimensions and timing, reserved derived-video disk space, and made frame
  interpolation use a constant-size working set.
- Made release verification data-only by default and tightened internal archive
  manifest coverage before any optional runtime smoke test.
- Pinned bootstrap tools, default model revisions, Remote GPU direct packages,
  cloudflared, and post-processing weights to reviewed immutable identities.
- Restricted local adapters to safetensors, hardened secret-file permissions,
  and replaced broad WSL firewall changes with reversible port/subnet rules.
- Removed the dedicated paired remote model/adapter profile and preserved
  repository-provided model safety components during pipeline loading.
- Published the supported-version policy, trust boundaries, security
  invariants, reportability criteria, accepted risks, and known limitations.

[0.6.0]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.6.0
[0.5.0]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.5.0
[0.4.1]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.4.1
[0.4.0]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.4.0
[0.3.1]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.3.1
[0.3.0]: https://github.com/wizards-ecosystem/wizards-brush/blob/v0.3.0/CHANGELOG.md
[0.2.1]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.2.1
[0.2.0]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.2.0
[0.1.7]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.7
[0.1.6]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.6
[0.1.5]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.5
[0.1.4]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.4
[0.1.3]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.3
[0.1.2]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.2
[0.1.1]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.1
[0.1.0]: https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.1.0
