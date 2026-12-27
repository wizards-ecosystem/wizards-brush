# Remote GPU deployment

The remote session is a second install of The Wizard's Brush, started on a GPU
machine as a **session host**. Every model and tool is one implementation in
the app, so anything runs on this machine, and anything a connected session
can run is sent there with `params.device = "remote"`
([HTTP API](api.md#where-a-job-runs-paramsdevice)). It is not a shared hosted
service, and this repository does not provide GPU access.

## Deployment boundary

Use a GPU host you operate or are explicitly authorized to use, and expose its
authenticated HTTPS endpoint. You are responsible for the account, hardware,
network exposure, model licenses and applicable law.

## Upgrading from 0.3.x

A 0.3.x Remote GPU worker is not a session host. The app now probes only
`/api/host/health`, and reports a worker's URL as "not a Brush session host".
Stop the old pod and start a new session from this version.

## Starting a session host

On the GPU machine, with this checkout:

```bash
openssl rand -hex 32        # the token; use it on both machines
SESSION_HOST=true API_TOKEN=<token> HOST=0.0.0.0 make start
```

The host refuses to start without `API_TOKEN`. On the client, put the host's
HTTPS URL in Settings -> Connections with the same token as the secret. The
client checks `/api/host/health`, and Diagnosis reports the GPU, VRAM, host RAM,
free disk, queue depth, the kinds it runs and whether it runs another build.

The host must resolve each model slot the way the client does: a job whose
model differs is refused with 409 rather than run on another model. Configure
the same slots in both `.env` files.

## Retired cloud rentals

Brush no longer starts, stops or forgets a RunPod or Colab rental. Existing
remote jobs and the authenticated manual session-host protocol remain supported.
The old rental mutation endpoints return HTTP 410.

Before upgrading from [v0.5.0](https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.5.0):

1. Preserve the original checkout and [backup the library](distribution.md).
2. Check your provider account for any running or billable runtime, even when
   Brush does not report one. Stop it with the original v0.5.0 app or through
   the provider. Do not start a session to test the upgrade.
3. Once the provider confirms the runtime has stopped, reconcile the record
   in v0.5.0. A saved rental record, or an unreadable runtime settings file,
   prevents startup before Brush resumes or rewrites the database. The new
   version never discards the record or changes the provider state.

For recovery, use the archived [RunPod](https://github.com/wizards-ecosystem/wizards-brush/blob/v0.5.0/docs/runpod.md)
or [Colab](https://github.com/wizards-ecosystem/wizards-brush/blob/v0.5.0/docs/colab.md)
instructions with v0.5.0. Do not remove the rental record just to bypass the check.
On rollback, do not run both servers against the same library.

## The container image

Each release publishes `ghcr.io/wizards-ecosystem/wizards-brush-remote-gpu`,
tagged with `backend.app.version.build_id()` (never `latest`) and built from the
shipped model slots with HunyuanVideo left empty. The image runs
`backend.app.main` with `SESSION_HOST=true`; `API_TOKEN` and `HF_TOKEN` arrive
as deploy-time environment and are never baked in. Every mutable path is under
`/app/data` (database, uploads, outputs, weights, caches): mount persistent
storage there or every start downloads the weights again.

To build your own with this install's model slots:

```bash
make remote-gpu-image       # writes the two files below, then builds, tagged with the build id
```

`make remote-gpu-config` writes this install's model slots as the image's
`.env`. `make remote-gpu-requirements` exports `uv.lock` with hashes, so the
image installs exactly the versions the app is tested with and there is no
second lock to keep in step. The build installs them with `--require-hashes
--no-deps`, runs `scripts/check_dependencies.py`, then imports the app, so a
missing or conflicting package fails the build rather than a rented GPU. The
check is `pip check` that allows only the two overrides `uv.lock` itself makes
(setuptools over torch's cap, protobuf over mediapipe's); plain `pip check`
refuses both.

torch and torchvision are the locked versions, but the cu128 build rather than
the desktop's cu130: cu128 needs NVIDIA driver 570 or newer, cu130 needs 580 or
newer, and rented hosts often run older drivers. The torch wheel brings its
own CUDA libraries, so the lock's `nvidia-*`, `cuda-*` and `triton` are left to
it.

## What a host serves

The host runs each job as an ordinary job on its own local lane, with its own
database, gallery and model slots:

- `GET /api/host/health` reports the version, build, device and VRAM, host RAM
  total and available, the kinds it can run and its `features`, the repo behind
  each model slot, resident models, free disk and queue depth.
- `HEAD`/`PUT /api/host/files/{sha256}` stores an upload under
  `output/host-files/` after checking the bytes against the hash.
- `POST /api/host/jobs` takes `{kind, params, files, loras, model, request_id}`.
  Every param ending in `_path` or `_paths` must be mapped by `files` to an
  uploaded hash and is rewritten to the host's copy; any other absolute path is
  refused with 400 naming it. `loras` places each adapter at the same name under
  the host's `LORA_DIR` atomically, one request per name at a time, and refuses
  to replace a different file. A different resolved model is a 409. A repeated
  `request_id` returns the same job, so a client retries a lost submit safely.
- `GET /api/host/jobs/{id}` reports status, progress, message, the model-load
  stage, error and the outputs saved so far with their SHA-256; `/preview`
  returns the latest preview JPEG, and `/cancel`, `/skip` and `/ack` act on the
  job. `POST /api/host/requests/{request_id}/ack` does the same by request id.
  Only jobs made through this API are visible.
- After `ack` the host deletes the job's outputs and the uploads no unfinished
  job reads. A job no client has asked about for 10 minutes is canceled, and
  outputs and uploads older than six hours are reclaimed.

The client keeps identity checks against a character reference set (the set
and its embeddings are in its database), prompt history, enrichment and output
checks. `adapter_train` never runs on a host.

## Fitting a model to the device

Large pipelines (the Qwen image and edit models, Wan, Hunyuan and LTX video) are
planned before any download from their safetensors headers: on the GPU when the
weights plus the request's working memory fit free VRAM and host RAM; with model
offload, and a job warning, when only the largest component fits the GPU; else
refused with the sizes needed and what the device has. A pipeline is built in
host RAM before it moves to the GPU, so host RAM is part of every plan.
`LOCAL_OFFLOAD=on` forces offload and `off` forbids it. One large pipeline is
resident at a time, and loading one releases the component store's models.

## Security requirements

- Use a unique, high-entropy token. It is the only protection between a public
  URL and the GPU.
- Do not add a second unauthenticated proxy in front of the host.
- Rebuild and redeploy after changing the app. The host reports its build, so a
  stale host is a Diagnosis warning instead of behaviour that contradicts your
  checkout.

## Operational notes

- **Manual hosts stay running until you stop them.** Closing Brush or canceling
  a job does not stop a manually run host or its associated charges.
- **The `colab_a100` generator id keeps its name.** It is written into every
  remote asset ever made. The labels say "Remote GPU" instead.
- HunyuanVideo is disabled in the public starter configuration. Its Tencent
  community license excludes use in the EU, UK and South Korea and adds
  hosted-service and field-of-use conditions. Read
  [the model-license inventory](model-licenses.md) before setting
  `HUNYUAN_VIDEO_MODEL`.
