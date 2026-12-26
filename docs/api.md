# HTTP API

Everything The Wizard's Brush does is available over HTTP, and the web UI is
just one client of that API. This guide covers the programmatic path:

1. Bring inputs in.
2. Queue generations and tools.
3. Wait for them.
4. Collect the results.
5. Run Variant Sets, which fan one source out across named axes.

The API is served by the app itself, at `http://127.0.0.1:8000` with the
default `HOST`/`PORT`. The live OpenAPI document is at `/openapi.json`, and an
interactive explorer is at `/docs`. Both describe request and response shapes.

A complete working client is in [`scripts/api_example.py`](../scripts/api_example.py).
The test suite runs it against the real app, so it stays correct.

## Contents

- [For AI agents and API tools](#for-ai-agents-and-api-tools)
- [Authentication](#authentication)
- [Conventions](#conventions)
- [Quick start](#quick-start)
- [Discovering what can run](#discovering-what-can-run)
- [Queuing a job](#queuing-a-job)
- [Editing with references by role](#editing-with-references-by-role)
- [Following and waiting](#following-and-waiting)
- [Assets](#assets)
- [Variant Sets](#variant-sets)
- [Recipes](#recipes)
- [Saved recipes](#saved-recipes)
- [Reference sets](#reference-sets)
- [Sprite sheets and atlases](#sprite-sheets-and-atlases)
- [Canvas](#canvas)
- [Sessions](#sessions)
- [Evaluations and corrections](#evaluations-and-corrections)
- [Finishing and validation reference](#finishing-and-validation-reference)
- [Endpoint index](#endpoint-index)

## For AI agents and API tools

A program that knows only the base URL can discover everything else from the
server itself. None of these entry points needs a token, and none contains
library data:

- `GET /llms.txt` is this guide as plain text for language models. It starts
  with the live base URL, the authentication rule and the core loop.
- `GET /openapi.json` is the OpenAPI document. It covers every route and
  schema, declares the `X-API-Token` header as its security scheme, and names
  the server's own address under `servers`, as the requesting client reached
  it. Tools that import OpenAPI, such as API clients, agent frameworks and
  custom GPT actions, can use it without editing.
- `GET /docs` and `GET /redoc` are interactive explorers over that document.
  Use **Authorize** with the token to try requests from `/docs`.

`GET /api/jobs/kinds` then gives the live list of kinds, with a JSON Schema
for each kind's settings. Like the rest of `/api`, it needs the token.

To hand the service to an AI agent, give it two facts: the base URL and the
token. Tell it to start at `<base>/llms.txt` and to send the token as
`X-API-Token` on every `/api` request. The agent needs a tool that can set
request headers, such as curl, Python or an HTTP action. A browse-only tool
cannot authenticate.

## Authentication

By default `API_TOKEN` is unset. In that state the app only answers requests
whose `Host` is loopback (`127.0.0.1`, `localhost`, `::1`), and no credential
is needed.

With `API_TOKEN` set, which is required for LAN access, send the token on every
`/api` request, as either header:

```
X-API-Token: <token>
Authorization: Bearer <token>
```

A present header is checked on its own. A wrong bearer token does not fall
through to the browser session cookie.

A missing token is still `{"detail": "unauthorized"}`, because that check
runs before the route. See [Agents](agents.md).

`/files/...` URLs, such as the `url` and `thumb_url` fields on an asset, are for
browsers. They accept only the HttpOnly cookie a browser session receives, so
a program fetches bytes from `GET /api/assets/{id}/file` instead, which honours
the header. The job WebSocket (`/api/jobs/ws`) is likewise a browser channel.
Programs should use the long-poll [wait endpoints](#following-and-waiting).

See [network security](network-security.md) for LAN, TLS and CORS details.

## Conventions

- **Ids.** Inputs are gallery asset ids. An id comes from an earlier job's
  output or from `POST /api/assets/import`. Files are never passed by path.
- **Errors.** A refused request is a JSON body whose `detail` is a string that
  says what to change. Job refusals (`POST /api/jobs` and `GET /api/jobs/{id}/wait`)
  also carry `code`, and when the server knows them `field`, `valid_options`
  and up to three `suggestions`. A 422 from a malformed body (an unknown
  top-level field, for example) keeps FastAPI's list-shaped `detail`. The
  status codes mean:

  | Status | Meaning |
  | --- | --- |
  | 400 | Invalid settings or inputs |
  | 404 | Unknown id, including trashed assets |
  | 409 | Conflicting state, such as deleting an active set |
  | 422 | A malformed body, such as an unknown top-level field |
  | 503 | The device or model is not available here, or no session host is connected |
  | 401 | A missing or wrong token |

  The OpenAPI document lists the answers each route can give, with this body.
- **Paths.** Where a response mentions a file on the server, as job params and
  error tracebacks do, the path is shown relative to the app's folder, and any
  other path in your home directory as `~/...`. Where the app is installed is
  never revealed. The stored records keep the real paths.
- **Strict settings.** `POST /api/jobs`, saved recipes and Variant Set recipes
  refuse an unknown setting name or a value outside its control's range, and
  name it. A value the model would run differently is refused as well, with
  the value that would run in `suggestions`: a Wan frame count that is not 4k+1
  (`out_of_range`, the two nearest counts), a Custom width or height the model
  would snap or cap, a `batch` above what this card runs, and a LoRA that would
  be dropped (missing from the library, not an adapter, a weight outside -2..2,
  more than four, or listed twice). The UI uses this path too, and shows a
  refusal beside the control it names.
- **Idempotency.** `POST /api/jobs`, `POST /api/recipes/{key}/run` and
  `POST /api/variant-sets` accept a `request_id`: 16 to 128 characters from
  `A-Z a-z 0-9 _ -`. Sending the same id again returns the original submission
  (`"duplicate": true`, or `"created": false` for a set) instead of queuing it
  twice, so a client can retry blindly after a dropped connection. The body of
  the repeat is not compared, because the key alone identifies the submission.
- **Deletes are soft.** A deleted asset moves to the trash. It is no longer
  served or accepted as an input, and it can be restored until the trash is
  emptied.
- **Client.** Each job records who submitted it: `ui` for the browser, `mcp`
  for a tool call, or `API_TOKEN_NAME` (default `api`) when the token was sent.
  The same value is copied into output metadata and returned as `client` on
  the job and on the assets that job produced.

## Quick start

```bash
BASE=http://127.0.0.1:8000
# Add -H "X-API-Token: $API_TOKEN" to every call when a token is set.

# 1. Import an image (PNG/JPEG/WebP; transparency is kept).
curl -s -F file=@photo.png $BASE/api/assets/import
# → {"id": 41, "kind": "image", "width": 1024, "height": 1024, "generator": "import", ...}

# 2. Queue an edit of it.
curl -s -H 'Content-Type: application/json' $BASE/api/jobs -d '{
  "kind": "image_edit",
  "params": {"prompt": "Place the subject on a plain light grey studio backdrop"},
  "inputs": {"images": [41]},
  "request_id": "my-script-edit-000001"
}'
# → {"job_id": 97, "job_ids": [97], "group_id": null, "duplicate": false}

# 3. Wait for it (returns within 30 s; repeat while "settled" is false).
curl -s "$BASE/api/jobs/97/wait?timeout=30"
# → {"job": {"id": 97, "status": "done", ...}, "settled": true, "assets": [{"id": 42, ...}]}

# 4. Download the output.
curl -s -o edited.png $BASE/api/assets/42/file
```

The same round trip in Python, plus a Variant Set and a ZIP export:

```bash
python scripts/api_example.py photo.png --out api-example-output
```

## Discovering what can run

```
GET /api/jobs/kinds
```

This returns every kind `POST /api/jobs` accepts on this install, right now.
Each entry has the following fields:

| Field | Meaning |
| --- | --- |
| `kind` | The id to submit. |
| `category` | `generator` (makes something new) or `tool` (post-processes an asset). |
| `operation` | What it does, independent of where: `text_to_image`, `image_to_image`, `inpaint`, `outpaint`, `edit`, `control`, `text_to_video`, `image_to_video`, `long_video`, or the tool's own name. Two kinds can share one (`image_local` and `image_colab` are both `text_to_image`). `refine` reports `refine`. |
| `backend` | Where it runs by default: `local` or `remote`. `params.device` can move a job (see below). |
| `lane` | `local` (this machine's GPU/CPU) or `remote` (the connected session host). The same as `backend`. |
| `output` | `image` or `video`. |
| `available`, `unavailable_reason` | False with a reason when the device probe failed, a tool's dependency is missing, or, for `remote` kinds, neither this machine nor a connected session host can run it right now. |
| `inputs` | `images: {min, max, asset_kind}`, `mask` (`none` or `required`), `last_frame`. |
| `params` | A JSON Schema for `params`, derived from the same registry the UI renders. Every property has its `default`; `additionalProperties` is false. |

The list is live, like the UI. A generator whose model is not configured does
not appear. ControlNet appears only with `ENABLE_CONTROLNET=true`. The i2v last
frame is offered only while the device that would run it supports it.

The kinds on a typical install are listed below. Check `/api/jobs/kinds` for
the kinds and settings available on yours.

| Kind | Lane | Inputs | What it does |
| --- | --- | --- | --- |
| `image_local` | local | none | Text to image on the local GPU (model picked by `model_variant`) |
| `img2img` | local | 1 image | Transform an image |
| `inpaint` | local | 1 image + mask | Regenerate the masked region (white = change) |
| `inpaint_remote` | remote | 1 image + mask | Masked remote inpaint on the same Edit-2511 weights; unmasked pixels stay the photograph |
| `outpaint` | local | 1 image | Extend past the frame (`direction`, `expand_pct`) |
| `control_local` | local | 1 image | ControlNet (when enabled) |
| `image_colab` | remote | none | Text to image on the Remote GPU |
| `image_edit` | remote | 1–3 images | Instruction edit; extra images are references. `input_fidelity=high` routes through `inpaint_remote` with a protect-face / named region mask |
| `image_edit_local` | local | 0–1 image + references | Instruction edit on a local model that can reference-edit (FLUX.2 klein, `LOCAL_IMAGE_MODEL_KLEIN`); references by role in `inputs.references` |
| `refine` | remote | 1 image | Facade: one sentence over a gallery image, routed to `inpaint_remote` or `image_edit`. Each turn is an ordinary job |
| `t2v`, `long_video` | remote | none | Text to video; chained shots |
| `i2v` | remote | 1 image (+ `last_frame`) | Image to video |
| `upscale` | local | 1 image | Real-ESRGAN ×2/×4 (`scale`) |
| `face_restore` | local | 1 image | GFPGAN |
| `detail` | local | 1 image | Re-render faces/hands with the image's own model, adapters and identity references (`targets`, `denoise`, `prompt`, `detail_faces`); see [Face detail](#face-detail) |
| `matte` | local | 1 image | Background matte: `mode` = `cutout` (transparent PNG), `mask` (subject), `inverse_mask` (surroundings) |
| `region_mask` | local | 1 image | SCHP / BiSeNet mask for hair, face, clothes, mouth or eyes (`region`, or `click_x` / `click_y`) |
| `interpolate` | local | 1 video | Multiply the frame rate (`factor`, `method`) |
| `extend_video` | remote | 1 video | Continue a clip from its last frame |
| `adapter_train` | local | a character reference set | Train a character adapter, here or on the session host. Not taken by `POST /api/jobs` and not listed by `/api/jobs/kinds`: [training routes](#training-a-character-adapter) create it |

A kind offers in `model_variant` only the models whose family can run it. The
family comes from the `_class_name` in the model's `model_index.json`, and
from the repository name only until the model is downloaded. diffusers has no
FLUX.2 klein image-to-image pipeline, so `img2img` on klein encodes the source,
noises it to the strength's point on klein's own schedule and runs the
text-to-image pipeline from there. Strength runs whole steps of that schedule,
rounded to the nearest and never fewer than one: at klein's 4 steps, 0.35 runs
1 step and 0.5 runs 2. The output's metadata records `strength_effective` and
`start_sigma`, and a strength that was rounded is named in `warnings`. The
`sampler` choices are flow-matching samplers; for an SDXL model the job runs
the model's own scheduler.

## Queuing a job

```
POST /api/jobs
{
  "kind": "image_local",
  "params": {"prompt": "a ceramic cup on a wooden table", "aspect": "3:2", "batch": 2},
  "inputs": {"images": [], "mask": null, "last_frame": null},
  "request_id": "optional-idempotency-key"
}
```

Response:

```json
{"job_id": 97, "job_ids": [97], "group_id": null, "duplicate": false}
```

`"dry_run": true` runs the same validation and returns the params that would
be stored, without creating a job:

```json
{"dry_run": true, "kind": "image_local", "params": {"prompt": "..."}, "would_queue": 1,
 "duplicate": false, "job_id": null, "job_ids": []}
```

`would_queue` is how many jobs a real submit would create (more than one for a
combinatorial prompt). When `request_id` already names a submission,
`duplicate` is true, `would_queue` is 0, and `job_ids` are the existing jobs.
A dry run does not write a mask file. It also does not require a session host
to be connected: a remote kind that would be 503 on submit still validates.
Submitting it for real is still 503 until a host answers.

`params` works as follows:

- Settings you leave out take their defaults, exactly as the form would. For
  example, guidance follows the chosen `model_variant`.
- A setting that is hidden in the UI's Simple form is still a setting. Hiding
  one never changes what runs.
- `finish_steps` runs named processors after generation. See
  [Finishing and validation reference](#finishing-and-validation-reference).
  Example: `[{"processor": "background_removal"}, {"processor": "resize",
  "width": 1024, "height": 1024, "mode": "contain", "background": "transparent"}]`.
- With `"combinatorial": true`, a prompt with `{a|b|c}` choices fans out into
  one job per combination, up to 32. The response then lists every `job_ids`
  entry and a shared `group_id`.

Instead of `params.prompt`, a request may send `composition`: the subject that
was typed and the style fragments to follow it, `{"subject": "a fox",
"styles": [{"id": "watercolor", "text": "soft watercolour washes"}]}`. The
server composes them the way the form does (the subject, then each text,
joined by `", "`) and keeps the parts on the job as `raw_prompt` and
`style_ids`, so reusing the job never appends a style twice. Sending both
`composition` and `params.prompt` is refused as `ambiguous_request`.

`inputs` works as follows:

- The number of `images` must fit the kind's `inputs.images` range.
- Every asset must be live (not trashed), be of the right kind, and still have
  its file.
- For `inpaint` and `inpaint_remote`, the mask must be the same size as the image.
- Gallery assets are used in place: nothing is copied.

A job created here is indistinguishable from one created in the UI. It appears
in the Queue, can be reordered, canceled, retried and rerun, and it survives a
restart while still queued.

A job sent to the remote device is refused with 503 while no session host is
connected, rather than queued only to fail. The request is still validated first, so a
malformed one gets its 400.

### Where a job runs: `params.device`

Every kind, tools included, takes `params.device`: `"local"` or `"remote"`.
The kind's `backend` is only its default. With `"remote"` the job
runs on the connected session host, another install of this app started with
`SESSION_HOST=true` (see [Remote GPU deployment](remote-gpu.md#starting-a-session-host)).
Inputs and LoRA files are uploaded to it, its outputs are saved here as
ordinary assets with `meta.ran_on.device = "remote"`, and the job sits on the
`remote` lane. A job stored without `device` runs where its kind always ran.

- `device` is accepted whether or not a host is connected. `"remote"` with no
  session host, or with one that cannot run the kind now, is 503
  `remote_offline` naming `params.device`.
- `GET /api/jobs/kinds` lists `device` in a kind's `params` schema only while
  the connected host can run it, and the generator form shows the "Run on"
  picker under the same rule.
- A `remote` kind (such as `image_colab`) with `device: "local"` runs the same
  pipeline on this machine, after the fit check below. `adapter_train` runs
  only here, and `refine` takes no `device` (it chooses its own kind).
- Before a large pipeline loads, the device that runs it checks that the
  weights fit its VRAM, or its host RAM when they load through it. A model
  that cannot fit fails with the numbers rather than loading and running out of
  memory. Qwen-Image on a 16 GB card with 20 GB of RAM reads: `Qwen/Qwen-Image-2512
  needs 59.5 GiB of GPU memory, or 43.9 GiB of GPU memory and 65.0 GiB of host
  RAM offloaded; this device has 15.0 GiB of GPU memory and 18.0 GiB of host RAM
  available.`
- Variant Set stages and grid cells take `device` the same way.
- For a local image kind sent to a host, sizing and batch limits follow the
  host's hardware profile. Model-specific limits still apply. Older hosts
  report VRAM instead of a profile. When neither is available, an offline
  preview assumes the 16 GB profile. Preview again after connecting.
- The host refuses with 409 `model_mismatch` when its `model_variant` resolves
  to a different repo than this install's, rather than running another model.
- A conversation turn's `state.settings.backend` is the device: see
  [Compiled turns](#compiled-turns) below.
- A model that is not in the cache is sized from the Hub's file listing before
  anything downloads, so a model too large for the device is refused before a
  byte is fetched. When the Hub cannot be reached it is refused in one line:
  `Qwen/Qwen-Image-2512 is not in the model cache and the Hub could not be
  reached to size it (...), so it was not downloaded.`

Two refused requests and their answers:

```
POST /api/jobs {"kind": "image_local", "params": {"promt": "x"}}
→ 400 {"detail": "'promt' is not a setting of image_local (valid: aspect, auto_negative, batch, ...)"}

POST /api/jobs {"kind": "image_edit", "params": {"prompt": "x"}}
→ 400 {"detail": "image_edit takes 1-3 input image(s); got 0"}
```

## Editing with references by role

The two edit kinds, `image_edit` (Remote GPU) and `image_edit_local`, take
references by role in `inputs.references`, beside at most one image to edit in
`inputs.images`. With references alone, the model makes a new image from them.
Both kinds accept `aspect` for this. The roles are `identity`, `outfit`, `pose`,
`scene` and `style`. Each takes a list of asset ids or a reference set,
`{"reference_set": id, "revision": n}`; without `revision` the set's current
revision is used and recorded. A set must be bound to its own role: a
character to `identity`, an outfit to `outfit`, a style to `style`, a scene to
`scene` (`400 role_mismatch`). Other kinds refuse `inputs.references`.

```http
POST /api/jobs
{"kind": "image_edit_local",
 "params": {"prompt": "she reads in a cafe", "seed": 7},
 "inputs": {"references": {"identity": {"reference_set": 7},
                           "outfit": {"reference_set": 9}}}}
```

For `image_edit_local` with a base image, Brush fits the base's proportions
to the chosen quality tier and records the resulting width and height before
submission. A session host uses those same dimensions. Compiled turns list
aspect and size settings in `unused` for this edit. Direct jobs reject
conflicting custom dimensions. With references alone, the requested aspect
or custom size sets the framing.

For `image_edit`, the default `"Match input"` follows the **last** image sent
to Qwen, at about one megapixel with each side rounded to a multiple of 32.
Choose an aspect ratio or pass `{"aspect":"Custom","width":768,"height":1152}`
in `params` (or `settings` for a preset) to set the framing independently.
The job records `output_size` before finishing. High fidelity requires
`"Match input"` and keeps the first image's original canvas.

For an ordered subset, use a binding such as
`{"reference_set": 7, "revision": 2, "asset_ids": [31, 18]}`. Each id must
occur exactly once in that role at that revision. Omit `asset_ids` for the
entire role. An empty selection, duplicate id, missing member or ambiguous
entry is refused before submission. Selection changes the candidates used
for generation. The profile and the set used to score character identity
stay the same.

How many images a model takes is fixed: FLUX.2 klein takes 4, the Remote GPU
edit model 3. The image to edit takes the first slot, every role present
takes one (its first entry), and any slots left go to further `identity`
references in the selected order, defaulting to set order. When the roles do not
fit, the request is `400 over_capacity` with `state: {capacity, needed}`;
nothing is dropped to make it fit. `input_fidelity: "high"` cannot be combined
with references. A set entry that is trashed, deleted or missing from disk is
skipped before the slots are filled and listed in `reference_skipped`, and every
output carries a warning naming it; a role left with no usable entry is
`409 conflict`. An asset id given directly must be usable, or the request is
refused. For the large-pipeline kinds (`backend: remote`) the composed model
prompt must fit 2000 characters; a longer one is `400` on `prompt`, saying how long the prompt
may be with those references.

The job records what was sent, and rerun sends it again:

- `reference_plan`: `[{index, role, asset_id, reference_set?, revision?}]`,
  where `index` is the image number the model sees (`role` is `base` for the
  image to edit);
- `prompt` is what was typed and `model_prompt` what the model received. The
  model prompt names each image by number and adds each bound set's profile
  `prompt` verbatim. For the request above, with a three-face character and an
  outfit described as "a long green wool coat", FLUX.2 klein receives `she
  reads in a cafe. Use the person from images 1, 2 and 3 and the clothing from
  image 4. The person: tall, short dark hair, round glasses. The clothing: a
  long green wool coat.` The Remote GPU model, with three slots, receives `...
  Use the person from Pictures 1 and 2 and the clothing from Picture 3. ...`,
  the name its own text encoder gives each image;
- `identity_ref`: `{"reference_set": id, "revision": n}` for a character set,
  or `{"asset_ids": [...]}` for raw identity references.

Every output of an edit with an `identity` reference is scored before it is
saved, and its metadata carries `identity`:

```json
{"reference_set": 7, "revision": 2, "similarity": 0.58, "threshold": 0.45,
 "threshold_source": "profile", "passes": true, "near_copy": false}
```

A character set is scored as `POST /api/reference-sets/{id}/identity/score`
does, against the mean of its usable references and the profile's
`identity_min`. Raw asset ids are compared with the first identity asset and
the general bound, and carry `asset_id` instead of the set. `face_identity_min`
overrides the threshold (`threshold_source: "request"`). When no score was
possible the record has a `status` instead (`unavailable`, `no_face`,
`no_usable_references`, `unreadable` or `error`) and a `detail`. A failed or
missing check is a job warning, never a failure, and nothing is regenerated.
The score has the limits described under
[Kinds and profiles](#kinds-and-profiles): it compares faces only, and a
similar-looking stranger can pass.

## Following and waiting

```
GET /api/jobs/{id}/wait?timeout=30
```

This is a long poll. It answers as soon as the job is `done`, `error` or
`canceled`, or when `timeout` expires, whichever comes first. `timeout` is at
most 60 seconds, so a proxy's idle limit never cuts the request. The answer
has three fields:

- `job`: the full job record, including `status`, `progress`, `message`,
  `error`, `tip` and `params`.
- `settled`: false means the timeout came first, so wait again.
- `assets`: every output the job saved. For a failed batch, this includes the
  images saved before the failure.

Other job routes:

| Route | Purpose |
| --- | --- |
| `GET /api/jobs?status=queued&limit=100` | Recent jobs, newest first |
| `GET /api/jobs/{id}` | One job |
| `GET /api/jobs/eta` | Remaining time per lane, with honest `estimating` states |
| `POST /api/jobs/{id}/cancel` | Cancel a queued or running job; `changed` says whether anything stopped |
| `POST /api/jobs/{id}/skip` | Skip the current item of a running batch |
| `POST /api/jobs/{id}/front` | Move a queued job to the front |
| `POST /api/jobs/{id}/rerun?reseed=false` | Run the same params again; with `reseed=true`, run with a new seed |

## Assets

**Import.** `POST /api/assets/import` takes a multipart upload.

| Field | Meaning |
| --- | --- |
| `file` | The image (required). |
| `role` | `source` (the default) or `mask`. A mask is stored single-channel, where white means change, and must not be empty. |
| `tags` | Comma-separated tags (optional). |
| `collection_id` | Also add the asset to this collection (optional). |

The file is re-encoded as PNG. Transparency and orientation are kept. EXIF,
location and any other embedded metadata are dropped. The response is the new
asset.

**Download.** `GET /api/assets/{id}/file` returns the original bytes. Add
`?download=true` to get it as an attachment with its file name.

**List and search.** `GET /api/assets` filters by `q` (prompt, tags and
caption), `kind`, `generator` (a prefix), `exclude_generator` (exact),
`favorite`, `min_rating`, `since_days`, `collection_id` and `has_findings`
(the latest result of some [check](#evaluations-and-corrections) is a warning
or failure, measured or estimated), ordered by `sort`:
`newest` (the default), `oldest`, `rating`, `favorite`, `used` or
`recently_used`. Every page returns `next_cursor`, which is `null` on the last
page. Send it back as `cursor`, with the same filters and `sort`, to get the
next page:

```bash
curl -s "$BASE/api/assets?sort=rating&limit=100"
# → {"items": [...], "total": 4210, "next_cursor": "WyJyYXRpbmciLDAsMTIzNF0", ...}
curl -s "$BASE/api/assets?sort=rating&limit=100&cursor=WyJyYXRpbmciLDAsMTIzNF0"
# → {"items": [...], "total": null, "next_cursor": "...", ...}
```

A cursor marks a position in the order, so assets added or trashed while a
client pages through neither repeat nor go missing. `offset` still works but
shifts when the library changes. A cursor is opaque: one that is malformed,
was issued for another `sort`, or is sent with `offset` is a 400 that says
which. `total` is counted only on a page requested without a cursor.
`GET /api/assets/trash` pages the same way. `semantic=true` ranks by meaning
and pages by `offset` only.

The other asset routes:

| Route | Purpose |
| --- | --- |
| `GET /api/assets?q=&kind=&generator=&collection_id=&sort=newest&limit=&cursor=` | Search the gallery, as above (`semantic=true` ranks by meaning when embeddings are available) |
| `GET /api/assets/{id}` | One asset, with its generation metadata (`meta`) |
| `POST /api/assets/export` | `{"ids": [...]}` returns a ZIP with a library manifest; privacy settings apply |
| `GET /api/assets/view?ids=907,908&max_px=768` | One image downsized (JPEG, or PNG when transparent), or 2 to 24 as a contact sheet labelled by asset id; `X-Brush-Cells` maps each cell's box to its asset id. The MCP `view_assets` tool returns the same picture |
| `POST /api/assets/{id}/transform` | `{crop: [x0, y0, x1, y1] fractions, rotate: 0/90/180/270 clockwise, flip: horizontal/vertical, resize: {max_px} or {width, height}}`, applied in that order, writes a new asset whose `meta.post` names the source; returns `{asset, source_asset_id, applied}`. A no-op is a 400 |
| `DELETE /api/assets/{id}` | Move to trash |
| `POST /api/assets/bulk-delete` | Move many to trash |
| `POST /api/assets/restore` | Restore from trash |
| `POST /api/assets/{id}/tags` | Set tags |
| `POST /api/assets/{id}/favorite` | Set favourite |
| `POST /api/assets/{id}/rating` | Set rating |
| `GET /api/collections`, `POST /api/collections` | List or create collections |
| `POST /api/collections/{id}/add` | Add assets to a collection |

## Variant Sets

A Variant Set takes one to three approved source images. It expands named axes
into every combination, renders one instruction template per combination, and
runs each combination as an ordinary job of an existing kind, usually
`image_edit`. It then applies deterministic finishing, validates every output,
and keeps the result as one durable, exportable object.

### A recipe

```json
{
  "sources": [41],
  "content": {"colour": {"slate": "a cool slate blue", "moss": "a muted moss green"}},
  "seed": {"mode": "fixed", "value": 1234},
  "stages": [{
    "name": "Colourways",
    "operation": "image_edit",
    "axes": [
      {"name": "colour", "values": ["slate", "moss"]},
      {"name": "angle", "values": ["front", "side"]}
    ],
    "prompt": "Recolour the object in {{colour}}, seen from the {{angle}}",
    "params": {"quality": "High"},
    "value_params": {"angle": {"side": {"guidance": 3.5}}},
    "finishing": [
      {"processor": "background_removal"},
      {"processor": "resize", "width": 1024, "height": 1024, "mode": "contain",
       "background": "transparent"}
    ],
    "validation": {"format": "PNG", "width": 1024, "height": 1024,
                   "alpha": "required", "corners_transparent": true},
    "naming": {"template": "{{colour}}/{{angle}}", "prefix": "catalogue/"}
  }]
}
```

The recipe fields, in order:

- **`sources`**: the asset ids the first stage edits. The operation decides how
  many: `image_edit` takes 1 to 3, and most others take 1.
- **`axes`**: named lists of values. Every combination of every axis becomes
  one variant, in a stable order. Values must be unique after normalisation;
  `Red` and `red` collide. The cap on combinations is `VARIANT_MAX_COMBINATIONS`
  (1000 by default). A recipe over the cap is refused, never truncated.
- **Templates**: `{{axis}}` renders the value, or its `content` text when there
  is one. `{{axis.value}}` renders the raw value. An unknown placeholder is an
  error, and so is a malformed one or one naming a later stage's axis.
- **`params`**: settings of the operation, validated like `POST /api/jobs`.
  The set supplies these itself, so they are refused here: `prompt`,
  `negative_prompt`, `seed`, `seed_mode`, `batch`, `combinatorial` and
  `finish_steps`. Use the stage's own `finishing` list instead of
  `finish_steps`.
- **`value_params`**: `axis → value → {setting: value}`, for what one axis
  value changes. Two axes that set the same setting for the same combination
  are refused.
- **`seed`**:
  - `fixed`: every variant shares one seed, so two variants differ only in
    what their axes change.
  - `per_variant`: each variant gets its own seed, derived from its key. It is
    stable across retries.
  - `-1`: resolved once at creation and recorded in the snapshot.
- **`masks`** and **`mask`**: the recipe declares
  `"masks": {"region": {"asset_id": 55}}`, and an `inpaint` or `inpaint_remote` stage names it with
  `"mask": "region"`. Make masks with `POST /api/assets/import` (`role=mask`),
  the `matte` tool (`mode: mask` or `inverse_mask`), or the `region_mask` tool.
- **Stages**: a recipe has 1 to 4 stages. Stage 2 onward runs on each output
  of the previous stage, and its axes multiply. A stage may also name up to two
  `references` (asset ids) as extra inputs for `image_edit`. When a parent
  fails, its descendants are `blocked`, not lost. Retrying the parent releases
  them.
- **`naming`**: deterministic archive paths. Placeholders are the axes plus
  `{{_index}}`, `{{_key}}` and `{{_stage}}`. Names are sanitised and checked
  for collisions before anything is queued. `prefix` is put in front of every
  name exactly as written, so end it with `/` for a folder (`catalogue/`) or
  with `-` for a name prefix.

### Preset stages

A stage can run a studio preset instead of naming an operation and settings:

```json
{"stages": [{"preset": {"id": "custom/watercolor", "revision": 2},
             "prompt": "a {{pose}} fox",
             "axes": [{"name": "pose", "values": ["sitting", "running"]}]}]}
```

The set resolves the preset once, with the same resolver a single run uses,
and writes the result into the stage: the kind it runs, the preset's settings
and adapters as `params`, its composed prompt (the stage prompt fills
`{{prompt}}` as written, so axis placeholders survive), its finishing and its
validation policy. Omit `revision` for the latest; the snapshot pins the
revision and definition hash it used, so a later preset edit never changes an
existing set. Explicit stage `params`, `value_params`, a non-empty `finishing`
and a non-empty `validation` override the preset's. Preview lists each preset
stage under `presets` with its pinned revision, target and readiness. A preset
that runs on the Remote GPU and would receive images needs
`"allow_remote": true` on the stage, or the routing policy's permission to
send inputs.

### Lifecycle

```
POST /api/variant-sets/preview   {"recipe": {...}, "limit": 100}
```

`preview` returns every combination with its effective prompt, seed and output
name, plus collisions, warnings, and an `eta` (`seconds`, `confidence`,
`label`) once three comparable jobs of that kind exist. For example, it warns
about an axis that changes nothing, or a stage that needs the Remote GPU while
it is offline. It creates nothing.

```
POST /api/variant-sets
{"recipe": {...}, "name": "Spring colourways", "request_id": "...",
 "collection": {"mode": "new"}}
```

This creates the set and queues its first stage. You can pass `recipe_id` (a
saved recipe) instead of `recipe`, and `sources` replaces the recipe's
sources, so one saved recipe can run on new material. `collection` takes a
`mode` of `none`, `new` or `existing` (with an `id`). As in the editor, a set
with any stage on the remote device is refused with 503 while no session host
is connected. A
resubmitted `request_id` always returns its existing set.

```
GET /api/variant-sets/{id}/wait?timeout=30&items=true
```

This is a long poll until the set is no longer `active`. It then reports one
of three statuses:

- `complete`: every variant succeeded and passed validation.
- `incomplete`: some variants failed, were invalid or were blocked.
- `canceled`.

`settled: false` means wait again.

Each item carries its `state`, `state_reason`, `values`, `key`, `job_id`,
`asset`, `validation` results and `output_name`. The states are `pending`,
`queued`, `succeeded`, `invalid` (the output failed validation), `failed`,
`canceled` and `blocked`.

| Route | Purpose |
| --- | --- |
| `GET /api/variant-sets?limit=&offset=` | Sets, newest first |
| `GET /api/variant-sets/{id}?items=true` | The set, its frozen `recipe` snapshot and its items |
| `GET /api/variant-sets/{id}/items?stage=&state=&limit=&offset=` | Items, filtered and paged |
| `GET /api/variant-sets/{id}/items/{item_id}` | One item with its job `params` |
| `POST /api/variant-sets/{id}/retry` | Run failed and invalid items again (`{"include_canceled": true}` adds canceled ones). Succeeded items are never touched. |
| `POST /api/variant-sets/{id}/items/{item_id}/rerun` | Run one variant again on purpose. `{"reseed": true}` gives a new seed; `{"cascade": true}` re-runs its descendants too. |
| `POST /api/variant-sets/{id}/cancel` | Stop the remaining work; finished items keep their results |
| `DELETE /api/variant-sets/{id}` | Remove the set record (cancel it first); its images stay in the library |
| `GET /api/variant-sets/{id}/manifest` | The export manifest as JSON |
| `POST /api/variant-sets/{id}/export` | `{"include_intermediate": false}` returns a ZIP of the succeeded outputs under their `output_name` paths, plus `wizards-brush-manifest.json` |
| `GET /api/variant-sets/capabilities` | Operations, finishing processors, validators and limits available here |

The manifest follows the app's privacy setting. With embedded metadata off,
prompts and settings are redacted from it, just as they are from exported
files.

## Sprite sheets and atlases

A finished set's final stage can be exported as a **grid sheet** (equal cells)
or a **packed atlas** (shelf-packed rectangles, optionally trimmed, across one
or more pages). Preview first; nothing is drawn or written:

```http
POST /api/variant-sets/12/sprites/preview
{"mode": "atlas", "trim": true, "padding": 2, "extrude": 1, "max_width": 1024,
 "max_height": 1024, "allow_multiple_pages": true}
```

The answer lists the pages and their sizes, every frame's page and rectangle,
and the frames that are missing. `POST /api/variant-sets/12/sprites` with the
same profile builds the PNG pages and `manifest.json`, checks them (every
rectangle inside its page, none overlapping, every frame cut back out of the
written PNG and compared with its source), zips them and publishes an
**artifact**.

| Profile field | Meaning |
| --- | --- |
| `mode` | `grid` or `atlas` |
| `order` | `set` (the set's own order) or `key` |
| `columns`, `cell_width`, `cell_height` | Grid layout; cells default to the largest frame |
| `fit` | Grid only: `require_match` (refuse other sizes), `pad` (centre unscaled) or `contain` (shrink into a fixed cell). Frames are never stretched |
| `max_width`, `max_height`, `allow_multiple_pages`, `trim` | Atlas layout |
| `padding`, `extrude` | Clear pixels around each rectangle; edge pixels repeated outward (padding must be at least twice the extrusion) |
| `background` | `transparent` or `#rrggbb` |
| `pixel_art` | Nearest-neighbour scaling, never smoothing |
| `pivot`, `durations` | Metadata written to the manifest; durations are never inferred |
| `partial` | Export what exists and list omissions, instead of refusing |

The manifest (`format: wizards-brush/atlas`, `format_version: 1`) records each
frame's stable key, index, asset id, page, `x`/`y`/`w`/`h`, original size and
trim offsets. Coordinates are top-left pixels; rectangles exclude padding and
are never rotated. A missing frame keeps its index in `missing`. With the
metadata privacy setting off, axis labels and the set name are left out.

### Artifacts

An artifact is a typed export output kept in managed storage. It has a MIME
type, size and SHA-256, and stays downloadable until `expires_at` (seven days),
not just for one response:

- `GET /api/artifacts/{id}`: the record
- `GET /api/artifacts/{id}/file`: the bytes (authenticated like every `/api` route; `X-Content-SHA256` header)
- `DELETE /api/artifacts/{id}`: remove it. The assets it was made from are untouched.

MCP: the `export` tool, actions `sprites_preview`, `sprites`, `artifact` and
`fetch` (the bytes as an embedded resource, up to 16 MB).

## Recipes

A Variant Set recipe is a saved definition of axes, templates and stages.
Editing one never changes a set already made from it, because each set keeps
its own snapshot. A saved generation recipe, which runs one ordinary job from
a short form, is a different resource: see [Saved recipes](#saved-recipes).

| Route | Purpose |
| --- | --- |
| `GET /api/variant-recipes` | List recipes |
| `POST /api/variant-recipes` | Create one: `{"name", "description", "recipe"}`. `sources` may be empty; supply them when you create the set. |
| `GET /api/variant-recipes/{id}` | Read one |
| `PUT /api/variant-recipes/{id}` | Replace one |
| `POST /api/variant-recipes/{id}/clone` | Copy one |
| `DELETE /api/variant-recipes/{id}` | Delete one |

## Preset requests and execution plans

`POST /api/jobs` takes a second request form: a preset (or an operation and a
model) plus overrides, instead of a `kind` and its `params`. The two forms
cannot be mixed in one request (`ambiguous_request`); kind-form requests are
unchanged.

```
POST /api/jobs
{
  "preset_id": "custom/storybook",
  "prompt": "a lantern festival",
  "styles": ["watercolor"],
  "settings": {"aspect": "16:9"},
  "inputs": {"images": []},
  "target": "auto",
  "dry_run": true
}
```

| Field | Meaning |
| --- | --- |
| `preset_id`, `revision` | The preset and revision (the head when omitted). |
| `operation`, `model` | Without a preset: `text_to_image`, `image_to_image`, `inpaint`, `outpaint`, `edit`, `control`, `text_to_video`, `image_to_video` or `long_video`, and a model resource id. With a preset, `model` overrides the preset's. |
| `adapters` | Ordered `[{"resource", "strength"}]`; replaces the preset's list, and `[]` means none. |
| `prompt`, `negative_prompt` | The subject the preset's template wraps; the negative replaces the preset's. |
| `styles`, `enhance`, `notes` | The preset's style ids to use; its declared enhancement text on or off; text for a `{{notes}}` placeholder. Without a preset, `style_fragments` (`[{id, text}]`) follow the prompt. |
| `settings` | Explicit overrides, named like the kind's controls. Validated strictly and never clamped. |
| `finish` | Ordered finishing steps; replaces the preset's. |
| `inputs` | `images`, `mask`, `last_frame` and `references`. Only the `edit` operation takes references: asset ids or `{reference_set, revision?, asset_ids?}` per role the preset declares or per semantic role, allocated as in [Editing with references by role](#editing-with-references-by-role). Other operations refuse them. |
| `target`, `allow_remote` | `local`, `remote` or `auto` (default). Auto prefers a ready local target and uses a connected session host only when `allow_remote` is true. Nothing here ever starts or rents hardware. |
| `seed` | Omit for a random seed. |
| `expected_plan_hash` | On submit: the `execution_plan_hash` you previewed. |

**Preparing.** With `dry_run: true` the answer is the execution plan, and
nothing is queued, downloaded, uploaded or started. A random seed is chosen
once here and returned as `seed`; send it back to keep the same request on
every preview. The plan holds:

- the preset revision and its definition hash, the logical operation, and the
  resolved target with the reason it was chosen;
- the persisted job kind it maps to, the model (resource id, revision,
  verification) and the ordered adapters with their status;
- the composed prompt (raw subject, styles, triggers, notes, enhancement
  applied, positive and negative);
- `settings` with each value's origin in `provenance` (`registry_default`,
  `dependent_default`, `preset`, `override`, `runtime`);
- `effective_params`: exactly what the job will store. They come from the same
  builders `POST /api/jobs` uses, and every value the builder changed is listed
  in `normalized`: quality overriding steps, an aspect overriding a size,
  batch capped by the pixel budget, speed-mode recipes;
- inputs with content hashes, the seed and per-item seeds, ordered finishing
  and the validation policy;
- `readiness` (`ready`, `blockers`, `actions`), `warnings`, and
  `capability_revision`;
- `hashes`: `creative_request_hash` (what is asked: operation, resources,
  prompts, settings, inputs, seed and finishing, never the target or ids),
  `execution_plan_hash` (that request on a concrete target, kind and slot,
  with the effective params and capabilities), and `material_hash` (the
  execution hash without capabilities).

Validity and readiness are separate. A malformed or invalid request is a 400
naming the field (`settings.guidance`, `styles.1`,
`inputs.references.character`). A valid plan that cannot run yet comes back
with `ready: false` and blockers such as `resource_not_ready`,
`target_unavailable`, `access_required`, `incompatible_resource` (an adapter
for another model family, kept in the plan with `status: blocked`),
`adapters_unsupported_for_model` (the model's pipeline does not take user
adapters, on either device, so they are refused instead of dropped) or `remote_not_allowed`. No model is
ever substituted to make a plan runnable.

**Submitting.** The same body without `dry_run` resolves the request again and
queues an ordinary job of the plan's kind, with exactly its effective params:

- A `request_id` already used for the same request returns that job
  (`duplicate: true`), even if capabilities changed since. Used for a
  different request, it is 409 `request_conflict`.
- With `expected_plan_hash`, a submission whose fresh plan would run
  differently is 409 `plan_stale`, with `state.changes` listing what changed
  when the preview is still known to this server. A capability change that
  changes nothing about what runs is not stale.
- A plan that is not ready creates no job: 503 (retryable) for an offline
  target or a missing download, 409 otherwise.
- When the job starts, its plan is checked once more. If the model slot now
  serves a different model, an adapter file moved or changed, or the session
  host is a different build, the job fails as `plan_stale` without
  running. The runtime that executed it (app and library versions, or the
  host build) is recorded on the job.

`GET /api/jobs/{id}` shows `plan_id`; `GET /api/plans/{id}` returns the plan and
the request that produced it.

**Replaying.** `POST /api/jobs/{id}/replay` with `{"mode": "exact"}` queues the
stored plan again, with the same resources and seed, or answers 409
`replay_resource_unavailable` naming what is gone. It never runs a substitute.
`{"mode": "latest"}` resolves the original request against the preset's
current revision and today's resources, which is a new plan. A job made the
kind-based way has no plan and answers `legacy_unverified`; `rerun` still
queues its stored params. The same plan and seed are controlled inputs, not a
promise of identical pixels on different hardware or kernels.

## Targets and routing

`GET /api/targets` describes where work can run, read-only and without asking
any provider: a capability report for this machine and one for the Remote GPU
(identity, hardware with a `confidence` of `measured`, `advertised` or
`unknown`, the operations and kinds offered, configured model slots and
whether each is installed, adapter support, finishing processors, runtime
versions, the observation time), the routing `policy`, and a
`capability_revision`. `/api/system` carries the same revision; when it
changes, the controls a client shows may have changed.

`PUT /api/targets/policy` changes the policy:

| Setting | Default | Meaning |
| --- | --- | --- |
| `remote_enabled` | `true` | Any remote target at all. Off refuses even an explicit `target: "remote"` (`remote_disabled`). |
| `auto_may_use_remote` | `false` | Whether `auto` may route to a connected session host when this machine cannot run a request. A request can allow it for itself with `allow_remote`. |
| `send_inputs_to_remote` | `false` | Whether a request's images, masks and references may be sent to a session host without that request setting `allow_remote` (`input_transfer_not_allowed` otherwise). |

Auto prefers a ready local target, then a connected remote one it is allowed
to use, and records the reason in the plan. It never changes the model,
adapters or settings to fit a device, and nothing on the resolve or generate
path starts or rents hardware.

A plan's `readiness.state` is `ready`, `needs_resources` (a first download or
import), `needs_check` (hardware not measured yet, an adapter that could not be
matched, or a memory estimate that looks tight) or `blocked`. Only `ready`
claims the plan runs as is; `submittable` is true for all but `blocked`. A
memory estimate is advisory, as it is for the loader, which waits for memory
before it gives up; it never shrinks a request.

## Studio presets

A studio preset is a named, versioned creative setup: a model and ordered
adapters by resource id, prompt fragments, settings defaults, ordered
finishing, reference roles and a validation policy. The schema and its
vocabulary are in [studio contracts](studio-contracts.md). Curated presets
ship with the app; custom ones are saved here, by a person or an AI client,
and both share one schema. `origin` says who owns a preset, never how good it
is: a preset an AI saved is `custom`, and `client` records who saved it.

| Route | Purpose |
| --- | --- |
| `GET /api/studio/presets` | The catalogue, head revisions by name. `include_archived`, `origin`, `tag`, `q` filter it. |
| `POST /api/studio/presets` | Save a new custom preset (the definition is the body). It starts at revision 1; `id` is derived from the name when omitted, and the `curated/` namespace is reserved. |
| `GET /api/studio/presets/{id}` | One preset, its head revision or `?revision=N`. |
| `PUT /api/studio/presets/{id}` | `{"definition", "base_revision", "on_conflict"}`: save an edit as the next revision. |
| `GET /api/studio/presets/{id}/revisions` | Every revision, oldest first. |
| `POST /api/studio/presets/{id}/clone` | Copy a revision (`{"revision", "name", "id"}`, all optional) into a new custom preset. |
| `POST /api/studio/presets/{id}/archive`, `.../unarchive` | Leave or return to the catalogue. |

Revisions never change once written:

- **Every save is a new revision**, made from the revision you say you started
  from. A save whose `base_revision` is not the head is a 409
  `revision_conflict` naming the current revision; with `"on_conflict":
  "copy"` your version is saved as a new custom preset instead, so neither
  version is lost. A save that changes nothing writes no revision.
- **Curated presets are immutable.** Saving an edit to one creates a custom
  copy, and the response's `cloned_from` names the source revision. The copy
  does not inherit the curated evaluation evidence.
- **Archive, never delete.** An archived preset leaves the catalogue, but
  every revision stays readable by id and number, so jobs and Variant Set
  snapshots that name one keep resolving.

Storage checks the schema only. A preset whose model is not installed here,
or needs a larger device, still saves: readiness is a separate question,
answered when the preset is resolved.

## Reference sets

A reference set is a named, ordered collection of gallery assets grouped by
role: a character, a product, a style or any other subject. Each entry may
carry a mask painted on that asset (the same size as it) and a short note. A
set is reference material only. It is not training data, and no model is
promised to preserve an identity.

```http
POST /api/reference-sets
{"name": "Mara", "definition": {
  "notes": "red scarf, freckles",
  "roles": [{"role": "character", "label": "Mara",
             "entries": [{"asset_id": 41}, {"asset_id": 42, "mask_id": 57, "note": "profile"}]}],
  "representatives": [41]}}
```

Every save is a new immutable revision. `PUT /api/reference-sets/{id}` takes
`{definition, base_revision}` and answers `409 revision_conflict` when someone
saved after the revision you edited, so nothing is overwritten silently.
`GET /api/reference-sets/{id}?revision=N` reads any revision; archiving
(`POST .../archive`) hides a set from pickers but keeps every revision
readable.

A preset role can bind a set (`references[].reference_set`), and a preset
request can fill a role from a set:

```json
{"preset_id": "custom/character-scene", "prompt": "she reads in a cafe",
 "inputs": {"reference_sets": {"character": {"id": 3}}}}
```

Omit `revision` for the latest. The plan records the revision it used under
`plan.inputs.reference_sets`, and the job runs those exact assets: editing the
set afterwards never changes work already queued. A role takes asset ids or a
set, never both (`ambiguous_request`). A set with more or fewer references
than the role accepts is refused, never trimmed. When the role has
`notes_in_prompt` and the request sends no `notes`, the set's notes fill
`{{notes}}`.

### Kinds and profiles

`kind` is set on create and never changes. `generic`, the default, is every
set made before kinds existed: any role names, no profile. The profile kinds
are `character`, `outfit`, `style` and `scene`. They take only the roles
`identity`, `outfit`, `pose`, `scene` and `style`, and each needs its own role:
a character needs `identity`, an outfit `outfit`, a style `style`, a scene
`scene`. Only a character holds `identity`, and a character holds no `outfit`:
who someone is and what they wear are separate sets. Within a role the first
entries are the canonical ones; a consumer that takes N images takes the
first N. `GET /api/reference-sets?kind=character` lists one kind.

### List summaries

Each summary in `GET /api/reference-sets` is enough to draw a card, so a client
need not read every set:

| Field | Meaning |
| --- | --- |
| `portrait_asset_id` | The first entry of the set's own role (`identity`, `outfit`, `style`, `scene`; for `generic`, its first role), or `null` when that asset is in the trash |
| `character` | For an outfit, `{id, name, archived}` of the character its profile names, even when that character is archived or filtered out of the list; otherwise `null` |
| `counts` | `{references}`, the entries in that role. A character also has `outfits`, its live (not archived) outfits; the key is absent for other kinds |
| `health` | Characters only: `{state, usable, total, outliers}` |

`health` is computed from face scans already cached in the local database, with
the statistics of `GET .../identity`, and the list never scans an image. `state`
is `ok` (every reference usable and none an outlier), `review` (some reference
is unusable, an outlier, or alone), `no_face` (no usable reference) or `unknown`
(some reference has no cached scan yet; `usable` and `outliers` are then 0).
Reading `GET /api/reference-sets/{id}/identity` caches the scans, so the next
list answers without `unknown`.

A profile kind may carry `definition.profile`, which is part of the revision
and its digest:

| Field | Meaning |
| --- | --- |
| `prompt` | How to describe the subject to an image model, up to 600 characters |
| `adapters` | `[{resource, family, scale, trigger}]`: trained adapters by resource id (`local:sha256:...`, `hf:...`), never a file path |
| `identity_min` | Character only: the face similarity a match must reach. Absent means the general bound, 0.363 |
| `character` | Outfit only: the id of the live character set this outfit belongs to |

Views carry `kind` and `adapters: [{resource, status}]`, where `status` is
`ok`, `missing` (not installed in the LoRA library here) or `not_adapter`. A
missing adapter never makes a set unreadable. An edit that binds the set adds
its `prompt` to the model prompt (see
[Editing with references by role](#editing-with-references-by-role)); nothing
applies the adapters yet.

```http
POST /api/reference-sets
{"name": "Courier", "kind": "character", "definition": {
  "roles": [{"role": "identity", "entries": [{"asset_id": 41}, {"asset_id": 42}, {"asset_id": 43}]}],
  "profile": {"prompt": "tall, short dark hair, round glasses", "identity_min": 0.45}}}

GET /api/reference-sets/7/identity
# → {"id": 7, "revision": 1, "threshold": {"value": 0.45, "source": "profile"},
#    "entries": [{"asset_id": 41, "status": "ok", "face_count": 1, "face_px": 212.0, ...}, ...],
#    "usable": 3, "agreement": {"leave_one_out": [{"asset_id": 41, "similarity": 0.71}, ...],
#    "leave_one_out_distribution": {...}, "pairwise_distribution": {...}}, "outliers": []}

POST /api/reference-sets/7/identity/score
{"asset_ids": [88, 89]}
# → {"threshold": {...}, "usable": 3, "scores": [{"asset_id": 88, "status": "ok",
#    "similarity": 0.62, "nearest_reference": 42, "nearest_similarity": 0.66,
#    "near_copy": false, "passes": true}, ...]}
```

`GET /api/reference-sets/{id}/identity` reads the `identity` entries of a
character set (any revision with `?revision=N`). Each entry has a `status`:
`ok`, `no_face`, `multiple_faces`, `too_small` (under 48 px) or `unreadable`.
Only `ok` entries are used. With two or more, `agreement` gives each
reference's similarity to the others and the distributions, and `outliers`
names references that disagree with the rest. `POST .../identity/score`
(`{asset_ids, revision}`, up to 32 ids) scores each asset's strongest face
against the mean of the usable references. `near_copy` marks a face closer to
one reference than any two references are to each other. `passes` compares
`similarity` with `identity_min`, or with the general bound. Both routes refuse
a set that is not a character (`400 not_a_character`), and scoring needs at
least one usable reference (`400 no_usable_references`). Without OpenCV they
answer 503.

The score compares faces only. It says nothing about hair, body, clothing or
style, and a similar-looking stranger can pass. The general bound is OpenCV's
published one for its face model, not a value measured for any character.
The first read of an image detects and embeds its face on the CPU and can take
seconds; the result is cached in the local database per asset. The embeddings
themselves are never returned by any route, exported or written into images.

### Training a character adapter

A character set can train a LoRA adapter for FLUX.2 klein 4B on this
machine's GPU or on the connected session host. The adapter is trained on the undistilled
`FLUX.2-klein-base-4B` (fetched once, about 7.8 GB) and applied to the
distilled klein model the app generates with. See [training](training.md) for
what a run does and what it costs.

```http
POST /api/reference-sets/7/training/plan
{"settings": {"steps": 1000, "rank": 32, "resolution": 768}, "captions": false}
# → {"ready": true, "problems": [], "trigger": "zqcourier", "dataset": {"counts":
#    {"references": 14, "train": 10, "holdout": 3, "rejected": 1, "upscaled": 0},
#    "items": [{"asset_id": 41, "role": "train", "framing": "close_up",
#    "crop": [0, 96, 1024, 1024], "bucket": [768, 768]}, ...]},
#    "fit": {"fits": true, "peak_vram_gb": ...}, "estimate_minutes": ..., ...}

POST /api/reference-sets/7/training
{"settings": {"steps": 1000}, "captions": {"41": "A woman in a red coat on a bridge."},
 "request_id": "a2f1c9d6e0b84c3f"}
# → the run view: {"id": 3, "status": "queued", "job": {"id": 120, ...}, ...}

GET /api/training-runs/3
POST /api/training-runs/3/resume
{"device": "remote"}
DELETE /api/training-runs/3?detach=false
```

`plan` is a dry run and writes nothing. It reads the set's `identity` entries
and reports, per asset, whether it trains, is held out for evaluation (never
trained on) or is rejected, with the reason: no face, more than one face, a
near duplicate of an earlier entry, a face that disagrees with the rest of the
set, or too small (an image that would need enlarging more than 2x for the
chosen resolution). About a fifth of the rest is held out across the framings
present, and references whose faces are near-identical (one photograph
re-exported or cropped) stay together on one side. Training needs at least 8
references to train and 2 to hold out. `"captions": true`
also writes the captions now (Florence-2 on the CPU, seconds per image);
otherwise the run writes them before training. Captions describe clothing,
setting and light, drop hair, eye, skin and age words, and name the person
with the trigger. `problems` names anything that stops a run, and a setting
that does not fit the card is refused with settings that would.

`settings` is strict: `steps` (50-6000), `rank` (8, 16, 32, 64),
`learning_rate`, `resolution` (512, 768, 1024), `checkpoint_every`, `seed`,
`trigger` (lower-case letters and digits; derived from the set name when
empty) and `holdout_share` (0.1-0.4). Every value is stored on the run.

Creating a run freezes the plan (asset ids, content hashes, crops, captions,
split; no file paths) and queues one `adapter_train` job on the local lane,
answered `409 busy` while another run of the same set is queued or running.
Progress, the probe previews and cancel are that job's: `POST
/api/jobs/{job_id}/cancel` stops it at the next step and keeps the last
checkpoint. `POST /api/training-runs/{id}/resume` (or a rerun of the job)
continues from what the run saved; a run whose references changed since it
was planned fails and must be planned again.

`device` on `plan`, create and resume is `local` (default) or `remote`. A
remote run trains on the connected session host: `plan` judges that host's
card and does not need the klein model downloaded here, create and resume are
`503 remote_offline` (field `device`) while no host can take it, and resume
without a body continues on the device of the run's last job. The host gets
the train and held-out images (uploaded by content), the plan's decisions
about them and the settings, never a face embedding; the run row here mirrors
its phase, checkpoints, captions and evaluation while the job's progress is
the host's, and the chosen adapter is downloaded and attached here as a local
run's is. The run view's `device` says where its last job ran, and
`metrics.restarts` lists every time training started again from step 0
because its state was on another device or the host no longer had it. See
[training](training.md#on-a-session-host).

A run's `status` is its phase (`queued`, `preparing`, `caching`, `training`,
`evaluating`, `attaching`, `done`), `failed`, `canceled`, or `interrupted`
when an unfinished run has no live job (after a restart). `evaluation` holds
every probe score, labelled `automated estimate`: the held-out face likeness
of the model without the adapter (`baseline`), of each checkpoint at scale 1,
and of the chosen checkpoint at 0.75, 1 and 1.25. A checkpoint whose probes
stop following their prompts (framing or variety) or mostly reproduce one
training photo is not chosen, and loss is never used to choose. The choice is
then confirmed on fresh seeds against the baseline (`evaluation.confirmation`:
paired `gain`, `t`, `passes`). When it passes, the adapter is copied into the
LoRA library (`trained/`), registered as a resource, and added to the
profile's `adapters` with its family, trigger and measured scale as a new
revision of the set; otherwise the run fails and nothing is attached. The job
holds the local GPU for the whole run, so other local jobs wait.

A finished run keeps only its attached adapter; its crops, caches, probes and
checkpoints are deleted. `DELETE /api/training-runs/{id}` removes a run with
its files and adapter, answering `409 attached` (naming the character) while
the adapter is on a profile unless `detach=true`. Purging a reference photo
removes the working files of the runs planned from it; such a run answers
`409 files_removed` to resume.
`GET /api/training-runs?reference_set=7` lists a set's runs.

## Canvas

A canvas project is a layered document over gallery assets. Layers are listed
bottom first; each points at an image (`asset_id`) and optionally a mask the
same size as that image (`mask_id`, white keeps). The transform places it: the
image is scaled by `scale_x`/`scale_y`, its top-left lands at `x`, `y` in
canvas pixels (origin top-left), and it is rotated by `rotation` degrees
clockwise about the centre of that scaled box, as CSS `rotate()` does.
`opacity` multiplies alpha; `blend_mode` is `normal`, `multiply` or `screen`.

```http
POST /api/canvas
{"name": "Poster", "document": {"schema_version": 1, "width": 1024, "height": 1024,
  "color_space": "srgb", "background": "transparent",
  "layers": [{"id": "bg", "asset_id": 41},
             {"id": "logo", "asset_id": 57, "mask_id": 58,
              "transform": {"x": 640, "y": 80, "scale_x": 0.5, "scale_y": 0.5, "rotation": 12},
              "opacity": 0.9, "blend_mode": "normal"}]}}
```

Assets are only referenced: editing never changes a gallery file, and
`DELETE /api/canvas/{id}` never deletes one. `PUT /api/canvas/{id}` takes
`{document, base_revision}` and answers `409 revision_conflict` when another
client saved first, so an autosave and an agent cannot overwrite each other.
Repeating the save that wrote the head returns that head, so a lost reply is safe
to retry.
Every revision stays readable with `?revision=N`. A layer whose asset was
trashed or purged stays as a placeholder and is listed under `missing`;
restoring the asset from the trash brings it back.

`POST /api/canvas/{id}/flatten` renders a revision with the server's renderer
into a new gallery PNG whose metadata names the project and revision (the
document is unchanged). It refuses with `missing_sources` while a source is
missing, unless `allow_missing` is set.

To edit part of a document, `POST /api/canvas/{id}/edit-inputs` with a
`layer_id` (or none, to flatten first) and an optional `mask_id` returns the
`inputs` for an ordinary `POST /api/jobs` request. When the job is done,
`POST /api/canvas/{id}/layers` with `{base_revision, job_id, from_layer}` puts
its output on top in that layer's place and records the lineage.

## Sessions

A session records a conversation over images as a tree of turns. A turn holds
the person's words (`text`), a structured `intent`, the `state` carried after
it, the jobs it ran and the outputs the person kept. Going back is a new turn
whose `parent_id` is an earlier turn; nothing in a turn changes after its jobs
are submitted except its selection. A turn either sends its own `jobs`, and
the server records `intent` as sent, or sends `"compile": true` and the server
derives the jobs from the intent and the turn's state (see
[Compiled turns](#compiled-turns)).

```http
POST /api/sessions
{"title": "Knight character"}
→ {"id": 7, "head_turn_id": null, "turns": [], ...}

POST /api/sessions/7/turns
{"parent_id": null, "text": "A knight in silver armour",
 "intent": {"operation": "generate", "references": {"identity": [41]}},
 "state": {"settings": {"aspect": "3:4"}},
 "jobs": [{"kind": "image_edit", "params": {"prompt": "a knight in silver armour"},
           "inputs": {"images": [41]}}],
 "request_id": "knight-turn-000000000001"}
→ {"id": 12, "group_id": "turn-5f0c...", "status": "queued", "jobs": [{"id": 98, ...}],
   "state": {"references": {"identity": [41]}, "settings": {"aspect": "3:4"}}, ...}

POST /api/sessions/7/turns
{"parent_id": 12, "text": "Same character and outfit, six more",
 "intent": {"operation": "variations", "target": 57, "count": 6, "keep": ["identity"]},
 "jobs": [{"kind": "image_colab", "params": {"prompt": "a knight, new pose", "batch": 6}}]}
```

Each entry of `jobs` is a `POST /api/jobs` body in its kind form (`kind`,
`params`, `inputs`, optionally `composition`) and is validated the same way.
Every job is checked before any is created; a refusal names its index, as in
`jobs[1].params.promt`. A turn with no jobs records a note or a decision point.
The jobs are ordinary jobs under the turn's `group_id`, and the turn becomes the
session's head. Resending a `request_id` returns the turn it made
(`duplicate: true`) and creates nothing.

**State.** A turn's state is its parent's, with the turn's changes laid over
it. `references` and `settings` are handled per role and per key:

- a role or key the turn does not mention is inherited;
- a value replaces it, from `intent.references` or `state.references` and
  `state.settings`;
- `null` in `state.references` or `state.settings` clears it.

Reference roles are `identity`, `outfit`, `pose`, `scene`, `style`, `lighting`,
`composition` and `base`. A role is a list of live image asset ids or
a [set binding](#editing-with-references-by-role). The state pins the set's
current revision when omitted and inherits any ordered `asset_ids` selection.
A role listed in `intent.keep` cannot also be
replaced or cleared by the same turn, and an empty list is refused, so every
request has one meaning. "Keep the character" is answerable from the parent's
stored state.

| Route | Purpose |
| --- | --- |
| `GET /api/sessions?limit=50&offset=0` | Newest activity first, each with a `cover` asset and `turn_count`; `next_offset` pages |
| `GET /api/sessions/intent-schema` | The intent's JSON Schema, the roles, the operations, the settings the compiler reads and its refusal codes |
| `GET /api/sessions/{id}` | The session and a summary of every turn, with `children` and `status` |
| `PATCH /api/sessions/{id}` | `title`, `archived`, or `head_turn_id` to move to another turn |
| `DELETE /api/sessions/{id}` | Archive it; turns, jobs and assets are kept |
| `GET /api/sessions/{id}/turns/{turn_id}` | The whole turn: `jobs`, `outputs`, `selected`, `children`, `missing` |
| `PUT /api/sessions/{id}/turns/{turn_id}/selection` | `{"asset_ids": [...]}`, outputs of this turn, in order |

A turn's `status` is `empty`, `queued`, `running`, `done`, `failed`, `partial`
or `canceled`, derived from its jobs. A `target` or reference asset must be
live when the turn is made. If it is trashed later, or an output is, the turn
lists it under `missing` and keeps working.

To follow a turn live, use the job ids it returned with the job WebSocket or
`GET /api/jobs/{id}/wait`. Progress events carry the job id, `asset` events
carry `job_id`, and terminal job events also carry the turn's `group_id`.

### Compiled turns

With `"compile": true` a turn sends no `jobs`: the server works them out from
`intent` and the state the turn leaves behind, with no language model and no
reading of free text. Sending both is `400 ambiguous_request`. The jobs are
judged and created exactly as sent jobs are. The answer is the ordinary turn
plus `compiled`, which is stored on the turn: reading the turn later, or
resending its `request_id`, returns the same `compiled` without compiling
again. Add `"dry_run": true` to see what would happen: nothing is stored or
queued, and the answer is `{"dry_run": true, "state": ..., "compiled": ...}`.

`compiled` holds:

- `jobs`: the `POST /api/jobs` kind-form bodies that ran (`kind`, `params`, `inputs`);
- `images` and `job_count`: how many images and jobs those bodies make once a
  `combinatorial` prompt fans out into one batch-1 job per combination. With
  such a prompt, `intent.count` is listed in `unused`;
- `backend` (`local` or `remote`) and `backend_reason`, one sentence;
- `prompt`: `{text, source}`, where `source` is `intent.prompt`, `text`,
  `target`, `ancestor` or `none`;
- `reference_plan` and `model_prompt` when the job is an edit with references,
  as the job records them;
- `decisions`: `[{code, message}]`, every choice that is not obvious, in order;
- `unused`: `[{field, reason}]`, everything in the intent or state the chosen
  kind cannot take. Nothing is dropped without being listed here.

The rules:

| `intent.operation` | Runs | Inputs |
| --- | --- | --- |
| `generate`, no image role bound | text to image (`image_local`, `image_colab`) | none; `count` is `batch` |
| `generate`, an image role bound | reference edit (`image_edit_local`, `image_edit`) | the bound roles, no base image |
| `edit` | reference edit | `target` as the image to edit, plus the bound roles |
| `variations` | reference edit; text to image when nothing is kept | the kept roles, and roles this turn binds |
| `inpaint` | `inpaint`, `inpaint_remote` | `target` and `intent.mask` |
| `outpaint` | `outpaint` | `target` |
| `upscale` | `upscale` | `target` |
| `remove_background` | `matte` | `target` |
| `other` | refused, `400 not_compilable` | send `jobs` instead |

- **Image roles** are `identity`, `outfit`, `pose`, `scene` and `style`.
  `lighting`, `composition` and `base` in the state go to `unused`: no edit
  model takes those images. The image to edit is always `intent.target`.
- **Variations.** A kept role that is bound uses its binding; a kept role
  with nothing bound uses `target` for that role (`<role>_from_target`). Bound
  roles that are neither kept nor bound by this turn are not sent
  (`roles_not_kept`) and stay in the state. The target is never sent as the
  image to edit (`target_not_base`): edit models keep the base image's
  composition, so six edits of one photograph come back as six near copies of
  it. What is kept reaches the model as references and each image gets its own
  seed.
- **Prompt.** `intent.prompt`, else the turn's `text`. A `variations` turn
  does not use its text, which asks for the variations rather than describing
  a picture: it reuses the prompt of the job that made `target` (or of the
  turn that job ran under), else the nearest earlier turn's. The prompt is
  not put in the state; it is recorded in `compiled.prompt`, which is where
  later turns find it. `generate`, `edit` and `variations` with no prompt
  anywhere are `400 missing_input` on `intent.prompt`.
- **Backend.** Set `state.settings.backend` to `local` or `remote` to pick
  the device. Among the edit kinds that can run there, the compiler prefers
  one offering the requested `state.settings.model_variant`. This includes
  generation and variations with image references. Next it prefers a kind
  that takes the character's attached adapter, then the device's default
  kind. A kind that moves devices gets `params.device` and a `device_local`
  or `device_remote` decision. If nothing can run there, the error is
  `remote_offline` or `unavailable` (503) on `state.settings.backend`. Without it,
  each kind runs on its default device when that is available (the local kind
  first), else on the other device if it can run there, else `503 unavailable`.
- **Count.** A kind with a `batch` setting gets `batch: count`; one without
  (`image_edit`, `inpaint_remote`) gets `count` jobs (`one_job_per_image`),
  with consecutive seeds when `state.settings.seed` is fixed. Tools make one
  image, so `count` above 1 is `400` on `intent.count`.
- **Settings.** Every other key in `state.settings` that is a setting of the
  chosen kind is passed as a param and validated strictly, as `POST /api/jobs`
  does; a bad value is refused naming `state.settings.<key>`. Keys the kind
  does not have go to `unused`, as do `prompt` and `batch`, which come from
  the intent.
- **Inpaint** needs `intent.mask`, the asset id of a mask the size of the
  target, white where it should change (`400 missing_input` names it
  otherwise; make one with `region_mask` or `matte` in `mask` mode, or import
  one), or a shape such as `{"box": [0.2, 0.1, 0.8, 0.6]}` in fractions of
  the target (also `ellipse`, `polygon`, `feather`, `invert`). A shape is drawn
  at the target's size and stored as a `mask` asset whose id the turn records;
  `compiled.mask_shape` accounts for it, and a dry run stores nothing. Other
  operations list a mask under `unused`.
- **Refusals** from the job API are renamed to the field behind them:
  `inputs.images` to `intent.target`, `inputs.mask` to `intent.mask`, a
  role's references to `intent.references.<role>`, `state.references.<role>`
  or `intent.target`, an over-capacity plan to `state.references` (or
  `intent.keep` for variations), and a param to `state.settings.<key>`.

The two-turn example: a character set (id 1, three faces) and an outfit set
(id 2) are bound, a picture is made, then six more of the same person in the
same clothes. The second turn's `target` (6) is an output of the first.

```http
POST /api/sessions/1/turns
{"compile": true, "text": "A woman reading in a sunlit cafe, film photograph",
 "intent": {"operation": "generate",
            "references": {"identity": {"reference_set": 1},
                           "outfit": {"reference_set": 2}}},
 "request_id": "courier-turn-000000000001"}
→ {"id": 1, "parent_id": null, "group_id": "turn-2730...", "status": "queued",
   "state": {"references": {"identity": {"reference_set": 1, "revision": 1},
                            "outfit": {"reference_set": 2, "revision": 1}},
             "settings": {}},
   "jobs": [{"id": 1, "kind": "image_edit_local", "status": "queued", ...}],
   "compiled": {
     "jobs": [{"kind": "image_edit_local",
               "params": {"prompt": "A woman reading in a sunlit cafe, film photograph"},
               "inputs": {"references": {"identity": {"reference_set": 1, "revision": 1},
                                         "outfit": {"reference_set": 2, "revision": 1}}}}],
     "backend": "local",
     "backend_reason": "No backend was asked for, and the local GPU can run image_edit_local.",
     "prompt": {"text": "A woman reading in a sunlit cafe, film photograph", "source": "text"},
     "decisions": [
       {"code": "generate_with_references",
        "message": "Identity and outfit are bound, so the reference edit model makes the image instead of text alone."},
       {"code": "prompt_from_text",
        "message": "There is no intent.prompt, so the turn's text is the prompt."}],
     "unused": [],
     "reference_plan": [
       {"index": 1, "role": "identity", "asset_id": 1, "reference_set": 1, "revision": 1},
       {"index": 2, "role": "identity", "asset_id": 2, "reference_set": 1, "revision": 1},
       {"index": 3, "role": "identity", "asset_id": 3, "reference_set": 1, "revision": 1},
       {"index": 4, "role": "outfit", "asset_id": 4, "reference_set": 2, "revision": 1}],
     "model_prompt": "A woman reading in a sunlit cafe, film photograph. Use the person from images 1, 2 and 3 and the clothing from image 4. The person: tall, short dark hair, round glasses. The clothing: a long green wool coat."},
   "duplicate": false, ...}

POST /api/sessions/1/turns
{"parent_id": 1, "compile": true,
 "text": "Keep the same character and outfit. Give me six more photographs",
 "intent": {"operation": "variations", "target": 6, "count": 6,
            "keep": ["identity", "outfit"]},
 "request_id": "courier-turn-000000000002"}
→ {"id": 2, "parent_id": 1, "status": "queued",
   "state": {"references": {"identity": {"reference_set": 1, "revision": 1},
                            "outfit": {"reference_set": 2, "revision": 1}},
             "settings": {}},
   "jobs": [{"id": 2, "kind": "image_edit_local", "status": "queued", ...}],
   "compiled": {
     "jobs": [{"kind": "image_edit_local",
               "params": {"prompt": "A woman reading in a sunlit cafe, film photograph",
                          "batch": 6},
               "inputs": {"references": {"identity": {"reference_set": 1, "revision": 1},
                                         "outfit": {"reference_set": 2, "revision": 1}}}}],
     "backend": "local",
     "backend_reason": "No backend was asked for, and the local GPU can run image_edit_local.",
     "prompt": {"text": "A woman reading in a sunlit cafe, film photograph", "source": "target"},
     "decisions": [
       {"code": "target_not_base",
        "message": "The target is not sent as the image to edit, so the new images are not near copies of it; what is kept reaches the model as references."},
       {"code": "prompt_from_target",
        "message": "There is no intent.prompt, so the prompt that made the target is used again; the turn's text asks for the variations and is not sent to the model."}],
     "unused": [],
     "reference_plan": [...the same four entries...],
     "model_prompt": "A woman reading in a sunlit cafe, film photograph. Use the person from images 1, 2 and 3 and the clothing from image 4. ..."},
   "duplicate": false, ...}
```

Months later, a turn with `"parent_id": 2` (or 1, to branch) inherits that
turn's state, so "the same character" is still bound. Refusal codes:
`ambiguous_request` (`compile` with `jobs`), `not_compilable`, `missing_input`
(`intent.target`, `intent.mask`, `intent.prompt`), `invalid_request`,
`invalid_option`, `out_of_range`, `invalid_type`,
`no_executor`, `over_capacity`, `role_mismatch`, and the 503s `unavailable` and
`remote_offline`. `GET /api/sessions/intent-schema` lists them with the rest of
what a client or planner needs.

## Resources

Models and adapters are resources: an identity that never changes, plus the
installs that hold it. A Hugging Face model is `hf:<repo>@<commit>` (or
`@unpinned` for a custom slot that follows its configured identifier); an
imported file is `local:sha256:<hash>` of its bytes. A storage location is an
install, never the identity, so two copies of one LoRA are one resource with
two installs, and installs are shown as a managed root and a relative path,
never as a path on this machine.

| Route | Purpose |
| --- | --- |
| `GET /api/resources` | Every resource: `state`, `verification`, `license`, `compat` observations and installs. Filter with `kind`, `family`, `state`. |
| `GET /api/resources/{id}` | One resource. |
| `POST /api/resources/rescan` | Re-register configured models and bring the LoRA library up to date. |
| `POST /api/resources/uploads` | `{"filename", "size", "kind", "sha256"}`: start a resumable upload. The format is checked here, before any bytes. |
| `PUT /api/resources/uploads/{id}?offset=N` | Append the body (at most `chunk_bytes`, 32 MB) at `offset`. A wrong offset is a 409 whose `state.received` says where to resume. |
| `POST /api/resources/uploads/{id}/complete` | Verify size and hash. The upload id is then a receipt. |
| `DELETE /api/resources/uploads/{id}` | Abandon an upload. Unfinished uploads are removed after a day. |
| `POST /api/resources/import` | `{"receipt", "kind", "label"}`: validate and install a completed upload. |

Importing checks four separate things, and only claims what it checked:

- **Safe handling.** Only `.safetensors` is imported. `.ckpt`, `.pt`, `.pth`,
  `.bin` and `.pkl` can run code when loaded and are refused as
  `unsafe_format`; archives are refused rather than expanded. Bytes wait in a
  quarantine directory beside their destination and are promoted with one
  atomic rename, so a refusal leaves nothing behind.
- **Structure and family.** The header is read with a bounded read and checked:
  known dtypes, shapes that match their byte ranges, ranges inside the file and
  not overlapping (`invalid_safetensors` otherwise). The tensor names give the
  family. A checkpoint imported as an adapter is `not_an_adapter`, an adapter
  imported as a model `not_a_model`.
- **Duplicates.** Content already installed is not imported again; the answer
  is `"status": "already_present"` with the existing resource.
- **What it does not claim.** An import does not prove the file will load or
  look good. A single-file checkpoint is catalogued with an error saying no
  loader runs it yet. Licence metadata from the file is recorded with
  `"reviewed": false`, and an absent licence is `unknown`.

`GET /api/loras` items carry `resource_id` once the library scan has hashed the
file, and `null` until then. Each start hashes at most a few GB of new files;
`POST /api/resources/rescan` finishes the rest. On this machine,
`scripts/import_resource.py <file>` imports a local file through the same
checks.

## Provider imports

Hugging Face and Civitai links are imported in two named steps with different
side effects. Inspecting a link reads provider metadata and nothing else;
creating an import binds one exact file or repository commit and queues a
durable download task. Nothing downloads on a preview, and the general image
import never fetches a URL.

| Route | Purpose |
| --- | --- |
| `POST /api/resource-imports/inspect` | `{"link"}`: what the link points at. No row, no download. |
| `POST /api/resource-imports` | `{"link", "selection", "kind", "acknowledge_license"}`: queue one download. |
| `GET /api/resource-imports`, `GET /api/resource-imports/{id}` | Tasks with state, progress and the resource each produced. |
| `POST /api/resource-imports/{id}/cancel`, `.../retry` | Stop one; run a failed, interrupted or canceled one again. |

Accepted links: `https://huggingface.co/<org>/<repo>` (also `/tree/<rev>`,
`/blob/<rev>/<file>`, `/resolve/<rev>/<file>`), `hf:<org>/<repo>[@<rev>]`,
`https://civitai.com/models/<id>[?modelVersionId=<id>]`,
`https://civitai.com/api/download/models/<version>` and
`civitai:model/<id>[/version/<id>[/file/<id>]]`. Only https is accepted.

**Inspection** answers with the exact `revision` (a Hugging Face link without a
revision is pinned to the default branch's current commit), the `license`,
`access` (`public`, `gated`, `private`) and `candidates`. Each candidate has an
`id` to send back as `selection`, its size and published sha256, and
`supported` with a `reason` when it cannot be imported: pickle-based formats,
archives, non-model Civitai files and Diffusers components that only ship
pickle weights are refused. A Hugging Face repository with a `model_index.json`
offers itself as one `repo` candidate (a Diffusers pipeline); its top-level
`.safetensors` files are offered one by one. Civitai candidates carry their
version, base model and the family it maps to. When more than one candidate is
usable, `selection_required` is true and creating an import without a
selection answers `selection_required` with the options; nothing picks
"latest" for you.

**Creating an import** refuses before anything is written:

- `selection_required` / `invalid_option`, and `unsafe_format` or
  `unsupported_format` for a refused candidate;
- `missing_input` on `kind` for a single Hugging Face file: say `adapter` or
  `model` (Civitai types say it themselves);
- `access_required` for a gated or private repository while `HF_TOKEN` is not
  set;
- `license_unreviewed` (409) when the licence is unknown, until the request
  carries `acknowledge_license: true`. Civitai publishes permission flags
  rather than a licence, so its licence stays `unknown` with those flags
  recorded (`commercial_use`, `derivatives`, `credit_required`), and the
  acknowledgement is stored with who gave it. Brush records licences; it does
  not give a legal guarantee;
- `insufficient_disk` (507) and `too_large`.

Content already installed is not downloaded again: the task is `done` at once
with `error_code: "already_present"`.

**Tasks** run on a small I/O worker, never the GPU lane. A single file streams
into the intake quarantine, resumes with a ranged request after an
interruption when the provider supports it, must match the published size and
sha256 (`size_mismatch`, `hash_mismatch` otherwise, and the bytes are
discarded), and then goes through the same checks as a local upload: the
safetensors structure, `not_an_adapter` for a checkpoint offered as a LoRA,
deduplication and an atomic promotion that never overwrites a resource. The
imported file's identity is its content (`local:sha256:`), with the provider,
exact version, licence statement and source recorded on the resource. A
Diffusers repository downloads file by file at the inspected commit into the
managed Hugging Face cache, each weight checked against its LFS hash, and is
registered as `hf:<repo>@<commit>`; configure it in a model slot to use it.
States are `queued`, `running`, `canceling`, `canceled`, `failed`,
`interrupted` and `done`. A task that was running when the app stopped becomes
`interrupted` and waits for a retry; it is never marked done.

**Network rules.** Every request and every redirect hop must be https to a
host whose every resolved address is publicly routable: loopback, private,
link-local, carrier-grade NAT and cloud metadata addresses are refused as
`unsafe_destination`. Redirects are followed by hand, at most five. The
Hugging Face token is sent only to huggingface.co and `CIVITAI_API_TOKEN` only
to civitai.com, never to a download host a redirect names. Tokens and signed
query strings never appear in task rows, responses or logs. A task row holds
no credential and stores its source URL without a query string.

## Saved recipes

A saved recipe freezes one job kind and the settings that should stay put,
then publishes the few fields a later run may change. The Recipes page,
`POST /api/recipes` and the MCP tools share one list: `input_schema` is the
JSON Schema both the run panel and an agent read. Running a recipe does not
add a job kind. The server checks `inputs` against that schema, overlays them
on the frozen params, and calls `POST /api/jobs`. Queueing, provenance, the
client tag, `dry_run` and structured errors stay on that path.

| Route | Purpose |
| --- | --- |
| `POST /api/recipes` | Save one. `expose` names the settings or inputs a run may change: any control of the kind, plus `images`, `mask` or `last_frame` when the kind accepts that role. Optional `styles` freezes ordered style fragments (see below). |
| `GET /api/recipes?limit=` | Newest first. Each row includes `fields` and `input_schema`. `limit` is 1–200, default 100. |
| `GET /api/recipes/{key}` | One recipe by numeric id, slug, or name, including frozen `params` and `inputs`. |
| `PUT /api/recipes/{key}` | Replace one. The slug stays unless `slug` is sent. Jobs already queued are unchanged. |
| `DELETE /api/recipes/{key}` | Delete the definition. Queued jobs stay. |
| `POST /api/recipes/{key}/run` | `{"inputs", "dry_run", "request_id"}`. Unknown input keys are refused. `dry_run` returns the params that would be stored and does not queue a job. |

A name is 1–80 characters and cannot contain `/`. It is unique ignoring case,
so calling a recipe by name is unambiguous. The slug is 1–64 characters of
lowercase letters, digits and hyphens. Omitting `slug` derives one from the
name and appends `-2`, `-3`, … when that slug is taken. An explicit slug is
used as given, or refused with 409 when it is taken. A name or slug that is
only digits is refused. A key of 1–18 ASCII digits is looked up as an id; a
longer digit string is not an id and does not match a slug.

`params` are the kind's settings, filled with that kind's defaults at save
time. A value the author omitted, or sent equal to the resolved default, is
recorded as defaulted. A later change to a registry default does not retune
that setup while the field it depends on stays the same. When a run changes
that field — `model_variant` for guidance, `engine` where a control follows
it — defaulted values are computed again from the live kind. A value the
author set to something else stays as saved. A control added to the kind
after the save is not pinned; the job builder applies it.

The published `input_schema` is a snapshot of each field's limits at save
time, which is what the form and agents read. A run does not enforce that
snapshot for settings. Setting values are checked against the live kind
after the merge, so changing `engine` to Hunyuan accepts `num_frames: 9` on
a recipe whose saved schema still shows Wan's 25–121 range. Input roles
(`images`, `mask`, `last_frame`) keep the saved counts. A disagreement comes
back as the usual structured error. Save the recipe again to refresh the
published schema.

`styles` is an ordered list of `{"id", "text"}` style fragments, frozen with
their text at save time, so editing a style preset later does not change the
recipe. A run composes them onto its prompt exactly as Generate does: the
prompt, then each text, joined by `", "`. Generate and a recipe run with the
same subject and styles therefore send the same prompt, and the job keeps the
subject (`raw_prompt`) and fragments (`style_ids`) apart.

`inputs.images`, `inputs.mask` and `inputs.last_frame` are gallery asset ids.
An exposed image list whose saved default is empty is required at run time
when the kind needs at least one image. A frozen id must exist, and a mask
must match its image when both are set. Saving does not ask whether the kind
can run right now. A real run does, and answers 503 when it cannot. `dry_run`
does not queue a job and does not require the Remote GPU. A local GPU kind is
still refused when this machine cannot run one, the same as `POST /api/jobs`.

The run response names the recipe (`recipe_id`, `slug`, `name`) and, for a
real run, the job ids. The job's own params stay the kind's params. They do
not gain a recipe id, so rerunning that job still validates. `client` on the
recipe records who saved it (`ui`, `mcp`, or the API token's name) and is
left alone by a later update. The job records who ran it.

`clear_all` deletes jobs, assets and variant sets. Saved generation recipes
stay, as variant recipes and presets do.

## Evaluations and corrections

The app measures what it made and says what is objectively wrong. It does not
judge taste, and it says plainly what it cannot check.

**What is measured.** After a generated image is saved, a background pass on
the CPU runs these checks (set `EVALUATE_OUTPUTS=false` to turn it off). It
never blocks generation and never uses the GPU. Each result is tier
`objective` and carries the number it measured.

| Check | Measures | Warns when |
| --- | --- | --- |
| `faces` | YuNet face detections: count, each face's box and size in pixels | A face box touches the image edge (a cropped head), or a face is under 64 px across. The size is a heuristic: below it a face spans fewer than 8x8 latent cells of an SD-family autoencoder, so its detail is unreliable |
| `sharpness` | Variance of the Laplacian of the luma, over the image (long side scaled to at most 1024 px) and over each face of 64 px or more (scaled to at most 256 px) | The variance is under 5. The scale is relative, not calibrated: on synthetic scenes a 2 px blur brings 295-508 down to 1.5-2.3, while a 1 px blur leaves 9.6-16. Flat or smooth subjects score low without being blurred |
| `exposure` | The share of visible pixels with luma at or below 1 or at or above 254 | More than a quarter is clipped at one end. A deliberate plain black or white backdrop trips it too |
| `near_duplicate` | A 64-bit difference hash, compared with the other outputs of the same job and of the jobs in its group | 8 or fewer bits differ. Unrelated synthetic scenes differ in 24-44 bits. The warning names the sibling asset |

**What is estimated.** `identity` runs only when the job's params carry
`identity_ref`: `{"reference_set": id, "revision": n}` compares the face with a
character set through its profile score, and `{"asset_ids": [...]}` compares it
with the first asset's face. It is the same judgement an edit embeds in its
output's `identity` metadata. Below the threshold it warns (an estimate never
fails an image), and it records the threshold and its source (`profile`,
`request` or `general`, OpenCV's published SFace bound of 0.363). It is tier
`estimate`: a learned similarity, not a measurement. `face_identity` from a validation spec is an estimate too.

**What is not assessed.** Hands, anatomy, skin texture and text legibility.
No licensed, validated detector for malformed hands or anatomy exists, and
small vision-language models are near chance at it, so a clean result says
nothing about them. Every evaluation response lists these under
`not_assessed`.

| Route | Purpose |
| --- | --- |
| `GET /api/assets/{id}/evaluations` | Stored results grouped by check, the latest per method, plus `summary` and `not_assessed` |
| `POST /api/assets/{id}/evaluations` | Run the checks now and return them, for an imported image or after a method change. `{"checks": ["sharpness"]}` runs only those |
| `GET /api/assets/{id}/corrections` | Proposed fixes, findings with no fix and why, and the attempts made |
| `POST /api/assets/{id}/corrections` | `{"finding": "..."}` runs one proposed fix |

A result has `check`, `tier`, `status` (`pass`, `warn`, `fail` or
`unavailable`, when the check could not run), `score`, `threshold`, `region`
(`[x, y, width, height]` in image pixels when the finding is local),
`details`, `measured_by` and `source` (`post_save`, `request`, `variant_set` or
`correction`). `measured_by` names the method and its version, so numbers
from a changed method are kept apart from old ones. Variant Set stages record
their validation results here as well; the item's own verdict is unchanged.

`GET /api/assets` and `GET /api/assets/{id}` carry `evaluation`:
`{"counts": {"pass": 3, "warn": 1}, "worst": "warn", "findings": [{"check":
"sharpness", "issue": "soft_face", "tier": "objective", "status": "warn",
"count": 1}]}` over the latest result of each check, or `null` before any
check ran. `findings` names each flagged issue once with how often it was
found, so a list can say what was flagged without a request per asset; an
identity estimate below its bound appears with `tier: "estimate"`.
`GET /api/assets?has_findings=true` lists only assets with a finding. The asset WebSocket event
(`{"type": "asset", "id": ...}`) fires when a post-save pass lands.

Results stay while an asset is in the trash and are deleted when it is purged.
They are never written into exports, manifests or image metadata.

**Corrections.** A fix is proposed only for an objective finding that names a
region or a whole-image defect and that an existing tool addresses. Today
that is a soft face (`sharpness`), fixed with the `detail` tool. The detail
tool re-renders every detected face, not only the flagged one. Small faces,
cropped heads, a soft whole image, clipping and duplicates are listed with the
reason no tool fixes them. Estimates, identity and anything not assessed are
never proposed.

```bash
curl -s "$BASE/api/assets/42/corrections"
# → {"proposals": [{"finding": "sharpness:soft_face@100,100,200,200",
#                   "tool": "detail", "attempts_left": 2, ...}], ...}
curl -s -X POST "$BASE/api/assets/42/corrections" \
  -H 'Content-Type: application/json' \
  -d '{"finding": "sharpness:soft_face@100,100,200,200"}'
# → {"job_id": 913, "correction": {"attempt": 1, "outcome": "pending", ...},
#    "attempts_left": 1}
```

The fix is an ordinary `detail` job on the asset with `source_asset_id` set,
and its output is a new asset; the original is never replaced. When the output
is saved, the same check runs on it, and the attempt becomes `confirmed` (the
finding is gone from that region) or `not_confirmed`. The output's result
carries `details.correction`. An attempt whose job fails or is canceled
becomes `failed`.

At most two attempts run per finding per source asset. Fixing a fix counts
against the asset the finding was first made on. A third request is a 409
with `code: "correction_limit"`; `state` holds the remaining finding and the
attempts so far.

## Finishing and validation reference

Finishing processors run in order after generation. They are available to any
image job as `params.finish_steps` and to a Variant Set stage as `finishing`.
`GET /api/variant-sets/capabilities` lists them with their options and says
whether each can run here.

| Processor | Options | Notes |
| --- | --- | --- |
| `background_removal` | none | BiRefNet-lite (MIT); writes real transparency. Downloads a 224 MB weight on first use. |
| `resize` | `width`, `height` (1–8192), `mode` (`contain`, `cover` or `stretch`), `background` (`transparent` or `#rrggbb`) | Exact canvas; contain pads, cover crops. |
| `upscale` | `scale` (`2` or `4`) | Real-ESRGAN, tiled, capped at 4096 px; keeps alpha. |
| `face_restore` | none | GFPGAN; keeps alpha. |

Validation is per stage, and every field is optional. The file must always
exist and decode.

| Check | Meaning |
| --- | --- |
| `format` | `PNG`, `JPEG` or `WEBP` |
| `width`, `height` | Exact pixel size |
| `alpha` | `required` (has an alpha channel), `forbidden` (fully opaque) or `any` |
| `corners_transparent` | All four corners at or below `transparent_threshold` |
| `min_transparent_fraction`, `max_transparent_fraction` | Share of transparent pixels |
| `safe_margin` | Clear pixels between visible content and every edge |
| `unmasked_match` | Unmasked source pixels must equal the output (needs the source image and original hard mask) |
| `face_identity_min` | Minimum OpenCV SFace cosine between the landmark-aligned strongest faces of the source and the output (0–1; OpenCV's general same-person bound is 0.363) |
| `face_identity_character` | `{id, revision}` of a character set: compare the output's strongest face with that character's identity references instead of the source. The bound is `face_identity_min` when given, else the profile's `identity_min`, else 0.363. A Variant Set pins the revision when it is created |

An output that fails a check is kept, and its item is marked `invalid` with the
reasons.

A spec may also say which checks are `required` and which are `optional`, by
name (`file`, `format`, `dimensions`, `alpha`, `corners`, `coverage`,
`margins`, `unmasked_match`, `face_identity`, `finishing`, and the
[evaluation checks](#evaluations-and-corrections) `faces`, `sharpness`,
`exposure`, `near_duplicate` and `identity`, which run in a spec only when it
names them). A check that cannot
judge (no source image, no face found, no transparency to measure margins on)
reports a warning with `available: false`. For a required check that warning
becomes a failure, and a required check that did not run at all fails too: an
unknown is never allowed to pass a condition that had to hold. An optional
check's failure is recorded as a warning (`details.original_status: "fail"`)
and the item advances. Checks named in neither list behave as before. The
policy is stored with the set's snapshot, so later default changes do not
reinterpret an old set.

A preset's `validation` list (`{validator, required, options}`) compiles into
the same spec. The plan shows the result as `validation_spec`.

### Face detail

`post_detail` (on with the `faces` and `faces + upscale` presets) and the
`detail` tool re-render faces after generation. Each face is cropped to a
square 2.6 face-widths across, scaled to 768-1024 px, re-rendered by
image-to-image at low strength, and blended back through a mask built from its
five landmarks: eyes, nose and mouth, a little brow and chin, not the hair or
shoulders. Pixels outside the mask are the source's, bit for bit. Pose and
lighting come from the source pixels; identity from the same model, the job's
adapters (`loras`) and, on FLUX.2 klein, the job's identity references as
conditioning images. A model without image-to-image uses a masked inpaint.

`detail_faces` chooses which faces: `small` (the default for `post_detail`)
re-renders only faces whose longer box side is under 12.5% of the square root
of the image's area, 96 px at 768x768, and leaves the rest as they are; `all`
(the default for the `detail` tool) re-renders every face, up to four. A job
stored before this setting existed re-renders every face.

The pass never switches models on a character. When the model that made the
image does not run here, an image with no adapter and no identity reference is
detailed by the local default model with a warning, and one with either is not
detailed: a generation keeps its image with a warning, the `detail` tool
fails naming why.

Face restore (`post_face`, GFPGAN) does not run over a character's face: when
the job has identity references, or the detail pass rendered faces with the
job's adapters, it is left out with a warning, because it redraws a face
toward a generic one (measured: likeness 0.75 fell to 0.46). The
`face_restore` tool still runs on any image when asked.

The output's `post` record (or the tool's `details`) lists what ran:
`regions`, `detected`, `skipped_large`, `faces`, `references`, `adapters`,
`model`, `seed`, and per region in `passes` the face `box`, `crop`, `render`
size, `mode`, `mask` (`landmarks`, or `box` when the landmarks were unusable),
`mask_area`, `references`, `denoise`, and the strength and steps that ran
(`strength_effective`, `steps_run`, `start_sigma` and `sigmas` on klein). On
klein the pass runs the 4-step schedule, so the default `denoise` 0.35 runs one
step from noise level about 0.74.

## Endpoint index

The OpenAPI document at `/openapi.json` is the authoritative list, grouped by
tag:

| Tag | Covers |
| --- | --- |
| `jobs` | Queue, wait, follow |
| `variant-sets` | Sets and variant recipes |
| `recipes` | Saved generation recipes |
| `assets` | Import, search, download, export |
| `tools` | Library maintenance (`/api/tools/enrich-all`); tools are job kinds |
| `evaluations` | Evaluations and corrections of assets |
| `references` | Reference sets |
| `training` | Character adapter training runs |
| `artifacts` | Export outputs (sprite sheets, atlases) |
| `canvas` | Canvas projects |
| `sessions` | Sessions and their turns |
| `resources`, `targets` | Models and adapters, imports, routing policy |
| `system`, `settings`, `library`, `collections`, `loras`, `wildcards`, `grid` | Supporting routes |

`POST /api/jobs` is the only way to queue a generator or tool. The multipart
routes (`/api/generate/image/...`, `/api/generate/video/...` and the per-tool
`/api/tools/...` routes) were removed: import the file with
`POST /api/assets/import`, then name its id in `inputs`. The CHANGELOG maps
each removed route to its kind. `/api/generate/grid` remains for X/Y grids.
