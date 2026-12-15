# Agents

An agent drives Brush through [MCP](https://modelcontextprotocol.io), mounted
on the same app as the [HTTP API](api.md).
Every tool calls the service the matching HTTP route calls, and validates its
arguments with that route's own models. There is no second generation path.

The app has to be running (`make dev` or `make start`) before a client connects.

## The usual path

1. `capabilities` once. It lists what can run where, the saved characters,
   outfits, styles and scenes by id, the intent vocabulary and the limits.
2. `import_asset` with `paths` for any image you start from, such as a
   reference or a picture to edit. The answer gives each one's asset id.
3. `turn` with an intent. The server compiles it into jobs, queues them and
   waits up to 55 seconds.
4. `session` `read_turn` (or `job` `wait`) until `settled` is true.
   `view_assets` shows the outputs as one labelled contact sheet to choose
   from; `annotate_assets` and `evaluate` record and check them.
5. `export` `files` writes the chosen images into the folder you are working
   in, such as `assets/hero.png`.

A saved character and outfit, then six more of the same, is two calls after
discovery:

```json
{"tool": "turn", "arguments": {"body": {
  "text": "A woman reading in a sunlit cafe, film photograph",
  "intent": {"operation": "generate", "references": {
    "identity": {"reference_set": 12}, "outfit": {"reference_set": 14}}}}}}
```

```json
{"tool": "turn", "arguments": {"body": {
  "parent_id": 41, "text": "Six more, same character and outfit",
  "intent": {"operation": "variations", "target": 907, "count": 6,
             "keep": ["identity", "outfit"]}}}}
```

The first call starts a session titled from the text. The second continues
from turn 41, so its references and settings carry over; `target` is one of
that turn's outputs. `parent_id` names the session, so `session_id` may be
left out; a `session_id` that disagrees with it is refused. Each answer holds the jobs, the outputs so far and
`compiled`, the compiler's account of its choices.

The model is sent `intent.prompt` when there is one. Without it, the whole
`text` is the prompt, and `compiled.decisions` says so (`prompt_from_text`);
`variations` instead reuse the prompt that made the target, since their text
asks for more rather than describing the image. `compiled.prompt.source`
names what was used.

To choose which views reach the model, pass a binding such as
`{"reference_set": 12, "revision": 1, "asset_ids": [31, 18]}` in
`inputs.references.identity` for `run` or `intent.references.identity` for `turn`.
List candidates in priority order. Each id must appear exactly once in the
role at the pinned revision. Omit `asset_ids` to use the whole role.
[Model slot limits](api.md#editing-with-references-by-role) still apply.
Check `reference_plan` to see which images were used. The profile, adapter
lookup and character scoring still use the pinned set.

To use klein for a character turn on a connected host, set
`state.settings` to `{"backend":"remote","model_variant":"klein"}`.
Preview with `dry_run: true` and check `compiled.execution` for the model and
device. If the host only offers Qwen, the preview lists the variant in
`compiled.unused`. Set `model_variant` to `null` to clear it on a later turn.

For a new scene with two views on a connected host, start with a preview.
Replace the set, revision and asset ids with the ones from `references`.
This example requests the host's default edit model with character adapters
disabled so the two images supply the identity.

```json
{"tool": "turn", "arguments": {"full": true, "body": {
  "dry_run": true,
  "text": "Full length photograph of the same musician seated on a park bench in a tan coat, both hands resting on a walking stick between his knees. Include his boots and the ground beneath them.",
  "intent": {"operation": "generate", "references": {
    "identity": {"reference_set": 12, "revision": 1, "asset_ids": [31, 18]}}},
  "state": {"settings": {
    "backend": "remote", "character_adapters": false, "finish": "none",
    "aspect": "Custom", "width": 896, "height": 1344,
    "quality": "Custom", "steps": 24, "guidance": 4,
    "auto_negative": false, "seed": 27441
  }}}}}
```

These sampling settings are for Qwen Edit. Check `compiled.execution` for
the model and size, `compiled.reference_plan` for the order of the two views,
and `compiled.unused` for skipped settings. Remove `dry_run` to submit.
On a later klein edit with a target, Brush fits the target's proportions
to the quality tier. The scene's custom dimensions remain in session state
for future turns and appear in `unused` on the edit.

If a first pass gets the pose right but needs another rendering, use its
asset id as a `pose` reference. Keep the original character views bound to
`identity`. This preview uses asset 907 from the musician turn and a host
with the 24 GB profile. For smaller devices, use the size suggested by the
preview.

```json
{"tool": "run", "arguments": {"full": true, "request": {
  "dry_run": true, "kind": "image_edit_local",
  "inputs": {"references": {
    "identity": {"reference_set": 12, "revision": 1, "asset_ids": [31, 18]},
    "pose": [907]}},
  "params": {
    "prompt": "Full length photograph of the same musician on a park bench in a tan coat. Both hands rest on the walking stick between his knees. Show his boots on the gravel. Soft side light, natural skin and wool texture.",
    "device": "remote", "model_variant": "klein", "finish": "none",
    "aspect": "Custom", "width": 1024, "height": 1536,
    "quality": "Custom", "steps": 4, "guidance": 1, "seed": 98126
  }}}}
```

Check `params.reference_plan` for two identity views followed by the pose.
The model can change the framing, gaze and hand contact. To edit the first
image more directly, move `[907]` to `inputs.images`, remove `pose`, `aspect`,
`width`, `height` and `steps`, and set `quality` to `"High"`. Preview again. The base
image now comes first and sets the proportions.

## Character quality

Reference images anchor identity; they are not a ceiling on image quality.
Keep two separate questions in the review:

- Does this remain the same character: face structure, eye color, hair color
  and length, and build, across the requested pose, expression and outfit?
- Is it a good image: correct anatomy and interaction with objects, natural
  texture and lighting, and the composition and action the prompt requested?

The face similarity estimate answers neither question by itself. It sees
the aligned inner face, not hair, build, hands or the scene. A generic
threshold passing is not approval of a character image. Compare finalists
individually at high resolution with the reference views before selecting
or exporting them; a contact sheet can hide small-face and hand defects.

A new character foundation needs both close face views and full-body views,
with consistent proportions, neutral lighting and simple clothing. Keep
accessories and outfits separate from identity. When redesigning, review
the candidate before replacing the existing references or training an
adapter: matching a flawed draft more closely is not an improvement.
Use fresh scenes, expressions, hairstyles and outfits to check a chosen
foundation, keeping some prompts and references out of training and tuning.

For a new scene, start with a clear face view and a full-body view. Specify
framing, the action of each visible hand and where objects touch. Inspect the
first result before adding more views. To isolate the effect of face detail,
repeat the same inputs and seed with only `post_detail` changed.

For character images, face detail uses the source model, adapters and supported
identity references, refusing an unavailable source model. It preserves pixels
outside its mask. If normal face detection finds
nothing, it retries at ±30 degrees, first at full resolution and then at
reduced resolution if needed. This can recover tilted faces; it does not
guarantee detection of every profile or occluded face. Inspect the result
again: detail can improve a face without fixing the rest of the image.

## Transports

Streamable HTTP, for clients that can send headers:

```
http://127.0.0.1:8000/api/mcp
```

Stdio, for clients that cannot. `scripts/brush-mcp.sh` (or `make mcp-stdio`)
relays each JSON-RPC line to that URL. It does not start a second server.
Point it elsewhere with `--url` or `BRUSH_URL`. The token is `BRUSH_API_TOKEN`.

## Connect a client

Start the app first. Replace `/path/to/wizards-brush` with this checkout; the
stdio script needs the checkout's `.venv` (`make setup`). Leave out the token
lines when `API_TOKEN` is unset.

Claude Code, HTTP:

```
claude mcp add --transport http brush http://127.0.0.1:8000/api/mcp
claude mcp add --transport http brush http://127.0.0.1:8000/api/mcp \
  --header "Authorization: Bearer $BRUSH_API_TOKEN"
```

Claude Code, stdio:

```
claude mcp add brush -- /path/to/wizards-brush/scripts/brush-mcp.sh
claude mcp add brush -e BRUSH_API_TOKEN=... -- /path/to/wizards-brush/scripts/brush-mcp.sh
```

`--scope project` writes the same entry to `.mcp.json`:

```json
{"mcpServers": {"brush": {"type": "http", "url": "http://127.0.0.1:8000/api/mcp"}}}
```

Codex CLI:

```
codex mcp add brush --url http://127.0.0.1:8000/api/mcp
codex mcp add brush --url http://127.0.0.1:8000/api/mcp --bearer-token-env-var BRUSH_API_TOKEN
codex mcp add brush -- /path/to/wizards-brush/scripts/brush-mcp.sh
```

Claude Desktop speaks stdio only; see [Claude Desktop](#claude-desktop). A
generic client takes the URL above with an `Authorization: Bearer` header, or
the script as a command with `BRUSH_API_TOKEN` in its environment.

The Python SDK's client is checked against both transports by
`tests/test_stdio_bridge.py`: it lists the tools and sends a dry-run `turn`.

## Authentication

With `API_TOKEN` unset, only a loopback `Host` is accepted and no credential
is required.

With `API_TOKEN` set, send it on every request:

```
Authorization: Bearer <token>
```

`X-API-Token` also works. The stdio bridge sends both, from `BRUSH_API_TOKEN`.

`/files/...` URLs are cookie-only once a token is set. Tool results include
`file_url` (`/api/assets/{id}/file`), which accepts the header.

The MCP SDK can keep its own host allow-list, but that list is fixed when
the session starts, so it cannot follow `API_TOKEN` or a LAN Host the bind
address does not name. The SDK allow-list is off. The app's Host check is
the boundary: a non-loopback Host is refused until `API_TOKEN` is set, and
then any Host that presents the token is accepted. See
[network security](network-security.md).

## Tools

| Tool | When to use it |
| --- | --- |
| `capabilities` | First. What runs where, saved references, intent vocabulary, limits; `kind` gives one kind's settings schema. |
| `turn` | Make or edit images by describing the change; continue an earlier turn with `parent_id`. |
| `session` | Start, list, read or rename conversations; read a turn; select a turn's best outputs. |
| `run` | One job a turn cannot express: a kind with exact settings, a preset, or a saved recipe. |
| `job` | A job by id: get, wait, cancel, retry or replay. |
| `search_assets` | Find gallery assets by text, rating, favourite, collection, findings or meaning; list the trash. |
| `view_assets` | Look at one image downsized, or several as one contact sheet labelled by asset id. |
| `fetch_asset` | An image's full-resolution bytes, up to 16 MB, for clients that need them inline. |
| `import_asset` | Add images from file paths (or one from a data URL), or a mask, and get their asset ids. |
| `transform_asset` | Crop, rotate, flip or resize an image into a new asset with its lineage. |
| `annotate_assets` | Rate, favourite, tag, file into collections, trash or restore. |
| `evaluate` | What the checks found on an image; run them again; list and run proposed fixes. |
| `references` | Saved characters, outfits, styles and scenes: list, get, save, archive, identity summary, score. |
| `training` | Train a character's LoRA adapter here or on the session host: plan, start, list, get, cancel, resume, delete. |
| `presets` | Versioned studio presets: list, get, revisions, save, update, clone, archive. |
| `recipes` | Saved recipes: list, get, save. Run one with `run`. |
| `variant_set` | Batches over named axes: preview, create, status, cancel, retry, rerun one item. |
| `export` | Save images into a folder on this machine; sprite sheets and atlases from a variant set as artifacts. |
| `canvas` | Layered canvas documents: list, get, create, save, flatten, add a layer. |

A tool with an `action` argument does what that action names. `body` is the
JSON body of the matching HTTP route, checked by the same model, so the
[HTTP guide](api.md) documents every field. None of the tools starts or rents
hardware, changes the routing policy (whether Auto may use a session host is
the person's choice in Settings), or changes a secret or the network exposure.
That policy governs preset requests to `run`. A turn runs on this machine
when it can and otherwise on a connected Remote GPU, whatever the policy;
`capabilities` `remote_gpu.routing` says both, and `state.settings.backend`
pins a turn to one.

Each tool carries MCP annotations for its most consequential action.
`capabilities`, `search_assets` and `fetch_asset` are read-only. `job`
(cancel), `annotate_assets` (trash, replaced tags), `recipes` (save replaces a
recipe in place) and `variant_set` (cancel) are destructive. The rest only
add: a new job, asset, revision or artifact, a rename, or an archive flag that
can be undone. `annotate_assets` is idempotent. No tool is open-world: none
fetches a URL or calls a third-party service. Reading a character's identity
may fill the face-embedding cache; no other read writes to the database.

Every list is one page. `session`, `references`, `presets`, `recipes` and
`canvas` `list`, and `variant_set` `status` with `items: true`, take
`body: {limit, offset}` (default 50, at most 200; sessions default to 20) and
answer `next_offset`, which is null on the last page. `search_assets` pages
with `cursor` and `next_cursor` instead, at most 50 a page.

Results are compact: ids, status, sizes, `file_url` and evaluation summaries.
A `run` dry run and a job answer that has not settled carry
`estimate: {seconds, confidence}` when past runs of the kind allow one: the
run time, or the time left once running, never the wait in the queue. It is
absent when there is too little history.
`full: true` returns whole records (params, metadata, plans).
`compiled.jobs` holds the request-shaped jobs; newly compiled turns also record
`compiled.execution`, each expanded child's kind, device, resolved model and prepared params,
including dimensions, seed, steps, guidance, finishing and reference allocation.
These prepared params describe execution and are not a request body to resubmit.
A shaped-mask dry run shows `mask_shape` instead of a path to an unwritten mask.
A dry run reserves nothing: pin a seed in the request to reuse it, and check
the submitted job and output metadata for what actually ran.

A Qwen edit uses bf16 when it fits, otherwise checks an NF4 fit from tensor headers
when `LOCAL_QUANT` permits 4-bit loading. Its job warnings record the precision and
placement, including on warm runs. NF4 skips the optional Lightning adapter and
refuses speed mode; retry with speed mode off to use this fallback. A memory
fit is not an image-quality verdict.

A compact turn leaves out `compiled.jobs` and `compiled.execution` once its
jobs exist and says a warning every output carries once, as `warnings`;
a dry-run turn lists identical entries once (`compiled.job_count` says how
many) and sums the estimates of the prepared children.
`full: true` keeps all of it as it was. Pictures come
from `view_assets`, or from `inline_images: true` on `turn`, `run`, `job` and
`session`, which attaches the same view of the outputs. Files go to disk with
`export` `files`; `fetch_asset` is the full-resolution fallback.

### capabilities

```json
{"kind": "image_local"}
```

Without arguments: `operations` (each operation's kinds by backend, whether
it is available and why not, and its models), `remote_gpu`, `local_gpu`,
`intent`, `characters`, `outfits`, `styles`, `scenes`, `reference_sets`,
`presets`, `recipes`, `finishing` and `limits`. `intent_schema: true` adds the full
intent JSON Schema. With `kind`: that kind's inputs and the settings JSON
Schema `POST /api/jobs` enforces. Do not invent settings; unknown names and
out-of-range values are refused.

`local_gpu` is this machine's GPU as it is now: `device`, `vram_gb`,
`free_vram_gb` (null until a local job has run), `offload` (`setting` auto, on
or off, what `set_by` it, and its `meaning`), `resident_models` (most recently
used first, with `placement` gpu or offload and why) and `components` (each
loaded part, its size in GB and the models using it). A local job whose model
is in `resident_models` starts without a load; any other pays one, from about
8 s for a cached Z-Image to minutes for a first download. Reading it never
loads anything.

### turn

```json
{"session_id": 3, "body": {"parent_id": 41, "text": "now at night",
 "intent": {"operation": "edit", "target": 907, "keep": ["identity"]}},
 "wait": false}
```

`body` is the `POST /api/sessions/{id}/turns` body. `compile` defaults to
true when `jobs` is empty, so an intent is enough. `dry_run: true` compiles
and returns `{session_id, dry_run, state, compiled}`, storing and queueing
nothing. Omit `session_id` to start a session; a `parent_id` needs its
session. A session started this way is kept only when the turn is recorded,
so a dry run or a refusal without `session_id` answers `session_id: null`. The answer waits up to 55 seconds and says `settled`.

When identity is bound to a character with a trained adapter, the compiler
adds the adapter to the job's `loras` at its stored scale and puts its
trigger at the front of the prompt, if the job's model is one the adapter
is for. `compiled.decisions` says so (`adapter_applied`: "Applied adapter
mira-c38dd7a1 at 1 for Mira; its trigger zqmira was added to the front of
the prompt.") or says why not (`adapter_not_applied`: another model family,
the file is no longer installed, or a job kind with no adapters;
`adapter_off`). The model is never switched to fit an adapter; the decision
names the `model_variant` setting that would use it. Setting
`state.settings.character_adapters` to `false` leaves adapters out while
the reference images are still sent; `null` clears it. The stored job carries the adapter as an
ordinary `loras` entry, so a rerun replays it.

When an adapter is applied and the kind has finishing, the compiler also
turns on face detail for small faces (`finish: custom`, `post_detail: true`,
`detail_faces: small`, keeping an upscale the state asked for), so a
full-body shot's face is re-rendered with the same model, adapter and
identity references (`face_detail_on`). Faces already larger than about a
ninth of the image's side are left as they are, and the output's `post`
record counts both. `state.settings.face_detail: false` turns it off
(`face_detail_off`); a finishing the state set that already details faces
is left alone (`face_detail_as_set`), and `finish: photoreal` cannot carry a
detail pass (`face_detail_not_applied`). See [Face detail](api.md#face-detail).

#### A region without painting

`intent.mask` takes a mask asset id or a shape, in fractions 0 to 1 of the
target from its top-left:

```json
{"body": {"text": "a red front door", "intent": {"operation": "inpaint",
 "target": 907, "mask": {"box": [0.35, 0.4, 0.65, 1.0], "feather": 0.02}}}}
```

`{box: [x0, y0, x1, y1]}`, `{ellipse: [x0, y0, x1, y1]}` (its bounding box) or
`{polygon: [[x, y], ...]}` (3 to 64 points). `feather` softens the edge as a
fraction of the shorter side (default 0.01, at most 0.25); `invert: true`
changes everything outside the shape. The server draws it at the target's size
and stores it as an ordinary `mask` asset whose source is the target, so the
turn records that asset id and a rerun replays it. `compiled.mask_shape`
gives the shape, the mask's `asset_id`, its size and the fraction that is
white. A dry run draws the shape to check it and stores nothing: `asset_id` is
null and the compiled job shows the shape in place of the id. A shape that is
missing a coordinate, out of range or encloses no area is refused naming the
field, such as `intent.mask.box`. `run` takes the same shape as
`inputs.mask`, drawn on `inputs.images[0]`, and answers with `mask`.

### session

```json
{"action": "read_turn", "session_id": 3, "turn_id": 42, "wait": 30}
```

`start {title}`, `list {limit, offset, include_archived}`, `get`,
`update {title, archived, head_turn_id}`, `read_turn` (waits up to `wait`
seconds, at most 60) and `select {asset_ids}`.

### run

```json
{"request": {"kind": "image_local", "params": {"prompt": "a cup", "seed": 11},
 "request_id": "cup-2026-12-12-a"}, "wait": false}
```

`request` is a `POST /api/jobs` body: the kind form, or the preset form
(`preset_id` or `operation`, `prompt`, `styles`, `settings`, `finish`,
`inputs`, `seed`, `expected_plan_hash`). A request with `recipe` runs that
saved recipe: `{recipe, inputs, request_id, dry_run}`, where `inputs` must
match the recipe's `input_schema`.

`dry_run: true` in the request validates it and returns what would be stored
(or, for a preset, the plan's hashes and readiness) without creating a job.
A dry run does not need the Remote GPU to be connected. `request_id` (16-128
letters, digits, `_` and `-`) makes a retry return the original job; a preset
request that differs is `request_conflict`. A preset run with
`expected_plan_hash` is refused as `plan_stale` if the plan would now differ.

The call waits up to 55 seconds and reports progress, then answers with
`settled: false` and the `job_id`; continue with `job`. `wait: false`
answers as soon as the job is queued.

### job

```json
{"job_id": 88, "action": "wait", "timeout": 30}
```

`get` (with outputs; `full` adds params and the stored plan), `wait`
(default 30 seconds, at most 60), `cancel`, `retry` (`reseed: true` makes
more instead of the same again) and `replay` (a preset job, `mode: exact` or
`latest`, with `dry_run` and `request_id`).

`cancel` reports one of `removed_from_queue` (it never ran),
`cancellation_requested` (it is running; the lane stops it at its next step,
and a remote job's polling loop tells the session host), `canceled`,
`settled_otherwise` (it finished first) or `already_settled`. Until the job
settles, `settled` is false. `timeout` waits for that. Saved outputs are kept.

### search_assets

```json
{"q": "lighthouse", "min_rating": 3, "limit": 20}
```

`semantic: true` ranks by meaning. At most 50 a page; pass `next_cursor` as
`cursor`. `trashed: true` lists the trash. `collection` takes an id or a
name; `capabilities` lists every collection with its id and asset count.
`has_findings: true` keeps assets
whose latest result of some check is a warning or a failure. In each
`evaluation`, `worst` counts only checks that ran: one that could not run is
in `counts` as `unavailable`, never the worst result.

### view_assets

```json
{"asset_ids": [907, 908, 909, 910], "max_px": 768}
```

One id: that image shrunk so its longest side is at most `max_px` (128 to
2048, default 768), as JPEG, or PNG when it has transparency. Two to 24 ids:
one contact sheet in the order given, a grid of square cells with each asset
id in a label in the cell's top-left corner, at most twice `max_px` on its
longest side. The text answer is
`{view, width, height, mime_type, bytes, cells}`, where each cell has its
`asset_id`, its `box` `[x, y, width, height]` in the picture, the asset's own
`width` and `height`, and the first 100 characters of its `prompt`. Videos are
refused; fetch them from `file_url`.

### fetch_asset

```json
{"asset_id": 907}
```

The original bytes inline, for clients that need them. To look at a result,
`view_assets` is smaller; to put it in a project, `export` `files` writes it
there. Images over 16 MB and videos are refused with the `file_url` to use;
credentials never go into a URL.

### import_asset

```json
{"paths": ["~/project/refs/face.png", "C:\\Users\\me\\Pictures\\coat.jpg"], "tags": ["ref"]}
```

`paths` takes 1 to 50 image files on the machine Brush runs on. `~` is
expanded, and under WSL a Windows path (`C:\...` or `C:/...`) is read from
`/mnt/c/...`. Each file takes the upload's checks: a regular file, at most
40 MB, that decodes as an image. The answer lists `assets` in the order sent,
each with its `path`, and `failed` with the index, path, code and reason of any
file that was not imported; the others are kept. Only when every file fails is
the call refused, with the list in `state.failed`. A file's contents are never
echoed.

```json
{"data_url": "data:image/png;base64,iVBOR...", "collection": "Courier"}
```

`data_url` is the other form, exactly one of the two. Only
`data:image/...;base64` URLs: an `http` URL is refused, so a call cannot make
the server fetch a remote file. `role: "mask"` stores a mask (white = change)
from one file or data URL; with `source_asset_id` its size must match that
image or it is `invalid_mask` and nothing is stored. A collection given by a
new name is created.

### transform_asset

```json
{"asset_id": 907, "crop": [0.1, 0.0, 0.9, 0.8], "rotate": 90, "resize": {"max_px": 1024}}
```

Writes a new gallery image and leaves the source as it was. `crop` is
`[x0, y0, x1, y1]` in fractions of the source; then `rotate` (0, 90, 180 or
270, clockwise) and `flip` (`horizontal` or `vertical`); then `resize`, either
`{max_px}` for the longest side or `{width, height}` (one of them keeps the
aspect ratio). The new asset's generator is `transform` (`mask` when the
source is a mask), and its `meta.post` records the source asset id and each
step. A request that would change nothing is refused. The answer is
`{asset, source_asset_id, applied}`. Over HTTP it is
`POST /api/assets/{id}/transform` with the same fields.

### annotate_assets

```json
{"asset_ids": [907, 908], "rating": 4, "add_tags": ["keeper"], "collection_add": ["Courier"]}
```

`tags` replaces the tags, `add_tags` adds to them. `trash: true` moves to the
trash (deletes are soft) and `trash: false` restores. Editing a trashed asset
is `conflict` until it is restored.

### evaluate

```json
{"asset_id": 907, "action": "corrections"}
```

`read` (the default) summarises each check (faces, sharpness, exposure,
near duplicates, identity) and lists what is not assessed. `run` runs the
checks again (`checks` limits them). `corrections` lists proposed fixes and
why other findings have none. `correct {finding}` queues one fix as a job;
each finding gets at most two attempts.

### references

```json
{"action": "save", "body": {"name": "Courier", "kind": "character",
 "description": "short silver hair", "images": [31, 32, 33]}}
```

Without `reference_set`, `save` creates. `images` fill the kind's role: a
character's `identity`, an outfit's `outfit`, a style's `style`, a scene's
`scene` and a generic set's `reference`; an optional `prompt` becomes the
profile prompt. The full form `{name, kind, definition}` still works, and a
refused shape answers with a working example and the roles that kind takes.
A character's answer has `identity_check`, one status per identity image
from the face cache (`not_scanned` until `identity` scans it), so a reference
with no usable face shows at save rather than at generation. With
`reference_set`, `save` takes `{definition, base_revision}` and a stale
revision is `revision_conflict`.
`get` takes an optional `revision`. `identity` summarises how a character's
reference faces agree; `score {asset_ids}` compares each asset with the
character. Neither returns a face vector.

### training

```json
{"action": "plan", "character": 12, "body": {"settings": {"steps": 1000, "resolution": 768}}}
```

`plan` reports what a run of that character would do and queues nothing:
the reference counts, which asset ids train, are held out or are rejected
and why, the settings, `estimate_minutes`, `peak_vram_gb`, whether it
`fits` this card (with `would_fit` settings when not) and `problems`, every
reason it cannot run. `start` takes the same body plus `captions` and
answers at once with the run id and its job; a run takes tens of minutes and
holds its device's GPU until it finishes or is canceled, so other jobs on that
device wait. `device` in the body of `plan`, `start` and `resume` is `local`
(the default) or `remote`: the connected session host trains, judged by its
card, while the run here mirrors its phase, checkpoints and estimates, and the
adapter is attached here. `remote` with no host is `remote_offline`; `resume`
without `device` continues where the last job ran. A repeated `request_id`
returns the same run (`duplicate: true`).
`list` (optionally for one `character`) and `get` give the phase, `device`, progress,
the chosen checkpoint and scale and whether the adapter was `attached`;
`get` adds the likeness numbers under `estimates`, which are automated
estimates from the app's face model, never a judgement of the adapter, and
`restarts` when training started again on another device.
`cancel` cancels the run's job as `job` `cancel` does, and `resume` queues
an unfinished run again from its last saved checkpoint. `delete {detach}`
removes the run, its files and its adapter; an attached adapter is refused
(`attached`, naming the character) unless `detach: true`. Results hold ids,
counts and scores, never a path, a face vector or an image. Nothing is
downloaded but the base model from the configured model source, and no
hardware is rented: a remote run uses a host that is already connected. `capabilities` lists a character's attached adapters
under its `characters` entry, with the model `variants` that apply each one.
A `turn` whose identity is that character applies the adapter when the job's
model is one of them (see the `character_adapters` setting under `turn`).
See [training](training.md).

### presets

```json
{"action": "update", "preset": "custom/storybook", "body": {"definition": {}, "base_revision": 2, "on_conflict": "copy"}}
```

A preset an agent saves is `custom` with `client: "mcp"`; `curated` is
reserved for presets that ship with the app. A stale `base_revision` is
`revision_conflict`, or a new copy with `on_conflict: "copy"`. See
[studio contracts](studio-contracts.md).

### recipes

```json
{"action": "save", "body": {"name": "Cup", "kind": "image_local",
 "params": {"prompt": "a cup", "seed": 11}, "expose": ["prompt"]}}
```

A recipe is one kind's settings frozen with a few exposed fields. Its
`input_schema` is what `run`'s `inputs` must match; an unknown input is
`unknown_setting` with the exposed fields as `valid_options`. `save` with
`recipe` replaces that recipe.

### variant_set

```json
{"action": "create", "body": {"name": "Animals", "request_id": "animals-2026-12-12",
 "recipe": {"stages": [{"preset": {"id": "custom/storybook"}, "prompt": "a {{animal}}",
 "axes": [{"name": "animal", "values": ["fox", "owl"]}]}]}}}
```

`preview` shows every variant and its readiness without side effects.
`status` waits up to `timeout` seconds (at most 60); `items: true` lists
them. `cancel`, `retry {include_canceled}` and `rerun_item {reseed, cascade}`
with `item`. See [Variant Sets](api.md#variant-sets).

### export

```json
{"action": "files", "asset_ids": [907, 908], "dir": "~/site/assets", "format": "webp",
 "max_px": 1600, "names": ["hero", "hero-alt"]}
```

`files` writes 1 to 100 assets into a folder on this machine, made if missing,
and answers with each file's absolute `path`, `bytes`, `width` and `height`.
`dir` takes `~` and, under WSL, Windows paths, but not the app's own output
folder. `format` is `original` (the default: the stored file as it is),
`png`, `jpg` or `webp`; `max_px` shrinks the longest side and never enlarges.
A JPEG has no transparency, so a cut-out is laid on white. Default names are
the asset id and a few words of its prompt (`asset-907-red-lighthouse.png`);
`names` gives one bare file name per asset, with or without its extension.
Each file is written to a temporary file in the same folder and renamed, so it
is whole or absent. An existing file is never replaced unless
`overwrite: true`: the refusal names it, and nothing is written. Every name is
checked before the first file is written.

The `embed_metadata` setting that governs the gallery ZIP export applies: with
it off, a re-encoded file carries no prompt or settings, and an original that
carries them is re-encoded without them. `embed_provenance` governs the
machine-generated XMP mark the same way.

```json
{"action": "sprites", "variant_set": 5, "profile": {"mode": "grid", "columns": 4}}
```

`sprites_preview` gives the pages and frame rectangles without writing
anything; `sprites` builds, validates and publishes an artifact. `artifact`
reads one, `fetch` returns its bytes up to 16 MB.

### canvas

```json
{"action": "add_layer", "canvas": 2, "body": {"base_revision": 3, "asset_id": 907}}
```

`create {name, document}`, `save {document, base_revision}` (a stale one is
`revision_conflict`), `flatten {allow_missing}` writes a new gallery image,
and `add_layer {base_revision, asset_id | job_id, from_layer}`.

### Images and the resource

Results carry resource links (`brush://assets/{id}`) and `file_url`. The
bytes stay on this machine until the client fetches them.
`brush://assets/{id}` is a JSON resource (the asset record and `file_url`),
not the image. `inline_images: true` attaches the `view_assets` view of the
answer's images at 768 px: the image itself when there is one, one contact
sheet when there are several (up to 24), followed by its cell map as text.

### Errors

A refused call has `isError: true`; its structured content, and its text, is
one JSON problem object, the same one `POST /api/jobs` returns:

```json
{
  "detail": "'promt' is not a setting of image_local (valid: ...)",
  "code": "unknown_setting",
  "field": "promt",
  "valid_options": ["prompt"],
  "suggestions": ["Did you mean 'prompt'?"]
}
```

`detail` is always a string. `field`, `valid_options` and `suggestions` are
present when the server knows them. An argument of the wrong type is
`invalid_request` naming the field, and an unknown tool is `not_found` with
the real names. Other codes include `missing_input`, `out_of_range`,
`invalid_option`, `kind_unavailable`, `remote_offline`, `revision_conflict`,
`request_conflict`, `conflict` and `too_large`.

## Removed tool names

The surface went from 53 tools to 16 (17 since `training`). The old names were removed without
aliases.

| Old tool | Use instead |
| --- | --- |
| `list_kinds` | `capabilities` |
| `describe_kind` | `capabilities` with `kind` |
| `list_targets` | `capabilities` (`operations`, `remote_gpu`) |
| `list_processors` | `capabilities` (`finishing`) |
| `generate` | `turn`, or `run` with a kind request |
| `edit` | `turn` with an edit intent, or `run`; import images first with `import_asset` |
| `get_job` | `job` |
| `wait_job` | `job` `wait` |
| `cancel_job` | `job` `cancel` |
| `replay_job` | `job` `replay` |
| `get_plan` | `job` with `full: true` |
| `search_library` | `search_assets` |
| `import_mask` | `import_asset` with `role: "mask"` |
| `list_recipes`, `get_recipe`, `save_recipe` | `recipes` |
| `run_recipe` | `run` with `{recipe, inputs}` |
| `list_presets`, `get_preset`, `preset_revisions`, `save_preset`, `update_preset`, `clone_preset`, `archive_preset` | `presets` |
| `resolve_preset` | `run` with a preset request and `dry_run: true` |
| `run_preset` | `run` with a preset request |
| `list_reference_sets`, `get_reference_set`, `save_reference_set`, `update_reference_set`, `archive_reference_set` | `references` |
| `preview_variant_set`, `create_variant_set`, `wait_variant_set`, `cancel_variant_set`, `retry_variant_set`, `rerun_variant_item` | `variant_set` |
| `preview_sprite_export`, `create_sprite_export`, `get_artifact`, `fetch_artifact` | `export` |
| `list_canvases`, `get_canvas`, `create_canvas`, `save_canvas`, `flatten_canvas`, `add_canvas_layer` | `canvas` |
| `list_resources`, `get_resource`, `rescan_resources` | HTTP only: `/api/resources` |

The resources `brush://kinds`, `brush://kinds/{kind}`, `brush://jobs/{id}`,
`brush://recipes` and `brush://recipes/{key}` were removed too; their content
comes from `capabilities`, `job` and `recipes`. `brush://assets/{id}` stays.

## Who submitted the job

Each job stores a client label, copied into the metadata of the files it
produces and returned as `client` on the job and those assets.

| Caller | Label |
| --- | --- |
| The browser UI | `ui` |
| An MCP tool | `mcp` |
| A request carrying the API token | `API_TOKEN_NAME`, or `api` when that is empty |

`API_TOKEN_NAME` is a provenance label, not a credential. It may contain
letters, digits, spaces, and `.` `_` `-`, up to 64 characters.

## Cursor

Cursor speaks Streamable HTTP. In MCP settings:

```json
{
  "mcpServers": {
    "brush": {
      "url": "http://127.0.0.1:8000/api/mcp",
      "headers": {"Authorization": "Bearer ${env:BRUSH_API_TOKEN}"}
    }
  }
}
```

Leave the header out when `API_TOKEN` is unset. Set `BRUSH_API_TOKEN` in the
environment Cursor launches from when a token is set.

## Claude Desktop

Claude Desktop speaks stdio. On the machine running Brush:

```json
{
  "mcpServers": {
    "brush": {
      "command": "/home/me/wizards-brush/scripts/brush-mcp.sh",
      "env": {"BRUSH_API_TOKEN": "…"}
    }
  }
}
```

Windows talking to a Brush install inside WSL uses `wsl` as the command. The
script path is the Linux path of this checkout:

```json
{
  "mcpServers": {
    "brush": {
      "command": "wsl",
      "args": ["-e", "/home/me/wizards-brush/scripts/brush-mcp.sh"],
      "env": {"BRUSH_API_TOKEN": "…"}
    }
  }
}
```

Omit `BRUSH_API_TOKEN` when the app has no token. The bridge prints protocol
errors as JSON-RPC on stdout and anything it could not deliver on stderr, so
the client's message stream stays valid JSON.

## Trying the surface without a GPU

These are development tools, not part of the product.

- `scripts/dev_fake_worker.py` is a stand-in session host. It answers
  `/api/host/health` and runs `image_colab`, `image_edit` and `inpaint_remote`
  with a Pillow placeholder. `--delay`, `--slow-prompt` and `--fail-prompt` make jobs
  slow or failing.
- `python scripts/dev_scratch_app.py <name> [port]` starts that stand-in and an
  app with its own library under `.runtime/tmp/<name>/`, the local GPU
  hidden, so every job runs on the stand-in. `stop <name>` stops both.
- `scripts/mcp_cli.py` lists the tools and calls them over streamable HTTP,
  printing what a client receives and logging each call.

`benchmarks/mcp/` uses all three to measure how well an agent completes
ordinary requests through MCP.
