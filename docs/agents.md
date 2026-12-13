# Agents

An agent drives Brush through [MCP](https://modelcontextprotocol.io) or the
OpenAI image API, both mounted on the same app as the [HTTP API](api.md).
Every tool calls the service the matching HTTP route calls, and validates its
arguments with that route's own models. There is no second generation path.

The app has to be running (`make dev` or `make start`) before a client connects.

## The usual path

1. `capabilities` once. It lists what can run where, the saved characters,
   outfits, styles and scenes by id, the intent vocabulary and the limits.
2. `turn` with an intent. The server compiles it into jobs, queues them and
   waits up to 55 seconds.
3. `session` `read_turn` (or `job` `wait`) until `settled` is true, then
   `fetch_asset`, `annotate_assets` or `evaluate` the outputs.

A saved character and outfit, then six more of the same, is two calls after
discovery:

```json
{"tool": "turn", "arguments": {"body": {
  "text": "A woman reading in a sunlit cafe, film photograph",
  "intent": {"operation": "generate", "references": {
    "identity": {"reference_set": 12}, "outfit": {"reference_set": 14}}}}}}
```

```json
{"tool": "turn", "arguments": {"session_id": 3, "body": {
  "parent_id": 41, "text": "Six more, same character and outfit",
  "intent": {"operation": "variations", "target": 907, "count": 6,
             "keep": ["identity", "outfit"]}}}}
```

The first call starts a session titled from the text. The second continues
from turn 41, so its references and settings carry over; `target` is one of
that turn's outputs. Each answer holds the jobs, the outputs so far and
`compiled`, the compiler's account of its choices.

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
| `search_assets` | Find gallery assets by text, rating, favourite, collection or meaning; list the trash. |
| `fetch_asset` | An image's full-resolution bytes, up to 16 MB. |
| `import_asset` | Add an image or a mask from a data URL and get its asset id. |
| `annotate_assets` | Rate, favourite, tag, file into collections, trash or restore. |
| `evaluate` | What the checks found on an image; run them again; list and run proposed fixes. |
| `references` | Saved characters, outfits, styles and scenes: list, get, save, archive, identity summary, score. |
| `training` | Train a character's LoRA adapter here: plan, start, list, get, cancel, resume, delete. |
| `presets` | Versioned studio presets: list, get, revisions, save, update, clone, archive. |
| `recipes` | Saved recipes: list, get, save. Run one with `run`. |
| `variant_set` | Batches over named axes: preview, create, status, cancel, retry, rerun one item. |
| `export` | Sprite sheets and atlases from a variant set as artifacts; read or fetch an artifact. |
| `canvas` | Layered canvas documents: list, get, create, save, flatten, add a layer. |

A tool with an `action` argument does what that action names. `body` is the
JSON body of the matching HTTP route, checked by the same model, so the
[HTTP guide](api.md) documents every field. None of the tools starts or rents
hardware, changes the routing policy (whether Auto may use a remote worker is
the person's choice in Settings), or changes a secret or the network exposure.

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
`full: true` returns whole records (params, metadata, plans). Image bytes come
only from `fetch_asset`, or as 512 px previews with `inline_images: true`.

### capabilities

```json
{"kind": "image_local"}
```

Without arguments: `operations` (each operation's kinds by backend, whether
it is available and why not, and its models), `remote_gpu`, `intent`,
`characters`, `outfits`, `styles`, `scenes`, `reference_sets`, `presets`,
`recipes`, `finishing` and `limits`. `intent_schema: true` adds the full
intent JSON Schema. With `kind`: that kind's inputs and the settings JSON
Schema `POST /api/jobs` enforces. Do not invent settings; unknown names and
out-of-range values are refused.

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
and a Remote GPU job's polling loop tells the worker), `canceled`,
`settled_otherwise` (it finished first) or `already_settled`. Until the job
settles, `settled` is false. `timeout` waits for that. Saved outputs are kept.

### search_assets

```json
{"q": "lighthouse", "min_rating": 3, "limit": 20}
```

`semantic: true` ranks by meaning. At most 50 a page; pass `next_cursor` as
`cursor`. `trashed: true` lists the trash.

### fetch_asset

```json
{"asset_id": 907}
```

For clients that cannot send the API token to `file_url`. Images over 16 MB
and videos are refused with the `file_url` to use; credentials never go into
a URL.

### import_asset

```json
{"data_url": "data:image/png;base64,iVBOR...", "tags": ["ref"], "collection": "Courier"}
```

Only `data:image/...;base64` URLs: an `http` URL is refused, so a call cannot
make the server fetch a remote file or read a local one. `role: "mask"`
stores a mask (white = change); with `source_asset_id` its size must match
that image or it is `invalid_mask` and nothing is stored. A collection given
by a new name is created.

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
 "definition": {"roles": [{"role": "identity", "entries": [{"asset_id": 31}]}]}}}
```

Without `reference_set`, `save` creates; with it, `save` takes
`{definition, base_revision}` and a stale revision is `revision_conflict`.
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
holds the local GPU until it finishes or is canceled, so other local jobs
wait. A repeated `request_id` returns the same run (`duplicate: true`).
`list` (optionally for one `character`) and `get` give the phase, progress,
the chosen checkpoint and scale and whether the adapter was `attached`;
`get` adds the likeness numbers under `estimates`, which are automated
estimates from the app's face model, never a judgement of the adapter.
`cancel` cancels the run's job as `job` `cancel` does, and `resume` queues
an unfinished run again from its last saved checkpoint. `delete {detach}`
removes the run, its files and its adapter; an attached adapter is refused
(`attached`, naming the character) unless `detach: true`. Results hold ids,
counts and scores, never a path, a face vector or an image. Nothing is
downloaded but the base model from the configured model source, and no
hardware is rented. `capabilities` lists a character's attached adapters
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
not the image. `inline_images: true` attaches one PNG preview per image,
at most 512 px on the long side.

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
| `prepare_resource_on_remote`, `resource_preparation_status` | HTTP only: copying to a Remote GPU worker stays a person's action |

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
| An OpenAI image request | `openai`, or `API_TOKEN_NAME` when that is set |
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

## OpenAI images

Base URL:

```
http://127.0.0.1:8000/api/openai/v1
```

There is no bare `/v1`. Host, token, Origin and Fetch-Metadata checks apply to
paths under `/api`. A second prefix would be a second copy of that boundary,
and clients that hard-code `https://api.openai.com/v1` already set `base_url`.

Authentication is the same as the rest of `/api`. The OpenAI SDK sends
`Authorization: Bearer`. `X-API-Token` also works. With `API_TOKEN` unset, a
loopback `Host` needs no credential.

A missing or wrong token is still `{"detail": "unauthorized"}`. That answer
comes from the shared middleware, before this route builds its own envelope.
Every other refusal from these routes is:

```json
{"error": {"message": "n must be between 1 and 8", "type": "invalid_request_error", "param": "n", "code": "out_of_range"}}
```

`message` is the same text `POST /api/jobs` puts in `detail`. `param` is the
field. `code` is the same stable code (`unknown_setting`, `out_of_range`,
`invalid_option`, `unsupported_parameter`, `invalid_request`, and the rest).
A failed job is `type: "server_error"`. A canceled job is 409. A wait that
exceeds `OPENAI_COMPAT_TIMEOUT` (default 300 seconds) is 504:

```json
{"error": {"message": "timed out after 300s waiting for job 12", "type": "timeout", "param": null, "code": "timeout", "job_id": 12}}
```

The job keeps running. Send the same `Idempotency-Key` to wait for it again.
Keys that already match the 16–128 `[A-Za-z0-9_-]` rule are stored as
`request_id`. Any other key is stored as the sha256 hex of its trimmed text.

### Models

`GET /models` lists one friendly id per configured image variant. `description`
is that variant's catalogue note. Raw ids are accepted and are not listed.

| Catalogue row | Friendly id | Raw id |
| --- | --- | --- |
| local / turbo | `brush-fast` | `local/turbo` |
| local / \<name\> | `brush-<name>` | `local/<name>` |
| remote / quality | `brush-remote` | `remote/quality` |
| remote / \<name\> | `brush-<name>` | `remote/<name>` |

`local/turbo` is `brush-fast` because that is the distilled default.
Remote `quality` is `brush-remote` so it does not collide with local
`brush-quality`. `colab/<name>` is accepted as an alias of `remote/<name>`
and is not listed. An unknown or unconfigured id is 400 `invalid_option` on
`model`. It does not fall back to another model.

### Calls

`POST /images/generations` queues `image_local` or `image_colab`.
`POST /images/edits` queues `inpaint` or `img2img` on the local lane, and
`inpaint_remote` or `image_edit` on the remote lane, depending on whether a
mask was sent.

| Field | What happens |
| --- | --- |
| `prompt` | Required. Becomes `params.prompt`. |
| `model` | A friendly or raw id. Omitted means `brush-fast`. |
| `n` | `batch`, from 1 to 8. A kind with no batch control accepts only 1. |
| `size` | A named ratio (`1:1`, `3:4`, `4:3`, `2:3`, `3:2`, `9:16`, `16:9`) becomes `aspect`. `WxH` becomes `aspect: "Custom"` plus `width` and `height`, each side 16–8192. `auto` or omitted keeps the kind's default. |
| `response_format` | `b64_json` (default) or `url` (absolute `/api/assets/{id}/file`). |
| `output_format` | `png` only. `jpeg` and `webp` are 400 `unsupported_parameter`. |
| `background` | `transparent` adds the `background_removal` finish step. `opaque` and `auto` leave the image opaque. |
| `quality`, `style`, `moderation`, `input_fidelity`, `output_compression` | Ignored. The response carries `X-Brush-Warning`. |
| `stream` | `true` is 400. `false` or omitted waits for the finished image. |
| `partial_images` | Greater than 0 is 400. |
| `user` | Dropped. It is an end-user label, not a generation setting. |

Edits take multipart `image`, `image[]` and `mask` files, or JSON data URLs
(`image`, `images[].image_url`, `mask`). An `http` or `https` URL is 400, so
this route cannot be pointed at another server.

The response is `{created, data, output_format, brush}`. `brush` holds
`job_ids`, `asset_ids`, each asset's `meta`, and `size` as the delivered
`WxH`. Top-level `size` is included only when it is one of `1024x1024`,
`1024x1536` or `1536x1024`. The official SDK's `ImagesResponse.size` is that
literal, and any other string makes the client discard a response that
already holds the image. Ratios and other pixel sizes stay on `brush.size`.

A kind with no aspect control ignores `size` and says so in `X-Brush-Warning`.
`image_edit` and `inpaint_remote` have no model picker: the id selects the
lane, and a variant other than that lane's default warns that the edit uses
the lane's edit model.

```python
import os

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/api/openai/v1",
    api_key=os.environ["BRUSH_API_TOKEN"],
)
image = client.images.generate(
    model="local/klein",
    prompt="a ceramic cup",
    size="1536x1024",
)
```

`GET /models` also publishes friendly ids such as `brush-fast`. Both forms
queue the same job. Leave `api_key` as any non-empty string when `API_TOKEN`
is unset; the SDK requires the argument, and the app ignores it until a token
is configured.

## Trying the surface without a GPU

These are development tools, not part of the product.

- `scripts/dev_fake_worker.py` is a stand-in Remote GPU worker. It speaks the
  worker protocol and answers every image, edit and inpaint request with a
  Pillow placeholder. `--delay`, `--slow-prompt` and `--fail-prompt` make jobs
  slow or failing.
- `python scripts/dev_scratch_app.py <name> [port]` starts that worker and an
  app with its own library under `.runtime/tmp/<name>/`, the local GPU
  hidden, so every job runs on the stand-in. `stop <name>` stops both.
- `scripts/mcp_cli.py` lists the tools and calls them over streamable HTTP,
  printing what a client receives and logging each call.

`benchmarks/mcp/` uses all three to measure how well an agent completes
ordinary requests through MCP.
