# UI, HTTP and MCP parity

What each surface can do today, row by row (build spec section 10). Each
capability is implemented once in service code; HTTP and MCP are adapters
over it, so a cell marked supported for both runs the same code. "Not yet"
names the packet that adds it. Checked against the tree on 2026-12-12; tests
named in the last column pin the MCP side.

| Capability | UI | HTTP | MCP | Pinned by |
| --- | --- | --- | --- | --- |
| Text to image | Supported (generator form, submitted as `POST /api/jobs`) | Supported (`POST /api/jobs` kind or preset form) | Supported (`turn` with a generate intent; `run` with a kind or preset request) | `test_mcp_server.py`, `test_mcp_studio.py` |
| Reference / image editing | Supported (Image Edit, Studio reference roles) | Supported (`image_edit`, preset `references`, `inputs.reference_sets`) | Supported (`turn` with references by role; `run` with `inputs.images`, `inputs.references` or `inputs.reference_sets`) | `test_mcp_studio.py`, `test_reference_sets.py` |
| Inpaint / outpaint | Supported | Supported | Supported (`turn` with `mask`; `run` with kinds `inpaint`, `inpaint_remote`, `outpaint` and `inputs.mask`) | `test_job_api.py` |
| Mask import / creation | Supported (mask painter and mask upload, imported as `mask` assets; set mask upload) | Supported (`POST /api/assets/import` role `mask`, `POST /api/variant-sets/masks`) | Supported (`import_asset` with `role: "mask"` from a path or data URL; `region_mask` and `matte` kinds through `run`) | `test_mcp_studio.py` |
| Refine | Supported (asset viewer) | Supported (kind `refine`) | Supported (`run` with kind `refine`) | `test_job_api.py` |
| Ordered finishing, upscale, background removal | Supported (finishing editor, Tools) | Supported (`finish_steps`, preset `finish`, tool kinds) | Supported (`finish_steps` in `params`, preset `finish`, tool kinds through `run`) | `test_resolver.py` |
| Video generation and video tools | Supported | Supported | Supported (`run` with the video kinds; `inputs.last_frame` for FLF2V) | `test_api.py` |
| Preset create / read / update / archive | Supported (Preset library, Save as preset) | Supported (`/api/studio/presets`) | Supported (`presets` save, get, revisions, update, clone, archive) | `test_mcp_studio.py` |
| Resolve / run / replay a preset | Supported (Studio) | Supported (preset form of `POST /api/jobs`, `/api/jobs/{id}/replay`) | Supported (`run` with a preset request, `dry_run` to resolve; `job` replay, and `full` for the stored plan); same hashes as HTTP | `test_mcp_studio.py` |
| Reference-set management | Supported (Reference sets page, Studio role pickers) | Supported (`/api/reference-sets`) | Supported (`references` list, get, save, archive, identity, score) | `test_mcp_studio.py`, `test_reference_sets.py` |
| Saved-generator check / run | Supported (Recipes) | Supported (`/api/recipes/{key}/run`) | Supported (`recipes`; `run` with `{recipe, inputs}`) | `test_mcp_server.py` |
| Variant Set preview / create / status / cancel / retry / rerun / export | Supported (Variant Sets pages, preset stages) | Supported (`/api/variant-sets/*`, stage `preset`) | Supported (`variant_set` preview, create, status, cancel, retry, rerun_item); ZIP export over HTTP only, sheets and atlases over MCP too | `test_mcp_studio.py`, `test_variant_sets_presets.py` |
| Sprite sheet / atlas export | Supported (Variant Set detail, Sheet / atlas) | Supported (`/api/variant-sets/{id}/sprites[/preview]`, `/api/artifacts/{id}[/file]`) | Supported (`export` sprites_preview, sprites, artifact, fetch) | `test_sprite_export.py`, `test_spritesheet.py` |
| Result search / inspect / download | Supported (Gallery) | Supported (`/api/assets`, `/api/assets/{id}/file`) | Partial: `search_assets`, `annotate_assets`, `job`, `brush://assets/{id}`, `fetch_asset` for images up to 16 MB; videos and larger files only through `file_url` | `test_mcp_studio.py` |
| Job cancellation | Supported | Supported (`/api/jobs/{id}/cancel`) | Supported (`job` cancel, which separates requested from settled) | `test_mcp_studio.py` |
| Targets and routing policy | Supported (Settings → Routing, Remote GPU panel) | Supported (`/api/targets`, `PUT /api/targets/policy`) | Read-only by design (`capabilities` `remote_gpu.routing`): an agent cannot widen where inputs may go | `test_mcp_server.py` |
| Resources: inventory, local import, provider import, remote preparation | Supported (Resources page) | Supported (`/api/resources/*`); provider imports with P07 | Not over MCP: `capabilities` names each kind's models; inventory, rescans and Remote GPU preparation stay on HTTP and the UI | - |
| Canvas document operations | Supported (Canvas page; Open in canvas from the asset viewer) | Supported (`/api/canvas/*`) | Supported (`canvas` list, get, create, save, flatten, add_layer); edits run through `turn` or `run` and come back with add_layer | `test_canvas.py` |
| Character adapter training | Not yet (no training page) | Supported (`/api/reference-sets/{id}/training[/plan]`, `/api/training-runs/*`) | Supported (`training` plan, start, list, get, cancel, resume, delete) | `test_adapter_training.py` |

## Client classes

| Client | Supplies images | Retrieves results |
| --- | --- | --- |
| A local coding client with a shell (Claude Code, Cursor) | File paths to `import_asset`, or asset ids from `POST /api/assets/import` | `export` `files` into its project folder, `view_assets` to look, or `GET /api/assets/{id}/file` with the `X-API-Token` header |
| A no-shell, browser-style MCP client | `data:` URLs to `import_asset` | `view_assets` or `inline_images` to look, `fetch_asset` for full resolution (images up to 16 MB) |

Network reachability and the API token are installation requirements: an
unreachable server or a 401 is not a failed generation. Body size, host and
origin checks are the same for MCP as for the rest of `/api`.
