# User guide

The Wizard's Brush starts with one task: make or edit an image on this
computer using a model configured for Brush. It does not make you create a
preset, configure a graph or start a conversation.

## Make a first image

1. Open **Studio**. Pick a local model and describe the image.
2. To edit instead, upload one reference image or choose it from **Library**.
   Select a model that supports edits and describe the change. Brush does not
   choose a different model for you.
3. Choose **Generate**. For a model that isn't yet installed, the button
   says **Download model and generate** instead. No model downloads as you
   choose or preview it. A configured remote worker does not take over.
4. Download the result, or find it later in **Library**. Activity still
   links to jobs that are running or waiting.

## Where previous work lives

- **Workspaces** opens the previous conversation, preset, batch, character,
  canvas, tool and hardware screens. Existing work remains where it was
  saved. For daily image creation you don't need any of them.
- The previous **Preset Studio** runs saved revisions and preserves prior draft
  overrides. Use **Export this request** to save the exact draft as JSON.
  Manage preset definitions through **Studio presets**; the old inline
  adapter/finishing authoring and dashboard widgets are no longer duplicated
  in this runner.
- **Library** holds the original image files, including earlier work.
  Use its existing download and bulk export controls. Trash still lets
  you restore items you previously deleted.
- Old bookmarks and hand-offs still work. Links such as
  `/?session=5&turn=2` open the same conversation and turn; all existing
  API and MCP routes are unchanged.

A seed makes a workflow repeatable only when the model and effective settings
also match. Reuse from the asset inspector restores the recorded values; values
that no longer exist are surfaced rather than silently substituted.

## Conversations

**Create** opens on your most recent conversation, with the list of
conversations on the left (behind the clock button on a phone). Each one keeps
every turn you made, and you can reopen it months later and carry on.

- **Start from a character.** With no conversation open, your saved
  characters are offered as starts; **Use in Create** on a character or outfit
  does the same. The character and outfit then appear as chips above the text
  box and stay with the conversation until you remove or replace them. **Add
  reference** binds a character, outfit, style or scene you saved, or pictures
  from the library, to a role.
- **Describe and send.** Each new image starts with a fresh description.
  References and settings carry over, so repeat any scene details you want to
  keep. Enter sends and Shift+Enter starts a new line.
- **Planned prompt.** In an existing conversation, expand the plan below the
  box to see the model, the description with any profile instructions, and the
  reference images in order. For multiple jobs the preview shows the first.
  If the plan changes between preview and Send, nothing is queued. Brush shows
  the updated plan so you can check it before sending again.
  A saved character can carry selected views from an agent's earlier turn.
  Reselecting the saved character uses the saved defaults at the revision
  listed when you opened the picker.
  Brush shows problems beside the control they concern.
- **Edit and variations.** Every image has **Select**, **Edit this** and
  **More like this**. Editing changes that image as your words say. More like
  this makes new images that keep what you tick (character and outfit by
  default) and choose how many; your words are kept with the turn but the
  model is given the prompt that made the image, unless you write a new
  description.
- **Branching.** **Continue from here** on an earlier turn makes your next
  message a new branch from it; nothing later is lost. Where a turn has other
  versions, **1 of 2** switches between them. A failed turn has **Retry**,
  which tries it again as another version.
- **How this was made.** Every turn has this disclosure: where it ran and why,
  the prompt and what the model was finally told, the pictures it saw in
  order with their roles, each decision taken, and anything that was not used
  and why.

## Start from an image

The launcher groups workflows by what you already have:

- **Remix an image** changes the whole composition while preserving influence from the source.
- **Replace part of an image** uses a painted mask; only the selected region is regenerated.
- **Extend past the edges** adds canvas around the source and composites the original pixels back in.
- **Edit by instruction** sends one to three reference images to the configured Remote GPU editor.
- **Copy a pose or composition** uses local ControlNet when its optional dependencies and safe device settings are enabled.
- **Animate an image** uses the selected Remote GPU video engine.

An image or mask you upload to one of these forms is added to the library
first, as an imported asset (a mask as a mask asset), and the job uses it from
there. Picking an image from the library or remixing one reuses it without a
copy. A mask must be the same size as its image and must not be empty.

When a setting cannot run as asked, the job is not queued. The message appears
beside that setting and says what would run instead, for example the nearest
frame count a Wan video accepts or the size a Custom aspect snaps to.

## Prompts, presets, and wildcards

Use `{red|blue|green}` for an inline choice. Use `__lighting__` or another
double-underscore name to sample from a file in `wildcards/`. Manage those files
from **Settings -> Wildcards**.

Save useful prompt fragments as presets instead of copying entire workflows.
X/Y Grid can compare prompt text or numeric controls across a repeatable matrix.
Grid cells retain their effective parameters and seed derivation.

## Queue behavior

Local and remote work use separate lanes, so network-bound remote jobs do not
block the local GPU. Local GPU operations are serialized to protect VRAM. You
can reorder queued work, cancel a running job cooperatively, skip queued work,
or rerun a completed job.

Queued jobs survive a normal restart and are resumed. Jobs that were actively
running are canceled during reconciliation because their original handler no
longer exists.

A failed job is announced once, when it fails; reloading the page does not
announce it again. The jobs of a variant set are summarised by their set
instead: one notice when the set settles, with its counts.

## Saved recipes

**Collections -> Recipes** is a saved generation or edit: the settings you
have now, plus the few fields a later run should ask for. It is not a variant
set. The **Save as recipe** button on a variant set still saves that set's
axes and template; the button on a generator saves this kind of recipe.

Open a generator, set it up, and choose **Save as recipe**. Check the fields
the next run may change. Everything else stays as it was when you saved. A
guidance value left at the model's default follows a different model if you
expose the model and pick another one later. A guidance value you set
yourself stays. A recipe with nothing checked runs as a one-step setup.

The image on the form is not stored. For an edit, leave **Source images**
checked, or pick an image that is already in the gallery.

**Run recipe** queues a normal job. **Check** confirms the form without
queueing. Ctrl / ⌘ + Enter runs while the form is focused, and does nothing
while the form is busy or a gallery dialog is open. **Delete recipe** removes
the definition; jobs already queued stay in the queue.

## Existing variant sets

Open **Workspaces → Batches, recipes and presets** to browse existing runs.
Download a set's frozen recipe as JSON or export its rendered output archive.
The old new-set link opens a recovery page where you can download the exact
unsaved browser draft. It does not alter that draft or queue work.
The [Variant Sets API](api.md#variant-sets) remains available, and
[Brush 0.5.0](https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.5.0)
still has the previous visual authoring interface.

### Progress, retry and rerun

The set page counts expected, done, running, queued, waiting, failed, invalid,
blocked and canceled variants - for example 48 expected, 46 done, 1 failed,
1 invalid - and lists every combination with its values, output, state, reason
and validation.

- **Retry failed** reruns only failed and invalid variants, from the exact
  parameters that failed. Successful variants are never touched.
- **Cancel remaining** stops queued and waiting variants; a running one stops
  at its next step. Finished variants keep their results, and **Resume
  canceled** picks the rest up again.
- **Rerun** and **New seed** on a row run one variant again on purpose, even a
  successful one. Earlier attempts stay in its history. In a staged set a rerun
  leaves what later stages made from it as it is; **+ later stages** reruns the
  variant and then everything derived from it.
- **Retry** in the queue (**Models and hardware -> Queue**) for a failed child retries its variant, so the set
  keeps tracking it.

A derived stage shows what each variant was made from, and a long stage shows
100 rows at a time.

### Names and export

Output names come from a template over the axes: `{{material}}/{{color}}_{{finish}}`
gives `wood/red_matte.png`. `{{axis}}` is the value's identifier (lower case,
hyphenated), `{{axis.value}}` the value as written, `/` makes a folder, and the
extension comes from the file. A **prefix** is put in front of every name exactly
as written: end it with `/` to make a folder (`catalogue/` gives
`catalogue/wood/red_matte.png`) or with `-` for a name prefix. A blank template uses every axis and cannot
collide. A template that would give two variants one name is refused before
anything runs, and names cannot leave the export folder.

**Export ZIP** holds every successful output of the final stage under its name,
plus `wizards-brush-manifest.json`: the set and its recipe snapshot, and for each
file its key, axis values, output name, asset id, source lineage, operation,
validation and - unless generation metadata is off in **Settings -> File
metadata** - model, prompt, seed and settings. Variants that were not exported
are listed with their state and reason. Library files keep their own unique
names; export names apply only inside the archive.

### Restarts

Sets survive restarts. Queued variants resume on their lanes. A variant that was
running is canceled with "interrupted by restart" and can be retried. A variant
that finished while the app was stopping is settled at startup, and a derived
stage continues from it.

## Library and files

The library supports text search, captions, tags, favorites, ratings,
collections, comparisons, and soft deletion. Trash (a tab of Library) hides an asset everywhere
else; permanent purge is the only operation that removes its file.

Generated files can embed two independent records:

- **Generation settings** - prompt, seed, model, adapters, and effective workflow values for replay.
- **AI provenance** - a standardized IPTC declaration that AI contributed to the pixels, without exposing the prompt.

Change these defaults in **Settings -> File metadata** before generating files
that will leave the private library. Disabling generation metadata also removes
it from future ZIP manifests and suppresses video sidecars; the private database
record remains available for library workflows. Existing PNG files are not
rewritten or scrubbed.

### Checks and fixes

After an image is saved, the app checks it in the background on the CPU. Open
an image to see its **Checks**: one line when nothing was flagged, and open
when something was. A check that passed says only that its own measurement
stayed within its bound. Checks are kept apart from your star rating and
review, which stay yours.

- **Measured**: faces (count, and any face that is small or touches the
  edge), sharpness (soft faces or a soft whole image), exposure (clipped
  pixels) and near duplicates among the outputs of the same job. Each result
  shows its number and bound under **Numbers**. **Show on image** outlines a
  flagged face.
- **Estimated**: whether a face matches the character or reference face the
  job kept. It is a learned similarity, not a measurement, and is never fixed
  automatically.
- **Not assessed**: hands, anatomy, skin texture and text legibility. No
  validated detector exists for them, so a clean result says nothing about
  them.

In the Library a tile with a finding gets one small mark; hover or focus the
tile to read it. **Has findings** limits the Library to those images. A near
duplicate links to a comparison with its twin.

Some measured findings have a fix: today a soft face, which the detail tool
re-renders. **Try this fix** says what will run and on what, and how many
attempts are left (two per finding, counted from the original). The fix makes
a new image and keeps the original; the same check then measures the output
and says whether the face now measures above the softness bound or the
finding remains.
Findings with no fix say why.

## Models and adapters

The model picker only shows configured slots. Local models stay loaded while
they fit on the GPU together, so going back to one already used is immediate;
a model that has to make room for another reloads on its next use. A Remote
GPU holds one image model, so switching there includes a long load. Queue
affinity groups jobs for models already loaded to avoid needless reloads.

Place `.safetensors` LoRA adapters in `models/loras/`. Pickle-backed `.pt` and
`.bin` adapters are not catalogued or loaded because they can execute publisher-
controlled Python. Convert a legacy adapter only in an isolated, trusted
environment, then review its license and provenance before using the result.

## Finishing tools

The **Finish** preset expands into recorded detail, face-restoration, and
upscale steps. These operations are explicit and appear in the saved metadata.
The detail step re-renders small faces with the image's own model, its LoRAs
and, for a reference edit, its identity references, keeping the head's pose
and lighting and blending back only the face itself. **Faces to detail**
switches between small faces only (the default) and every face. A
conversation turn with a character whose trained adapter applies turns it on
by itself; `face_detail: false` in the turn's settings turns that off.
Upscaling is tiled and local CPU work is capped so finishing does not monopolize
the workstation. Any image generation and every variant set stage can add
further named steps, such as background removal to a real PNG alpha channel and
resizing to an exact canvas; they are recorded in the same processing history.

**Create -> Tools -> Background** runs the background matte (BiRefNet-lite, MIT) on an
image you already have: **Cut out the subject** saves a transparent PNG, and
**Mask the subject** or **Mask the background** saves a mask (white = change)
for inpainting or a variant set. Viewers show transparency on a checkerboard.

## Scripting and the API

Everything here is also available over HTTP, and the interface is one client of
that API. The [API guide](api.md) covers bringing images in, queuing any
generator or tool, waiting for results and running variant sets from a script.

To see the request for what is on screen, use **Copy as** (the copy icon at
the top of any generator's panel). It offers the job API `curl` command, an
MCP `generate` or `edit` call. **Copy API request** in the variant set editor copies
the set as `curl`.

## Remote GPU

Remote generation is optional and uses a session host, this app started with
`SESSION_HOST=true` on hardware you operate or are authorized to expose. Any
model or tool can then run here or there: the form's "Run on" picker, or
`params.device` on the API, chooses per job. The tunnel URL is not an
authentication boundary; the host's `API_TOKEN` and network policy are. Follow the complete
[Remote GPU guide](remote-gpu.md) before enabling the lane.

## Privacy and responsibility

Prompts, uploads, captions, generated media, and metadata stay in this
checkout unless you configure a Remote GPU or notification URL. A Remote GPU
receives the inputs required for its jobs. Notification endpoints receive the
documented event payload.

You are responsible for the media you provide and create, the rights and terms
attached to models and adapters, and the law that applies to your use. The
application does not grant rights to third-party training data, input media,
model weights, or generated likenesses.
