# User guide

The Wizard's Brush is organized around a simple loop: choose a process, queue
work, inspect the result, and reuse what worked. The Simple form shows the safe
core controls; Full controls exposes the model-specific surface.

## Finding your way

The rail on the left (the bar at the bottom on a phone) has four places:

- **Create** is where images are made. It opens on a conversation (below); its
  tabs hold the preset-first **Studio**, **All processes** (every classic generator form, with X/Y grids, wildcards
  and prompt history), **Tools** and **Canvas**.
- **Library** holds everything you have made. Its **Trash** tab shows deleted
  items, which you can restore or purge.
- **Characters** holds the people and creatures you return to: their ordered
  reference pictures, a description, their outfits, and a reference health
  check that says which pictures agree with each other. Styles and scenes
  live there too, and general reference sets have their own page under it.
- **Collections** holds variant sets, saved recipes and Studio presets.

Below them, **Activity** shows running and queued work with progress and
cancel, and links to the full queue. **Models and hardware** shows whether the
local GPU is ready and the Remote GPU is connected; its tabs are Overview,
Queue, Models, Connection and Diagnosis. The gear opens **Settings**: file
metadata, wildcards, saved prompt presets, API access, shortcuts and about.
Old addresses such as `/gallery` or `/variants/12` still work and open the new
place.

## Make a first image

1. Open **Create -> All processes** and choose **New image** under **From a
   description**. The **Studio** tab of Create does the same from a preset,
   and a conversation (below) does it from a sentence.
2. Write what should be visible, including subject, setting, light, and medium.
3. Keep the default size and quality for the first run.
4. Submit the job, then follow its stage and preview in **Activity**.
5. Open the result in **Library** to compare, favorite, tag, export, or reuse it.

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

## Variant sets

A variant set takes approved source material, varies it along named axes, and
tracks every combination as its own job: one object in several materials, one
layout in several locales, one scene under several lighting setups. Open it from
**Collections**. X/Y Grid is unchanged and remains the tool for a
parameter study of one prompt; "variant" here is unrelated to the model picker.

### Recipes and sets

- A **recipe** is a reusable definition: the operation, axes, templates,
  settings, finishing, validation and output names. Save one from the editor
  with **Save as recipe**, and start new sets from it under **Saved recipes ->
  Use**. Editing a recipe never changes a set already made from it. This is
  not the **Recipes** page, which runs one saved generation or edit.
- A **set** is one execution: a frozen snapshot of the recipe plus one item per
  combination, each with its own state, job, output and validation.
- On a set's page, **Duplicate as new set** opens its recipe in the editor to
  run again, changed or not; **Save as recipe** keeps it for later; **Delete
  set** removes the set record once it is no longer running. Its images and
  jobs stay in the library either way.

### Axes and the count

An axis has a name (letters, digits and `_`, starting with a letter) and a list
of values. A stage's count is the product of its axes' value counts: axes of 3,
2, 4 and 2 values make 3 x 2 x 4 x 2 = 48 variants. A stage with no axes runs
once; an axis with no values makes the count 0. The editor shows the count as
you type.

Every set is checked against `VARIANT_MAX_COMBINATIONS` (default 1000), counted
across every stage, before anything is queued. A set over the limit is refused
with its count; combinations are never silently dropped. Values that differ only
by case, spacing or punctuation (`Dark grey`, `dark-grey`) are one value to a set
and are refused, because their variants could not be told apart by name.

### Templates

Write the instruction once, for example
`Render the object in {{finish}} {{color}} {{material}}, {{lighting}}`, and
click an axis chip to insert its placeholder. **Describe each value** maps a
value to longer text: with `soft -> soft even neutral studio illumination`,
`{{lighting}}` renders the description and `{{lighting.value}}` renders `soft`.

Templates are checked before anything runs. An unknown name, an axis that only
a later stage defines, and a stray `{{` are errors. Substitution happens once:
a description is inserted as written and never expanded again. The prompt
engine's own `{a|b}` choices and `__wildcard__` files keep their usual meaning.

### A one-stage reference-driven edit

1. **Collections -> New variant set**, then choose **Image Edit**.
2. **From gallery** picks a reference image (up to three); **Upload** brings
   one in from this computer, keeping its transparency. Every variant uses the
   same references; only the instruction and settings vary.
3. Add axes and values, and write the instruction template.
4. Adjust the operation's own settings: the same registry controls its
   generator page offers, including its Finishing preset.
5. Optionally add finishing steps, validation checks, an output-name template,
   and a new collection for the results.
6. Check the preview (every rendered instruction and output name), then
   **Create set**.

Img2img and outpaint take one source image; text-to-image takes none; ControlNet
appears when it is enabled. Inpaint takes one source plus a mask: **Select the
subject** or **Select the background** makes one in a click (the background
matte below, run on this machine), or paint it over the source. Masks are kept
as reusable gallery assets.

### Staged derivation

**Add a derived stage** runs another operation on every output of the stage
before it, with its own axes, template and settings, and access to the earlier
stages' axes. A variant's key accumulates across stages
(`material=wood,angle=front`). A derived Image Edit stage can also send up to
two fixed **reference images** after its source, the same for every variant of
that stage. A derived variant waits until its source succeeds. If the source fails, is invalid or is canceled, the variant is
**blocked** and does not run; retrying the source unblocks it. Stages are an
ordered list, not a graph.

### Seeds

**Shared seed** gives every variant the same seed, so variants differ only in
what their axes change. **Seed per variant** derives each variant's seed from the
base seed and its key, so it stays stable when values are added or reordered. A
base seed of -1 is resolved once, when the set is created, and recorded.

### Finishing

The operation's own Finishing preset runs as usual. A set can add an ordered
list of steps that run inside each variant's job, after the preset, in the
order shown; move a step up or down to change it. The same list is available to
any single image generation under **Full controls -> Advanced controls ->
Finishing steps**.

- **Remove background** writes a real PNG alpha channel at the original size
  using BiRefNet-lite (MIT; a 224 MB weight downloaded on first use). Pixels
  are never composited onto a checkerboard or a colour. It needs an image with
  a clear subject: a scene without one can come back almost entirely
  transparent, which a maximum-transparency check catches.
- **Resize to an exact size**: contain (with transparent or colour padding),
  cover, or stretch.
- **Upscale** (Real-ESRGAN, 2x or 4x) and **Restore faces** (GFPGAN), which
  carry transparency across.

A step that the installation cannot run is named with the reason instead of
being offered.

A step that cannot run keeps the image from before it and records a warning on
the asset, and the set marks that variant **invalid**: what was asked for did
not happen.

### Validation

Each finished file can be checked for: a readable file, PNG format, an exact
size, alpha required or forbidden, transparent corners, a minimum and maximum
transparent percentage, and a safe margin around the visible content. Margins
are measured from real transparency; on an opaque image the check reports a
warning rather than a guess. A failed check marks the variant **invalid**; a
warning keeps it successful. Every result and its details are shown per variant.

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
