# Training a character adapter

A character reference set (kind `character`, with `identity` entries) can
train a LoRA adapter on this machine or on a connected session host. The routes are in the
[API guide](api.md#training-a-character-adapter) and the MCP `training` tool in
the [agents guide](agents.md#training); this page covers what a run does, what
it costs here and where it stops.

## What a run does

1. **Plan.** The identity references are checked and split. Rejected: images
   that cannot be read, no face or more than one face, exact or near duplicates
   (a 64-bit difference hash within 6 bits of an earlier entry), faces that
   disagree with the rest of the set (the same outlier rule as the identity
   summary), and images that would need enlarging more than 2x for the chosen
   resolution. About a fifth of the rest is held out, taken in turn from each
   framing (close-up, half body, full body by face height), and is never
   trained on. References whose faces are near-identical (cosine 0.97 or
   more: one photograph re-exported or cropped; a conservative estimate, not a
   calibrated threshold) are kept together on one side. The split is seeded
   and does not depend on entry order. Each
   training image gets a crop in an aspect bucket of about the chosen area,
   with the face centred across and in the upper third. Needs at least 8
   training and 2 held-out references.
2. **Captions.** Florence-2 (`<MORE_DETAILED_CAPTION>`, CPU) describes each
   training image. Sentences and clauses about hair, eyes, skin, age and build
   are removed (they are what the adapter should learn), the person becomes
   `<trigger> <woman|man|person>`, and everything else (clothing, setting,
   light, pose, expression) stays so it remains promptable. Every removal is
   listed on the run. Captions can also be supplied when the run is created.
3. **Cache.** Images are encoded by the VAE and captions by the text encoder
   of the klein model the app generates with, one model at a time, and written
   to one file. Then both are released. A plan whose klein model is not
   downloaded is refused before the GPU is touched.
4. **Train.** The undistilled base transformer
   (`black-forest-labs/FLUX.2-klein-base-4B`, pinned by revision) is loaded in
   bf16 with gradient checkpointing, and a LoRA (alpha = rank) is trained with
   AdamW on the flow-matching velocity target, batch 1. An adapter and the
   optimizer state are saved every `checkpoint_every` steps.
5. **Evaluate.** Fixed probes (close-up, half body, full body; two seeds; 832
   x 1216, 4 steps) are rendered through the app's ordinary local klein
   generation path: once without an adapter, once per checkpoint at scale 1,
   and for the best checkpoint at 0.75 and 1.25. Each probe's strongest face is
   compared with the centroid of the held-out references. A checkpoint is not
   chosen if its probes stop following their prompts (the framings no longer
   order by face size, or renders of different prompts become too alike) or
   sit much closer to one training photo than to the held-out set (`copy_gap`
   more than 0.15 above the baseline's); among the rest the highest held-out
   likeness wins. Loss is recorded and never used to choose.
6. **Confirm.** The best of several noisy averages is biased upwards, so the
   chosen checkpoint and scale, and the model without an adapter, render the
   same prompts again on four fresh seeds (12 pairs). The adapter passes when
   the mean paired gain in held-out likeness is at least 0.05 and the paired t
   statistic at least 2. In a simulation of an adapter that changes nothing
   (`tests/test_adapter_training.py`), this gate passed 0.9%, 4.1% and 4.1% of
   2000 runs at a probe noise of 0.05, 0.1 and 0.2; the old rule (best
   checkpoint above the baseline on the same numbers it was chosen by) passed
   81% at a noise of 0.05. With 12 pairs it rejects a useless adapter most
   of the time; it cannot tell a small real gain from noise, and says
   nothing about anything but the face.
7. **Attach.** If the confirmation passes, the file is copied to
   `models/loras/trained/` with a sidecar naming the klein variant and the
   measured scale, registered as a resource, and appended to the profile's
   `adapters` as a new revision of the set. Otherwise the run fails with the numbers and nothing is
   attached. `training.adapters.for_profile(set_id, family)` lists a profile's
   adapters that apply to a model family and are installed here.

A run is one `adapter_train` job. It holds the local GPU from caching to the
last probe, so other local jobs (generation, finishing steps, tools) wait
until it finishes or is canceled; the job says so while it waits for the GPU.
Cancel stops it within one step, image or caption; a rerun of the job, or
`POST /api/training-runs/{id}/resume`, continues from the last saved step,
reusing the cache and every probe already rendered. The run fails before
using the GPU if a reference file changed since it was planned.

## On a session host

A run started or resumed with `device: "remote"` trains on the connected
session host (another install of this app with `SESSION_HOST=true`). The run
row here stays the run: its plan, phase, checkpoints, evaluation, estimates,
attached adapter and resume all read the same as a local run's.

What is sent, through the host's ordinary job API: the train and held-out
images (uploaded by SHA-256, skipped when the host already has the bytes),
and for each one its asset id as a label, content hash, role, crop, bucket and
caption; the settings, trigger and class word; the family, base model and
target model with revisions. Rejected images, file paths beyond the upload
map and face embeddings are not sent. The host refuses a different base or
target model (`409 model_mismatch`) and a plan that differs from the one it
already holds for the run (`409 plan_mismatch`).

On the host, the run is a run row of its own keyed by this run's token, and
the phases above run unmodified on its GPU: captions (when none were
supplied), crops, the cache, training with its `state.pt`, probes through its
`local_image.generate`, checkpoint and scale choice and the confirmation. The
face embeddings for scoring are made there from the uploaded images by the
same YuNet and SFace code the references were scanned with here;
`metrics.scan_parity` counts any train or held-out image whose scan there was
not one usable face. Only attaching happens here.

What comes back: every poll (once a second) mirrors the host run's phase,
checkpoints, evaluation, captions and measured cache and training metrics into
the run row, and the job's progress, message and probe previews are the
host's. When the host finishes, the chosen checkpoint is downloaded (checked
against its SHA-256) to where a local run keeps it, the host is told to
release the run, and it is attached here with its sidecar. Probe images do not
come back: a local run deletes them when it finishes too, and the previews
already showed them; they stay on the host only until it releases the run.

What the host keeps, and for how long: the run's crops, cache, `state.pt`,
checkpoints and probe images, and the uploaded images, until this install
releases the run (after collecting the adapter, or when the run is deleted
here, or when a reference photo it used is purged here), or 6 hours after the
host run last changed with no job of it live. Releasing also replaces the plan
and captions in the host's job records with the run key alone.

Cancel and resume:

| What happened | What happens next |
| --- | --- |
| Canceled here | The host job is canceled, saves `state.pt` at the step reached and keeps it. Resume continues from that step. |
| This install restarted mid-run | Startup cancels the host job as above. Resume continues from the host's state. |
| The connection dropped mid-run | The job fails after about ten missed polls. The host keeps training while its 10-minute lease lasts; a resume in that time takes over the running host job, after that it is canceled with its state saved and resume continues from it. |
| The host no longer has the run (a new pod, or its 6 hours passed) | Training starts again from step 0 on the host with the same plan and captions. The run's checkpoints and evaluation are cleared and `metrics.restarts` says why. |
| Resumed with the other device | State does not move between devices: training starts again from step 0 there, with the same entry in `metrics.restarts`. |
| The host finished, but attaching failed here | The adapter and evaluation are already here, so a resume on either device attaches without the host. |

A client polling normally renews the host's lease on every poll, so a run of
any length is not canceled by it; a poll that sees no change in progress for
30 minutes fails the job as stalled.

## Where the files go

Everything a run writes is personal data and stays in gitignored storage in
the app folder:

| Path | Contents |
| --- | --- |
| `TRAINING_DIR/<token>/` (default `models/training/`) | crops, the latent and text cache, `state.pt`, probe images |
| `models/loras/.training/<token>/` | checkpoints (hidden from the LoRA picker) |
| `models/loras/trained/` | attached adapters and their sidecars |

The run row holds asset ids, content hashes, crops, captions and scores, never
file paths or face embeddings. A local run uploads nothing, and the base
weights are its only download; a remote run's uploads are described above.

When files are removed:

- A run that finishes keeps only its attached adapter in `trained/`. Its
  crops, cache, optimizer state, probe images and checkpoints are deleted.
- An unfinished run (failed, canceled, interrupted) keeps them so it can
  resume, until it is deleted.
- `DELETE /api/training-runs/{id}` deletes the run, its files and its
  adapter. An adapter still attached to a character is refused (`409
  attached`, naming the character) unless `detach=true`, which first removes
  it from the profile as a new revision.
- Purging (emptying from the trash) any reference photo a run was planned
  from deletes that run's working files and checkpoints; its adapter stays
  only while a character still uses it. Moving a photo to the trash alone
  changes nothing. Reference sets cannot be deleted, only archived, which
  keeps the files.

## Measured

2026-12-12, NVIDIA GeForce RTX 4070 Ti SUPER (16 GB), 20 GB host RAM, WSL2,
torch 2.11 (CUDA 13.0), diffusers 0.40, peft 0.21. All data was synthetic: a
16-entry character set rendered by klein from a generated portrait. Each run
was capped at 14 GB of host memory with no swap.

Training, rank 32, 30 steps per resolution, batch 1:

| Resolution | Seconds per step | Peak VRAM | Peak process RSS |
| --- | --- | --- | --- |
| 512 | 0.68 | 8.26 GB | 9.11 GB |
| 768 | 1.33 | 8.80 GB | 9.11 GB |
| 1024 | 2.41 | 9.57 GB | 9.24 GB |

Caching peaked at 7.77 GB VRAM. With another GPU workload present, 512 ran at
1.29 s per step, so these figures hold on an otherwise idle card only.

One whole run: 1000 steps at 768, rank 32, checkpoints every 250, canceled at
step 400 and resumed:

- The plan kept 10 training and 2 held-out references and rejected 4 near
  duplicates. It took 204 s on the CPU, most of it Florence captions (about
  7-8 s per image).
- The cache took 8.6 s. The resume reused it and reloaded the base
  transformer in 7.0 s.
- Training ran at 1.34 s per step, peak VRAM 8.8 GB, peak RSS 9.0 GB.
- Probes took about 5.2 s each, scoring included.
- Wall time was 1680 s, cancel and resume included. Time spent waiting for
  the GPU is not counted.

Held-out face likeness (mean cosine to the held-out centroid, 6 probes each):
no adapter 0.359, step 250 0.478, step 500 0.467, step 750 0.517, step 1000
0.502. At step 750 the scales gave 0.513 (0.75), 0.517 (1.0) and 0.513 (1.25).
The base-trained adapter therefore does transfer to the distilled klein it was
applied to. The held-out references were variants of the same few renders as
the training images, which is why the no-adapter baseline is already near the
0.363 same-person bound and why these numbers overstate generalisation.

One run on a session host, 2026-12-13: this install as the client, a Colab L4
(22 GB VRAM, 52 GB RAM) started by the Colab provisioner as the host. 300 steps
at 768, rank 32, checkpoints every 100, 12 training and 3 held-out references
uploaded:

- Preparing took 3 min 45 s, most of it the host downloading the base model.
- The cache took 8.5 s and peaked at 8.3 GB VRAM.
- Training ran at 2.40 s per step, peak VRAM 9.3 GB, peak RSS 11.1 GB.
- Evaluation took 5 min 20 s on the host.
- Wall time was 21 min 31 s from start to the adapter attached here (134 MB,
  downloaded over the SSH forward). The host's scan of the uploaded images
  agreed with this install's on all 15.

A second run the same day, 150 steps with checkpoints every 50, on a fresh
session each time: the first attempts failed in the cache phase because the
host had never fetched the target model's VAE, text encoder and tokenizer
files (fixed; the run now fetches them with the base). The failed run was
then resumed on a new session, which no longer held it, so it started again
from the stored plan and captions; it was canceled at step 60 and resumed, and
training continued from step 61 on the host's saved state to a passing
adapter (confirmation gain 0.25 over no adapter on 12 pairs).

The run was made before the confirmation step existed. The step was then run
on its stored checkpoints with the current code. Step 750 at scale 1.0 and the
model without an adapter rendered the same prompts on seeds 33, 44, 55 and 66,
24 probes in 152 s (process peak RSS 9.47 GB). Held-out likeness was 0.492
with the adapter and 0.357 without it, over 12 pairs. The mean gain was 0.135
with a paired t of 4.91, so the adapter passes (the thresholds are 0.05 and 2).
The copy gaps were -0.030 with the adapter and 0.031 without it. These are
automated estimates on one synthetic character; they show the gate passing
once, not how often it is right.

## Limits

- One family so far: FLUX.2 klein 4B. A second flow-matching family is a
  row in `backend/app/training/families.py` plus a conditioning module like
  `flux2.py`; none is wired yet.
- Memory and pace are measured at rank 32 only. Other ranks are accepted, but
  the plan cannot check whether they fit and gives no time estimate.
- The likeness score compares faces with the app's SFace model. It says
  nothing about hair, body, clothing or style, and a similar-looking stranger
  can score well. When held-out references are close variants of training
  images, held-out likeness overstates how well the adapter generalises;
  `copy_gap` (nearest training image minus held-out likeness) shows it.
- Probes are scored only where a face is found; full-body probes often have
  faces too small to embed.
- A compiled session turn (MCP `turn`, `POST /api/sessions/{id}/turns`)
  whose identity is the character applies the adapter when the job's model
  is the klein variant it is pinned to, and says so in `compiled.decisions`;
  `state.settings.character_adapters: false` turns that off. The model is
  never switched to fit the adapter. The same turn re-renders the image's
  small faces with the adapter and the identity references
  (`state.settings.face_detail: false` turns that off), which is where an
  adapter's likeness is weakest: faces about 50-60 px wide at 768 px scored
  0.52-0.55 where close shots scored 0.58-0.79 (measured 2026-12-13). Other routes (the generator forms,
  presets, Variant Sets) do not add it on their own; the attached file can
  be picked in the LoRA picker like any other adapter, and its sidecar
  recommends the measured scale.
- One run per character at a time. Training holds its device's GPU for the
  whole run, so other jobs on that device wait.
- The memory and pace figures come from a 16 GB card; a remote run is judged
  against the host's card with the same figures, and its estimate does not
  know the host's speed.
- No Prodigy optimizer, 8-bit Adam or torchao quantization: those would be new
  dependencies.
