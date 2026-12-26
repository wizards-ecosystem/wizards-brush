# Local Studio upgrade

Brush focuses on single image and clip generations in one Studio composer.
Upgrading is a compatibility transition, not a storage migration. Existing
media, collections, presets, reference sets, and model and adapter files stay
as they are, and the database migrations are unchanged from v0.5.0. The old
URL for a specific conversation still opens that conversation.

## Local clips

The same Studio composer makes either one image or one short clip. Choose
**Video** under **Create** and optionally add the first frame. The result is
playable in Studio and downloadable from the Library. Collections can group
images and clips without creating a batch pipeline.

For the opt-in local video slot, set `ENABLE_LOCAL_VIDEO=true` with
`VIDEO_MODEL=Wan-AI/Wan2.2-TI2V-5B-Diffusers` in `.env` and restart.
This is the checkpoint the local clip chooser offers. Choosing or previewing
it does not download weights or start a job. If the weights are not in the
cache, Studio labels the generation button **Download model and generate**.
A clip reviewed with complete cached weights won't start a download if the
cache changes before it runs. No Studio request silently moves to a remote worker.

Start with a short 480p clip to check GPU fit. The
[Wan model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
gives a 24 GB GPU example for its 720p command with offload.

## What's retired

- New Variant Sets and X/Y sweeps, Variant Set recipe authoring, retries and reruns:
  the retired HTTP writes return 410. Existing batch jobs can finish or
  be canceled. The archive can read and download frozen recipes, ZIPs,
  sprites and this browser's saved drafts. Old grid links and downloaded
  images remain valid. This does not retire individual image or video jobs.
- New character adapter training and resumption: saved adapters still apply
  to compatible images. Archived run records and available outputs can be
  inspected. Previous queued and running training records are preserved and
  never auto-restarted or canceled. Use v0.5.0 to reconcile a live legacy
  training run on its original host; see [Training archive](training.md).
- The duplicate preset settings editor: the preset runner still opens a
  saved revision, keeps existing draft overrides, and exports the request.
  Edit saved definitions in Studio presets.
- The built-in RunPod and Colab lifecycle: Brush no longer starts, reconnects
  or stops provider rentals. Manually operated session hosts are not
  retired. Old rental mutations return HTTP 410.

## What stays

Canvas editing, the classic Preset Studio, character reference profiles and the
Library stay. Existing collections can be read and exported, including sprite
sheets from existing sets. Small projects can still be organized as Library
collections.

## Upgrade an existing install

With the app stopped, make a separate backup of the entire local state you
want to preserve, including its output database and files, configuration,
models and adapters, and wildcards. Export browser drafts before clearing
browser data or switching browser profiles. Keep configuration and originals
private. Do not point two versions at the same database simultaneously.
Use a disposable copy for the first upgrade.

If this install has a saved cloud rental record, Brush stops before opening
the database and leaves the record alone. Use the original configuration with
[Brush v0.5.0](https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.5.0)
to reconcile the record, and verify billing status with the provider. An old
session missing from the app is not proof that it stopped billing. Do not
delete a session record just to make Brush start. After recovery, manually
operated hosts can still be configured through Models and hardware.

## Roll back

Keep v0.5.0 and the backup intact until, on a copy, you can open an old image
and conversation, inspect an old preset, export a variant recipe and rendered
archive, and produce and download a new local image and a short clip on
supported hardware. To roll back, stop the new version and run v0.5.0 against
the backed-up state in its own checkout. Preserve any files created after the
backup before switching back. The rollback does not remove user files; keep a
backup until the archive reads and new outputs are verified.
