# Archived character adapter training

Brush no longer trains character LoRAs. It still applies installed adapters
and uses saved references on compatible models. Upgrading keeps every existing
run, adapter, setting and image, with no table migration.

## Recover a run

Job status and checkpoint data are historical. Brush does not resume or cancel
queued or running legacy training at startup, and it will not retry those
jobs. Use the original [v0.5.0 release](https://github.com/wizards-ecosystem/wizards-brush/releases/tag/v0.5.0)
and its [training instructions](https://github.com/wizards-ecosystem/wizards-brush/blob/v0.5.0/docs/training.md)
to settle an unfinished run. Check an older remote worker independently
before assuming its work stopped. Back up the library and do not run both
versions against the same files; follow [distribution and rollback](distribution.md).

## Read or remove archived data

List and inspect through the [HTTP API](api.md#archived-training) or MCP
`training` tool. Existing trained adapters remain in the LoRA library.
A manual session host still serves an archived chosen checkpoint and accepts
explicit releases. The host no longer automatically expires training
checkpoints. Deleting from the originating install also sends the host a
removal request without waiting for confirmation, so when removing private
data, verify it on the matching worker.

Explicit purge of a source reference still removes the run's working copies
and removes its adapter if it is not attached. Deleting a run with an attached
adapter requires explicit detachment. Do not remove the database to free
training data; use the run controls or the v0.5.0 archival path.
