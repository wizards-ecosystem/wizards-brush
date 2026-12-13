import { useEffect, useState } from "react";
import { ApiError, api } from "../../api/client";
import type { ReferenceEntry, ReferenceSetRead } from "../../api/types";
import {
  MAX_REFERENCES,
  primaryRole,
  roleEntries,
  withPrompt,
  withRoleEntries,
  type ProfileKind,
} from "../../lib/characters";
import { GalleryPicker } from "../GalleryPicker";
import { Button } from "../ui";
import { DescriptionField, GUIDANCE } from "./DescriptionField";
import { ReferenceStrip, type TileMark } from "./ReferenceStrip";

interface Draft {
  key: string;
  name: string;
  entries: ReferenceEntry[];
  prompt: string;
}

function draftOf(read: ReferenceSetRead): Draft {
  return {
    key: `${read.id}:${read.revision}`,
    name: read.name,
    entries: roleEntries(read.definition, primaryRole(read.kind)),
    prompt: read.definition.profile?.prompt ?? "",
  };
}

export type ProfileDraft = ReturnType<typeof useProfileDraft>;

/**
 * The editable copy of one saved revision. Saving writes the next revision
 * only if nobody saved since (`base_revision`); a 409 leaves the draft as it
 * is and reports the revision that won.
 */
export function useProfileDraft(read: ReferenceSetRead, onSaved: (read: ReferenceSetRead) => void) {
  const [draft, setDraft] = useState<Draft>(() => draftOf(read));
  const [saving, setSaving] = useState(false);
  const [conflict, setConflict] = useState<number | null>(null);
  const [error, setError] = useState("");
  const saved = draftOf(read);
  if (draft.key !== saved.key) {
    setDraft(saved);
    setConflict(null);
    setError("");
  }
  const role = primaryRole(read.kind);
  const dirty =
    draft.name.trim() !== read.name ||
    draft.prompt !== saved.prompt ||
    JSON.stringify(draft.entries.map(clean)) !== JSON.stringify(saved.entries.map(clean));
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  const problem = !draft.name.trim()
    ? "Give it a name."
    : draft.entries.length === 0
      ? "Keep at least one image."
      : "";

  const save = async () => {
    setSaving(true);
    setConflict(null);
    setError("");
    try {
      const definition = withPrompt(
        withRoleEntries(read.definition, role, draft.entries.map(clean)),
        draft.prompt,
      );
      const next = await api.updateReferenceSet(
        read.id,
        definition,
        read.head_revision,
        draft.name.trim() !== read.name ? draft.name.trim() : undefined,
      );
      onSaved(next);
    } catch (e) {
      if (e instanceof ApiError && e.code === "revision_conflict") {
        setConflict(Number(e.state?.current_revision ?? 0) || read.head_revision + 1);
      } else if (e instanceof ApiError && e.code === "name_taken") {
        setError(`Another set is already named "${draft.name.trim()}".`);
      } else {
        setError(`Could not save: ${e instanceof Error ? e.message : e}`);
      }
    } finally {
      setSaving(false);
    }
  };

  return {
    read,
    name: draft.name,
    entries: draft.entries,
    prompt: draft.prompt,
    setName: (name: string) => setDraft((d) => ({ ...d, name })),
    setEntries: (entries: ReferenceEntry[]) => setDraft((d) => ({ ...d, entries })),
    setPrompt: (prompt: string) => setDraft((d) => ({ ...d, prompt })),
    discard: () => setDraft(draftOf(read)),
    dirty,
    problem,
    save,
    saving,
    conflict,
    error,
  };
}

function clean(entry: ReferenceEntry): ReferenceEntry {
  const out: ReferenceEntry = { asset_id: entry.asset_id };
  if (entry.mask_id) out.mask_id = entry.mask_id;
  if (entry.note?.trim()) out.note = entry.note;
  return out;
}

const ORDER_NOTE: Record<ProfileKind, string> = {
  character:
    "Order matters: a model that takes only a few images receives the first ones, so put the clearest, most typical pictures first.",
  outfit:
    "Order matters: a model that takes only a few images receives the first ones, so lead with the clearest views.",
  style: "Order matters: a model that takes only a few images receives the first ones.",
  scene: "Order matters: a model that takes only a few images receives the first ones.",
};

/** References, description and the save bar for one profile set. */
export function ProfileForm({
  draft,
  marks,
  onReload,
}: {
  draft: ProfileDraft;
  marks?: Map<number, TileMark>;
  onReload: () => void;
}) {
  const [picking, setPicking] = useState(false);
  const kind = (draft.read.kind === "generic" ? "character" : draft.read.kind) as ProfileKind;
  const noun = kind === "character" ? "reference" : "image";
  return (
    <div className="space-y-6">
      <label className="block max-w-md">
        <span className="label">Name</span>
        <input
          className="input"
          maxLength={80}
          value={draft.name}
          onChange={(event) => draft.setName(event.target.value)}
        />
      </label>

      <section aria-labelledby="refs-title" className="space-y-2">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="refs-title" className="text-base font-semibold">
            {kind === "character" ? "References" : "Images"}
          </h2>
          <span className="text-xs text-muted">
            {draft.entries.length} of {MAX_REFERENCES}
          </span>
        </div>
        <p className="max-w-2xl text-xs leading-relaxed text-muted">
          {ORDER_NOTE[kind]} Drag to reorder, or focus a picture and use the arrow keys.
        </p>
        <ReferenceStrip
          entries={draft.entries}
          onChange={draft.setEntries}
          onAdd={() => setPicking(true)}
          marks={marks}
          noun={noun}
        />
      </section>

      <DescriptionField value={draft.prompt} onChange={draft.setPrompt} guidance={GUIDANCE[kind]} />

      {draft.conflict !== null && (
        <div
          className="space-y-2 border-l-2 border-warn pl-3 text-sm"
          role="alert"
          data-testid="save-conflict"
        >
          <p className="text-warn">
            This was saved elsewhere as revision {draft.conflict} after you opened it. Nothing was
            overwritten.
          </p>
          <p className="text-xs text-muted">
            Reload to see that version. Your unsaved changes here will be replaced.
          </p>
          <Button size="sm" icon="refresh" onClick={onReload}>
            Reload
          </Button>
        </div>
      )}
      {draft.error && (
        <p className="border-l-2 border-danger pl-2 text-xs text-danger" role="alert">
          {draft.error}
        </p>
      )}

      <div className="flex flex-wrap items-center gap-3" data-testid="save-bar">
        <Button
          variant="primary"
          loading={draft.saving}
          disabled={!draft.dirty || Boolean(draft.problem) || draft.conflict !== null}
          onClick={() => void draft.save()}
        >
          Save changes
        </Button>
        {draft.dirty && (
          <Button variant="quiet" onClick={draft.discard}>
            Discard
          </Button>
        )}
        <span className="text-xs text-muted" data-testid="revision">
          {draft.problem
            ? draft.problem
            : draft.dirty
              ? `Unsaved. Saving writes revision ${draft.read.head_revision + 1}.`
              : `Saved, revision ${draft.read.revision}.`}
        </span>
      </div>

      {picking && (
        <GalleryPicker
          title={`Add ${noun}s`}
          onClose={() => setPicking(false)}
          many={{
            max: MAX_REFERENCES - draft.entries.length,
            onConfirm: (assets) => {
              draft.setEntries([...draft.entries, ...assets.map((a) => ({ asset_id: a.id }))]);
              setPicking(false);
            },
          }}
        />
      )}
    </div>
  );
}
