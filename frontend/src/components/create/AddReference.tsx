import { useEffect, useState } from "react";
import { api } from "../../api/client";
import type { Binding, ProfileRole, ReferenceSetKind, ReferenceSetSummary } from "../../api/types";
import { ROLE_LABEL } from "../../lib/conversation";
import { IMAGE_ROLES } from "../../lib/intent";
import { MAX_REFERENCES } from "../../lib/characters";
import { AssetThumb } from "../characters/AssetThumb";
import { GalleryPicker } from "../GalleryPicker";
import { Button, Modal, SegmentedControl, Spinner } from "../ui";

/** The saved-set kind that fills each role, where there is one. */
export const KIND_FOR_ROLE: Partial<Record<ProfileRole, Exclude<ReferenceSetKind, "generic">>> = {
  identity: "character",
  outfit: "outfit",
  style: "style",
  scene: "scene",
};

const KIND_WORDS: Record<string, string> = {
  character: "characters",
  outfit: "outfits",
  style: "styles",
  scene: "scenes",
};

/**
 * Bind a role to a saved character, outfit, style or scene, or to pictures
 * from the library. Pose has no saved kind, so it takes pictures only.
 */
export function AddReference({
  initialRole,
  onBind,
  onClose,
}: {
  initialRole?: ProfileRole;
  onBind: (role: ProfileRole, binding: Binding) => void;
  onClose: () => void;
}) {
  const [role, setRole] = useState<ProfileRole>(initialRole ?? "identity");
  const [picking, setPicking] = useState(false);
  const kind = KIND_FOR_ROLE[role];
  const [sets, setSets] = useState<{ kind: string; items: ReferenceSetSummary[] | null; error: string }>({
    kind: "",
    items: null,
    error: "",
  });

  useEffect(() => {
    if (!kind) return;
    let alive = true;
    api
      .referenceSets(false, kind)
      .then((items) => alive && setSets({ kind, items, error: "" }))
      .catch((error) => alive && setSets({ kind, items: [], error: String(error) }));
    return () => {
      alive = false;
    };
  }, [kind]);

  const items = sets.kind === kind ? sets.items : null;

  if (picking) {
    return (
      <GalleryPicker
        title={`Pictures for ${ROLE_LABEL[role].toLowerCase()}`}
        onClose={() => setPicking(false)}
        many={{
          max: MAX_REFERENCES,
          confirmLabel: (n) => (n === 1 ? "Use 1 picture" : `Use ${n} pictures`),
          onConfirm: (assets) => {
            if (assets.length)
              onBind(
                role,
                assets.map((a) => a.id),
              );
            setPicking(false);
          },
        }}
      />
    );
  }

  return (
    <Modal onClose={onClose} label="Add a reference">
      <div className="space-y-5 p-5">
        <div>
          <h2 className="text-lg font-semibold">Add a reference</h2>
          <p className="mt-1 text-sm text-fg-muted">
            Choose what the reference is for, then a saved one or pictures from your library.
          </p>
        </div>
        <SegmentedControl
          label="Reference for"
          value={role}
          onChange={setRole}
          options={IMAGE_ROLES.map((r) => ({ value: r, label: ROLE_LABEL[r] }))}
        />
        {kind && (
          <section aria-label={`Saved ${KIND_WORDS[kind]}`}>
            <div className="label">Saved {KIND_WORDS[kind]}</div>
            {items === null ? (
              <Spinner className="text-fg-subtle" />
            ) : items.length === 0 ? (
              <p className="text-sm text-fg-subtle">
                {sets.error ? `Could not list them: ${sets.error}` : `No saved ${KIND_WORDS[kind]} yet.`}
              </p>
            ) : (
              <ul className="grid max-h-72 grid-cols-2 gap-2 overflow-y-auto sm:grid-cols-3">
                {items.map((set) => (
                  <li key={set.id}>
                    <button
                      type="button"
                      className="flex w-full items-center gap-2 rounded-control border border-edge bg-panel2 p-1.5 text-left text-sm text-fg hover:border-fg-subtle"
                      onClick={() => onBind(role, { reference_set: set.id, revision: set.head_revision })}
                    >
                      <AssetThumb
                        id={set.portrait_asset_id ?? set.representatives[0] ?? null}
                        className="size-10 shrink-0 rounded-[4px]"
                      />
                      <span className="min-w-0 truncate">{set.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        )}
        <div className="flex flex-wrap justify-between gap-2 border-t border-edge pt-4">
          <Button icon="gallery" onClick={() => setPicking(true)}>
            Choose pictures from the library
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </div>
    </Modal>
  );
}
