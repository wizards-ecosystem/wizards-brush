import { useRef, useState } from "react";
import { ApiError, api } from "../../api/client";
import type { Asset, ReferenceSetRead } from "../../api/types";
import { MAX_REFERENCES, newProfileDefinition, type ProfileKind } from "../../lib/characters";
import { GalleryPicker } from "../GalleryPicker";
import { Icon } from "../icons";
import { Button, IconButton, Modal } from "../ui";
import { AssetThumb } from "./AssetThumb";
import { DescriptionField, GUIDANCE } from "./DescriptionField";

const NOUN: Record<ProfileKind, string> = {
  character: "character",
  outfit: "outfit",
  style: "style",
  scene: "scene",
};

/** One short flow: a name, images from the library, an optional description. */
export function NewSetDialog({
  kind,
  character,
  onClose,
  onCreated,
}: {
  kind: ProfileKind;
  /** For an outfit: the character it belongs to. */
  character?: { id: number; name: string };
  onClose: () => void;
  onCreated: (read: ReferenceSetRead) => void;
}) {
  const [name, setName] = useState("");
  const [images, setImages] = useState<Asset[]>([]);
  const [prompt, setPrompt] = useState("");
  const [picking, setPicking] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const noun = NOUN[kind];
  const nameRef = useRef<HTMLElement | null>(null);

  const problem = !name.trim()
    ? `Name the ${noun}.`
    : images.length === 0
      ? "Choose at least one image."
      : "";

  const save = async () => {
    setSaving(true);
    setError("");
    try {
      const read = await api.createReferenceSet(
        name.trim(),
        newProfileDefinition(
          kind,
          images.map((a) => a.id),
          prompt,
          character?.id,
        ),
        kind,
      );
      onCreated(read);
    } catch (e) {
      setError(
        e instanceof ApiError && e.code === "name_taken"
          ? `A set named "${name.trim()}" already exists. Choose another name.`
          : `Could not save: ${e instanceof Error ? e.message : e}`,
      );
    } finally {
      setSaving(false);
    }
  };

  const title = character ? `New outfit for ${character.name}` : `New ${noun}`;
  // The picker is a sibling of this dialog, not a child: a fixed overlay
  // inside the dialog's animated (transformed) box would be clipped to it.
  return (
    <>
      <Modal onClose={onClose} label={title} initialFocusRef={nameRef}>
        <form
          className="flex min-h-0 flex-col"
          onSubmit={(event) => {
            event.preventDefault();
            if (!problem) void save();
          }}
        >
          <div className="flex items-center justify-between gap-3 border-b border-edge p-4">
            <div className="font-semibold">{title}</div>
            <IconButton icon="close" label="Close" type="button" onClick={onClose} />
          </div>
          <div className="min-h-0 space-y-4 overflow-y-auto p-4">
            <label className="block">
              <span className="label">Name</span>
              <input
                className="input"
                maxLength={80}
                value={name}
                ref={(node) => {
                  nameRef.current = node;
                }}
                onChange={(event) => setName(event.target.value)}
              />
            </label>
            <div>
              <div className="label">Images</div>
              <p className="mb-2 text-xs text-muted">
                {kind === "character"
                  ? "Pictures of this character from the library. Clear, varied views of the face work best; you can reorder them later."
                  : "Pictures from the library that show it well. You can reorder them later."}
              </p>
              {images.length > 0 && (
                <ol className="mb-2 flex flex-wrap gap-2" data-testid="new-set-images">
                  {images.map((asset, index) => (
                    <li key={asset.id} className="relative">
                      <AssetThumb id={asset.id} className="size-16 rounded-[5px]" />
                      <button
                        type="button"
                        className="absolute -right-1.5 -top-1.5 flex size-6 items-center justify-center rounded-full border border-edge bg-panel3 text-muted hover:text-ink"
                        aria-label={`Remove image ${index + 1}`}
                        onClick={() => setImages((list) => list.filter((a) => a.id !== asset.id))}
                      >
                        <Icon name="close" size={12} />
                      </button>
                    </li>
                  ))}
                </ol>
              )}
              {images.length < MAX_REFERENCES && (
                <Button type="button" size="sm" icon="image" onClick={() => setPicking(true)}>
                  {images.length ? "Add more images" : "Choose images"}
                </Button>
              )}
              <p className="mt-2 text-xs text-muted">
                To use a new picture, import it into the library first; this picks from images already there.
              </p>
            </div>
            <DescriptionField
              label="Description (optional)"
              value={prompt}
              onChange={setPrompt}
              guidance={GUIDANCE[kind]}
            />
            {error && (
              <p className="border-l-2 border-danger pl-2 text-xs text-danger" role="alert">
                {error}
              </p>
            )}
          </div>
          <div className="flex flex-wrap items-center justify-end gap-2 border-t border-edge p-3">
            {problem && <span className="mr-auto text-xs text-muted">{problem}</span>}
            <Button type="button" variant="quiet" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" loading={saving} disabled={Boolean(problem)}>
              Save {noun}
            </Button>
          </div>
        </form>
      </Modal>
      {picking && (
        <GalleryPicker
          title={`Choose images for ${name.trim() || `the ${noun}`}`}
          onClose={() => setPicking(false)}
          many={{
            max: MAX_REFERENCES - images.length,
            onConfirm: (picked) => {
              setImages((list) => [...list, ...picked.filter((a) => !list.some((b) => b.id === a.id))]);
              setPicking(false);
            },
          }}
        />
      )}
    </>
  );
}
