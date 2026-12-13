import { useMemo, useState } from "react";
import type { Asset } from "../api/types";
import { useAssetFeed, useDebounced } from "../lib/assetFeed";
import { AssetBrowser, type AssetSelection } from "./AssetBrowser";
import { Icon } from "./icons";
import { Button, IconButton, Modal, EmptyState } from "./ui";

/** Choose several images, in the order they were selected, up to `max`. */
export interface PickMany {
  onConfirm: (assets: Asset[]) => void;
  max?: number;
  confirmLabel?: (count: number) => string;
}

/**
 * Modal search over every image in the library; click one to use it as an
 * input. `masks` chooses between mask assets and everything else, on the
 * server, so the choice reaches the whole library rather than a recent slice.
 * With `many`, a click toggles an image instead and a confirm button returns
 * the selection in the order it was made.
 */
export function GalleryPicker({
  onPick,
  onClose,
  title = "Choose an image from your gallery",
  masks = false,
  many,
}: {
  onPick?: (a: Asset) => void;
  onClose: () => void;
  title?: string;
  masks?: boolean;
  many?: PickMany;
}) {
  const [search, setSearch] = useState("");
  const [chosen, setChosen] = useState<Asset[]>([]);
  const q = useDebounced(search.trim());
  const query = useMemo(
    () => ({
      kind: "image",
      sort: "newest",
      q: q || undefined,
      ...(masks ? { generator: "mask" } : { exclude_generator: "mask" }),
    }),
    [q, masks],
  );
  const feed = useAssetFeed(query);

  const max = many?.max ?? Infinity;
  const toggle = (asset: Asset) =>
    setChosen((current) =>
      current.some((a) => a.id === asset.id)
        ? current.filter((a) => a.id !== asset.id)
        : current.length < max
          ? [...current, asset]
          : current,
    );
  const selection: AssetSelection = many
    ? { mode: "multiple", selected: new Set(chosen.map((a) => a.id)), onToggle: toggle }
    : { mode: "single", selectedId: null };

  return (
    <Modal onClose={onClose} size="wide" label={title}>
      <div className="flex items-center justify-between gap-3 border-b border-edge p-4">
        <div>
          <div className="page-kicker">Gallery input</div>
          <div className="font-semibold">{title}</div>
        </div>
        <IconButton icon="close" label="Close gallery picker" onClick={onClose} />
      </div>
      <div className="border-b border-edge p-3">
        <label className="relative block">
          <span className="sr-only">Search the library</span>
          <Icon
            name="search"
            size={16}
            className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted"
          />
          <input
            className="input pl-9 text-sm"
            placeholder="Search prompts, captions, or tags"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </label>
        {feed.total != null && (
          <div className="technical mt-1 text-[10px] text-muted">
            {feed.total} {masks ? "mask" : "image"}
            {feed.total === 1 ? "" : "s"}
          </div>
        )}
      </div>
      <AssetBrowser
        feed={feed}
        label={title}
        onActivate={many ? toggle : (asset) => onPick?.(asset)}
        selection={selection}
        minTileWidth={120}
        ownScroll
        className="h-[min(60dvh,640px)] p-4"
        empty={
          <div className="flex min-h-72 items-center justify-center">
            <EmptyState
              icon={q ? "search" : "image"}
              title={q ? "Nothing matches that search" : masks ? "No masks available" : "No images available"}
              description={
                q
                  ? "Try another word from the prompt, caption or tags."
                  : "Generate or import an image first, then it can be reused as source material here."
              }
            />
          </div>
        }
      />
      {many && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-edge p-3">
          <span className="text-xs text-muted" aria-live="polite">
            {chosen.length === 0
              ? "Select one or more images."
              : `${chosen.length} selected${chosen.length >= max ? ", the most this can take" : ""}`}
          </span>
          <div className="flex gap-2">
            {chosen.length > 0 && (
              <Button variant="quiet" onClick={() => setChosen([])}>
                Clear
              </Button>
            )}
            <Button variant="primary" disabled={chosen.length === 0} onClick={() => many.onConfirm(chosen)}>
              {many.confirmLabel?.(chosen.length) ??
                (chosen.length === 0
                  ? "Add images"
                  : `Add ${chosen.length} image${chosen.length === 1 ? "" : "s"}`)}
            </Button>
          </div>
        </div>
      )}
    </Modal>
  );
}
