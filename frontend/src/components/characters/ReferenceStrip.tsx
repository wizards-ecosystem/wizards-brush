import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { ReferenceEntry } from "../../api/types";
import { CANONICAL_COUNT, MAX_REFERENCES, NOTE_MAX, moveItem } from "../../lib/characters";
import { Icon } from "../icons";
import { AssetThumb } from "./AssetThumb";

export interface TileMark {
  label: string;
  tone: "attention" | "none";
}

function keysFor(entries: ReferenceEntry[]): string[] {
  const seen = new Map<number, number>();
  return entries.map((entry) => {
    const n = seen.get(entry.asset_id) ?? 0;
    seen.set(entry.asset_id, n + 1);
    return `${entry.asset_id}:${n}`;
  });
}

/**
 * Ordered references. Drag a tile, or focus its picture and use the arrow
 * keys (Home and End jump to either end); the buttons under each tile do the
 * same for touch. The first CANONICAL_COUNT are marked as canonical.
 */
export function ReferenceStrip({
  entries,
  onChange,
  onAdd,
  marks,
  noun = "reference",
}: {
  entries: ReferenceEntry[];
  onChange: (entries: ReferenceEntry[]) => void;
  onAdd: () => void;
  marks?: Map<number, TileMark>;
  noun?: string;
}) {
  const [dragging, setDragging] = useState<number | null>(null);
  const [over, setOver] = useState<number | null>(null);
  const [announcement, setAnnouncement] = useState("");
  // Focus waits until the tile it wants is where the new order puts it.
  const focusAfter = useRef<{ index: number; key: string } | null>(null);
  const listRef = useRef<HTMLOListElement>(null);
  const keys = keysFor(entries);
  const count = entries.length;

  useEffect(() => {
    const wanted = focusAfter.current;
    if (wanted === null) return;
    const tile = listRef.current?.querySelectorAll<HTMLElement>("[data-key]")[wanted.index];
    if (tile?.dataset.key !== wanted.key) return;
    focusAfter.current = null;
    tile.querySelector<HTMLElement>("[data-handle]")?.focus();
  });

  const focusLater = (next: ReferenceEntry[], index: number) => {
    const key = keysFor(next)[index];
    focusAfter.current = key === undefined ? null : { index, key };
  };

  const move = (from: number, to: number, keepFocus = false) => {
    const target = Math.max(0, Math.min(count - 1, to));
    if (target === from) return;
    const next = moveItem(entries, from, target);
    onChange(next);
    setAnnouncement(`${capital(noun)} moved to position ${target + 1} of ${count}.`);
    if (keepFocus) focusLater(next, target);
  };

  const onHandleKey = (index: number) => (event: KeyboardEvent) => {
    const to: Record<string, number> = {
      ArrowLeft: index - 1,
      ArrowUp: index - 1,
      ArrowRight: index + 1,
      ArrowDown: index + 1,
      Home: 0,
      End: count - 1,
    };
    if (!(event.key in to)) return;
    event.preventDefault();
    move(index, to[event.key], true);
  };

  const remove = (index: number) => {
    const next = entries.filter((_, n) => n !== index);
    onChange(next);
    setAnnouncement(`${capital(noun)} ${index + 1} removed.`);
    focusLater(next, Math.min(index, next.length - 1));
  };

  return (
    <div>
      <ol
        ref={listRef}
        className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4"
        data-testid="reference-strip"
      >
        {entries.map((entry, index) => {
          const canonical = index < CANONICAL_COUNT;
          const mark = marks?.get(entry.asset_id);
          return (
            <li
              key={keys[index]}
              data-testid="reference-tile"
              data-key={keys[index]}
              data-asset={entry.asset_id}
              data-canonical={canonical || undefined}
              draggable
              onDragStart={(event) => {
                setDragging(index);
                event.dataTransfer.effectAllowed = "move";
                event.dataTransfer.setData("text/plain", String(index));
              }}
              onDragOver={(event) => {
                if (dragging === null) return;
                event.preventDefault();
                setOver(index);
              }}
              onDragLeave={() => setOver((current) => (current === index ? null : current))}
              onDrop={(event) => {
                event.preventDefault();
                if (dragging !== null) move(dragging, index);
                setDragging(null);
                setOver(null);
              }}
              onDragEnd={() => {
                setDragging(null);
                setOver(null);
              }}
              className={`min-w-0 rounded-[8px] border p-1.5 transition-colors ${
                over === index && dragging !== index
                  ? "border-accent bg-accent/10"
                  : canonical
                    ? "border-accent/45 bg-panel2"
                    : "border-edge/70 bg-panel"
              } ${dragging === index ? "opacity-50" : ""}`}
            >
              <button
                type="button"
                data-handle
                className="relative block w-full cursor-grab overflow-hidden rounded-[5px] active:cursor-grabbing"
                aria-label={`${capital(noun)} ${index + 1} of ${count}${canonical ? ", canonical" : ""}${mark ? `, ${mark.label}` : ""}. Use the arrow keys to move it.`}
                onKeyDown={onHandleKey(index)}
              >
                <AssetThumb id={entry.asset_id} className="aspect-square w-full" />
                <span className="absolute left-1.5 top-1.5 flex items-center gap-1">
                  <span className="rounded-[4px] bg-black/70 px-1.5 py-0.5 text-[11px] font-medium text-ink">
                    {index + 1}
                  </span>
                  {canonical && (
                    <span className="rounded-[4px] bg-accent-deep px-1.5 py-0.5 text-[11px] font-medium text-ink">
                      Canonical
                    </span>
                  )}
                </span>
                {mark && (
                  <span
                    className={`absolute inset-x-1.5 bottom-1.5 truncate rounded-[4px] bg-black/75 px-1.5 py-0.5 text-left text-[11px] ${
                      mark.tone === "attention" ? "text-warn" : "text-muted"
                    }`}
                  >
                    {mark.label}
                  </span>
                )}
              </button>
              <div className="mt-1.5 flex items-center justify-between gap-1">
                <span className="flex gap-1">
                  <button
                    type="button"
                    className="icon-btn size-8 min-h-0"
                    aria-label={`Move ${noun} ${index + 1} earlier`}
                    disabled={index === 0}
                    onClick={() => move(index, index - 1)}
                  >
                    <Icon name="chevron-left" size={15} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn size-8 min-h-0"
                    aria-label={`Move ${noun} ${index + 1} later`}
                    disabled={index === count - 1}
                    onClick={() => move(index, index + 1)}
                  >
                    <Icon name="chevron-right" size={15} />
                  </button>
                </span>
                <button
                  type="button"
                  className="icon-btn size-8 min-h-0"
                  aria-label={`Remove ${noun} ${index + 1}`}
                  onClick={() => remove(index)}
                >
                  <Icon name="close" size={15} />
                </button>
              </div>
              <label className="mt-1 block text-xs">
                <span className="sr-only">
                  Note for {noun} {index + 1}
                </span>
                <input
                  className="input py-1 text-xs"
                  placeholder="Note"
                  maxLength={NOTE_MAX}
                  value={entry.note ?? ""}
                  onChange={(event) =>
                    onChange(entries.map((e, n) => (n === index ? { ...e, note: event.target.value } : e)))
                  }
                />
              </label>
            </li>
          );
        })}
        {count < MAX_REFERENCES && (
          <li className="min-w-0">
            <button
              type="button"
              onClick={onAdd}
              className="flex aspect-square w-full flex-col items-center justify-center gap-2 rounded-[8px] border border-dashed border-edge text-sm text-muted transition-colors hover:border-accent/60 hover:text-ink"
            >
              <Icon name="plus" size={20} />
              Add images
            </button>
          </li>
        )}
      </ol>
      <div className="sr-only" aria-live="polite" data-testid="reference-announcer">
        {announcement}
      </div>
      {count >= MAX_REFERENCES && (
        <p className="mt-2 text-xs text-muted">
          This holds {MAX_REFERENCES} references, the most a set can take.
        </p>
      )}
    </div>
  );
}

function capital(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
