import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import type { Asset } from "../api/types";
import type { AssetFeed } from "../lib/assetFeed";
import { AssetCard } from "./AssetCard";
import { Button, EmptyState, Skeleton, Spinner } from "./ui";

export type AssetSelection =
  | { mode: "none" }
  | { mode: "single"; selectedId: number | null }
  | { mode: "multiple"; selected: ReadonlySet<number>; onToggle: (asset: Asset) => void };

interface Viewport {
  width: number;
  height: number;
  scrollTop: number;
  /** Where the grid starts inside the scrolled content. */
  offset: number;
}

const UNMEASURED: Viewport = { width: 1024, height: 800, scrollTop: 0, offset: 0 };

function scrollParent(node: HTMLElement | null): HTMLElement | null {
  for (let current = node; current; current = current.parentElement) {
    const overflow = getComputedStyle(current).overflowY;
    if (overflow === "auto" || overflow === "scroll") return current;
  }
  return null;
}

export function gridLayout(width: number, count: number, minTile: number, gap: number) {
  const columns = Math.max(2, Math.floor((width + gap) / (minTile + gap)));
  const tile = Math.max(1, (width - gap * (columns - 1)) / columns);
  const rows = Math.ceil(count / columns);
  return { columns, tile, row: tile + gap, height: rows ? rows * (tile + gap) - gap : 0 };
}

/**
 * The one asset grid: windowed, cursor-paged and keyboard navigable.
 *
 * Only the rows near the viewport are mounted, so the DOM stays the same size
 * however far the reader scrolls; reaching the end of what is loaded asks the
 * feed for the next page. Tiles are square, which is what lets the layout be
 * computed from the width alone. Arrow keys, Home/End and Page Up/Down move a
 * single roving tab stop, Enter opens, and Space toggles in multiple mode.
 */
export function AssetBrowser({
  feed,
  label,
  onActivate,
  selection = { mode: "none" },
  minTileWidth = 150,
  gap = 8,
  overscanRows = 3,
  ownScroll = false,
  className = "",
  empty,
}: {
  feed: AssetFeed;
  label: string;
  onActivate: (asset: Asset) => void;
  selection?: AssetSelection;
  minTileWidth?: number;
  gap?: number;
  overscanRows?: number;
  /** Scroll inside this component (a picker) rather than its scrolling ancestor. */
  ownScroll?: boolean;
  className?: string;
  empty?: ReactNode;
}) {
  const outerRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const scroller = useRef<HTMLElement | null>(null);
  const [view, setView] = useState<Viewport>(UNMEASURED);
  const [active, setActive] = useState(0);
  const focusWanted = useRef<number | null>(null);

  const measure = useCallback(() => {
    const grid = gridRef.current;
    if (!grid) return;
    const port = scroller.current;
    const gridTop = grid.getBoundingClientRect().top;
    const next: Viewport = port
      ? {
          width: grid.clientWidth || UNMEASURED.width,
          height: port.clientHeight || UNMEASURED.height,
          scrollTop: port.scrollTop,
          offset: gridTop - port.getBoundingClientRect().top + port.scrollTop,
        }
      : {
          width: grid.clientWidth || UNMEASURED.width,
          height: window.innerHeight || UNMEASURED.height,
          scrollTop: window.scrollY,
          offset: gridTop + window.scrollY,
        };
    setView((previous) =>
      previous.width === next.width &&
      previous.height === next.height &&
      previous.scrollTop === next.scrollTop &&
      previous.offset === next.offset
        ? previous
        : next,
    );
  }, []);

  useLayoutEffect(() => {
    scroller.current = ownScroll ? outerRef.current : scrollParent(outerRef.current?.parentElement ?? null);
    const target: HTMLElement | Window = scroller.current ?? window;
    measure();
    target.addEventListener("scroll", measure, { passive: true });
    window.addEventListener("resize", measure);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    if (observer && gridRef.current) observer.observe(gridRef.current);
    return () => {
      target.removeEventListener("scroll", measure);
      window.removeEventListener("resize", measure);
      observer?.disconnect();
    };
  }, [measure, ownScroll]);

  const scrollTo = useCallback(
    (y: number) => {
      const port = scroller.current;
      if (port) port.scrollTop = y;
      else window.scrollTo({ top: y });
      measure();
    },
    [measure],
  );

  const items = feed.items;
  const count = items.length;
  const layout = gridLayout(view.width, count, minTileWidth, gap);
  const relativeTop = view.scrollTop - view.offset;
  const firstRow = Math.max(0, Math.floor(relativeTop / layout.row) - overscanRows);
  const lastRow = Math.max(firstRow, Math.ceil((relativeTop + view.height) / layout.row) + overscanRows);
  const start = Math.min(count, firstRow * layout.columns);
  const end = Math.min(count, (lastRow + 1) * layout.columns);
  const rowsInView = Math.max(1, Math.floor(view.height / layout.row));

  const { loadMore, showPending, done, loadingMore, error, pending } = feed;
  useEffect(() => {
    if (count && !done && !loadingMore && !error && end + layout.columns * overscanRows >= count) loadMore();
  }, [count, done, loadingMore, error, end, layout.columns, overscanRows, loadMore]);

  const atTop = relativeTop <= layout.row / 2;
  useEffect(() => {
    if (pending.length && atTop) showPending();
  }, [pending, atTop, showPending]);

  const loading = feed.loading;
  useEffect(() => {
    if (loading && relativeTop > 0) scrollTo(view.offset);
    // Only a new query should move the reader, not every scroll while loading.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading]);

  const focused = Math.min(active, Math.max(0, count - 1));
  useEffect(() => {
    const wanted = focusWanted.current;
    if (wanted == null) return;
    const tile = gridRef.current?.querySelector<HTMLElement>(`[data-index="${wanted}"] button`);
    if (tile) {
      focusWanted.current = null;
      tile.focus({ preventScroll: true });
    }
  });

  const moveTo = (index: number) => {
    const target = Math.max(0, Math.min(count - 1, index));
    setActive(target);
    focusWanted.current = target;
    const top = view.offset + Math.floor(target / layout.columns) * layout.row;
    if (top < view.scrollTop) scrollTo(top);
    else if (top + layout.tile > view.scrollTop + view.height) scrollTo(top + layout.tile - view.height);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const tile = (event.target as HTMLElement).closest<HTMLElement>("[data-index]");
    if (!tile || !count) return;
    const index = Number(tile.dataset.index);
    const step: Record<string, number> = {
      ArrowRight: 1,
      ArrowLeft: -1,
      ArrowDown: layout.columns,
      ArrowUp: -layout.columns,
      PageDown: layout.columns * rowsInView,
      PageUp: -layout.columns * rowsInView,
    };
    if (event.key in step) moveTo(index + step[event.key]);
    else if (event.key === "Home") moveTo(0);
    else if (event.key === "End") moveTo(count - 1);
    else if (
      event.key === " " &&
      selection.mode === "multiple" &&
      event.target === tile.querySelector("button")
    ) {
      selection.onToggle(items[index]);
    } else return;
    event.preventDefault();
  };

  const shown: number[] = [];
  for (let index = start; index < end; index++) shown.push(index);
  if (focused < count && (focused < start || focused >= end)) shown.push(focused);
  const size = done ? count : (feed.total ?? -1);

  let body: ReactNode;
  if (!count && feed.loading) {
    body = (
      <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-6" aria-hidden="true">
        {Array.from({ length: 12 }).map((_, index) => (
          <Skeleton key={index} className="aspect-square" />
        ))}
      </div>
    );
  } else if (!count && feed.error) {
    body = (
      <div className="flex min-h-72 items-center justify-center">
        <EmptyState
          icon="alert"
          title="The assets could not be loaded"
          description={feed.error}
          action={
            <Button icon="refresh" onClick={feed.reload}>
              Try again
            </Button>
          }
        />
      </div>
    );
  } else if (!count) {
    body = empty ?? null;
  }

  return (
    <div ref={outerRef} className={className} style={ownScroll ? { overflowY: "auto" } : undefined}>
      {pending.length > 0 && !atTop && (
        <div className="sticky top-2 z-10 flex justify-center">
          <Button
            size="sm"
            icon="arrow-up"
            onClick={() => {
              showPending();
              scrollTo(view.offset);
            }}
          >
            {feed.pendingGap ? "Show new items" : `Show ${pending.length} new`}
          </Button>
        </div>
      )}
      {body}
      <div
        ref={gridRef}
        role="feed"
        aria-label={label}
        aria-busy={feed.loading || loadingMore}
        className="relative"
        style={{ height: layout.height }}
        onKeyDown={onKeyDown}
      >
        {shown.map((index) => {
          const asset = items[index];
          const column = index % layout.columns;
          const row = Math.floor(index / layout.columns);
          return (
            <div
              key={asset.id}
              data-index={index}
              className="absolute"
              style={{
                top: row * layout.row,
                left: column * (layout.tile + gap),
                width: layout.tile,
                height: layout.tile,
              }}
              onFocus={() => setActive(index)}
            >
              <AssetCard
                asset={asset}
                onClick={onActivate}
                tabIndex={index === focused ? 0 : -1}
                position={{ index, size }}
                selectable={selection.mode === "multiple"}
                selected={
                  selection.mode === "multiple"
                    ? selection.selected.has(asset.id)
                    : selection.mode === "single" && selection.selectedId === asset.id
                }
                onToggleSelect={selection.mode === "multiple" ? selection.onToggle : undefined}
              />
            </div>
          );
        })}
      </div>
      {count > 0 && (loadingMore || (feed.error && !done)) && (
        <div className="flex items-center justify-center gap-2 py-6 text-xs text-muted">
          {loadingMore ? (
            <>
              <Spinner /> Loading more…
            </>
          ) : (
            <>
              Couldn't load more.
              <Button size="sm" onClick={loadMore}>
                Retry
              </Button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
