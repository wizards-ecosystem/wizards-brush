import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { Asset, AssetPage, AssetQuery } from "../api/types";
import { useStore } from "../store/useStore";

/** What to list: the gallery query without paging, or the trash. */
export type FeedQuery = Omit<AssetQuery, "limit" | "offset" | "cursor"> & { trash?: boolean };

export interface AssetFeed {
  items: Asset[];
  /** Matching assets when the first page was counted, else null. */
  total: number | null;
  /** The first page of the current query is still on its way. */
  loading: boolean;
  loadingMore: boolean;
  done: boolean;
  error: string | null;
  /** Assets that arrived at the head of the order and are not shown yet. */
  pending: Asset[];
  /** More arrived than one page holds, so showing them means starting over. */
  pendingGap: boolean;
  loadMore: () => void;
  showPending: () => void;
  reload: () => void;
  patch: (asset: Asset) => void;
  remove: (ids: Iterable<number>) => void;
}

interface Pages {
  key: string;
  items: Asset[];
  total: number | null;
  /** Where the next page starts; null once the end was reached. */
  next: string | null;
  /** The cursor the last page was read from, kept so the tail can be reread
   *  when assets arrive after the end (an oldest-first view). */
  tail: string | null;
  done: boolean;
  error: string | null;
  pending: Asset[];
  pendingGap: boolean;
}

const fresh = (key: string): Pages => ({
  key,
  items: [],
  total: null,
  next: null,
  tail: null,
  done: false,
  error: null,
  pending: [],
  pendingGap: false,
});

function fetchPage(query: FeedQuery, limit: number, cursor: string | null): Promise<AssetPage> {
  const { trash, ...rest } = query;
  const paging = { limit, ...(cursor ? { cursor } : {}) };
  return trash ? api.trash(paging) : api.assets({ ...rest, ...paging });
}

/** The assets of `head` that come before anything already known. */
export function arrivals(head: Asset[], known: ReadonlySet<number>): { added: Asset[]; overlap: boolean } {
  const firstKnown = head.findIndex((asset) => known.has(asset.id));
  if (firstKnown < 0) return { added: head, overlap: false };
  return { added: head.slice(0, firstKnown), overlap: true };
}

function appendUnique(items: Asset[], more: Asset[]): Asset[] {
  const seen = new Set(items.map((asset) => asset.id));
  return [...items, ...more.filter((asset) => !seen.has(asset.id))];
}

/**
 * Cursor-paged assets for one query. Pages accumulate as `loadMore` is called;
 * a changed query starts again. A response for a query or a cursor that is no
 * longer current is dropped, so a slow first page cannot overwrite a newer
 * search and a duplicate "load more" cannot append a page twice.
 *
 * When the library announces new assets the head of the order is reread and
 * whatever precedes the first loaded asset is held in `pending`: the caller
 * decides whether to show it now (the reader is at the top) or offer it, so
 * the list never moves under someone who has scrolled away. Loaded assets the
 * reread returned are replaced in place, which is how a tile learns that its
 * checks landed.
 */
export function useAssetFeed(query: FeedQuery, { pageSize = 60 }: { pageSize?: number } = {}): AssetFeed {
  const revision = useStore((state) => state.assetRevision) ?? 0;
  const key = useMemo(() => JSON.stringify(query), [query]);
  const [pages, setPages] = useState<Pages>(() => fresh(key));
  const [inflight, setInflight] = useState<"first" | "more" | null>("first");
  const current = useRef(pages);
  const queryRef = useRef(query);
  const generation = useRef(0);
  const busy = useRef(false);
  const firstPending = useRef(true);

  const commit = useCallback((update: (previous: Pages) => Pages) => {
    current.current = update(current.current);
    setPages(current.current);
  }, []);

  const loadFirst = useCallback(() => {
    const ticket = ++generation.current;
    const target = key;
    busy.current = true;
    firstPending.current = true;
    setInflight("first");
    commit(() => fresh(target));
    fetchPage(queryRef.current, pageSize, null).then(
      (page) => {
        if (ticket !== generation.current) return;
        busy.current = false;
        firstPending.current = false;
        setInflight(null);
        const next = page.next_cursor ?? null;
        commit((previous) => ({
          ...previous,
          items: page.items,
          total: page.total ?? null,
          next,
          done: !next,
        }));
      },
      (error) => {
        if (ticket !== generation.current) return;
        busy.current = false;
        firstPending.current = false;
        setInflight(null);
        commit((previous) => ({ ...previous, error: String(error) }));
      },
    );
  }, [commit, key, pageSize]);

  useEffect(() => {
    queryRef.current = query;
    const tickets = generation;
    const timer = setTimeout(loadFirst, 0);
    return () => {
      clearTimeout(timer);
      tickets.current++;
    };
    // `key` stands for `query`, whose identity may change on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, loadFirst]);

  const loadMore = useCallback(() => {
    const state = current.current;
    if (busy.current || state.done || !state.next) return;
    const ticket = generation.current;
    const from = state.next;
    busy.current = true;
    setInflight("more");
    fetchPage(queryRef.current, pageSize, from).then(
      (page) => {
        if (ticket !== generation.current) return;
        busy.current = false;
        setInflight(null);
        if (current.current.next !== from) return;
        const next = page.next_cursor ?? null;
        commit((previous) => ({
          ...previous,
          items: appendUnique(previous.items, page.items),
          next,
          tail: from,
          done: !next,
          error: null,
        }));
      },
      (error) => {
        if (ticket !== generation.current) return;
        busy.current = false;
        setInflight(null);
        commit((previous) => ({ ...previous, error: String(error) }));
      },
    );
  }, [commit, pageSize]);

  const lastRevision = useRef(revision);
  useEffect(() => {
    if (revision === lastRevision.current) return;
    lastRevision.current = revision;
    const ticket = generation.current;
    const timer = setTimeout(() => {
      const state = current.current;
      if (firstPending.current || ticket !== generation.current) return;
      if (!state.items.length) {
        loadFirst();
        return;
      }
      const reads: Promise<AssetPage | null>[] = [fetchPage(queryRef.current, pageSize, null)];
      if (state.done) reads.push(fetchPage(queryRef.current, pageSize, state.tail));
      Promise.all(reads).then(
        ([head, tail]) => {
          if (ticket !== generation.current || !head) return;
          commit((previous) => {
            const known = new Set([...previous.items, ...previous.pending].map((asset) => asset.id));
            const { added, overlap } = arrivals(head.items, known);
            const tailItems = tail ? tail.items.filter((asset) => !known.has(asset.id)) : [];
            const headIds = new Set(added.map((asset) => asset.id));
            const appended = tailItems.filter((asset) => !headIds.has(asset.id));
            const reread = new Map(head.items.map((asset) => [asset.id, asset]));
            const items = previous.items.map((asset) => reread.get(asset.id) ?? asset);
            return {
              ...previous,
              pending: [...added, ...previous.pending],
              pendingGap: previous.pendingGap || (!overlap && added.length > 0),
              items: appended.length ? [...items, ...appended] : items,
              next: tail?.next_cursor ?? previous.next,
              done: tail ? !tail.next_cursor : previous.done,
              total: head.total ?? previous.total,
            };
          });
        },
        () => {},
      );
    }, 250);
    return () => clearTimeout(timer);
  }, [revision, commit, loadFirst, pageSize]);

  const showPending = useCallback(() => {
    const state = current.current;
    if (!state.pending.length) return;
    if (state.pendingGap) {
      loadFirst();
      return;
    }
    commit((previous) => ({
      ...previous,
      items: appendUnique(previous.pending, previous.items),
      pending: [],
    }));
  }, [commit, loadFirst]);

  const patch = useCallback(
    (asset: Asset) =>
      commit((previous) => ({
        ...previous,
        items: previous.items.map((item) => (item.id === asset.id ? asset : item)),
      })),
    [commit],
  );

  const remove = useCallback(
    (ids: Iterable<number>) => {
      const gone = new Set(ids);
      commit((previous) => {
        const items = previous.items.filter((item) => !gone.has(item.id));
        const removed = previous.items.length - items.length;
        return {
          ...previous,
          items,
          pending: previous.pending.filter((item) => !gone.has(item.id)),
          total: previous.total == null ? null : Math.max(0, previous.total - removed),
        };
      });
    },
    [commit],
  );

  const stale = pages.key !== key;
  return {
    items: stale ? [] : pages.items,
    total: stale ? null : pages.total,
    loading: stale || inflight === "first",
    loadingMore: inflight === "more",
    done: !stale && pages.done,
    error: stale ? null : pages.error,
    pending: stale ? [] : pages.pending,
    pendingGap: !stale && pages.pendingGap,
    loadMore,
    showPending,
    reload: loadFirst,
    patch,
    remove,
  };
}

/** `value`, once it has stopped changing for `ms`. */
export function useDebounced<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return settled;
}
