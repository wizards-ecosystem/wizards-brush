import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../../api/client";
import type { ReferenceSetSummary, TurnView } from "../../api/types";
import { useStore } from "../../store/useStore";

/** What every part of the workspace shares: whole turns already read, and names to show. */
export interface Workspace {
  /** Whole turns by `${sessionId}:${turnId}`, so a turn scrolled back into view is not read again. */
  turns: Map<string, TurnView>;
  /** Reference sets by id, archived ones included, for naming what a turn used. */
  sets: Map<number, ReferenceSetSummary>;
}

export const WorkspaceContext = createContext<Workspace>({ turns: new Map(), sets: new Map() });

export const useWorkspace = () => useContext(WorkspaceContext);

export const turnKey = (sessionId: number, turnId: number) => `${sessionId}:${turnId}`;

const LIVE = /(?:^|,)(?:queued|running)(?:,|$)/;

/**
 * One whole turn, read once and read again only when something about it moved:
 * one of its jobs changed status, an asset was announced while it runs, or the
 * session's summary of it says something the view does not.
 *
 * It subscribes to its jobs' statuses as one string, so a progress event or a
 * preview frame for any job never re-renders the turn.
 */
export function useTurnView(sessionId: number, turnId: number, summaryStatus?: string) {
  const { turns } = useWorkspace();
  const key = turnKey(sessionId, turnId);
  const [state, setState] = useState<{ key: string; view: TurnView | null; error: string }>(() => ({
    key,
    view: turns.get(key) ?? null,
    error: "",
  }));
  const current = state.key === key ? state : { key, view: turns.get(key) ?? null, error: "" };
  const view = current.view;

  const recorded = view ? view.jobs.map((j) => j.status).join(",") : "";
  const live = useStore((s) =>
    view ? view.jobs.map((j) => s.jobs[j.id]?.status ?? j.status).join(",") : "",
  );
  const active = LIVE.test(live);
  const assetRevision = useStore((s) => (active ? s.assetRevision : 0));
  const stale = !view || live !== recorded || (summaryStatus != null && summaryStatus !== view.status);

  useEffect(() => {
    if (!stale && !assetRevision) return;
    let alive = true;
    api
      .turn(sessionId, turnId)
      .then((next) => {
        if (!alive) return;
        turns.set(key, next);
        setState({ key, view: next, error: "" });
      })
      .catch((error) => {
        if (alive) setState((s) => ({ key, view: s.key === key ? s.view : null, error: String(error) }));
      });
    return () => {
      alive = false;
    };
  }, [sessionId, turnId, key, turns, stale, assetRevision]);

  const replace = useCallback(
    (next: TurnView) => {
      turns.set(key, next);
      setState({ key, view: next, error: "" });
    },
    [key, turns],
  );

  return { view, error: current.error, active, replace };
}

/** A clock for relative times, advanced once a minute rather than read during render. */
export function useNow(intervalMs = 60_000): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [intervalMs]);
  return now;
}
