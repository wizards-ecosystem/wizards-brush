import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { TurnSummary } from "../../api/types";
import { siblingsOf } from "../../lib/conversation";
import { Button } from "../ui";
import { TurnCard, type TurnHandlers } from "./TurnCard";

/** Turns mounted at once; earlier ones arrive a page at a time. */
export const THREAD_PAGE = 8;
const STICK_PX = 48;

/**
 * The turns from the root to the head, oldest first.
 *
 * Only the newest `THREAD_PAGE` turns are mounted until the person asks for
 * earlier ones, so a conversation of hundreds of turns never mounts hundreds
 * of image grids. Showing earlier turns keeps the reader's place, and a reader
 * at the bottom stays there as the newest images arrive.
 */
export function Thread({
  sessionId,
  turns,
  path,
  composerParentId,
  handlers,
  footer,
}: {
  sessionId: number;
  turns: readonly TurnSummary[];
  path: readonly TurnSummary[];
  composerParentId: number | null;
  handlers: TurnHandlers;
  footer?: ReactNode;
}) {
  const [shown, setShown] = useState(THREAD_PAGE);
  const scroller = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const fromBottom = useRef<number | null>(null);
  const atBottom = useRef(true);

  const siblings = useMemo(() => {
    const out = new Map<number, { index: number; ids: number[] }>();
    for (const turn of turns) {
      if (out.has(turn.id)) continue;
      const ids = siblingsOf(turns, turn).map((t) => t.id);
      ids.forEach((id, index) => out.set(id, { index, ids }));
    }
    return out;
  }, [turns]);

  const visible = path.slice(Math.max(0, path.length - shown));
  const hidden = path.length - visible.length;
  const lastId = path.length ? path[path.length - 1].id : null;

  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el || fromBottom.current == null) return;
    el.scrollTop = el.scrollHeight - fromBottom.current;
    fromBottom.current = null;
  }, [shown]);

  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    atBottom.current = true;
  }, [lastId]);

  useEffect(() => {
    const el = scroller.current;
    const inner = content.current;
    if (!el || !inner || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => {
      if (atBottom.current) el.scrollTop = el.scrollHeight;
    });
    observer.observe(inner);
    return () => observer.disconnect();
  }, []);

  const showEarlier = () => {
    const el = scroller.current;
    if (el) fromBottom.current = el.scrollHeight - el.scrollTop;
    setShown((n) => n + THREAD_PAGE);
  };

  return (
    <div
      ref={scroller}
      className="min-h-0 flex-1 overflow-y-auto"
      onScroll={(event) => {
        const el = event.currentTarget;
        atBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < STICK_PX;
      }}
      data-testid="thread"
    >
      <div ref={content} className="mx-auto w-full max-w-5xl space-y-10 px-4 py-6 sm:px-6 lg:px-8">
        {hidden > 0 && (
          <div className="flex justify-center">
            <Button size="sm" variant="quiet" onClick={showEarlier}>
              Show {Math.min(hidden, THREAD_PAGE)} earlier{" "}
              {Math.min(hidden, THREAD_PAGE) === 1 ? "turn" : "turns"}
            </Button>
          </div>
        )}
        <ol className="space-y-12" aria-label="Conversation">
          {visible.map((turn) => (
            <li key={turn.id}>
              <TurnCard
                sessionId={sessionId}
                summary={turn}
                siblings={siblings.get(turn.id) ?? NO_SIBLINGS}
                isComposerParent={turn.id === composerParentId}
                isLast={turn.id === lastId}
                handlers={handlers}
              />
            </li>
          ))}
        </ol>
        {footer}
      </div>
    </div>
  );
}

const NO_SIBLINGS = { index: 0, ids: [] as number[] };
