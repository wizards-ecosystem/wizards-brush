import { memo, useEffect, useRef, type RefObject } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { paths } from "../../routes/paths";
import { useActiveJobIds, useActivityCounts, useJob, usePreview } from "../../store/selectors";
import { useStore } from "../../store/useStore";
import { Icon } from "../icons";
import { ProgressBar } from "../ProgressBar";

export function activitySummary({ running, queued }: { running: number; queued: number }): string {
  if (!running && !queued) return "Nothing running";
  const parts = [];
  if (running) parts.push(`${running} running`);
  if (queued) parts.push(`${queued} queued`);
  return parts.join(", ");
}

/** The shell's activity trigger: running and queued counts at a glance. */
export function ActivityButton({
  open,
  onToggle,
  variant,
  buttonRef,
}: {
  open: boolean;
  onToggle: () => void;
  variant: "rail" | "bar";
  buttonRef?: RefObject<HTMLButtonElement | null>;
}) {
  const counts = useActivityCounts();
  const total = counts.running + counts.queued;
  const summary = activitySummary(counts);
  const badge = total > 0 && (
    <span className="absolute -right-2 -top-1.5 min-w-4 rounded-full bg-accent px-1 text-center text-3xs font-semibold text-on-accent">
      {total > 99 ? "99+" : total}
    </span>
  );
  const icon = (
    <span className="relative inline-flex">
      <Icon name="queue" size={18} />
      {badge}
      {counts.running > 0 && (
        <span className="absolute -bottom-0.5 -left-1 size-1.5 animate-pulse rounded-full bg-accent" />
      )}
    </span>
  );

  if (variant === "bar") {
    return (
      <button
        ref={buttonRef}
        type="button"
        className="relative flex min-h-11 min-w-11 items-center justify-center gap-2 px-2 text-fg-muted hover:text-fg"
        aria-label={`Activity: ${summary}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={onToggle}
      >
        {icon}
      </button>
    );
  }
  return (
    <button
      ref={buttonRef}
      type="button"
      className={`relative flex min-h-14 w-full flex-col items-center justify-center gap-1 px-1 text-3xs font-medium transition-colors ${
        open ? "bg-panel2 text-fg" : "text-fg-muted hover:bg-panel2 hover:text-fg"
      }`}
      aria-label={`Activity: ${summary}`}
      aria-expanded={open}
      aria-haspopup="dialog"
      onClick={onToggle}
    >
      {icon}
      <span>Activity</span>
    </button>
  );
}

/** One job in the popover. Subscribes to its own row and preview only, so a
 *  progress event for another job does not render it again. */
export const ActivityRow = memo(function ActivityRow({ id }: { id: number }) {
  const job = useJob(id);
  const preview = usePreview(id);
  const toast = useStore((s) => s.toast);
  if (!job) return null;
  const cancel = () =>
    api.cancel(job.id).catch((error: unknown) => toast(`Could not cancel job #${job.id}: ${error}`, "error"));
  return (
    <li className="flex items-center gap-2 py-2.5">
      <div className="min-w-0 flex-1">
        <ProgressBar job={job} preview={preview} />
      </div>
      <button
        type="button"
        className="icon-btn size-8 shrink-0 text-danger"
        aria-label={`Cancel job ${job.id}`}
        title="Cancel"
        onClick={cancel}
      >
        <Icon name="close" size={15} />
      </button>
    </li>
  );
});

const SHOWN = 8;

/** Current jobs, with cancel, and the way to the full ledger. Not modal: the
 *  page behind stays usable, Escape or a click outside closes it. */
export function ActivityPopover({
  onClose,
  returnFocusTo,
}: {
  onClose: () => void;
  returnFocusTo: RefObject<HTMLButtonElement | null>;
}) {
  const ids = useActiveJobIds();
  const counts = useActivityCounts();
  const panelRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const restore = returnFocusTo.current;
    panelRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeRef.current();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      restore?.focus();
    };
  }, [returnFocusTo]);

  return (
    <>
      <button
        type="button"
        tabIndex={-1}
        className="fixed inset-0 z-40 cursor-default bg-black/30 lg:bg-transparent"
        aria-label="Close activity"
        onClick={onClose}
      />
      <div
        ref={panelRef}
        role="dialog"
        aria-label="Activity"
        tabIndex={-1}
        className="fixed inset-x-2 top-[calc(var(--spacing-bar)+0.5rem)] z-50 flex max-h-[70dvh] flex-col border border-edge bg-panel3 shadow-float pop-in rounded-panel outline-none lg:inset-x-auto lg:top-auto lg:bottom-3 lg:left-[calc(var(--spacing-rail)+0.75rem)] lg:w-[400px]"
      >
        <div className="flex items-start justify-between gap-3 border-b border-edge px-4 pb-3 pt-4">
          <div>
            <h2 className="text-sm font-semibold text-fg">Activity</h2>
            <p className="mt-0.5 text-2xs text-fg-muted" aria-live="polite">
              {activitySummary(counts)}
            </p>
          </div>
          <button type="button" className="icon-btn size-8" aria-label="Close activity" onClick={onClose}>
            <Icon name="close" size={15} />
          </button>
        </div>
        {ids.length === 0 ? (
          <p className="px-4 py-6 text-sm text-fg-muted">
            New work appears here while it runs. Finished runs stay in the queue ledger.
          </p>
        ) : (
          <ul className="min-h-0 flex-1 divide-y divide-edge overflow-y-auto px-4">
            {ids.slice(0, SHOWN).map((id) => (
              <ActivityRow key={id} id={id} />
            ))}
          </ul>
        )}
        <div className="flex items-center justify-between gap-3 border-t border-edge px-4 py-3">
          <span className="text-2xs text-fg-subtle">
            {ids.length > SHOWN ? `${ids.length - SHOWN} more in the ledger` : ""}
          </span>
          <Link to={paths.queue} className="btn-ghost text-xs" onClick={onClose}>
            Open the queue <Icon name="arrow-right" size={14} />
          </Link>
        </div>
      </div>
    </>
  );
}
