import { memo, type ReactNode } from "react";
import type { Asset, Binding, ProfileRole, TurnSummary, TurnView } from "../../api/types";
import { ROLE_LABEL, aspectRatio, jobProblem, roleList } from "../../lib/conversation";
import { IMAGE_ROLES, isSetBinding } from "../../lib/intent";
import { AssetThumb } from "../characters/AssetThumb";
import { Icon } from "../icons";
import { Button, Skeleton } from "../ui";
import { HowMade } from "./HowMade";
import { TurnResults, type ImageActions } from "./TurnResults";
import { useTurnView, useWorkspace } from "./workspace";

export interface TurnHandlers {
  actions: ImageActions & {
    onSelectIn: (view: TurnView, asset: Asset, replace: (v: TurnView) => void) => void;
  };
  onSwitchBranch: (turnId: number) => void;
  onContinueFrom: (turnId: number) => void;
  onRetry: (view: TurnView) => void;
}

const OPERATION_WORDS: Record<string, string> = {
  generate: "New image",
  edit: "Edit",
  variations: "More like this",
  inpaint: "Paint over",
  outpaint: "Extend",
  upscale: "Upscale",
  remove_background: "Remove background",
  other: "Other",
};

function bindingName(binding: Binding, sets: Map<number, { name: string }>): string {
  if (isSetBinding(binding)) return sets.get(binding.reference_set)?.name ?? `Set ${binding.reference_set}`;
  return binding.length === 1 ? "1 picture" : `${binding.length} pictures`;
}

function Chip({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex min-h-6 items-center gap-1 rounded-control border border-edge bg-panel px-2 text-2xs text-fg-muted">
      {children}
    </span>
  );
}

function TurnContext({ view }: { view: TurnView }) {
  const { sets } = useWorkspace();
  const roles = IMAGE_ROLES.filter((role) => view.state.references[role]);
  const keep = (view.intent.keep ?? []) as ProfileRole[];
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5" aria-label="What this turn used">
      {view.intent.target != null && (
        <span className="inline-flex items-center gap-1.5 rounded-control border border-edge bg-panel py-0.5 pr-2 pl-0.5 text-2xs text-fg-muted">
          <AssetThumb id={view.intent.target} className="size-6 rounded-[4px]" />
          {view.missing.includes(view.intent.target) ? "Image in the trash" : "From this image"}
        </span>
      )}
      {view.intent.operation !== "generate" && (
        <Chip>{OPERATION_WORDS[view.intent.operation] ?? "Other"}</Chip>
      )}
      {roles.map((role) => (
        <Chip key={role}>
          <span className="text-fg-subtle">{ROLE_LABEL[role]}</span>
          <span className="text-fg">{bindingName(view.state.references[role]!, sets)}</span>
        </Chip>
      ))}
      {keep.length > 0 && <Chip>Keeps the {roleList(keep)}</Chip>}
      {view.intent.count > 1 && <Chip>{view.intent.count} images</Chip>}
    </div>
  );
}

function turnRatio(view: TurnView): number {
  const fromSettings = aspectRatio(view.state.settings.aspect ?? view.jobs[0]?.params?.aspect);
  if (fromSettings) return fromSettings;
  const first = view.outputs[0];
  if (first?.width && first.height) return first.width / first.height;
  return 1;
}

function Problems({ view }: { view: TurnView }) {
  const problems = view.jobs.map((job) => jobProblem(job)).filter((p): p is string => !!p);
  const unique = [...new Set(problems)];
  const interrupted = view.jobs.length === 0 && view.status === "queued";
  const references = view.missing.filter(
    (id) => id !== view.intent.target && !view.outputs.some((a) => a.id === id),
  );
  const notes: string[] = [];
  if (interrupted)
    notes.push(
      "This turn was recorded but its work never started, most likely because the app stopped. Retry runs it.",
    );
  notes.push(...unique);
  if (view.intent.target != null && view.missing.includes(view.intent.target))
    notes.push("The image this turn acted on is now in the trash.");
  if (references.length)
    notes.push(
      references.length === 1
        ? "One picture this turn used is now in the trash."
        : `${references.length} pictures this turn used are now in the trash.`,
    );
  if (!notes.length) return null;
  return (
    <ul className="space-y-1 text-sm" data-testid="turn-problems">
      {notes.map((note) => (
        <li key={note} className="flex items-start gap-2 text-fg-muted">
          <Icon name="alert" size={14} className="mt-0.5 shrink-0 text-warn" />
          <span>{note}</span>
        </li>
      ))}
    </ul>
  );
}

const RETRYABLE = new Set(["failed", "canceled", "partial"]);

/** One turn of the thread: the person's words, its images, and how they were made. */
export const TurnCard = memo(function TurnCard({
  sessionId,
  summary,
  siblings,
  isComposerParent,
  isLast,
  handlers,
}: {
  sessionId: number;
  summary: TurnSummary;
  /** This turn's place among its parent's children, oldest first. */
  siblings: { index: number; ids: number[] };
  isComposerParent: boolean;
  isLast: boolean;
  handlers: TurnHandlers;
}) {
  const { view, error, replace } = useTurnView(sessionId, summary.id, summary.status);
  const text = view?.text ?? summary.text;
  const actions: ImageActions = {
    ...handlers.actions,
    onSelect: (asset) => view && handlers.actions.onSelectIn(view, asset, replace),
  };
  const canRetry =
    !!view && (RETRYABLE.has(view.status) || (view.jobs.length === 0 && view.status === "queued"));

  return (
    <article className="space-y-3" aria-label={`Turn: ${text || "no words"}`} data-turn={summary.id}>
      <div className="max-w-3xl">
        <p className="text-[15px] leading-relaxed whitespace-pre-wrap text-fg">
          {text || <span className="text-fg-subtle">{OPERATION_WORDS[summary.operation ?? "other"]}</span>}
        </p>
        {view && <TurnContext view={view} />}
      </div>

      {view ? (
        <>
          <TurnResults view={view} ratio={turnRatio(view)} actions={actions} />
          <Problems view={view} />
          <HowMade view={view} />
        </>
      ) : error ? (
        <p className="text-sm text-fg-muted">This turn could not be read: {error}</p>
      ) : (
        <Skeleton className="aspect-square w-full max-w-sm" />
      )}

      <div className="flex flex-wrap items-center gap-2 text-xs">
        {siblings.ids.length > 1 && (
          <div className="inline-flex items-center gap-0.5" role="group" aria-label="Versions of this turn">
            <button
              type="button"
              className="icon-btn size-8 min-h-8"
              aria-label="Previous version"
              disabled={siblings.index === 0}
              onClick={() => handlers.onSwitchBranch(siblings.ids[siblings.index - 1])}
            >
              <Icon name="chevron-left" size={15} />
            </button>
            <span className="technical px-1 text-fg-muted" aria-live="polite">
              {siblings.index + 1} of {siblings.ids.length}
            </span>
            <button
              type="button"
              className="icon-btn size-8 min-h-8"
              aria-label="Next version"
              disabled={siblings.index === siblings.ids.length - 1}
              onClick={() => handlers.onSwitchBranch(siblings.ids[siblings.index + 1])}
            >
              <Icon name="chevron-right" size={15} />
            </button>
          </div>
        )}
        {isComposerParent && !isLast && (
          <span className="inline-flex items-center gap-1 rounded-control bg-accent/15 px-2 py-1 text-fg">
            <Icon name="arrow-down" size={13} />
            Continuing from here
          </span>
        )}
        {!isLast && !isComposerParent && (
          <Button size="sm" variant="quiet" onClick={() => handlers.onContinueFrom(summary.id)}>
            Continue from here
          </Button>
        )}
        {canRetry && view && (
          <Button size="sm" icon="refresh" onClick={() => handlers.onRetry(view)}>
            Retry
          </Button>
        )}
      </div>
    </article>
  );
});
