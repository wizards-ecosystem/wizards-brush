import { memo } from "react";
import type { Asset, Job, TurnView } from "../../api/types";
import { LOAD_STAGE_LABEL } from "../../lib/jobEvents";
import { useJob, useLoad, usePreview } from "../../store/selectors";
import { Icon } from "../icons";

export interface ImageActions {
  onOpen: (asset: Asset, list: Asset[]) => void;
  onSelect: (asset: Asset) => void;
  onEdit: (asset: Asset) => void;
  onVariations: (asset: Asset) => void;
}

function gridClass(slots: number): string {
  if (slots <= 1) return "grid-cols-1 max-w-2xl";
  if (slots === 2) return "grid-cols-2 max-w-4xl";
  if (slots <= 4) return "grid-cols-2 max-w-4xl";
  return "grid-cols-2 sm:grid-cols-3";
}

const expected = (job: Job) => {
  const batch = Number(job.params?.batch ?? 1);
  return Number.isFinite(batch) && batch > 0 ? Math.floor(batch) : 1;
};

function TileAction({
  label,
  icon,
  pressed,
  onClick,
}: {
  label: string;
  icon: "check" | "edit" | "layers";
  pressed?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className={`inline-flex min-h-8 items-center gap-1.5 rounded-control border px-2 text-2xs font-medium backdrop-blur-sm ${
        pressed
          ? "border-accent bg-accent text-on-accent"
          : "border-edge bg-panel3/90 text-fg hover:border-fg-subtle"
      }`}
      aria-pressed={pressed}
      onClick={onClick}
    >
      <Icon name={icon} size={13} />
      {label}
    </button>
  );
}

function ResultTile({
  asset,
  position,
  ratio,
  large,
  selected,
  actions,
  list,
}: {
  asset: Asset;
  position: number;
  ratio: number;
  large: boolean;
  selected: boolean;
  actions: ImageActions;
  list: Asset[];
}) {
  const src = large ? asset.url : asset.thumb_url || asset.url;
  return (
    <figure
      className={`group/tile media-tile m-0 ${selected ? "media-tile-selected" : ""}`}
      style={{ aspectRatio: ratio }}
      data-testid="result"
    >
      <button
        type="button"
        className="block size-full"
        aria-label={`Open image ${position}${selected ? ", selected" : ""}`}
        onClick={() => actions.onOpen(asset, list)}
      >
        <img src={src} alt="" loading="lazy" draggable={false} className="size-full object-contain" />
      </button>
      {selected && (
        <span className="pointer-events-none absolute top-2 left-2 inline-flex items-center gap-1 rounded-control bg-accent px-1.5 py-0.5 text-2xs font-semibold text-on-accent">
          <Icon name="check" size={12} />
          Selected
        </span>
      )}
      <div
        className="absolute inset-x-0 bottom-0 flex flex-wrap gap-1 bg-gradient-to-t from-bg/90 to-transparent p-2 pt-6 opacity-0 transition-opacity group-hover/tile:opacity-100 group-focus-within/tile:opacity-100 pointer-coarse:opacity-100"
        role="group"
        aria-label={`Image ${position} actions`}
      >
        <TileAction
          label={selected ? "Selected" : "Select"}
          icon="check"
          pressed={selected}
          onClick={() => actions.onSelect(asset)}
        />
        <TileAction label="Edit this" icon="edit" onClick={() => actions.onEdit(asset)} />
        <TileAction label="More like this" icon="layers" onClick={() => actions.onVariations(asset)} />
      </div>
    </figure>
  );
}

/** The tiles a job still owes, the first showing its live preview and progress. */
const PendingTiles = memo(function PendingTiles({
  fallback,
  remaining,
  ratio,
}: {
  fallback: Job;
  remaining: number;
  ratio: number;
}) {
  const live = useJob(fallback.id) ?? fallback;
  const preview = usePreview(fallback.id);
  const load = useLoad(fallback.id);
  if (live.status !== "queued" && live.status !== "running") return null;
  const percent = Math.round((live.progress || 0) * 100);
  const words = load
    ? `${LOAD_STAGE_LABEL[load.stage]}${load.detail ? `: ${load.detail}` : ""}`
    : live.status === "queued"
      ? "Waiting in the queue"
      : live.message || "Making";
  return (
    <>
      {Array.from({ length: remaining }, (_, i) => (
        <div
          key={i}
          className="media-tile flex items-end"
          style={{ aspectRatio: ratio }}
          data-testid="pending-result"
          role={i === 0 ? "status" : undefined}
        >
          {i === 0 && preview && live.status === "running" && (
            <img src={preview} alt="" className="absolute inset-0 size-full object-contain opacity-90" />
          )}
          {i === 0 ? (
            <div className="relative w-full bg-gradient-to-t from-bg/90 to-transparent p-3 pt-8">
              <div className="text-xs text-fg">{words}</div>
              {load?.hint && <div className="mt-0.5 text-2xs text-fg-subtle">{load.hint}</div>}
              {live.status === "running" && !load && (
                <div
                  className="mt-2 h-[3px] overflow-hidden rounded-full bg-edge"
                  role="progressbar"
                  aria-label="Progress"
                  aria-valuenow={percent}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <div className="h-full bg-accent transition-[width]" style={{ width: `${percent}%` }} />
                </div>
              )}
            </div>
          ) : (
            <div className="skeleton absolute inset-0 rounded-none" aria-hidden="true" />
          )}
        </div>
      ))}
    </>
  );
});

/**
 * A turn's images as a grid that fills in place: every image the turn still
 * expects holds a tile of the final shape, so an image arriving never moves
 * what is below it.
 */
export function TurnResults({
  view,
  ratio,
  actions,
}: {
  view: TurnView;
  ratio: number;
  actions: ImageActions;
}) {
  const outputs = view.outputs;
  const pending = view.jobs
    .map((job) => ({ job, remaining: expected(job) - outputs.filter((a) => a.job_id === job.id).length }))
    .filter((p) => p.remaining > 0);
  const notStarted = view.jobs.length === 0 && view.status === "queued" ? view.intent.count || 1 : 0;
  const slots = outputs.length + pending.reduce((n, p) => n + p.remaining, 0) + notStarted;
  if (slots === 0) return null;
  const selected = new Set(view.selected);
  const large = slots <= 2;
  return (
    <div className={`grid gap-2 sm:gap-3 ${gridClass(slots)}`}>
      {outputs.map((asset, i) => (
        <ResultTile
          key={asset.id}
          asset={asset}
          position={i + 1}
          ratio={ratio}
          large={large}
          selected={selected.has(asset.id)}
          actions={actions}
          list={outputs}
        />
      ))}
      {pending.map(({ job, remaining }) => (
        <PendingTiles key={job.id} fallback={job} remaining={remaining} ratio={ratio} />
      ))}
      {Array.from({ length: notStarted }, (_, i) => (
        <div
          key={`not-started-${i}`}
          className="media-tile flex items-center justify-center text-xs text-fg-subtle"
          style={{ aspectRatio: ratio }}
        >
          Not started
        </div>
      ))}
    </div>
  );
}
