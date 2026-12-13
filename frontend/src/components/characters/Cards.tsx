import { Link } from "react-router-dom";
import type { ReferenceSetRead, ReferenceSetSummary } from "../../api/types";
import { portraitOf, primaryRole } from "../../lib/characters";
import { AssetThumb } from "./AssetThumb";
import { ToneDot, useIdentityReport } from "./ReferenceHealth";

function countOf(set: ReferenceSetSummary, role: string) {
  return set.roles.find((r) => r.role === role)?.count ?? 0;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

function Health({ id, revision }: { id: number; revision: number }) {
  const state = useIdentityReport(id, revision);
  if (!state || state.state === "loading")
    return <span className="text-xs text-muted/70">Checking faces</span>;
  if (state.state !== "ready") return null;
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted" data-testid="card-health">
      <ToneDot tone={state.summary.tone} />
      {state.summary.short}
    </span>
  );
}

export function CharacterCard({
  set,
  detail,
  outfits,
}: {
  set: ReferenceSetSummary;
  detail?: ReferenceSetRead;
  outfits: number;
}) {
  const portrait = detail ? portraitOf(detail) : (set.representatives[0] ?? null);
  return (
    <li className="min-w-0">
      <Link
        to={{ search: `?id=${set.id}` }}
        className="group block rounded-[10px] border border-edge/70 bg-panel p-2 transition-colors hover:border-accent/50 hover:bg-panel2"
        data-testid="character-card"
      >
        <AssetThumb
          id={portrait}
          className={`aspect-[4/5] w-full rounded-[6px] ${set.archived ? "opacity-60" : ""}`}
        />
        <div className="px-1 pb-1 pt-2.5">
          <div className="truncate text-base font-semibold text-ink">{set.name}</div>
          <div className="mt-0.5 text-xs text-muted">
            {plural(countOf(set, "identity"), "reference")}, {plural(outfits, "outfit")}
            {set.archived ? ", archived" : ""}
          </div>
          <div className="mt-1.5 min-h-4">
            <Health id={set.id} revision={set.head_revision} />
          </div>
        </div>
      </Link>
    </li>
  );
}

export function SetCard({
  set,
  detail,
  to,
  subtitle,
  compact = false,
}: {
  set: ReferenceSetSummary;
  detail?: ReferenceSetRead;
  to: string;
  subtitle?: string;
  compact?: boolean;
}) {
  const portrait = detail ? portraitOf(detail) : (set.representatives[0] ?? null);
  const count = countOf(set, primaryRole(set.kind));
  const line = [subtitle, plural(count, "image"), set.archived ? "archived" : ""].filter(Boolean).join(", ");
  if (compact)
    return (
      <li className="min-w-0">
        <Link
          to={{ search: to }}
          className="flex items-center gap-3 rounded-[8px] p-1.5 transition-colors hover:bg-panel2"
          data-testid="set-row"
        >
          <AssetThumb id={portrait} className="size-11 shrink-0 rounded-[5px]" />
          <span className="min-w-0">
            <span className="block truncate text-sm text-ink">{set.name}</span>
            <span className="block truncate text-xs text-muted">{line}</span>
          </span>
        </Link>
      </li>
    );
  return (
    <li className="min-w-0">
      <Link
        to={{ search: to }}
        className="group block rounded-[10px] border border-edge/70 bg-panel p-2 transition-colors hover:border-accent/50 hover:bg-panel2"
        data-testid="outfit-card"
      >
        <AssetThumb
          id={portrait}
          className={`aspect-square w-full rounded-[6px] ${set.archived ? "opacity-60" : ""}`}
        />
        <div className="px-1 pb-0.5 pt-2">
          <div className="truncate text-sm font-semibold text-ink">{set.name}</div>
          <div className="truncate text-xs text-muted">{line}</div>
        </div>
      </Link>
    </li>
  );
}
