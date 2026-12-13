import { Link } from "react-router-dom";
import type { ReferenceSetSummary } from "../../api/types";
import { cardHealth } from "../../lib/characters";
import { AssetThumb } from "./AssetThumb";
import { ToneDot } from "./ReferenceHealth";

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

function Health({ set }: { set: ReferenceSetSummary }) {
  const words = cardHealth(set.health);
  if (!words)
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-muted/70" data-testid="card-health">
        <ToneDot tone="none" />
        Not checked yet
      </span>
    );
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted" data-testid="card-health">
      <ToneDot tone={words.tone} />
      {words.short}
    </span>
  );
}

export function CharacterCard({ set }: { set: ReferenceSetSummary }) {
  return (
    <li className="min-w-0">
      <Link
        to={{ search: `?id=${set.id}` }}
        className="group block rounded-[10px] border border-edge/70 bg-panel p-2 transition-colors hover:border-accent/50 hover:bg-panel2"
        data-testid="character-card"
      >
        <AssetThumb
          id={set.portrait_asset_id}
          className={`aspect-[4/5] w-full rounded-[6px] ${set.archived ? "opacity-60" : ""}`}
        />
        <div className="px-1 pb-1 pt-2.5">
          <div className="truncate text-base font-semibold text-ink">{set.name}</div>
          <div className="mt-0.5 text-xs text-muted">
            {plural(set.counts.references, "reference")}, {plural(set.counts.outfits ?? 0, "outfit")}
            {set.archived ? ", archived" : ""}
          </div>
          <div className="mt-1.5 min-h-4">
            <Health set={set} />
          </div>
        </div>
      </Link>
    </li>
  );
}

export function SetCard({
  set,
  to,
  subtitle,
  compact = false,
}: {
  set: ReferenceSetSummary;
  to: string;
  subtitle?: string;
  compact?: boolean;
}) {
  const line = [subtitle, plural(set.counts.references, "image"), set.archived ? "archived" : ""]
    .filter(Boolean)
    .join(", ");
  if (compact)
    return (
      <li className="min-w-0">
        <Link
          to={{ search: to }}
          className="flex items-center gap-3 rounded-[8px] p-1.5 transition-colors hover:bg-panel2"
          data-testid="set-row"
        >
          <AssetThumb id={set.portrait_asset_id} className="size-11 shrink-0 rounded-[5px]" />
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
          id={set.portrait_asset_id}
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
