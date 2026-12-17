import type { PresetSummary } from "../../api/types";

export function OriginBadge({ preset }: { preset: Pick<PresetSummary, "origin" | "client"> }) {
  if (preset.origin === "curated") {
    return (
      <span className="technical border border-accent/60 px-1.5 py-0.5 text-[9px] uppercase text-accent">
        Curated
      </span>
    );
  }
  const by = preset.client && preset.client !== "ui" ? ` · saved by ${preset.client}` : "";
  return (
    <span className="technical border border-edge px-1.5 py-0.5 text-[9px] uppercase text-muted">
      Custom{by}
    </span>
  );
}
