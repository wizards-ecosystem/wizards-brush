import { useId, useState, type ReactNode } from "react";
import type { Asset, EvaluationCheck, EvaluationResult } from "../api/types";
import {
  checkName,
  checksHeadline,
  duplicatesOf,
  isFlagged,
  resultNumbers,
  resultSentence,
  statusWord,
} from "../lib/evaluations";
import type { AssetChecks as Checks } from "../lib/useAssetChecks";
import { AssetCorrections } from "./AssetCorrections";
import { Icon } from "./icons";
import { Button } from "./ui";

const ORDER = ["faces", "sharpness", "exposure", "near_duplicate"];
const byOrder = (a: EvaluationCheck, b: EvaluationCheck) => {
  const ia = ORDER.indexOf(a.check);
  const ib = ORDER.indexOf(b.check);
  return (ia < 0 ? ORDER.length : ia) - (ib < 0 ? ORDER.length : ib);
};

function ResultRow({ check, onCompare }: { check: EvaluationCheck; onCompare: (assetId: number) => void }) {
  const result: EvaluationResult | undefined = check.results[0];
  if (!result) return null;
  const word = statusWord(result.status);
  const numbers = resultNumbers(result);
  const duplicates = isFlagged(result.status) ? duplicatesOf(result) : [];
  return (
    <li className="py-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-fg">{checkName(check.check)}</span>
        {word && (
          <span className={`text-2xs ${word === "Flagged" ? "text-warn" : "text-fg-subtle"}`}>{word}</span>
        )}
      </div>
      <p className="mt-0.5 text-xs leading-relaxed text-fg-muted">{resultSentence(result)}</p>
      {duplicates.length > 0 && (
        <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
          {duplicates.map((duplicate) => (
            <button
              key={duplicate.asset_id}
              type="button"
              className="text-xs text-accent underline underline-offset-2"
              onClick={() => onCompare(duplicate.asset_id)}
            >
              Compare with image #{duplicate.asset_id}
            </button>
          ))}
        </div>
      )}
      <details className="mt-1 text-2xs text-fg-subtle">
        <summary className="w-fit cursor-pointer select-none rounded-control">Numbers</summary>
        <div className="mt-1 space-y-0.5 border-l border-edge pl-2 leading-relaxed">
          {check.measures && <p>Measures {check.measures}.</p>}
          {numbers.map((line) => (
            <p key={line}>{line}</p>
          ))}
          <p className="technical">Method {result.measured_by}</p>
        </div>
      </details>
    </li>
  );
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  const id = useId();
  return (
    <section aria-labelledby={id} className="pt-2">
      <h3 id={id} className="text-2xs font-semibold uppercase tracking-wide text-fg-subtle">
        {title}
      </h3>
      {children}
    </section>
  );
}

/**
 * The Checks section of the asset viewer: what was measured, what was
 * estimated and what is never assessed, kept apart from the person's own
 * rating and review.
 */
export function AssetChecks({
  asset,
  checks,
  regionCount,
  regionsShown,
  onToggleRegions,
  onCompare,
}: {
  asset: Asset;
  checks: Checks;
  regionCount: number;
  regionsShown: boolean;
  onToggleRegions: () => void;
  onCompare: (assetId: number) => void;
}) {
  const [expanded, setExpanded] = useState<boolean | null>(null);
  const bodyId = useId();
  const { state, waiting, rerunning, rerunError } = checks;

  const rerunButton = (
    <Button size="sm" icon="refresh" loading={rerunning} onClick={checks.rerun}>
      Run checks again
    </Button>
  );

  if (state.status === "loading") {
    return (
      <section aria-label="Checks" className="border-y border-edge py-3">
        <div className="label mb-0">Checks</div>
        <p className="mt-1 text-xs text-fg-muted">Loading checks.</p>
      </section>
    );
  }
  if (state.status === "error") {
    return (
      <section aria-label="Checks" className="border-y border-edge py-3">
        <div className="label mb-0">Checks</div>
        <p className="mt-1 text-xs text-fg-muted">The checks could not be loaded: {state.error}</p>
        <Button size="sm" className="mt-2" onClick={checks.reload}>
          Try again
        </Button>
      </section>
    );
  }

  const data = state.data;
  const notAssessed = (
    <Group title="Not assessed">
      <ul className="mt-1 space-y-1.5">
        {data.not_assessed.map((item) => (
          <li key={item.aspect} className="text-xs leading-relaxed text-fg-muted">
            <span className="text-fg">{item.aspect.charAt(0).toUpperCase() + item.aspect.slice(1)}.</span>{" "}
            {item.reason}
          </li>
        ))}
      </ul>
    </Group>
  );

  if (!data.evaluated) {
    return (
      <section aria-label="Checks" className="border-y border-edge py-3">
        <div className="label mb-0">Checks</div>
        {waiting ? (
          <p className="mt-1 text-xs text-fg-muted" role="status">
            Checks are queued for this new image. Results appear here when they finish.
          </p>
        ) : (
          <>
            <p className="mt-1 text-xs text-fg-muted">No checks have run on this image.</p>
            <Button size="sm" icon="refresh" className="mt-2" loading={rerunning} onClick={checks.rerun}>
              Run checks
            </Button>
          </>
        )}
        {rerunError && <p className="mt-1 text-xs text-danger">{rerunError}</p>}
        {notAssessed}
      </section>
    );
  }

  const sorted = [...data.checks].sort(byOrder);
  const measured = sorted.filter((check) => check.tier !== "estimate");
  const estimated = sorted.filter((check) => check.tier === "estimate");
  const flagged = sorted.some((check) => isFlagged(check.status));
  const open = expanded ?? flagged;

  return (
    <section aria-label="Checks" className="border-y border-edge py-3">
      <button
        type="button"
        className="flex w-full items-center justify-between gap-3 rounded-control text-left"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setExpanded(!open)}
      >
        <span className="label mb-0">Checks</span>
        <span className="flex min-w-0 items-center gap-1.5 text-2xs text-fg-muted">
          <span className="truncate">{checksHeadline(sorted)}</span>
          <Icon name={open ? "chevron-down" : "chevron-right"} size={13} />
        </span>
      </button>
      {open && (
        <div id={bodyId} className="mt-1">
          <p className="text-2xs leading-relaxed text-fg-subtle">
            Separate from your rating and review. A check that passed says only that its own measurement
            stayed within bound.
          </p>
          <Group title="Measured">
            {measured.length ? (
              <ul className="divide-y divide-edge/60">
                {measured.map((check) => (
                  <ResultRow key={check.check} check={check} onCompare={onCompare} />
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-xs text-fg-muted">No measurement is stored for this image.</p>
            )}
          </Group>
          <Group title="Estimated">
            {estimated.length ? (
              <ul className="divide-y divide-edge/60">
                {estimated.map((check) => (
                  <ResultRow key={check.check} check={check} onCompare={onCompare} />
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-xs text-fg-muted">
                None for this image. Face identity is estimated only when the job kept a character or
                reference face.
              </p>
            )}
          </Group>
          {notAssessed}
          <div className="mt-3 flex flex-wrap gap-2">
            {regionCount > 0 && (
              <Button size="sm" aria-pressed={regionsShown} onClick={onToggleRegions}>
                {regionsShown ? "Hide on image" : "Show on image"}
              </Button>
            )}
            {rerunButton}
          </div>
          {rerunError && <p className="mt-1 text-xs text-danger">{rerunError}</p>}
          {flagged && <AssetCorrections asset={asset} evaluations={data} onCompare={onCompare} />}
        </div>
      )}
    </section>
  );
}
