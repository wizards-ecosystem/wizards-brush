import { useEffect, useState } from "react";
import { ApiError, api, isAbort } from "../../api/client";
import type { IdentityReport } from "../../api/types";
import {
  formatSimilarity,
  referenceList,
  summarizeIdentity,
  type HealthSummary,
  type HealthTone,
} from "../../lib/characters";
import { Button, Spinner } from "../ui";
import { AssetThumb } from "./AssetThumb";

export type IdentityState =
  | { state: "loading" }
  | { state: "ready"; report: IdentityReport; summary: HealthSummary }
  | { state: "unavailable"; message: string }
  | { state: "error"; message: string };

/** The identity report for one saved revision. Never blocks the caller. */
export function useIdentityReport(setId: number | null, revision: number, attempt = 0): IdentityState | null {
  const [result, setResult] = useState<{ key: string; value: IdentityState } | null>(null);
  const key = `${setId}:${revision}:${attempt}`;
  useEffect(() => {
    if (setId === null) return;
    const controller = new AbortController();
    api
      .referenceSetIdentity(setId, revision, controller.signal)
      .then((report) =>
        setResult({ key, value: { state: "ready", report, summary: summarizeIdentity(report) } }),
      )
      .catch((error) => {
        if (isAbort(error)) return;
        const value: IdentityState =
          error instanceof ApiError && error.status === 503
            ? { state: "unavailable", message: error.message }
            : { state: "error", message: `${error instanceof Error ? error.message : error}` };
        setResult({ key, value });
      });
    return () => controller.abort();
  }, [setId, revision, key]);
  if (setId === null) return null;
  return result?.key === key ? result.value : { state: "loading" };
}

export function ToneDot({ tone }: { tone: HealthTone }) {
  const color = tone === "good" ? "bg-ok" : tone === "attention" ? "bg-warn" : "bg-muted/50";
  return <span className={`status-dot ${color}`} aria-hidden="true" />;
}

const ISSUE_TITLE = {
  no_face: "No face found",
  multiple_faces: "Several faces",
  too_small: "Face too small",
  unreadable: "Could not be read",
  outlier: "Differs from the others",
} as const;

export function issueTitle(kind: keyof typeof ISSUE_TITLE) {
  return ISSUE_TITLE[kind];
}

function Elapsed() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return seconds >= 3 ? <span className="text-muted"> ({seconds} s)</span> : null;
}

/**
 * Reference health in words first: what each problem reference needs, one
 * overall line, then the numbers behind a disclosure and what they cannot see.
 */
export function ReferenceHealth({
  state,
  count,
  stale,
  onRetry,
  onRemove,
}: {
  state: IdentityState | null;
  count: number;
  /** The editor holds changes that are not saved yet. */
  stale: boolean;
  onRetry: () => void;
  onRemove?: (assetId: number) => void;
}) {
  return (
    <section aria-labelledby="health-title" className="space-y-3" data-testid="reference-health">
      <h2 id="health-title" className="text-base font-semibold">
        Reference health
      </h2>
      {state === null || state.state === "loading" ? (
        <div role="status" className="flex items-start gap-2 text-sm text-muted" data-testid="health-loading">
          <Spinner className="mt-0.5 shrink-0" />
          <span>
            Checking the faces in {count} reference{count === 1 ? "" : "s"}.
            <Elapsed />
            <span className="mt-1 block text-xs">
              The first check of an image can take a few seconds. You can keep editing meanwhile.
            </span>
          </span>
        </div>
      ) : state.state === "unavailable" ? (
        <p className="text-sm text-muted">The face check is not available on this install. {state.message}</p>
      ) : state.state === "error" ? (
        <div className="space-y-2 text-sm">
          <p className="text-danger">The references could not be checked: {state.message}</p>
          <Button size="sm" icon="refresh" onClick={onRetry}>
            Try again
          </Button>
        </div>
      ) : (
        <HealthBody report={state.report} summary={state.summary} onRemove={onRemove} />
      )}
      {stale && state?.state === "ready" && (
        <p className="text-xs text-muted">This describes the saved revision. Save to check your changes.</p>
      )}
    </section>
  );
}

function HealthBody({
  report,
  summary,
  onRemove,
}: {
  report: IdentityReport;
  summary: HealthSummary;
  onRemove?: (assetId: number) => void;
}) {
  const similarity = new Map(report.agreement?.leave_one_out.map((row) => [row.asset_id, row.similarity]));
  const outliers = new Set(report.outliers);
  return (
    <div className="space-y-3">
      <p className="flex items-start gap-2 text-sm" data-testid="health-headline">
        <span className="pt-1.5">
          <ToneDot tone={summary.tone} />
        </span>
        <span>{summary.headline}</span>
      </p>
      {summary.groups.length > 0 && (
        <ul className="space-y-2" data-testid="health-issues">
          {summary.groups.map((group) => (
            <li
              key={`${group.kind}:${group.positions.join(",")}`}
              className="flex gap-3 rounded-[8px] bg-panel2 p-2"
              data-testid="health-issue"
              data-kind={group.kind}
            >
              <span className="relative shrink-0">
                <AssetThumb id={group.asset_ids[0]} className="size-14 rounded-[5px]" />
                {group.asset_ids.length > 1 && (
                  <span className="absolute -bottom-1 -right-1 rounded-[4px] bg-panel3 px-1 text-[11px] text-ink">
                    {group.asset_ids.length}
                  </span>
                )}
              </span>
              <div className="min-w-0 flex-1 text-sm">
                <div className="font-medium">
                  {referenceList(group.positions)}: {issueTitle(group.kind)}
                </div>
                <p className="mt-0.5 text-xs leading-relaxed text-muted">{group.message}</p>
                {group.kind === "outlier" && onRemove && (
                  <Button
                    size="sm"
                    variant="quiet"
                    className="mt-1 -ml-2"
                    onClick={() => onRemove(group.asset_ids[0])}
                  >
                    Remove reference {group.positions[0]}
                  </Button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
      <details className="group text-sm">
        <summary className="cursor-pointer text-muted hover:text-ink">Show the numbers</summary>
        <div className="mt-2 space-y-2 text-xs text-muted">
          <table className="w-full text-left" data-testid="health-numbers">
            <thead>
              <tr className="text-ink/80">
                <th className="py-1 font-medium">Ref.</th>
                <th className="py-1 font-medium">Face</th>
                <th className="py-1 text-right font-medium">Agreement</th>
              </tr>
            </thead>
            <tbody className="technical">
              {report.entries.map((entry, index) => (
                <tr key={`${entry.asset_id}:${index}`} className="border-t border-edge/50">
                  <td className="py-1">{index + 1}</td>
                  <td className="py-1">
                    {entry.status === "ok"
                      ? `${Math.round(entry.face_px ?? 0)} px`
                      : entry.status.replace("_", " ")}
                  </td>
                  <td className="py-1 text-right">
                    {formatSimilarity(similarity.get(entry.asset_id))}
                    {outliers.has(entry.asset_id) ? " (outlier)" : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            Agreement is each face's similarity to the average of the other usable faces, from -1 to 1.
            {report.agreement?.pairwise_distribution.median !== undefined &&
              ` The median between any two references is ${formatSimilarity(report.agreement.pairwise_distribution.median)}.`}{" "}
            A face counts as this character at {formatSimilarity(report.threshold.value)} or above (
            {report.threshold.source === "profile" ? "set for this character" : "the general bound"}).
          </p>
          {report.agreement && <p>Outlier rule: {report.agreement.outlier_rule}.</p>}
          <p>Revision {report.revision}.</p>
        </div>
      </details>
      <p className="text-xs leading-relaxed text-muted">
        This compares faces only. It cannot see hair, build or clothes, and a similar-looking stranger can
        pass.{" "}
        {report.threshold.source === "profile"
          ? "The bound was set for this character."
          : "The bound is a general one for the face model, not one measured for this character."}
      </p>
    </div>
  );
}
