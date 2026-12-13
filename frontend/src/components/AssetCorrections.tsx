import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api/client";
import type {
  Asset,
  AssetCorrections as Corrections,
  CorrectionAttempt,
  CorrectionProposal,
} from "../api/types";
import { attemptsLeftText, findingLabel, outcomeSentence, sameFinding, TOOL_NAMES } from "../lib/evaluations";
import { useJob } from "../store/selectors";
import { Button } from "./ui";

const TERMINAL = new Set(["done", "error", "canceled"]);
const RECHECK_MS = 5000;

/** One running fix. Subscribes to its own job only, so progress elsewhere
 *  never re-renders the viewer. */
function RunningFix({ jobId, onSettled }: { jobId: number; onSettled: () => void }) {
  const job = useJob(jobId);
  const settled = !!job && TERMINAL.has(job.status);
  useEffect(() => {
    if (!settled) return;
    onSettled();
    const timer = setInterval(onSettled, RECHECK_MS);
    return () => clearInterval(timer);
  }, [settled, onSettled]);
  const percent = job?.status === "running" ? Math.round((job.progress || 0) * 100) : 0;
  const label =
    !job || job.status === "queued" ? "Queued" : settled ? "Measuring the output" : `Running, ${percent}%`;
  return (
    <div className="mt-2" role="status">
      <div className="flex items-center justify-between text-2xs text-fg-muted">
        <span>{label}</span>
        <span className="technical">Job #{jobId}</span>
      </div>
      <div className="mt-1 h-1 overflow-hidden rounded-full bg-edge">
        <div
          className="h-full bg-accent transition-[width]"
          style={{ width: `${settled ? 100 : percent}%` }}
        />
      </div>
    </div>
  );
}

function OutputBeside({
  original,
  outputId,
  onCompare,
}: {
  original: Asset;
  outputId: number;
  onCompare: (assetId: number) => void;
}) {
  const [output, setOutput] = useState<Asset | null | "gone">(null);
  useEffect(() => {
    let live = true;
    api.asset(outputId).then(
      (found) => live && setOutput(found),
      () => live && setOutput("gone"),
    );
    return () => {
      live = false;
    };
  }, [outputId]);
  if (output === "gone") {
    return (
      <p className="mt-1 text-2xs text-fg-subtle">
        The output, image #{outputId}, is no longer in the Library.
      </p>
    );
  }
  return (
    <div className="mt-2">
      <div className="grid grid-cols-2 gap-2">
        <figure>
          <img
            src={original.thumb_url || original.url}
            alt={`Original, image #${original.id}`}
            className="aspect-square w-full rounded-control object-cover"
          />
          <figcaption className="mt-0.5 text-2xs text-fg-subtle">Original</figcaption>
        </figure>
        <figure>
          {output ? (
            <img
              src={output.thumb_url || output.url}
              alt={`Output of the fix, image #${output.id}`}
              className="aspect-square w-full rounded-control object-cover"
            />
          ) : (
            <div className="aspect-square w-full rounded-control bg-panel2" />
          )}
          <figcaption className="mt-0.5 text-2xs text-fg-subtle">Output, image #{outputId}</figcaption>
        </figure>
      </div>
      <button
        type="button"
        className="mt-1 text-xs text-accent underline underline-offset-2"
        onClick={() => onCompare(outputId)}
      >
        Compare the output with the original
      </button>
    </div>
  );
}

function Attempt({
  attempt,
  original,
  onCompare,
  onSettled,
}: {
  attempt: CorrectionAttempt;
  original: Asset;
  onCompare: (assetId: number) => void;
  onSettled: () => void;
}) {
  return (
    <li className="mt-2 border-l border-edge pl-2">
      <div className="text-2xs text-fg-subtle">Attempt {attempt.attempt ?? ""}</div>
      <p className="text-xs text-fg-muted">{outcomeSentence(attempt)}</p>
      {attempt.outcome === "pending" && attempt.job_id != null && (
        <RunningFix jobId={attempt.job_id} onSettled={onSettled} />
      )}
      {attempt.output_asset_id != null && attempt.outcome !== "pending" && (
        <OutputBeside original={original} outputId={attempt.output_asset_id} onCompare={onCompare} />
      )}
    </li>
  );
}

function Proposal({
  proposal,
  attempts,
  original,
  refusal,
  starting,
  onStart,
  onCompare,
  onSettled,
}: {
  proposal: CorrectionProposal;
  attempts: CorrectionAttempt[];
  original: Asset;
  refusal: string | null;
  starting: boolean;
  onStart: () => void;
  onCompare: (assetId: number) => void;
  onSettled: () => void;
}) {
  const pending = attempts.some((attempt) => attempt.outcome === "pending");
  const tool = TOOL_NAMES[proposal.tool] ?? proposal.tool;
  return (
    <li className="py-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-fg">{findingLabel(proposal.check, proposal.issue)}</span>
        <span className="text-2xs text-fg-muted">{attemptsLeftText(proposal.attempts_left)}</span>
      </div>
      <p className="mt-0.5 text-xs leading-relaxed text-fg-muted">
        {tool} tool. {proposal.why}
      </p>
      <p className="mt-1 text-2xs leading-relaxed text-fg-subtle">{proposal.scope}</p>
      {refusal && (
        <p className="mt-1 text-xs text-warn" role="alert">
          {refusal}
        </p>
      )}
      {!pending && proposal.attempts_left > 0 && (
        <Button size="sm" className="mt-2" loading={starting} onClick={onStart}>
          Try this fix
        </Button>
      )}
      {attempts.length > 0 && (
        <ul>
          {attempts.map((attempt) => (
            <Attempt
              key={attempt.id}
              attempt={attempt}
              original={original}
              onCompare={onCompare}
              onSettled={onSettled}
            />
          ))}
        </ul>
      )}
    </li>
  );
}

/**
 * Fixes for measured findings: proposals the person starts, at most the
 * server's limit per finding, each judged afterwards by the same check. The
 * original is never replaced, and estimates are never offered a fix.
 */
export function AssetCorrections({
  asset,
  evaluations,
  onCompare,
}: {
  asset: Asset;
  /** The evaluations these corrections follow; a new pass rereads them. */
  evaluations: unknown;
  onCompare: (assetId: number) => void;
}) {
  const [data, setData] = useState<Corrections | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState<string | null>(null);
  const [refusals, setRefusals] = useState<Record<string, string>>({});
  const ticket = useRef(0);

  const load = useCallback(() => {
    const mine = ++ticket.current;
    api.corrections(asset.id).then(
      (found) => {
        if (mine !== ticket.current) return;
        setData(found);
        setError(null);
      },
      (caught) => mine === ticket.current && setError(String(caught)),
    );
  }, [asset.id]);

  useEffect(() => {
    load();
    const tickets = ticket;
    return () => {
      tickets.current++;
    };
  }, [load, evaluations]);

  const start = async (proposal: CorrectionProposal) => {
    setStarting(proposal.finding);
    setRefusals((current) => {
      const next = { ...current };
      delete next[proposal.finding];
      return next;
    });
    try {
      const started = await api.startCorrection(asset.id, proposal.finding);
      setData((current) =>
        current
          ? {
              ...current,
              attempts: [...current.attempts, started.correction],
              proposals: current.proposals.map((p) =>
                p.finding === proposal.finding
                  ? { ...p, attempts_left: started.attempts_left, attempts_used: p.attempts_used + 1 }
                  : p,
              ),
            }
          : current,
      );
    } catch (caught) {
      const message = caught instanceof ApiError ? caught.message : String(caught);
      setRefusals((current) => ({ ...current, [proposal.finding]: message }));
      if (caught instanceof ApiError && caught.code === "correction_limit") load();
    } finally {
      setStarting(null);
    }
  };

  if (error) {
    return <p className="mt-3 text-xs text-fg-muted">Fixes could not be loaded: {error}</p>;
  }
  if (!data) return null;
  const proposals = data.proposals.filter((proposal) => proposal.tier === "objective");
  if (!proposals.length && !data.not_proposed.length) return null;

  return (
    <section aria-label="Fixes" className="mt-3 border-t border-edge pt-2">
      <h3 className="text-2xs font-semibold uppercase tracking-wide text-fg-subtle">Fixes</h3>
      <p className="mt-1 text-2xs leading-relaxed text-fg-subtle">
        A fix makes a new image and keeps this one. The same check then measures the new image.
      </p>
      {proposals.length > 0 && (
        <ul className="divide-y divide-edge/60">
          {proposals.map((proposal) => (
            <Proposal
              key={proposal.finding}
              proposal={proposal}
              attempts={data.attempts.filter((attempt) => sameFinding(attempt, proposal))}
              original={asset}
              refusal={refusals[proposal.finding] ?? null}
              starting={starting === proposal.finding}
              onStart={() => void start(proposal)}
              onCompare={onCompare}
              onSettled={load}
            />
          ))}
        </ul>
      )}
      {data.not_proposed.length > 0 && (
        <ul className="mt-1 space-y-1.5">
          {data.not_proposed.map((finding) => (
            <li key={finding.finding} className="text-xs leading-relaxed text-fg-muted">
              <span className="text-fg">{findingLabel(finding.check, finding.issue, finding.tier)}.</span> No
              fix is offered. {finding.reason}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
