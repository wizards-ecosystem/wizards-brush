import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { Asset, Job, VariantSetDetail as SetDetail } from "../api/types";
import { AssetModal } from "../components/AssetModal";
import { Icon } from "../components/icons";
import { SpriteExportDialog } from "../components/SpriteExportDialog";
import { Button, ConfirmDialog, EmptyState, PageHeader, SegmentedControl, Spinner } from "../components/ui";
import { jsonDataUrl } from "../lib/jsonDownload";
import { ITEM_STATE_LABEL, liveState, settledFraction, stateTone } from "../lib/variantSets";
import { useJobsById } from "../store/selectors";
import { useStore } from "../store/useStore";
import { paths } from "../routes/paths";

type Filter = "all" | "succeeded" | "problems" | "active" | "blocked" | "canceled";

/** Rows rendered at once; a 1000-variant set pages instead of mounting 1000 rows. */
const PAGE = 100;

const FILTERS: { value: Filter; label: string; match: (state: string) => boolean }[] = [
  { value: "all", label: "All", match: () => true },
  { value: "succeeded", label: "Done", match: (s) => s === "succeeded" },
  { value: "problems", label: "Failed · invalid", match: (s) => s === "failed" || s === "invalid" },
  {
    value: "active",
    label: "In progress",
    match: (s) => s === "queued" || s === "running" || s === "pending",
  },
  { value: "blocked", label: "Blocked", match: (s) => s === "blocked" },
  { value: "canceled", label: "Canceled", match: (s) => s === "canceled" },
];

const VALIDATION_TONE: Record<string, string> = {
  passed: "text-ok",
  warned: "text-warn",
  failed: "text-danger",
  pending: "text-muted",
  skipped: "text-muted",
};

function Stat({ label, value, tone = "text-ink" }: { label: string; value: number; tone?: string }) {
  return (
    <div className="min-w-20">
      <div className={`text-xl font-semibold ${tone}`}>{value}</div>
      <div className="technical text-[10px] uppercase tracking-wide text-muted">{label}</div>
    </div>
  );
}

/** One Variant Set: every combination, its live state, its validation, and the
 *  actions that respect it — retry what failed, rerun one on purpose, stop the
 *  rest, export what succeeded. */
export function VariantSetDetail() {
  const { id } = useParams();
  const setId = Number(id);
  const revision = useStore((s) => s.variantRevision);
  const toast = useStore((s) => s.toast);
  const [detail, setDetail] = useState<SetDetail | null>(null);
  const [error, setError] = useState("");
  const [stage, setStage] = useState(-1);
  const [filter, setFilter] = useState<Filter>("all");
  const [open, setOpen] = useState<Asset | null>(null);
  const [busy, setBusy] = useState("");
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [spriteOpen, setSpriteOpen] = useState(false);
  const [expanded, setExpanded] = useState<number | null>(null);
  // How many rows of the current stage+filter are shown; a new view starts at one page.
  const [paging, setPaging] = useState({ view: "", count: PAGE });

  const load = useCallback(() => {
    if (!Number.isFinite(setId)) return;
    api
      .variantSet(setId)
      .then((next) => {
        setDetail(next);
        setError("");
      })
      .catch((e) => setError(String(e).replace(/^Error: /, "")));
  }, [setId]);

  // This set's jobs only: a progress event elsewhere in the queue leaves the page alone.
  const itemJobIds = useMemo(
    () => (detail?.items ?? []).flatMap((item) => (item.job_id != null ? [item.job_id] : [])),
    [detail],
  );
  const setJobs = useJobsById(itemJobIds);
  const jobs = useMemo(() => {
    const byJob: Record<number, Job> = {};
    setJobs.forEach((job) => {
      if (job) byJob[job.id] = job;
    });
    return byJob;
  }, [setJobs]);

  // Refresh when the set announces a change, or when one of its jobs does —
  // debounced, because a set finishing child by child would otherwise fetch
  // once per transition.
  const jobStatuses = (detail?.items ?? [])
    .map((item) => (item.job_id != null ? (jobs[item.job_id]?.status ?? "") : ""))
    .join(",");
  useEffect(() => {
    const timer = setTimeout(load, detail ? 400 : 0);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [load, revision, jobStatuses]);
  useEffect(() => {
    if (detail?.status !== "active") return;
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [detail?.status, load]);

  const stages = useMemo(() => detail?.stages ?? [], [detail]);
  const lastStage = Math.max(0, stages.length - 1);
  const shownStage = stage < 0 ? lastStage : Math.min(stage, lastStage);
  const axes = useMemo(
    () => stages.slice(0, shownStage + 1).flatMap((s) => s.axes.map((a) => a.name)),
    [stages, shownStage],
  );
  const rows = useMemo(() => {
    const match = FILTERS.find((f) => f.value === filter)?.match ?? (() => true);
    return (detail?.items ?? [])
      .filter((item) => item.stage === shownStage)
      .filter((item) => match(liveState(item.state, jobs[item.job_id ?? -1]?.status ?? item.job_status)));
  }, [detail, shownStage, filter, jobs]);
  const outputs = rows.map((item) => item.asset).filter(Boolean) as Asset[];
  const byId = useMemo(() => new Map((detail?.items ?? []).map((item) => [item.id, item])), [detail]);
  const view = `${shownStage}:${filter}`;
  const shownCount = paging.view === view ? paging.count : PAGE;
  const visible = rows.slice(0, shownCount);
  const derived = shownStage > 0;

  if (error && !detail) {
    return (
      <div className="page-pad">
        <EmptyState
          icon="alert"
          title="Variant set not found"
          description={error}
          action={
            <Link to={paths.collections} className="btn">
              All variant sets
            </Link>
          }
        />
      </div>
    );
  }
  if (!detail) {
    return (
      <div className="page-pad flex items-center gap-3 text-sm text-muted">
        <Spinner /> Loading variant set…
      </div>
    );
  }

  const c = detail.counts;
  const act = async (label: string, fn: () => Promise<unknown>, done: string) => {
    setBusy(label);
    try {
      await fn();
      toast(done, "success");
      load();
    } catch (e) {
      toast(`${label} failed: ${String(e).replace(/^Error: /, "")}`, "error");
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="page-pad h-full overflow-y-auto">
      <PageHeader
        kicker="Variant set"
        title={detail.name}
        meta={detail.status}
        description={
          <span className="technical text-xs">
            {detail.operation} · {stages.length} stage{stages.length === 1 ? "" : "s"} ·{" "}
            {new Date(detail.created_at).toLocaleString()}
          </span>
        }
        actions={
          <>
            {detail.status === "active" && (
              <Button variant="danger" icon="close" onClick={() => setConfirmCancel(true)}>
                Cancel remaining
              </Button>
            )}
            {(c.succeeded || 0) > 0 && (
              <Button
                variant="primary"
                icon="download"
                loading={busy === "Export"}
                onClick={() => act("Export", () => api.exportVariantSet(setId), "Export ready")}
              >
                Export ZIP
              </Button>
            )}
            {(c.succeeded || 0) > 0 && (
              <Button icon="layers" onClick={() => setSpriteOpen(true)}>
                Sheet / atlas
              </Button>
            )}
          </>
        }
      />

      {spriteOpen && <SpriteExportDialog setId={setId} onClose={() => setSpriteOpen(false)} />}

      <section className="mt-6 border-y border-edge py-4" aria-label="Set progress">
        <div className="flex flex-wrap gap-x-6 gap-y-3">
          <Stat label="Expected" value={detail.expected} />
          <Stat label="Done" value={c.succeeded || 0} tone="text-ok" />
          <Stat label="Running" value={c.running || 0} tone="text-accent2" />
          <Stat label="Queued" value={c.queued || 0} />
          <Stat label="Waiting" value={c.pending || 0} />
          <Stat label="Failed" value={c.failed || 0} tone={c.failed ? "text-danger" : "text-ink"} />
          <Stat label="Invalid" value={c.invalid || 0} tone={c.invalid ? "text-danger" : "text-ink"} />
          <Stat label="Blocked" value={c.blocked || 0} tone={c.blocked ? "text-warn" : "text-ink"} />
          <Stat label="Canceled" value={c.canceled || 0} />
        </div>
        <div
          className="mt-4 h-[3px] overflow-hidden bg-edge"
          role="progressbar"
          aria-label="Settled variants"
          aria-valuenow={Math.round(settledFraction(c) * 100)}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            className="h-full bg-ok transition-[width]"
            style={{ width: `${settledFraction(c) * 100}%` }}
          />
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          {detail.collection_id != null ? (
            <Link
              to={paths.libraryCollection(detail.collection_id)}
              className="inline-flex items-center gap-1 text-xs text-accent"
            >
              <Icon name="gallery" size={13} /> Open the results collection
            </Link>
          ) : (
            <span />
          )}
          <div className="flex flex-wrap gap-1" role="group" aria-label="Set actions">
            {detail.recipe && (
              <a href={jsonDataUrl(detail.recipe)} download="brush-variant-recipe.json" className="btn">
                Download recipe
              </a>
            )}
          </div>
        </div>
      </section>

      <div className="mt-5 flex flex-wrap items-center gap-3">
        {stages.length > 1 && (
          <SegmentedControl
            label="Stage"
            className="max-w-full overflow-x-auto [&_.seg]:flex-none [&_.seg]:whitespace-nowrap"
            value={String(shownStage)}
            onChange={(next) => setStage(Number(next))}
            options={stages.map((s) => ({
              value: String(s.index),
              label: `Stage ${s.index + 1}${s.name ? ` · ${s.name}` : ""}`,
            }))}
          />
        )}
        <div className="flex flex-wrap gap-1" role="group" aria-label="Filter variants">
          {FILTERS.map((f) => (
            <button
              key={f.value}
              className={`chip ${filter === f.value ? "chip-active" : ""}`}
              aria-pressed={filter === f.value}
              onClick={() => setFilter(f.value)}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4 overflow-x-auto border border-edge">
        <table className="w-full min-w-[720px] text-left text-xs">
          <thead className="bg-panel text-[10px] uppercase tracking-wide text-muted">
            <tr>
              <th className="px-3 py-2">Output</th>
              {derived && <th className="px-3 py-2">From</th>}
              {axes.map((axis) => (
                <th key={axis} className="technical px-3 py-2">
                  {axis}
                </th>
              ))}
              <th className="px-3 py-2">State</th>
              <th className="px-3 py-2">Validation</th>
              <th className="px-3 py-2">Name</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-edge/70">
            {visible.map((item) => {
              const parent = item.parent_item_id != null ? byId.get(item.parent_item_id) : undefined;
              const job = item.job_id != null ? jobs[item.job_id] : undefined;
              const state = liveState(item.state, job?.status ?? item.job_status);
              const progress = job?.progress ?? item.progress ?? 0;
              return (
                <tr key={item.id} className="align-top" data-testid="variant-row">
                  <td className="px-3 py-2">
                    {item.asset ? (
                      <button
                        className="media-tile block size-14"
                        onClick={() => setOpen(item.asset)}
                        aria-label={`Open output for ${item.key || "variant"}`}
                      >
                        <img
                          src={item.asset.thumb_url || item.asset.url}
                          alt=""
                          className="h-full w-full object-cover"
                        />
                      </button>
                    ) : (
                      <div className="flex size-14 items-center justify-center border border-edge bg-bg text-[10px] text-muted">
                        {state === "running" ? (
                          `${Math.round(progress * 100)}%`
                        ) : (
                          <Icon name="image" size={16} />
                        )}
                      </div>
                    )}
                  </td>
                  {derived && (
                    <td className="px-3 py-2">
                      {parent?.asset ? (
                        <button
                          className="media-tile block size-10 opacity-80 hover:opacity-100"
                          onClick={() => setOpen(parent.asset)}
                          aria-label={`Open the input it was made from: ${parent.key || "source"}`}
                          title={parent.key}
                        >
                          <img
                            src={parent.asset.thumb_url || parent.asset.url}
                            alt=""
                            className="h-full w-full object-cover"
                          />
                        </button>
                      ) : (
                        <span className="technical text-[10px] text-muted">{parent?.key ?? "—"}</span>
                      )}
                    </td>
                  )}
                  {axes.map((axis) => (
                    <td key={axis} className="px-3 py-2 text-ink/85">
                      {item.values[axis]}
                    </td>
                  ))}
                  <td className="px-3 py-2">
                    <div className={`font-medium ${stateTone(state)}`}>{ITEM_STATE_LABEL[state]}</div>
                    {item.state_reason && (
                      <div
                        className="mt-0.5 max-w-56 truncate text-[10px] text-muted"
                        title={item.state_reason}
                      >
                        {item.state_reason}
                      </div>
                    )}
                    {item.attempts > 1 && (
                      <div className="technical text-[10px] text-muted">attempt {item.attempts}</div>
                    )}
                  </td>
                  <td className="px-3 py-2">
                    <button
                      className={`technical text-[11px] ${VALIDATION_TONE[item.validation_state] || "text-muted"}`}
                      onClick={() => setExpanded(expanded === item.id ? null : item.id)}
                      aria-expanded={expanded === item.id}
                      disabled={!item.validation.length}
                    >
                      {item.validation_state}
                    </button>
                    {expanded === item.id && (
                      <ul className="mt-1 space-y-0.5 text-[10px]">
                        {item.validation.map((r) => (
                          <li
                            key={r.validator}
                            className={
                              VALIDATION_TONE[
                                r.status === "pass" ? "passed" : r.status === "warn" ? "warned" : "failed"
                              ]
                            }
                          >
                            {r.validator}: {r.message}
                          </li>
                        ))}
                      </ul>
                    )}
                  </td>
                  <td
                    className="technical max-w-48 truncate px-3 py-2 text-[10px] text-muted"
                    title={item.output_name}
                  >
                    {item.output_name}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {!rows.length && <div className="p-6 text-sm text-muted">No variants match this view.</div>}
      </div>
      {rows.length > visible.length && (
        <div className="mt-3 flex items-center gap-3 text-xs text-muted">
          <Button size="sm" onClick={() => setPaging({ view, count: shownCount + PAGE })}>
            Show {Math.min(PAGE, rows.length - visible.length)} more
          </Button>
          Showing {visible.length} of {rows.length}
        </div>
      )}

      {open && <AssetModal asset={open} onClose={() => setOpen(null)} list={outputs} onNavigate={setOpen} />}
      {confirmCancel && (
        <ConfirmDialog
          title="Cancel the remaining variants?"
          message="Queued and waiting variants stop now; one that is running stops at its next step. Finished variants keep their results. Canceling cannot be undone in this version."
          confirmLabel="Cancel remaining"
          onConfirm={() => act("Cancel", () => api.cancelVariantSet(setId), "Remaining variants canceled")}
          onClose={() => setConfirmCancel(false)}
        />
      )}
    </div>
  );
}
