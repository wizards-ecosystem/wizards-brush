import type { VariantItemState } from "../api/types";

export interface Combinations {
  /** Combinations each stage adds per item of the stage before it. */
  perStage: number[];
  /** Items at each stage: the product of every stage so far. */
  totals: number[];
  /** Every generation the set will run. */
  total: number;
}

/** The same arithmetic the backend uses before it builds anything: a stage's
 *  count is the product of its axes' value counts (no axes = one), and every
 *  stage runs once per item of the stage before it. */
export function countCombinations(stages: { axes: { values: unknown[] }[] }[]): Combinations {
  const perStage = stages.map((stage) => stage.axes.reduce((n, axis) => n * axis.values.length, 1));
  const totals: number[] = [];
  let running = 1;
  for (const n of perStage) {
    running *= n;
    totals.push(running);
  }
  return { perStage, totals, total: totals.reduce((sum, n) => sum + n, 0) };
}

export const ITEM_STATE_LABEL: Record<VariantItemState | "running", string> = {
  pending: "Waiting",
  queued: "Queued",
  running: "Running",
  succeeded: "Done",
  invalid: "Invalid",
  failed: "Failed",
  canceled: "Canceled",
  blocked: "Blocked",
};

export function stateTone(state: string): string {
  if (state === "succeeded") return "text-ok";
  if (state === "failed" || state === "invalid") return "text-danger";
  if (state === "blocked" || state === "canceled") return "text-warn";
  if (state === "running" || state === "queued") return "text-accent2";
  return "text-muted";
}

/** An item's displayed state: `queued` splits into queued/running by its job. */
export function liveState(state: VariantItemState, jobStatus: string | null | undefined) {
  return state === "queued" && jobStatus === "running" ? "running" : state;
}

/** How much of a set is settled, for a progress bar. */
export function settledFraction(counts: {
  total?: number;
  succeeded?: number;
  failed?: number;
  invalid?: number;
  canceled?: number;
  blocked?: number;
}): number {
  const total = counts.total || 0;
  if (!total) return 0;
  const settled =
    (counts.succeeded || 0) +
    (counts.failed || 0) +
    (counts.invalid || 0) +
    (counts.canceled || 0) +
    (counts.blocked || 0);
  return Math.min(1, settled / total);
}

type NoticeCounts = Parameters<typeof settledFraction>[0];

/** The one announcement a set earns when it settles, instead of one toast per
 *  failed child. Only a transition seen live counts: a set that was already
 *  finished when the page loaded is not news, and a cancel was the user's own. */
export function settledNotice(
  previous: string | undefined,
  event: { name?: string; status?: string; counts?: NoticeCounts },
): { text: string; kind: "success" | "error" } | null {
  if (previous !== "active") return null;
  if (event.status !== "complete" && event.status !== "incomplete") return null;
  const c = event.counts ?? {};
  const name = event.name ? `“${event.name}”` : "Variant set";
  const done = c.succeeded || 0;
  if (event.status === "complete") {
    return { text: `${name} finished: ${done} variant${done === 1 ? "" : "s"} ready`, kind: "success" };
  }
  const parts = [`${done} done`];
  for (const key of ["failed", "invalid", "blocked", "canceled"] as const) {
    if (c[key]) parts.push(`${c[key]} ${key}`);
  }
  return { text: `${name} finished with problems: ${parts.join(", ")}`, kind: "error" };
}

/** A job that belongs to a Variant Set reports through its set, not on its own. */
export function isVariantGroup(groupId: string | null | undefined): boolean {
  return !!groupId && groupId.startsWith("vset-");
}
