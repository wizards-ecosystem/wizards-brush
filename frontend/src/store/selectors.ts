import { useShallow } from "zustand/react/shallow";
import type { Asset, Job } from "../api/types";
import { laneOf } from "../lib/generators";
import { useStore } from "./useStore";

/**
 * Narrow subscriptions to the live job state.
 *
 * Every job event replaces the `jobs` map and every preview frame replaces the
 * `previews` map, several times a second while anything runs. A component that
 * subscribes to a whole map re-renders on all of them. These hooks return only
 * what one caller draws: a job row (whose object identity survives events for
 * other jobs, see `applyJobEvent`), a preview URL, or a list of ids compared
 * shallowly, so a progress event re-renders the one row it moved.
 */

const ACTIVE = new Set<Job["status"]>(["running", "queued"]);

export const isActive = (job: Job | undefined) => !!job && ACTIVE.has(job.status);

export function useJob(id: number | null | undefined): Job | undefined {
  return useStore((s) => (id == null ? undefined : s.jobs[id]));
}

export function usePreview(id: number | null | undefined): string | undefined {
  return useStore((s) => (id == null ? undefined : s.previews[id]));
}

export function useLoad(id: number | null | undefined) {
  return useStore((s) => (id == null ? undefined : s.loads[id]));
}

/** Queued and running counts as primitives: a progress event changes neither. */
export function useActivityCounts(): { running: number; queued: number } {
  return useStore(
    useShallow((s) => {
      let running = 0;
      let queued = 0;
      for (const job of Object.values(s.jobs)) {
        if (job.status === "running") running += 1;
        else if (job.status === "queued") queued += 1;
      }
      return { running, queued };
    }),
  );
}

/** Running jobs first (newest first), then queued jobs in run order. */
export function activeJobIds(jobs: Record<number, Job>): number[] {
  const values = Object.values(jobs);
  const running = values.filter((j) => j.status === "running").sort((a, b) => b.id - a.id);
  const queued = values.filter((j) => j.status === "queued").sort(byRunOrder);
  return [...running, ...queued].map((j) => j.id);
}

export function useActiveJobIds(): number[] {
  return useStore(useShallow((s) => activeJobIds(s.jobs)));
}

/** Queued jobs in the order their lane will take them: priority, then age. */
export function byRunOrder(a: Job, b: Job): number {
  const pa = a.priority ?? 0;
  const pb = b.priority ?? 0;
  if (pa !== pb) return pb - pa;
  return a.id - b.id;
}

/** The given ids' jobs, in the given order; the array changes only when one of them does. */
export function useJobsById(ids: readonly number[]): Array<Job | undefined> {
  return useStore(useShallow((s) => ids.map((id) => s.jobs[id])));
}

/** The first running job on a lane, by id; changes only when that answer does. */
export function useRunningJobId(lane: "local GPU" | "Remote GPU"): number | undefined {
  return useStore((s) => {
    for (const job of Object.values(s.jobs)) {
      if (job.status === "running" && laneOf(job.kind, s.specs) === lane) return job.id;
    }
    return undefined;
  });
}

/** Recent assets a caller filters to; the array changes only when a matching asset does. */
export function useRecentAssets(match: (asset: Asset) => boolean): Asset[] {
  return useStore(useShallow((s) => s.assets.filter(match)));
}
