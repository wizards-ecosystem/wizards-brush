/** Pure helpers for the conversation workspace: the tree of turns, and the words it shows. */
import type {
  CompiledTurn,
  Job,
  ProfileRole,
  ReferencePlanEntry,
  SessionRole,
  TurnSummary,
} from "../api/types";

export const ROLE_LABEL: Record<SessionRole, string> = {
  identity: "Character",
  outfit: "Outfit",
  pose: "Pose",
  scene: "Scene",
  style: "Style",
  lighting: "Lighting",
  composition: "Composition",
  base: "Image to edit",
};

/** Lower-case role words for running text ("keeps the character and outfit"). */
export const ROLE_WORD: Record<ProfileRole, string> = {
  identity: "character",
  outfit: "outfit",
  pose: "pose",
  scene: "scene",
  style: "style",
};

/** The turns from the root to `headId`, oldest first. Empty when the head is unknown. */
export function pathTo(turns: readonly TurnSummary[], headId: number | null | undefined): TurnSummary[] {
  if (headId == null) return [];
  const byId = new Map(turns.map((t) => [t.id, t]));
  const path: TurnSummary[] = [];
  const seen = new Set<number>();
  for (
    let at = byId.get(headId);
    at && !seen.has(at.id);
    at = at.parent_id == null ? undefined : byId.get(at.parent_id)
  ) {
    seen.add(at.id);
    path.push(at);
  }
  return path.reverse();
}

/** The turns sharing `turn`'s parent, itself included, oldest first. */
export function siblingsOf(turns: readonly TurnSummary[], turn: TurnSummary): TurnSummary[] {
  return turns.filter((t) => t.parent_id === turn.parent_id).sort((a, b) => a.id - b.id);
}

/** Where a branch leads: from `startId`, follow the newest child until there is none. */
export function branchLeaf(turns: readonly TurnSummary[], startId: number): number {
  const byId = new Map(turns.map((t) => [t.id, t]));
  let at = startId;
  const seen = new Set<number>();
  for (;;) {
    seen.add(at);
    const children = byId.get(at)?.children ?? [];
    const next = children.length ? Math.max(...children) : undefined;
    if (next === undefined || seen.has(next) || !byId.has(next)) return at;
    at = next;
  }
}

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

function joinWords(parts: string[]): string {
  if (parts.length <= 1) return parts.join("");
  return `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

export function roleList(roles: readonly ProfileRole[]): string {
  return joinWords(roles.map((r) => ROLE_WORD[r]));
}

/** How many images the compiled jobs make: the server's count, else each job's batch, or one. */
export function imageCount(compiled: CompiledTurn): number {
  if (compiled.images != null) return compiled.images;
  return compiled.jobs.reduce((sum, job) => {
    const batch = Number(job.params.batch ?? job.params.count ?? 1);
    return sum + (Number.isFinite(batch) && batch > 0 ? batch : 1);
  }, 0);
}

export function backendWords(backend: string): string {
  if (backend === "local") return "on this computer";
  if (backend === "remote") return "on the Remote GPU";
  return backend ? `on ${backend}` : "";
}

export interface PlanNames {
  /** A reference set's name by id. */
  set: (id: number) => string | undefined;
  /** A job kind's display name. */
  kind: (kind: string) => string | undefined;
}

/** The references a plan used, grouped by the set or role they came from, in plan order. */
export function referenceGroups(
  plan: readonly ReferencePlanEntry[],
): Array<{ role: SessionRole; reference_set?: number; entries: ReferencePlanEntry[] }> {
  const groups: Array<{ role: SessionRole; reference_set?: number; entries: ReferencePlanEntry[] }> = [];
  for (const entry of [...plan].sort((a, b) => a.index - b.index)) {
    if (entry.role === "base") continue;
    const found = groups.find((g) =>
      entry.reference_set != null
        ? g.reference_set === entry.reference_set
        : g.reference_set == null && g.role === entry.role,
    );
    if (found) found.entries.push(entry);
    else groups.push({ role: entry.role, reference_set: entry.reference_set, entries: [entry] });
  }
  return groups;
}

/**
 * One quiet sentence of what a compiled turn will do, for example
 * "6 images on this computer with FLUX.2 klein, using 3 pictures of Wren and 1 of Rain cape".
 */
export function describePlan(compiled: CompiledTurn, names: PlanNames): string {
  const count = imageCount(compiled);
  if (!compiled.jobs.length) return "Nothing will run for this turn.";
  const model = names.kind(compiled.jobs[0].kind) || compiled.jobs[0].kind;
  let line = `${plural(count, "image")} ${backendWords(compiled.backend)}`.trim();
  if (model) line += ` with ${model}`;
  const plan = compiled.reference_plan ?? [];
  const parts: string[] = [];
  if (plan.some((e) => e.role === "base")) parts.push("editing the chosen image");
  const used = referenceGroups(plan).map((group, i) => {
    const n = group.entries.length;
    const name = group.reference_set != null ? names.set(group.reference_set) : undefined;
    const what = name ?? `the ${ROLE_LABEL[group.role].toLowerCase()} references`;
    return `${i === 0 ? plural(n, "picture") : n} of ${what}`;
  });
  if (used.length) parts.push(`using ${joinWords(used)}`);
  const reused = PROMPT_REUSE[compiled.prompt?.source ?? ""];
  if (reused) parts.push(reused);
  return parts.length ? `${line}, ${parts.join(", ")}` : line;
}

const PROMPT_REUSE: Record<string, string> = {
  target: "reusing the prompt that made the chosen image",
  ancestor: "reusing the prompt of an earlier turn",
};

/** Where a compiled turn's prompt came from, as a sentence. */
export function promptSourceWords(source: string | undefined): string {
  switch (source) {
    case "intent.prompt":
    case "intent":
      return "The new description written for the model.";
    case "text":
      return "Your words, as written.";
    case "target":
      return "The prompt that made the chosen image; your words asked for the variations and were not sent.";
    case "ancestor":
      return "The prompt of the nearest earlier turn.";
    case "none":
      return "This operation takes no prompt.";
    default:
      return "";
  }
}

/** A job's outcome in words, for a turn that did not finish cleanly. */
export function jobProblem(job: Pick<Job, "status" | "error" | "tip" | "message">): string | null {
  if (job.status === "canceled") {
    return /restart/i.test(job.message ?? "") ? "Interrupted when the app restarted." : "Canceled.";
  }
  if (job.status !== "error") return null;
  const first = (job.error || "").split("\n").find((line) => line.trim()) ?? "";
  return job.tip || first || "It failed without a recorded reason.";
}

/** Server times may arrive without a zone; they are UTC. */
export function parseServerTime(iso: string): number {
  const zoned = /(?:Z|[+-]\d\d:?\d\d)$/.test(iso) ? iso : `${iso}Z`;
  return new Date(zoned).getTime();
}

export function relativeTime(iso: string, now = Date.now()): string {
  const at = parseServerTime(iso);
  if (!Number.isFinite(at)) return "";
  const seconds = Math.max(0, Math.round((now - at) / 1000));
  if (seconds < 60) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${plural(minutes, "minute")} ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${plural(hours, "hour")} ago`;
  const days = Math.round(hours / 24);
  if (days === 1) return "yesterday";
  if (days < 7) return `${days} days ago`;
  return new Date(at).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

/** A width/height ratio from an aspect setting such as "3:4", or null. */
export function aspectRatio(value: unknown): number | null {
  const match = typeof value === "string" ? /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(value.trim()) : null;
  if (!match) return null;
  const ratio = Number(match[1]) / Number(match[2]);
  return Number.isFinite(ratio) && ratio > 0 ? ratio : null;
}
