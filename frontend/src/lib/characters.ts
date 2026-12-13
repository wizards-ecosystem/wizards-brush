import type {
  IdentityReport,
  IdentityScore,
  IdentityStatus,
  ProfileRole,
  ReferenceEntry,
  ReferenceSetDefinition,
  ReferenceSetHealth,
  ReferenceSetKind,
} from "../api/types";

/** Server limits, from backend/app/references.py. */
export const PROFILE_PROMPT_MAX = 600;
export const MAX_REFERENCES = 16;
export const NOTE_MAX = 400;
/** How many leading references are marked canonical. Consumers take the first N they can use. */
export const CANONICAL_COUNT = 3;

export type ProfileKind = Exclude<ReferenceSetKind, "generic">;

export const PRIMARY_ROLE: Record<ProfileKind, ProfileRole> = {
  character: "identity",
  outfit: "outfit",
  style: "style",
  scene: "scene",
};

export function primaryRole(kind: ReferenceSetKind): string {
  return kind === "generic" ? "character" : PRIMARY_ROLE[kind];
}

export function roleEntries(definition: ReferenceSetDefinition, role: string): ReferenceEntry[] {
  return definition.roles.find((r) => r.role === role)?.entries ?? [];
}

/** The definition with one role's entries replaced; representatives stay members. */
export function withRoleEntries(
  definition: ReferenceSetDefinition,
  role: string,
  entries: ReferenceEntry[],
): ReferenceSetDefinition {
  const roles = definition.roles.some((r) => r.role === role)
    ? definition.roles.map((r) => (r.role === role ? { ...r, entries } : r))
    : [...definition.roles, { role, label: "", entries }];
  const members = new Set(roles.flatMap((r) => r.entries.map((e) => e.asset_id)));
  return {
    ...definition,
    roles,
    representatives: (definition.representatives ?? []).filter((id) => members.has(id)),
  };
}

export function withPrompt(definition: ReferenceSetDefinition, prompt: string): ReferenceSetDefinition {
  return { ...definition, profile: { ...(definition.profile ?? {}), prompt } };
}

export function moveItem<T>(list: readonly T[], from: number, to: number): T[] {
  const next = [...list];
  const target = Math.max(0, Math.min(next.length - 1, to));
  const [item] = next.splice(from, 1);
  next.splice(target, 0, item);
  return next;
}

export function newProfileDefinition(
  kind: ProfileKind,
  assetIds: number[],
  prompt: string,
  character?: number,
): ReferenceSetDefinition {
  const profile: ReferenceSetDefinition["profile"] = {};
  if (prompt.trim()) profile.prompt = prompt.trim();
  if (character) profile.character = character;
  return {
    roles: [{ role: PRIMARY_ROLE[kind], label: "", entries: assetIds.map((asset_id) => ({ asset_id })) }],
    ...(Object.keys(profile).length ? { profile } : {}),
  };
}

// ---- reference health -------------------------------------------------------------------------

export type HealthTone = "good" | "attention" | "none";

export interface ReferenceIssue {
  asset_id: number;
  /** 1-based place in the saved order. */
  position: number;
  kind: Exclude<IdentityStatus, "ok"> | "outlier";
}

export interface HealthSummary {
  tone: HealthTone;
  /** One plain line for the whole set. */
  headline: string;
  /** A few words for a card. */
  short: string;
  /** One per reference with a problem, in reference order. */
  issues: ReferenceIssue[];
  /** The same, with references that share a problem together; each outlier stands alone. */
  groups: IssueGroup[];
  total: number;
  usable: number;
  agreeing: number;
}

export interface IssueGroup {
  kind: ReferenceIssue["kind"];
  positions: number[];
  asset_ids: number[];
  message: string;
}

function issueMessage(kind: ReferenceIssue["kind"], count: number): string {
  const it = count === 1 ? "it" : "them";
  switch (kind) {
    case "no_face":
      return `No face was found, so the face check leaves ${it} out.`;
    case "multiple_faces":
      return `More than one face. The check cannot tell which one is this character, so it leaves ${it} out. A crop to one person would let ${it} count.`;
    case "too_small":
      return `The face is too small to measure. A closer crop would let ${it} count.`;
    case "unreadable":
      return count === 1 ? "This image could not be read." : "These images could not be read.";
    case "outlier":
      return "This face differs from the others more than they differ from each other. If it shows someone else or a heavy edit, remove or replace it.";
  }
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

function groupIssues(issues: ReferenceIssue[]): IssueGroup[] {
  const groups: IssueGroup[] = [];
  for (const issue of issues) {
    const same = issue.kind !== "outlier" && groups.find((g) => g.kind === issue.kind);
    if (same) {
      same.positions.push(issue.position);
      same.asset_ids.push(issue.asset_id);
    } else {
      groups.push({
        kind: issue.kind,
        positions: [issue.position],
        asset_ids: [issue.asset_id],
        message: "",
      });
    }
  }
  return groups.map((g) => ({ ...g, message: issueMessage(g.kind, g.positions.length) }));
}

/** "Reference 4", "References 4 and 7", "References 1, 2 and 5". */
export function referenceList(positions: number[]): string {
  if (positions.length === 1) return `Reference ${positions[0]}`;
  const head = positions.slice(0, -1).join(", ");
  return `References ${head} and ${positions[positions.length - 1]}`;
}

function cardWords(total: number, usable: number, outliers: number): Pick<HealthSummary, "tone" | "short"> {
  if (total === 0) return { tone: "none", short: "No references" };
  if (usable === 0) return { tone: "attention", short: "No usable face" };
  if (usable === 1) return { tone: "attention", short: "One usable face" };
  const agreeing = Math.max(0, usable - outliers);
  return agreeing === total
    ? { tone: "good", short: "References agree" }
    : { tone: "attention", short: `${plural(total - agreeing, "reference")} to review` };
}

/** A card's few words for a character from the list's cached health; null until it has been checked. */
export function cardHealth(
  health: ReferenceSetHealth | undefined,
): Pick<HealthSummary, "tone" | "short"> | null {
  if (!health || health.state === "unknown") return null;
  return cardWords(health.total, health.usable, health.outliers);
}

export function summarizeIdentity(report: IdentityReport): HealthSummary {
  const total = report.entries.length;
  const position = new Map(report.entries.map((e, index) => [e.asset_id, index + 1]));
  const issues: ReferenceIssue[] = report.entries.flatMap((entry, index) =>
    entry.status === "ok" ? [] : [{ asset_id: entry.asset_id, position: index + 1, kind: entry.status }],
  );
  for (const id of report.outliers)
    issues.push({ asset_id: id, position: position.get(id) ?? 0, kind: "outlier" });
  issues.sort((a, b) => a.position - b.position);

  const usable = report.usable;
  const agreeing = Math.max(0, usable - report.outliers.length);
  const unchecked = total - usable;
  const base = {
    issues,
    groups: groupIssues(issues),
    total,
    usable,
    agreeing,
    ...cardWords(total, usable, report.outliers.length),
  };
  if (total === 0) return { ...base, headline: "No references yet." };
  if (usable === 0)
    return {
      ...base,
      headline:
        total === 1
          ? "The reference has no clear face the check can use."
          : `None of the ${total} references has one clear face the check can use.`,
    };
  if (usable === 1)
    return {
      ...base,
      headline: "Only one reference has a usable face, so there is nothing to compare it with yet.",
    };
  return {
    ...base,
    headline:
      `${agreeing} of ${plural(total, "reference")} agree with each other.` +
      (unchecked ? ` ${unchecked} could not be checked.` : ""),
  };
}

export interface ScoreWords {
  tone: HealthTone;
  verdict: string;
  notes: string[];
}

/** One scored image in words, claiming no more than the score shows. */
export function describeScore(score: IdentityScore, referencePosition?: number): ScoreWords {
  const notes: string[] = [];
  if (score.status === "no_face")
    return { tone: "none", verdict: "No face was found in this image, so it cannot be compared.", notes };
  if (score.status === "too_small")
    return { tone: "none", verdict: "The face in this image is too small to compare.", notes };
  if (score.status === "unreadable" || score.passes === null)
    return { tone: "none", verdict: "This image could not be read.", notes };
  if (score.status === "multiple_faces")
    notes.push("It shows more than one face; the clearest one was compared.");
  if (score.near_copy)
    notes.push(
      `It is closer to ${referencePosition ? `reference ${referencePosition}` : "one reference"} than any two references are to each other, so it may be a near copy of that picture rather than a new one.`,
    );
  return score.passes
    ? { tone: "good", verdict: "The face in this image scores as this character.", notes }
    : { tone: "attention", verdict: "The face in this image does not score as this character.", notes };
}

export function formatSimilarity(value: number | null | undefined): string {
  return value == null ? "n/a" : value.toFixed(2);
}
