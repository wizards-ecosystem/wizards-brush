import type {
  Asset,
  AssetEvaluations,
  CorrectionAttempt,
  EvaluationCheck,
  EvaluationFlag,
  EvaluationResult,
  EvaluationSummary,
  Region,
} from "../api/types";

/**
 * Every sentence the Library says about checks and fixes. Components render
 * these and never assemble wording from raw statuses, so a status the server
 * adds reads as "flagged" or "could not run" rather than as a raw token, and a
 * clean result is never worded as a judgement of the image.
 */

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  const abs = Math.abs(value);
  const digits = abs >= 100 ? 0 : abs >= 1 ? 1 : 3;
  return String(Number(value.toFixed(digits)));
}

const percent = (fraction: number) => `${formatNumber(fraction * 100)}%`;

const CHECK_NAMES: Record<string, string> = {
  faces: "Faces",
  sharpness: "Sharpness",
  exposure: "Exposure",
  near_duplicate: "Near duplicate",
  identity: "Identity",
  face_identity: "Face identity",
};

export function checkName(check: string): string {
  const name = CHECK_NAMES[check] ?? check.replace(/_/g, " ");
  return name.charAt(0).toUpperCase() + name.slice(1);
}

const IDENTITY_CHECKS = new Set(["identity", "face_identity"]);

/** A short name for one flagged issue, for a tile mark or an outline. */
export function findingLabel(
  check: string,
  issue: string,
  tier: EvaluationFlag["tier"] = "objective",
): string {
  if (IDENTITY_CHECKS.has(check)) return "May not match the reference face";
  switch (`${check}:${issue}`) {
    case "sharpness:soft_face":
      return "Soft face";
    case "sharpness:soft_image":
      return "Soft image";
    case "faces:small_face":
      return "Small face";
    case "faces:cropped_face":
      return "Face cut off by the edge";
    case "exposure:clipped":
      return "Clipped pixels";
    case "near_duplicate:duplicate":
      return "Near duplicate";
  }
  return tier === "estimate"
    ? `${checkName(check)} estimate below its bound`
    : `${checkName(check)} check flagged this`;
}

/** One line saying what was found, for hover and focus on a tile. */
export function findingLine(flag: EvaluationFlag): string {
  const n = flag.count;
  switch (`${flag.check}:${flag.issue}`) {
    case "sharpness:soft_face":
      return n === 1
        ? "A face measures below the softness bound."
        : `${n} faces measure below the softness bound.`;
    case "sharpness:soft_image":
      return "The whole image measures below the softness bound.";
    case "faces:small_face":
      return n === 1
        ? "A face is too small for its detail to be reliable."
        : `${n} faces are too small for their detail to be reliable.`;
    case "faces:cropped_face":
      return n === 1 ? "A face touches the edge of the image." : `${n} faces touch the edge of the image.`;
    case "exposure:clipped":
      return "More than a quarter of the visible pixels are clipped.";
    case "near_duplicate:duplicate":
      return "Nearly identical to another output of the same job.";
  }
  if (IDENTITY_CHECKS.has(flag.check)) {
    return "Face similarity to the reference is below its bound. This is an estimate, not a measurement.";
  }
  return flag.tier === "estimate"
    ? `The ${checkName(flag.check).toLowerCase()} estimate is below its bound.`
    : `The ${checkName(flag.check).toLowerCase()} check flagged this image.`;
}

export interface TileMark {
  /** The accessible name: what was found, and how many more. */
  name: string;
  line: string;
}

function mark(flags: EvaluationFlag[]): TileMark | null {
  if (!flags.length) return null;
  const [first] = flags;
  const more = flags.length - 1;
  const label = findingLabel(first.check, first.issue, first.tier);
  return {
    name: more ? `${label}, and ${plural(more, "more finding")}` : label,
    line: findingLine(first),
  };
}

const SEVERITY: Record<string, number> = { fail: 2, warn: 1 };

/**
 * What a tile shows: nothing for a clean or unevaluated image, one quiet mark
 * for measured findings and a separate one for estimates below their bound.
 */
export function tileMarks(summary: EvaluationSummary | null | undefined): {
  measured: TileMark | null;
  estimated: TileMark | null;
} {
  const findings = [...(summary?.findings ?? [])].sort(
    (a, b) => (SEVERITY[b.status] ?? 0) - (SEVERITY[a.status] ?? 0),
  );
  return {
    measured: mark(findings.filter((flag) => flag.tier !== "estimate")),
    estimated: mark(findings.filter((flag) => flag.tier === "estimate")),
  };
}

export const isFlagged = (status: string) => status === "warn" || status === "fail";

/** "5 checks ran, nothing flagged", counting each check's latest result once. */
export function checksHeadline(checks: Pick<EvaluationCheck, "status">[]): string {
  const unavailable = checks.filter((check) => check.status === "unavailable").length;
  const flagged = checks.filter((check) => isFlagged(check.status)).length;
  const ran = checks.length - unavailable;
  let line = `${plural(ran, "check")} ran, ${flagged ? `${flagged} flagged` : "nothing flagged"}`;
  if (unavailable) line += `; ${unavailable} could not run`;
  return line;
}

export type StatusWord = "Flagged" | "Could not run" | null;

export function statusWord(status: string): StatusWord {
  if (isFlagged(status)) return "Flagged";
  if (status === "unavailable") return "Could not run";
  return null;
}

type Face = { box?: number[]; size_px?: number; issues?: string[]; variance?: number };
const faceList = (value: unknown): Face[] => (Array.isArray(value) ? (value as Face[]) : []);

function facesSentence(result: EvaluationResult): string {
  const faces = faceList(result.details.faces);
  const count = typeof result.details.count === "number" ? result.details.count : faces.length;
  if (!isFlagged(result.status)) {
    return count ? `Found ${plural(count, "face")}, none cut off or small.` : "No face was detected.";
  }
  const small = faces.filter((face) => face.issues?.includes("small")).length;
  const cropped = faces.filter((face) => face.issues?.includes("cropped")).length;
  const parts = [
    small ? `${plural(small, "face")} too small for reliable detail` : "",
    cropped ? `${plural(cropped, "face")} touching the edge` : "",
  ].filter(Boolean);
  return parts.length ? `Of ${plural(count, "face")}: ${parts.join(", ")}.` : "A face was flagged.";
}

function sharpnessSentence(result: EvaluationResult): string {
  const soft = faceList(result.details.soft_faces);
  if (soft.length) {
    return soft.length === 1
      ? "A face measures below the softness bound."
      : `${soft.length} faces measure below the softness bound.`;
  }
  if (result.details.whole_image) return "The whole image measures below the softness bound.";
  if (isFlagged(result.status)) return "Sharpness was flagged.";
  return "Nothing measured below the softness bound.";
}

function exposureSentence(result: EvaluationResult): string {
  const black = Number(result.details.black_fraction ?? 0);
  const white = Number(result.details.white_fraction ?? 0);
  if (isFlagged(result.status)) {
    const end = black >= white ? "black" : "white";
    return `${percent(Math.max(black, white))} of the visible pixels are clipped at ${end}.`;
  }
  return "No more than a quarter of the visible pixels is clipped at either end.";
}

function duplicateSentence(result: EvaluationResult): string {
  const duplicates = duplicatesOf(result);
  if (duplicates.length) {
    return duplicates.length === 1
      ? `Nearly identical to image #${duplicates[0].asset_id}.`
      : `Nearly identical to ${duplicates.length} other outputs.`;
  }
  const compared = Number(result.details.compared ?? 0);
  return compared
    ? `No near duplicate among ${plural(compared, "other output")} of this job.`
    : "There were no other outputs of this job to compare with.";
}

function identitySentence(result: EvaluationResult): string {
  return isFlagged(result.status)
    ? "Face similarity to the reference is below its bound. This is an estimate, not a measurement."
    : "Face similarity to the reference is at or above its bound. This is an estimate, not a measurement.";
}

/** The plain sentence for one result. */
export function resultSentence(result: EvaluationResult): string {
  if (result.status === "unavailable") return "This check could not run on this image.";
  switch (result.check) {
    case "faces":
      return facesSentence(result);
    case "sharpness":
      return sharpnessSentence(result);
    case "exposure":
      return exposureSentence(result);
    case "near_duplicate":
      return duplicateSentence(result);
  }
  if (IDENTITY_CHECKS.has(result.check)) return identitySentence(result);
  if (isFlagged(result.status)) return result.tier === "estimate" ? "Below its bound." : "Flagged.";
  return result.tier === "estimate" ? "At or above its bound." : "Within its bound.";
}

/** The numbers behind a result, for the disclosure: "variance 3.1, warns below 5". */
export function resultNumbers(result: EvaluationResult): string[] {
  const d = result.details;
  const bound = result.threshold;
  const lines: string[] = [];
  if (result.status === "unavailable") {
    if (result.message) lines.push(`Reason: ${result.message}`);
    return lines;
  }
  switch (result.check) {
    case "sharpness": {
      const limit = bound != null ? `, warns below ${formatNumber(bound)}` : "";
      if (typeof d.image_variance === "number") {
        lines.push(`Image variance ${formatNumber(d.image_variance)}${limit}`);
      }
      for (const face of faceList(d.faces)) {
        if (typeof face.variance === "number" && face.box) {
          lines.push(
            `Face at ${face.box[0]},${face.box[1]}: variance ${formatNumber(face.variance)}${limit}`,
          );
        }
      }
      if (typeof d.scale === "string") lines.push(`Scale: ${d.scale}`);
      break;
    }
    case "exposure":
      if (typeof d.black_fraction === "number" && typeof d.white_fraction === "number") {
        lines.push(
          `Clipped ${percent(d.black_fraction)} at black, ${percent(d.white_fraction)} at white` +
            (bound != null ? `, warns above ${percent(bound)} at either end` : ""),
        );
      }
      if (typeof d.note === "string") lines.push(d.note);
      break;
    case "faces":
      for (const face of faceList(d.faces)) {
        if (face.box && typeof face.size_px === "number") {
          lines.push(
            `Face at ${face.box[0]},${face.box[1]}: ${formatNumber(face.size_px)} px across` +
              (face.issues?.length ? ` (${face.issues.join(", ")})` : ""),
          );
        }
      }
      if (typeof d.small_face_px === "number") {
        lines.push(`Warns under ${d.small_face_px} px across, or within ${d.border_px ?? 2} px of an edge`);
      }
      break;
    case "near_duplicate":
      if (result.score != null) {
        lines.push(
          `Nearest output differs in ${formatNumber(result.score)} of 64 hash bits` +
            (bound != null ? `, warns at ${formatNumber(bound)} or fewer` : ""),
        );
      }
      break;
    default:
      if (IDENTITY_CHECKS.has(result.check) && result.score != null) {
        const source = typeof d.threshold_source === "string" ? ` (${d.threshold_source} bound)` : "";
        lines.push(
          `Similarity ${formatNumber(result.score)}` +
            (bound != null ? `, warns below ${formatNumber(bound)}${source}` : ""),
        );
      } else if (result.score != null) {
        lines.push(
          `Score ${formatNumber(result.score)}` + (bound != null ? `, bound ${formatNumber(bound)}` : ""),
        );
      }
  }
  return lines;
}

export function duplicatesOf(result: EvaluationResult): { asset_id: number; distance: number }[] {
  const list = result.details.duplicates;
  return Array.isArray(list)
    ? list.filter(
        (entry): entry is { asset_id: number; distance: number } => typeof entry?.asset_id === "number",
      )
    : [];
}

export interface RegionMark {
  box: Region;
  label: string;
}

/** Flagged regions of the latest results, for the outline over the image. */
export function flaggedRegions(evaluations: AssetEvaluations | null): RegionMark[] {
  const out: RegionMark[] = [];
  for (const check of evaluations?.checks ?? []) {
    const result = check.results[0];
    if (!result || !isFlagged(result.status)) continue;
    const d = result.details;
    if (result.check === "faces") {
      for (const face of faceList(d.faces)) {
        for (const issue of face.issues ?? []) {
          if (face.box?.length === 4) {
            out.push({ box: face.box as Region, label: findingLabel("faces", `${issue}_face`) });
          }
        }
      }
    } else if (result.check === "sharpness") {
      for (const face of faceList(d.soft_faces)) {
        if (face.box?.length === 4) out.push({ box: face.box as Region, label: "Soft face" });
      }
    } else if (result.region) {
      out.push({ box: result.region, label: findingLabel(result.check, result.status, result.tier) });
    }
  }
  return out;
}

/** Where a region sits as percentages of the image, for an overlay box. */
export function regionStyle(box: Region, width: number, height: number) {
  const [x, y, w, h] = box;
  return {
    left: `${(x / width) * 100}%`,
    top: `${(y / height) * 100}%`,
    width: `${(w / width) * 100}%`,
    height: `${(h / height) * 100}%`,
  };
}

function overlap(a: Region, b: Region): number {
  const w = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  const union = a[2] * a[3] + b[2] * b[3] - w * h;
  return union > 0 ? (w * h) / union : 0;
}

/** The server's rule for "the same finding": same check and issue, and boxes
 *  overlapping by at least 0.3 of their union (or both whole-image). */
export function sameFinding(
  a: { check: string; issue: string; region: Region | null },
  b: { check: string; issue: string; region: Region | null },
): boolean {
  if (a.check !== b.check || a.issue !== b.issue) return false;
  if (!a.region || !b.region) return !a.region && !b.region;
  return overlap(a.region, b.region) >= 0.3;
}

export function attemptsLeftText(left: number): string {
  if (left <= 0) return "No attempts left";
  return `${plural(left, "attempt")} left`;
}

/** What happened to one attempt, judged by the same check on its output. */
export function outcomeSentence(attempt: Pick<CorrectionAttempt, "outcome" | "check" | "issue">): string {
  switch (attempt.outcome) {
    case "pending":
      return "Waiting for the fix to finish and be measured.";
    case "confirmed":
      if (attempt.check === "sharpness" && attempt.issue === "soft_face") {
        return "The face now measures above the softness bound.";
      }
      return "The same check no longer finds this.";
    case "not_confirmed":
      return "The same finding remains.";
    case "failed":
      return "The fix did not finish, so nothing was measured.";
  }
  return "The outcome is not known.";
}

export const TOOL_NAMES: Record<string, string> = { detail: "Detail" };

/** How long a just-saved image may wait for its first pass before it reads as unchecked. */
export const PASS_WAIT_MS = 10 * 60 * 1000;

/** A generated image young enough that its post-save pass may still be queued. */
export function passMayBePending(asset: Pick<Asset, "job_id" | "created_at">, now = Date.now()): boolean {
  if (asset.job_id == null) return false;
  const made = Date.parse(asset.created_at);
  return Number.isFinite(made) && now - made < PASS_WAIT_MS;
}
