/**
 * The person's request for one turn, assembled in one place.
 *
 * The composer holds what the person chose: their words, the operation, the
 * image acted on, how many, what to keep, and changes to the references and
 * settings the conversation already carries. `assembleTurn` turns that and the
 * inherited state into the `{text, intent, state}` a turn is created with. A
 * planner that reads plain sentences fills the same `Composer`; nothing else
 * builds a request.
 */
import type {
  Binding,
  ProfileRole,
  SessionIntent,
  SessionRole,
  SessionState,
  SessionStateChange,
  SetBinding,
  TurnRequest,
  TurnView,
} from "../api/types";

/** The roles a person binds to images, in the order they are shown. */
export const IMAGE_ROLES: readonly ProfileRole[] = ["identity", "outfit", "pose", "scene", "style"];

/** What "more like this" keeps unless the person says otherwise. */
export const DEFAULT_KEEP: readonly ProfileRole[] = ["identity", "outfit"];

export const MIN_COUNT = 1;
export const MAX_COUNT = 8;

export type ComposerMode = "generate" | "edit" | "variations";

export interface Composer {
  text: string;
  mode: ComposerMode;
  /** The image an edit or variations acts on. */
  target: number | null;
  count: number;
  /** Roles a variation carries unchanged. Only sent for variations. */
  keep: ProfileRole[];
  /** Variations only: a new description for the model. A variations turn never sends its
   *  text to the model, so empty reuses the prompt that made the target. */
  prompt: string;
  /** Changes to the inherited references: a binding replaces, null clears, absent inherits. */
  references: Partial<Record<ProfileRole, Binding | null>>;
  /** Changes to the inherited settings: a value replaces, null clears, absent inherits. */
  settings: Record<string, unknown>;
}

export function emptyComposer(): Composer {
  return {
    text: "",
    mode: "generate",
    target: null,
    count: 1,
    keep: [...DEFAULT_KEEP],
    prompt: "",
    references: {},
    settings: {},
  };
}

export function emptyState(): SessionState {
  return { references: {}, settings: {} };
}

export function clampCount(value: number): number {
  if (!Number.isFinite(value)) return MIN_COUNT;
  return Math.min(MAX_COUNT, Math.max(MIN_COUNT, Math.round(value)));
}

export function isSetBinding(binding: Binding | null | undefined): binding is SetBinding {
  return !!binding && !Array.isArray(binding);
}

/** Equality preserves ordered candidates and the difference between a pinned revision and the head. */
export function sameBinding(a: Binding | null | undefined, b: Binding | null | undefined): boolean {
  if (a == null || b == null) return a == null && b == null;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((id, i) => id === b[i]);
  }
  return (
    a.reference_set === b.reference_set &&
    (a.revision ?? null) === (b.revision ?? null) &&
    sameValue(a.asset_ids, b.asset_ids)
  );
}

const sameValue = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** The state the next turn would carry: the inherited one with the composer's changes laid over it. */
export function effectiveState(inherited: SessionState, composer: Composer): SessionState {
  const references: SessionState["references"] = { ...inherited.references };
  for (const [role, value] of Object.entries(composer.references) as [ProfileRole, Binding | null][]) {
    if (value === null) delete references[role];
    else references[role] = value;
  }
  const settings: Record<string, unknown> = { ...inherited.settings };
  for (const [key, value] of Object.entries(composer.settings)) {
    if (value === null) delete settings[key];
    else settings[key] = value;
  }
  return { references, settings };
}

/**
 * The turn the composer describes, relative to the state it continues from.
 *
 * Only real changes are sent: a role or setting the composer sets to what is
 * already inherited is left out, so a kept role is never also "replaced". New
 * bindings go in `intent.references` (what this turn asked for), clears in
 * `state.references` as `null`, and settings in `state.settings`. A role the
 * turn replaces or clears is dropped from `keep`, since it is explicitly not kept.
 */
export function assembleTurn(composer: Composer, inherited: SessionState): TurnRequest {
  const references: SessionIntent["references"] = {};
  const stateReferences: SessionStateChange["references"] = {};
  for (const role of IMAGE_ROLES) {
    if (!(role in composer.references)) continue;
    const value = composer.references[role];
    if (value === undefined) continue;
    const current = inherited.references[role];
    if (value === null) {
      if (current !== undefined) stateReferences[role] = null;
    } else if (!sameBinding(value, current)) {
      references[role] = value;
    }
  }
  const settings: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(composer.settings)) {
    if (value === undefined) continue;
    const has = Object.prototype.hasOwnProperty.call(inherited.settings, key);
    if (value === null) {
      if (has) settings[key] = null;
    } else if (!has || !sameValue(inherited.settings[key], value)) {
      settings[key] = value;
    }
  }

  const operation = composer.target == null ? "generate" : composer.mode;
  const changed = new Set<string>([...Object.keys(references), ...Object.keys(stateReferences)]);
  const intent: SessionIntent = {
    operation,
    count: clampCount(composer.count),
    keep:
      operation === "variations"
        ? IMAGE_ROLES.filter((r) => composer.keep.includes(r) && !changed.has(r))
        : [],
    references,
  };
  if (operation !== "generate" && composer.target != null) intent.target = composer.target;
  if (operation === "variations" && composer.prompt.trim()) intent.prompt = composer.prompt.trim();
  return { text: composer.text.trim(), intent, state: { references: stateReferences, settings } };
}

/** The changes that turn `from` into `to`, per role and per key. */
export function stateChange(from: SessionState, to: SessionState): SessionStateChange {
  const references: SessionStateChange["references"] = {};
  const roles = new Set([...Object.keys(from.references), ...Object.keys(to.references)]) as Set<SessionRole>;
  for (const role of roles) {
    const next = to.references[role];
    if (next === undefined) references[role] = null;
    else if (!sameValue(from.references[role], next)) references[role] = next;
  }
  const settings: Record<string, unknown> = {};
  for (const key of new Set([...Object.keys(from.settings), ...Object.keys(to.settings)])) {
    const has = Object.prototype.hasOwnProperty.call(to.settings, key);
    if (!has) settings[key] = null;
    else if (!sameValue(from.settings[key], to.settings[key])) settings[key] = to.settings[key];
  }
  return { references, settings };
}

/**
 * The same request again, as a sibling of `turn`: its words and intent, and
 * the state it ran with expressed as changes to its parent's. Roles the intent
 * named are pinned to the revisions the turn recorded, so a retry runs what
 * the first attempt meant rather than whatever a set has become since.
 */
export function retryTurn(turn: TurnView, parentState: SessionState): TurnRequest {
  const references: SessionIntent["references"] = {};
  for (const [role, value] of Object.entries(turn.intent.references ?? {}) as [SessionRole, Binding][]) {
    references[role] = turn.state.references[role] ?? value;
  }
  const change = stateChange(parentState, turn.state);
  for (const role of Object.keys(references) as SessionRole[]) delete change.references[role];
  for (const role of turn.intent.keep ?? []) delete change.references[role];
  return { text: turn.text, intent: { ...turn.intent, references }, state: change };
}

/** Where a refusal belongs: the control its `field` names. */
export type RefusalSlot =
  | `role:${ProfileRole}`
  | `setting:${string}`
  | "references"
  | "target"
  | "count"
  | "keep"
  | "text"
  | "prompt"
  | "general";

export function refusalSlot(field: string | undefined | null): RefusalSlot {
  if (!field) return "general";
  const role = /^(?:intent|state)\.references\.([a-z_]+)/.exec(field)?.[1];
  if (role)
    return (IMAGE_ROLES as readonly string[]).includes(role) ? `role:${role as ProfileRole}` : "general";
  if (/^(?:intent|state)\.references$/.test(field)) return "references";
  const setting = /^(?:state\.)?settings\.([A-Za-z0-9_]+)/.exec(field)?.[1];
  if (setting) return `setting:${setting}`;
  if (/^intent\.target\b/.test(field)) return "target";
  if (/^intent\.count\b/.test(field)) return "count";
  if (/^intent\.keep\b/.test(field)) return "keep";
  if (/^intent\.prompt\b/.test(field)) return "prompt";
  if (/^text\b/.test(field)) return "text";
  return "general";
}

function isBinding(value: unknown): value is Binding {
  if (Array.isArray(value)) return value.length > 0 && value.every((id) => Number.isInteger(id) && id > 0);
  const v = value as Partial<SetBinding> | null;
  return (
    typeof v === "object" &&
    v !== null &&
    Number.isInteger(v.reference_set) &&
    (v.revision == null || Number.isInteger(v.revision)) &&
    (v.asset_ids === undefined ||
      (Array.isArray(v.asset_ids) &&
        v.asset_ids.length > 0 &&
        v.asset_ids.every((id) => Number.isInteger(id) && id > 0)))
  );
}

/** A stored draft read back, or null when it is not one. Unknown fields are dropped. */
export function parseComposer(raw: unknown): Composer | null {
  const v = raw as Partial<Composer> | null;
  if (typeof v !== "object" || v === null || typeof v.text !== "string") return null;
  const base = emptyComposer();
  const references: Composer["references"] = {};
  for (const role of IMAGE_ROLES) {
    const value = (v.references as Record<string, unknown> | undefined)?.[role];
    if (value === null || isBinding(value)) references[role] = value;
  }
  return {
    text: v.text,
    mode: v.mode === "edit" || v.mode === "variations" ? v.mode : "generate",
    target: Number.isInteger(v.target) ? (v.target as number) : null,
    count: clampCount(Number(v.count ?? base.count)),
    keep: Array.isArray(v.keep) ? IMAGE_ROLES.filter((r) => v.keep!.includes(r)) : base.keep,
    prompt: typeof v.prompt === "string" ? v.prompt : "",
    references,
    settings: typeof v.settings === "object" && v.settings !== null ? { ...v.settings } : {},
  };
}
