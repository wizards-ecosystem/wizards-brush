/**
 * What the Characters page hands to the Create workspace through router
 * state: `navigate(CREATE_PATH, { state: characterHandoffState(...) })`.
 * The consumer reads it back with `readCharacterHandoff(location.state)`,
 * which rejects anything that is not this shape.
 */
import { paths } from "../routes/paths";

export interface HandoffSet {
  id: number;
  /** The revision the person was looking at; a consumer may pin it or take the head. */
  revision: number;
  name: string;
}

export interface CharacterHandoff {
  version: 1;
  character: HandoffSet;
  outfit?: HandoffSet;
}

export const CREATE_PATH = paths.create;
const KEY = "characterHandoff";

export function characterHandoffState(character: HandoffSet, outfit?: HandoffSet): Record<string, unknown> {
  const handoff: CharacterHandoff = { version: 1, character, ...(outfit ? { outfit } : {}) };
  return { [KEY]: handoff };
}

function isSet(value: unknown): value is HandoffSet {
  const v = value as HandoffSet | null;
  return (
    typeof v === "object" &&
    v !== null &&
    Number.isInteger(v.id) &&
    Number.isInteger(v.revision) &&
    typeof v.name === "string"
  );
}

export function readCharacterHandoff(state: unknown): CharacterHandoff | null {
  const found = (state as Record<string, unknown> | null)?.[KEY] as CharacterHandoff | undefined;
  if (!found || found.version !== 1 || !isSet(found.character)) return null;
  if (found.outfit !== undefined && !isSet(found.outfit)) return null;
  return found;
}
