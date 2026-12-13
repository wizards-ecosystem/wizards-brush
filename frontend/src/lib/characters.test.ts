import { describe, expect, it } from "vitest";
import type { IdentityReport } from "../api/types";
import { characterHandoffState, readCharacterHandoff } from "./characterHandoff";
import { describeScore, summarizeIdentity, withRoleEntries } from "./characters";

const report = (statuses: string[], outliers: number[] = []): IdentityReport => ({
  id: 1,
  name: "Wren",
  revision: 1,
  digest: "",
  embedding_model: "",
  threshold: { value: 0.363, source: "general" },
  entries: statuses.map(
    (status, n) => ({ asset_id: n + 1, status, face_count: 1 }) as IdentityReport["entries"][0],
  ),
  usable: statuses.filter((s) => s === "ok").length,
  agreement: null,
  outliers,
});

describe("summarizeIdentity", () => {
  it("calls a set whose usable faces all agree good, and counts the rest as unchecked", () => {
    expect(summarizeIdentity(report(["ok", "ok", "ok"]))).toMatchObject({
      tone: "good",
      headline: "3 of 3 references agree with each other.",
    });
    expect(summarizeIdentity(report(["ok", "ok", "no_face"])).headline).toBe(
      "2 of 3 references agree with each other. 1 could not be checked.",
    );
  });

  it("does not claim agreement it cannot measure", () => {
    expect(summarizeIdentity(report([])).tone).toBe("none");
    expect(summarizeIdentity(report(["ok", "no_face"])).headline).toMatch(/nothing to compare/);
    expect(summarizeIdentity(report(["too_small"])).short).toBe("No usable face");
  });
});

describe("describeScore", () => {
  it("answers in words and never passes an image without a face", () => {
    const base = { asset_id: 9, face_count: 1, similarity: 0.2, passes: false } as const;
    expect(describeScore({ ...base, status: "ok" }).verdict).toMatch(/does not score/);
    expect(describeScore({ ...base, status: "no_face", similarity: null, passes: null }).tone).toBe("none");
    expect(describeScore({ ...base, status: "multiple_faces", passes: true }).notes[0]).toMatch(
      /clearest one/,
    );
  });
});

describe("withRoleEntries", () => {
  it("keeps representatives only while they are still members", () => {
    const next = withRoleEntries(
      { roles: [{ role: "identity", entries: [{ asset_id: 1 }, { asset_id: 2 }] }], representatives: [1, 2] },
      "identity",
      [{ asset_id: 2 }],
    );
    expect(next.representatives).toEqual([2]);
  });
});

describe("character hand-off", () => {
  it("round-trips through router state and rejects anything else", () => {
    const state = characterHandoffState(
      { id: 7, revision: 2, name: "Wren" },
      { id: 9, revision: 1, name: "Coat" },
    );
    expect(readCharacterHandoff(state)?.outfit?.id).toBe(9);
    expect(readCharacterHandoff(null)).toBeNull();
    expect(readCharacterHandoff({ characterHandoff: { version: 2 } })).toBeNull();
  });
});
