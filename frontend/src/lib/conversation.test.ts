import { describe, expect, it } from "vitest";
import type { CompiledTurn, TurnSummary } from "../api/types";
import {
  branchLeaf,
  describePlan,
  imageCount,
  jobProblem,
  pathTo,
  relativeTime,
  siblingsOf,
} from "./conversation";

const turn = (id: number, parent_id: number | null, children: number[] = []): TurnSummary => ({
  id,
  parent_id,
  text: `turn ${id}`,
  operation: "generate",
  status: "done",
  jobs: 1,
  selected: [],
  children,
  created_at: "2026-12-12T10:00:00",
});

// 1 -> 2 -> 4, and 1 -> 3 -> 5 -> 6
const tree = [
  turn(1, null, [2, 3]),
  turn(2, 1, [4]),
  turn(3, 1, [5]),
  turn(4, 2),
  turn(5, 3, [6]),
  turn(6, 5),
];

describe("the tree of turns", () => {
  it("walks from the root to the head", () => {
    expect(pathTo(tree, 6).map((t) => t.id)).toEqual([1, 3, 5, 6]);
    expect(pathTo(tree, null)).toEqual([]);
  });

  it("lists siblings oldest first", () => {
    expect(siblingsOf(tree, tree[2]).map((t) => t.id)).toEqual([2, 3]);
  });

  it("follows a branch to its newest leaf", () => {
    expect(branchLeaf(tree, 2)).toBe(4);
    expect(branchLeaf(tree, 3)).toBe(6);
  });
});

const compiled = (patch: Partial<CompiledTurn>): CompiledTurn => ({
  jobs: [{ kind: "image_edit_local", params: { prompt: "x", batch: 6 }, inputs: {} }],
  backend: "local",
  backend_reason: "",
  decisions: [],
  unused: [],
  ...patch,
});

describe("describePlan", () => {
  const names = {
    set: (id: number) => ({ 1: "Wren", 2: "Rain cape" })[id],
    kind: (kind: string) => (kind === "image_edit_local" ? "FLUX.2 klein" : undefined),
  };

  it("says how many, where, with what, and which references", () => {
    const line = describePlan(
      compiled({
        reference_plan: [
          { index: 1, role: "identity", asset_id: 1, reference_set: 1, revision: 1 },
          { index: 2, role: "identity", asset_id: 2, reference_set: 1, revision: 1 },
          { index: 3, role: "identity", asset_id: 3, reference_set: 1, revision: 1 },
          { index: 4, role: "outfit", asset_id: 4, reference_set: 2, revision: 1 },
        ],
      }),
      names,
    );
    expect(line).toBe(
      "6 images on this computer with FLUX.2 klein, using 3 pictures of Wren and 1 of Rain cape",
    );
  });

  it("counts one job per image, and says when the prompt is reused", () => {
    const line = describePlan(
      compiled({
        jobs: [1, 2].map(() => ({ kind: "image_colab", params: { prompt: "x" }, inputs: {} })),
        backend: "remote",
        prompt: { text: "x", source: "target" },
      }),
      names,
    );
    expect(line).toBe(
      "2 images on the Remote GPU with image_colab, reusing the prompt that made the chosen image",
    );
  });

  it("counts what the server says will be made when a prompt fans out", () => {
    const fanned = compiled({
      jobs: [
        { kind: "image_colab", params: { prompt: "a {red|blue} cup", combinatorial: true }, inputs: {} },
      ],
      backend: "remote",
      images: 2,
      job_count: 2,
    });
    expect(imageCount(fanned)).toBe(2);
    expect(describePlan(fanned, names)).toBe("2 images on the Remote GPU with image_colab");
  });
});

describe("words", () => {
  it("names why a job did not finish", () => {
    expect(jobProblem({ status: "canceled", message: "interrupted by restart", error: "", tip: "" })).toBe(
      "Interrupted when the app restarted.",
    );
    expect(jobProblem({ status: "error", message: "", error: "Traceback\nboom", tip: "" })).toBe("Traceback");
    expect(jobProblem({ status: "error", message: "", error: "x", tip: "Free some VRAM." })).toBe(
      "Free some VRAM.",
    );
    expect(jobProblem({ status: "done", message: "", error: "", tip: "" })).toBeNull();
  });

  it("reads zone-less server times as UTC", () => {
    const now = Date.parse("2026-12-12T12:00:00Z");
    expect(relativeTime("2026-12-12T11:59:30", now)).toBe("just now");
    expect(relativeTime("2026-12-12T09:00:00", now)).toBe("3 hours ago");
    expect(relativeTime("2026-12-11T10:00:00+00:00", now)).toBe("yesterday");
  });
});
