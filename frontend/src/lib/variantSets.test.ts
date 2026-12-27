import { describe, expect, it } from "vitest";
import { countCombinations, liveState, settledFraction } from "./variantSets";

const axes = (...counts: number[]) =>
  counts.map((n, i) => ({ name: `a${i}`, values: Array.from({ length: n }, (_, j) => `v${j}`) }));

describe("combination counting", () => {
  it("multiplies a stage's axes: 3 × 2 × 4 × 2 = 48", () => {
    const counts = countCombinations([{ axes: axes(3, 2, 4, 2) }]);
    expect(counts).toEqual({ perStage: [48], totals: [48], total: 48 });
  });

  it("runs every later stage once per item of the stage before it", () => {
    // 2 bases, then 3 views of each: 2 + 6 generations.
    const counts = countCombinations([{ axes: axes(2) }, { axes: axes(3) }]);
    expect(counts.totals).toEqual([2, 6]);
    expect(counts.total).toBe(8);
  });

  it("treats a stage without axes as one run, and an empty axis as nothing", () => {
    expect(countCombinations([{ axes: [] }]).total).toBe(1);
    expect(countCombinations([{ axes: axes(3, 0) }]).total).toBe(0);
  });
});

describe("presentation", () => {
  it("splits queued into queued and running from the job", () => {
    expect(liveState("queued", "running")).toBe("running");
    expect(liveState("queued", "queued")).toBe("queued");
    expect(liveState("failed", "error")).toBe("failed");
  });

  it("measures how much of a set has settled", () => {
    expect(settledFraction({ total: 4, succeeded: 1, failed: 1, blocked: 1 })).toBe(0.75);
    expect(settledFraction({})).toBe(0);
  });
});
