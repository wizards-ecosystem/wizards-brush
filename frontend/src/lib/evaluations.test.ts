import { describe, expect, it } from "vitest";
import type { AssetEvaluations, EvaluationFlag, EvaluationResult, Region } from "../api/types";
import {
  attemptsLeftText,
  checksHeadline,
  findingLabel,
  findingLine,
  flaggedRegions,
  formatNumber,
  outcomeSentence,
  passMayBePending,
  regionStyle,
  resultNumbers,
  resultSentence,
  sameFinding,
  statusWord,
  tileMarks,
} from "./evaluations";

const result = (over: Partial<EvaluationResult>): EvaluationResult => ({
  id: 1,
  check: "sharpness",
  tier: "objective",
  status: "pass",
  message: "",
  score: null,
  threshold: null,
  region: null,
  measured_by: "pillow.laplacian-variance/1",
  job_id: 3,
  source: "post_save",
  details: {},
  created_at: "2026-12-01T00:00:00Z",
  ...over,
});

const flag = (over: Partial<EvaluationFlag>): EvaluationFlag => ({
  check: "sharpness",
  issue: "soft_face",
  tier: "objective",
  status: "warn",
  count: 1,
  ...over,
});

describe("result wording", () => {
  const cases: Array<[string, Partial<EvaluationResult>, string]> = [
    ["faces, none", { check: "faces", details: { count: 0, faces: [] } }, "No face was detected."],
    [
      "faces, clean",
      { check: "faces", details: { count: 2, faces: [{ issues: [] }, { issues: [] }] } },
      "Found 2 faces, none cut off or small.",
    ],
    [
      "faces, flagged",
      {
        check: "faces",
        status: "warn",
        details: { count: 3, faces: [{ issues: ["small"] }, { issues: ["cropped"] }, { issues: [] }] },
      },
      "Of 3 faces: 1 face too small for reliable detail, 1 face touching the edge.",
    ],
    ["sharpness, clean", { check: "sharpness" }, "Nothing measured below the softness bound."],
    [
      "sharpness, soft face",
      {
        check: "sharpness",
        status: "warn",
        details: { soft_faces: [{ box: [1, 1, 80, 80], variance: 1.2 }] },
      },
      "A face measures below the softness bound.",
    ],
    [
      "sharpness, soft image",
      { check: "sharpness", status: "warn", details: { whole_image: true } },
      "The whole image measures below the softness bound.",
    ],
    [
      "exposure, clean",
      { check: "exposure", details: { black_fraction: 0.01, white_fraction: 0.02 } },
      "No more than a quarter of the visible pixels is clipped at either end.",
    ],
    [
      "exposure, clipped",
      { check: "exposure", status: "warn", details: { black_fraction: 0.381, white_fraction: 0.02 } },
      "38.1% of the visible pixels are clipped at black.",
    ],
    [
      "duplicate, none compared",
      { check: "near_duplicate", details: { compared: 0, duplicates: [] } },
      "There were no other outputs of this job to compare with.",
    ],
    [
      "duplicate, clean",
      { check: "near_duplicate", details: { compared: 3, duplicates: [] } },
      "No near duplicate among 3 other outputs of this job.",
    ],
    [
      "duplicate, flagged",
      { check: "near_duplicate", status: "warn", details: { duplicates: [{ asset_id: 12, distance: 3 }] } },
      "Nearly identical to image #12.",
    ],
    [
      "identity, at bound",
      { check: "identity", tier: "estimate" },
      "Face similarity to the reference is at or above its bound. This is an estimate, not a measurement.",
    ],
    [
      "identity, below",
      { check: "identity", tier: "estimate", status: "warn" },
      "Face similarity to the reference is below its bound. This is an estimate, not a measurement.",
    ],
    ["unavailable", { check: "faces", status: "unavailable" }, "This check could not run on this image."],
    ["unknown objective pass", { check: "dimensions" }, "Within its bound."],
    ["unknown objective fail", { check: "dimensions", status: "fail" }, "Flagged."],
    ["unknown estimate pass", { check: "aesthetic", tier: "estimate" }, "At or above its bound."],
    ["unknown estimate warn", { check: "aesthetic", tier: "estimate", status: "warn" }, "Below its bound."],
  ];
  it.each(cases)("%s", (_name, over, sentence) => {
    expect(resultSentence(result(over))).toBe(sentence);
  });

  it("never words a pass as a judgement of the image", () => {
    for (const [, over] of cases) {
      const text = resultSentence(result(over)).toLowerCase();
      expect(text).not.toMatch(/\b(good|great|fine|perfect|ok|quality)\b/);
    }
  });

  it("names the status only when there is something to say", () => {
    expect(statusWord("pass")).toBeNull();
    expect(statusWord("warn")).toBe("Flagged");
    expect(statusWord("fail")).toBe("Flagged");
    expect(statusWord("unavailable")).toBe("Could not run");
  });
});

describe("numbers behind a result", () => {
  it("gives the measurement and its bound", () => {
    const lines = resultNumbers(
      result({
        status: "warn",
        threshold: 5,
        details: { image_variance: 312.44, faces: [{ box: [100, 100, 200, 200], variance: 3.1 }] },
      }),
    );
    expect(lines).toContain("Image variance 312, warns below 5");
    expect(lines).toContain("Face at 100,100: variance 3.1, warns below 5");
  });

  it("says where an estimate's bound came from", () => {
    const lines = resultNumbers(
      result({
        check: "identity",
        tier: "estimate",
        status: "warn",
        score: 0.2124,
        threshold: 0.363,
        details: { threshold_source: "profile" },
      }),
    );
    expect(lines).toEqual(["Similarity 0.212, warns below 0.363 (profile bound)"]);
  });

  it("gives exposure and duplicate bounds in their own units", () => {
    expect(
      resultNumbers(
        result({ check: "exposure", threshold: 0.25, details: { black_fraction: 0.4, white_fraction: 0 } }),
      )[0],
    ).toBe("Clipped 40% at black, 0% at white, warns above 25% at either end");
    expect(resultNumbers(result({ check: "near_duplicate", score: 4, threshold: 8 }))).toEqual([
      "Nearest output differs in 4 of 64 hash bits, warns at 8 or fewer",
    ]);
  });

  it("gives the reason a check could not run", () => {
    expect(
      resultNumbers(result({ status: "unavailable", message: "face detection could not run: no weights" })),
    ).toEqual(["Reason: face detection could not run: no weights"]);
  });

  it("formats numbers without false precision", () => {
    expect(formatNumber(312.44)).toBe("312");
    expect(formatNumber(3.14)).toBe("3.1");
    expect(formatNumber(0.36312)).toBe("0.363");
  });
});

describe("tile marks", () => {
  it("shows nothing for a clean, unevaluated or could-not-run image", () => {
    expect(tileMarks(null)).toEqual({ measured: null, estimated: null });
    expect(tileMarks(undefined)).toEqual({ measured: null, estimated: null });
    expect(tileMarks({ counts: { pass: 5 }, worst: "pass", findings: [] })).toEqual({
      measured: null,
      estimated: null,
    });
    expect(tileMarks({ counts: { pass: 4, unavailable: 1 }, worst: "unavailable", findings: [] })).toEqual({
      measured: null,
      estimated: null,
    });
  });

  it("names a measured finding and keeps an estimate apart", () => {
    const marks = tileMarks({
      counts: { warn: 2, pass: 3 },
      worst: "warn",
      findings: [flag({}), flag({ check: "identity", issue: "warn", tier: "estimate" })],
    });
    expect(marks.measured).toEqual({ name: "Soft face", line: "A face measures below the softness bound." });
    expect(marks.estimated?.name).toBe("May not match the reference face");
    expect(marks.estimated?.line).toMatch(/estimate, not a measurement/);
  });

  it("puts a failure first and counts the rest", () => {
    const marks = tileMarks({
      counts: { warn: 1, fail: 1 },
      worst: "fail",
      findings: [
        flag({ check: "exposure", issue: "clipped" }),
        flag({ check: "format", issue: "fail", status: "fail" }),
      ],
    });
    expect(marks.measured?.name).toBe("Format check flagged this, and 1 more finding");
    expect(marks.estimated).toBeNull();
  });

  it("labels every known finding", () => {
    expect(findingLabel("faces", "small_face")).toBe("Small face");
    expect(findingLabel("faces", "cropped_face")).toBe("Face cut off by the edge");
    expect(findingLabel("sharpness", "soft_image")).toBe("Soft image");
    expect(findingLabel("exposure", "clipped")).toBe("Clipped pixels");
    expect(findingLabel("near_duplicate", "duplicate")).toBe("Near duplicate");
    expect(findingLine(flag({ check: "faces", issue: "cropped_face", count: 2 }))).toBe(
      "2 faces touch the edge of the image.",
    );
  });
});

describe("the checks headline", () => {
  it("counts what ran, what was flagged and what could not run", () => {
    expect(checksHeadline(Array(5).fill({ status: "pass" }))).toBe("5 checks ran, nothing flagged");
    expect(checksHeadline([{ status: "warn" }, { status: "pass" }])).toBe("2 checks ran, 1 flagged");
    expect(checksHeadline([{ status: "pass" }, { status: "unavailable" }])).toBe(
      "1 check ran, nothing flagged; 1 could not run",
    );
  });
});

describe("corrections wording", () => {
  it("words every outcome", () => {
    expect(outcomeSentence({ outcome: "confirmed", check: "sharpness", issue: "soft_face" })).toBe(
      "The face now measures above the softness bound.",
    );
    expect(outcomeSentence({ outcome: "confirmed", check: "faces", issue: "small_face" })).toBe(
      "The same check no longer finds this.",
    );
    expect(outcomeSentence({ outcome: "not_confirmed", check: "sharpness", issue: "soft_face" })).toBe(
      "The same finding remains.",
    );
    expect(outcomeSentence({ outcome: "failed", check: "sharpness", issue: "soft_face" })).toMatch(
      /did not finish/,
    );
    expect(outcomeSentence({ outcome: "pending", check: "sharpness", issue: "soft_face" })).toMatch(
      /Waiting/,
    );
  });

  it("counts attempts left", () => {
    expect(attemptsLeftText(2)).toBe("2 attempts left");
    expect(attemptsLeftText(1)).toBe("1 attempt left");
    expect(attemptsLeftText(0)).toBe("No attempts left");
  });

  it("matches attempts to a finding the way the server does", () => {
    const finding: { check: string; issue: string; region: Region } = {
      check: "sharpness",
      issue: "soft_face",
      region: [100, 100, 200, 200],
    };
    expect(
      sameFinding({ ...finding, region: [110, 105, 200, 200] }, { ...finding, region: [100, 100, 200, 200] }),
    ).toBe(true);
    expect(
      sameFinding({ ...finding, region: [600, 600, 50, 50] }, { ...finding, region: [100, 100, 200, 200] }),
    ).toBe(false);
    expect(
      sameFinding(
        { check: "exposure", issue: "clipped", region: null },
        { check: "exposure", issue: "clipped", region: null },
      ),
    ).toBe(true);
  });
});

describe("regions and the pending pass", () => {
  it("outlines only flagged local findings", () => {
    const evaluations: AssetEvaluations = {
      asset_id: 7,
      evaluated: true,
      summary: null,
      not_assessed: [],
      checks: [
        {
          check: "sharpness",
          tier: "objective",
          measures: "",
          status: "warn",
          results: [
            result({ status: "warn", details: { soft_faces: [{ box: [100, 100, 200, 200], variance: 1 }] } }),
          ],
        },
        {
          check: "faces",
          tier: "objective",
          measures: "",
          status: "pass",
          results: [result({ check: "faces", details: { faces: [{ box: [0, 0, 10, 10], issues: [] }] } })],
        },
      ],
    };
    expect(flaggedRegions(evaluations)).toEqual([{ box: [100, 100, 200, 200], label: "Soft face" }]);
    expect(regionStyle([100, 100, 200, 200], 1000, 500)).toEqual({
      left: "10%",
      top: "20%",
      width: "20%",
      height: "40%",
    });
  });

  it("waits for a pass only on a just-generated image", () => {
    const now = Date.parse("2026-12-12T12:00:00Z");
    expect(passMayBePending({ job_id: 3, created_at: "2026-12-12T11:58:00Z" }, now)).toBe(true);
    expect(passMayBePending({ job_id: 3, created_at: "2026-12-12T10:00:00Z" }, now)).toBe(false);
    expect(passMayBePending({ job_id: null, created_at: "2026-12-12T11:59:00Z" }, now)).toBe(false);
  });
});
