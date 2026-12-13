import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type {
  Asset,
  AssetCorrections,
  AssetEvaluations,
  CorrectionAttempt,
  CorrectionProposal,
  EvaluationCheck,
  Job,
} from "../api/types";
import { useStore } from "../store/useStore";
import { AssetModal } from "./AssetModal";

const mocks = vi.hoisted(() => ({
  evaluations: vi.fn(),
  runEvaluations: vi.fn(),
  corrections: vi.fn(),
  startCorrection: vi.fn(),
  asset: vi.fn(),
  viewerRenders: 0,
}));

vi.mock("../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api/client")>();
  return {
    ApiError: actual.ApiError,
    api: {
      evaluations: mocks.evaluations,
      runEvaluations: mocks.runEvaluations,
      corrections: mocks.corrections,
      startCorrection: mocks.startCorrection,
      asset: mocks.asset,
    },
    markUsed: vi.fn(),
    prepareBrowserSession: () => Promise.resolve(),
    jobSocket: vi.fn(),
  };
});

// The viewer is drawn on every AssetModal render, so its count is the modal's.
vi.mock("./ZoomableImage", () => ({
  ZoomableImage: ({ alt, overlay }: { alt: string; overlay?: ReactNode }) => {
    mocks.viewerRenders += 1;
    return (
      <div data-testid="viewer" aria-label={alt}>
        {overlay}
      </div>
    );
  },
}));

vi.mock("./CompareModal", () => ({
  CompareModal: ({ a, b }: { a: Asset; b: Asset }) => (
    <div data-testid="compare">
      compare {a.id} with {b.id}
    </div>
  ),
}));

const OLD = "2026-01-01T00:00:00Z";

const asset = (over: Partial<Asset> = {}): Asset => ({
  id: 7,
  kind: "image",
  filename: "study.png",
  url: "/files/images/study.png",
  thumb_url: "/files/thumbs/study.jpg",
  width: 1000,
  height: 1000,
  job_id: 3,
  generator: "image_local",
  meta: { prompt: "A studio study" },
  created_at: OLD,
  favorite: false,
  rating: 0,
  tags: [],
  ...over,
});

const NOT_ASSESSED = [
  { aspect: "hands", reason: "No licensed, validated malformed-hand detector exists." },
  { aspect: "anatomy", reason: "Extra or missing limbs are not detected." },
  { aspect: "skin texture", reason: "There is no validated measure." },
  { aspect: "text legibility", reason: "Text in the image is neither read nor compared." },
];

function check(
  name: string,
  status: EvaluationCheck["status"],
  details: Record<string, unknown> = {},
  over: Partial<EvaluationCheck["results"][number]> = {},
): EvaluationCheck {
  const tier = name === "identity" ? "estimate" : "objective";
  return {
    check: name,
    tier,
    measures: `${name} measure`,
    status,
    results: [
      {
        id: 1,
        check: name,
        tier,
        status,
        message: "",
        score: null,
        threshold: null,
        region: null,
        measured_by: `${name}/1`,
        job_id: 3,
        source: "post_save",
        details,
        created_at: OLD,
        ...over,
      },
    ],
  };
}

const clean = (): AssetEvaluations => ({
  asset_id: 7,
  evaluated: true,
  summary: { counts: { pass: 4 }, worst: "pass", findings: [] },
  not_assessed: NOT_ASSESSED,
  checks: [
    check("faces", "pass", { count: 1, faces: [{ box: [10, 10, 200, 200], issues: [] }] }),
    check("sharpness", "pass", { image_variance: 312 }),
    check("exposure", "pass", { black_fraction: 0, white_fraction: 0 }),
    check("near_duplicate", "pass", { compared: 0, duplicates: [] }),
  ],
});

const SOFT = [100, 100, 200, 200] as [number, number, number, number];

const flagged = (): AssetEvaluations => ({
  ...clean(),
  checks: [
    check("faces", "pass", { count: 1, faces: [{ box: SOFT, issues: [] }] }),
    check(
      "sharpness",
      "warn",
      {
        image_variance: 312,
        faces: [{ box: SOFT, variance: 1.2 }],
        soft_faces: [{ box: SOFT, variance: 1.2 }],
      },
      { threshold: 5, region: SOFT },
    ),
    check("exposure", "pass", { black_fraction: 0, white_fraction: 0 }),
    check("near_duplicate", "pass", { compared: 0, duplicates: [] }),
    check("identity", "warn", { threshold_source: "profile" }, { score: 0.2, threshold: 0.363 }),
  ],
});

const proposal = (over: Partial<CorrectionProposal> = {}): CorrectionProposal => ({
  finding: "sharpness:soft_face@100,100,200,200",
  check: "sharpness",
  issue: "soft_face",
  tier: "objective",
  region: SOFT,
  message: "soft face (Laplacian variance 1.2)",
  tool: "detail",
  params: {},
  why: "The detail tool re-renders a face at a larger working size.",
  scope: "The detail tool re-renders every detected face, not only this one.",
  attempts_used: 0,
  attempts_left: 2,
  ...over,
});

const attempt = (over: Partial<CorrectionAttempt> = {}): CorrectionAttempt => ({
  id: 1,
  finding: "sharpness:soft_face@100,100,200,200",
  check: "sharpness",
  issue: "soft_face",
  region: SOFT,
  tool: "detail",
  job_id: 913,
  asset_id: 7,
  root_asset_id: 7,
  output_asset_id: null,
  outcome: "pending",
  attempt: 1,
  created_at: OLD,
  ...over,
});

const corrections = (over: Partial<AssetCorrections> = {}): AssetCorrections => ({
  asset_id: 7,
  root_asset_id: 7,
  max_attempts: 2,
  evaluated: true,
  proposals: [proposal()],
  not_proposed: [
    {
      finding: "identity:warn@image",
      check: "identity",
      issue: "warn",
      tier: "estimate",
      region: null,
      message: "below",
      reason: "An estimate is never corrected automatically.",
    },
  ],
  attempts: [],
  not_assessed: NOT_ASSESSED,
  ...over,
});

const job = (status: Job["status"], progress = 0): Job => ({
  id: 913,
  kind: "detail",
  status,
  progress,
  message: "",
  params: {},
  result: {},
  error: "",
  created_at: OLD,
  started_at: null,
  finished_at: null,
});

function renderModal(shown = asset()) {
  return render(
    <MemoryRouter>
      <AssetModal asset={shown} onClose={() => {}} />
    </MemoryRouter>,
  );
}

const checksSection = () => screen.getByRole("region", { name: "Checks" });

beforeEach(() => {
  vi.clearAllMocks();
  mocks.viewerRenders = 0;
  useStore.setState({ jobs: {}, previews: {}, assetRevision: 0 });
  mocks.corrections.mockResolvedValue(corrections());
});

describe("the Checks section", () => {
  it("is one line when nothing was flagged, and still lists what is not assessed", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockResolvedValue(clean());
    renderModal();
    const toggle = await screen.findByRole("button", { name: /Checks/ });
    expect(toggle).toHaveTextContent("4 checks ran, nothing flagged");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText("Measured")).toBeNull();
    expect(mocks.corrections).not.toHaveBeenCalled();

    await user.click(toggle);
    const section = checksSection();
    expect(within(section).getByText("Measured")).toBeInTheDocument();
    expect(within(section).getByText("Estimated")).toBeInTheDocument();
    expect(within(section).getByText(/Face identity is estimated only when/)).toBeInTheDocument();
    expect(within(section).getByText("Not assessed")).toBeInTheDocument();
    for (const aspect of ["Hands.", "Anatomy.", "Skin texture.", "Text legibility."]) {
      expect(within(section).getByText(aspect)).toBeInTheDocument();
    }
    expect(within(section).getByText("Found 1 face, none cut off or small.")).toBeInTheDocument();
    expect(within(section).queryByText("Flagged")).toBeNull();
    expect(within(section).queryByRole("button", { name: "Show on image" })).toBeNull();
  });

  it("opens on a finding, groups measured apart from estimated, and shows the numbers on request", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    renderModal();
    const toggle = await screen.findByRole("button", { name: /Checks/ });
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveTextContent("5 checks ran, 2 flagged");
    const section = checksSection();
    const measured = within(section).getByRole("region", { name: "Measured" });
    const estimated = within(section).getByRole("region", { name: "Estimated" });
    expect(within(measured).getByText("A face measures below the softness bound.")).toBeInTheDocument();
    expect(within(measured).queryByText(/estimate/)).toBeNull();
    expect(within(estimated).getByText(/This is an estimate, not a measurement/)).toBeInTheDocument();
    expect(within(section).getAllByText("Flagged")).toHaveLength(2);
    expect(within(measured).getByText("Face at 100,100: variance 1.2, warns below 5")).toBeInTheDocument();
    expect(within(measured).getByText("Measures sharpness measure.")).toBeInTheDocument();
    expect(
      within(estimated).getByText("Similarity 0.2, warns below 0.363 (profile bound)"),
    ).toBeInTheDocument();
    expect(within(section).getByRole("region", { name: "Not assessed" })).toBeInTheDocument();
  });

  it("outlines a flagged region on the image when asked", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockResolvedValue(flagged());
    renderModal();
    const show = await screen.findByRole("button", { name: "Show on image" });
    const viewer = screen.getByTestId("viewer");
    expect(within(viewer).queryByText("Soft face")).toBeNull();
    await user.click(show);
    const label = within(viewer).getByText("Soft face");
    expect(label.parentElement).toHaveStyle({ left: "10%", top: "10%", width: "20%", height: "20%" });
    const hide = screen.getByRole("button", { name: "Hide on image" });
    expect(hide).toHaveAttribute("aria-pressed", "true");
    await user.click(hide);
    expect(within(viewer).queryByText("Soft face")).toBeNull();
  });

  it("waits for the pass of a just-saved image and shows it when it lands", async () => {
    mocks.evaluations.mockResolvedValueOnce({ ...clean(), evaluated: false, checks: [], summary: null });
    renderModal(asset({ created_at: new Date().toISOString() }));
    expect(await screen.findByText(/Checks are queued for this new image/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Run checks" })).toBeNull();
    expect(screen.getByText("Not assessed")).toBeInTheDocument();

    mocks.evaluations.mockResolvedValueOnce(clean());
    act(() => useStore.setState({ assetRevision: 1 }));
    expect(await screen.findByRole("button", { name: /4 checks ran, nothing flagged/ })).toBeInTheDocument();
  });

  it("offers to run checks on an image that never had them", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockResolvedValue({ ...clean(), evaluated: false, checks: [], summary: null });
    mocks.runEvaluations.mockResolvedValue(clean());
    renderModal();
    expect(await screen.findByText("No checks have run on this image.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Run checks" }));
    expect(mocks.runEvaluations).toHaveBeenCalledWith(7);
    expect(await screen.findByRole("button", { name: /4 checks ran/ })).toBeInTheDocument();
  });

  it("says when a check could not run, and why", async () => {
    const user = userEvent.setup();
    const data = clean();
    data.checks[0] = check(
      "faces",
      "unavailable",
      {},
      { message: "face detection could not run: no weights" },
    );
    mocks.evaluations.mockResolvedValue(data);
    renderModal();
    const toggle = await screen.findByRole("button", { name: /Checks/ });
    expect(toggle).toHaveTextContent("3 checks ran, nothing flagged; 1 could not run");
    await user.click(toggle);
    expect(screen.getByText("Could not run")).toBeInTheDocument();
    expect(screen.getByText("This check could not run on this image.")).toBeInTheDocument();
    expect(screen.getByText("Reason: face detection could not run: no weights")).toBeInTheDocument();
  });

  it("says when the checks could not be loaded, and retries", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockRejectedValueOnce(new Error("Can't reach the backend"));
    renderModal();
    expect(
      await screen.findByText(/The checks could not be loaded: Error: Can't reach the backend/),
    ).toBeInTheDocument();
    mocks.evaluations.mockResolvedValueOnce(clean());
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("button", { name: /4 checks ran/ })).toBeInTheDocument();
  });

  it("reruns the checks on request", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.runEvaluations.mockResolvedValue(clean());
    renderModal();
    await user.click(await screen.findByRole("button", { name: "Run checks again" }));
    expect(mocks.runEvaluations).toHaveBeenCalledWith(7);
    expect(await screen.findByRole("button", { name: /4 checks ran, nothing flagged/ })).toBeInTheDocument();
  });

  it("links a near duplicate to a comparison with it", async () => {
    const user = userEvent.setup();
    const data = clean();
    data.checks[3] = check("near_duplicate", "warn", { duplicates: [{ asset_id: 12, distance: 3 }] });
    mocks.evaluations.mockResolvedValue(data);
    mocks.corrections.mockResolvedValue(corrections({ proposals: [], not_proposed: [] }));
    mocks.asset.mockResolvedValue(asset({ id: 12 }));
    renderModal();
    expect(await screen.findByText("Nearly identical to image #12.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Compare with image #12" }));
    expect(mocks.asset).toHaveBeenCalledWith(12);
    expect(await screen.findByTestId("compare")).toHaveTextContent("compare 7 with 12");
  });
});

describe("fixes", () => {
  it("proposes a bounded fix for a measured finding and none for an estimate", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    renderModal();
    const fixes = await screen.findByRole("region", { name: "Fixes" });
    expect(within(fixes).getByText("Soft face")).toBeInTheDocument();
    expect(within(fixes).getByText("2 attempts left")).toBeInTheDocument();
    expect(within(fixes).getByText(/Detail tool\. The detail tool re-renders a face/)).toBeInTheDocument();
    expect(within(fixes).getByText(/every detected face, not only this one/)).toBeInTheDocument();
    expect(within(fixes).getAllByRole("button", { name: "Try this fix" })).toHaveLength(1);
    expect(within(fixes).getByText(/An estimate is never corrected automatically/)).toBeInTheDocument();
  });

  it("never offers a fix for an estimate, even if one is proposed", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.corrections.mockResolvedValue(
      corrections({
        proposals: [proposal({ check: "identity", issue: "warn", tier: "estimate" })],
        not_proposed: [],
      }),
    );
    renderModal();
    await waitFor(() => expect(mocks.corrections).toHaveBeenCalled());
    await act(async () => {});
    expect(screen.queryByRole("button", { name: "Try this fix" })).toBeNull();
  });

  it("runs a fix, follows its job, and reports the confirmed outcome beside the original", async () => {
    const user = userEvent.setup();
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.startCorrection.mockResolvedValue({ job_id: 913, correction: attempt(), attempts_left: 1 });
    mocks.asset.mockResolvedValue(asset({ id: 8, thumb_url: "/files/thumbs/fixed.jpg" }));
    renderModal();
    await user.click(await screen.findByRole("button", { name: "Try this fix" }));
    expect(mocks.startCorrection).toHaveBeenCalledWith(7, "sharpness:soft_face@100,100,200,200");
    const fixes = screen.getByRole("region", { name: "Fixes" });
    expect(within(fixes).getByText("1 attempt left")).toBeInTheDocument();
    expect(within(fixes).getByText("Queued")).toBeInTheDocument();
    expect(within(fixes).queryByRole("button", { name: "Try this fix" })).toBeNull();

    act(() => useStore.setState({ jobs: { 913: job("running", 0.4) } }));
    expect(within(fixes).getByText("Running, 40%")).toBeInTheDocument();

    mocks.corrections.mockResolvedValue(
      corrections({
        proposals: [proposal({ attempts_used: 1, attempts_left: 1 })],
        attempts: [attempt({ outcome: "confirmed", output_asset_id: 8 })],
      }),
    );
    act(() => useStore.setState({ jobs: { 913: job("done", 1) } }));
    expect(
      await within(fixes).findByText("The face now measures above the softness bound."),
    ).toBeInTheDocument();
    expect(await within(fixes).findByAltText("Output of the fix, image #8")).toHaveAttribute(
      "src",
      "/files/thumbs/fixed.jpg",
    );
    expect(within(fixes).getByAltText("Original, image #7")).toBeInTheDocument();
    expect(within(fixes).getByText("1 attempt left")).toBeInTheDocument();
  });

  it("says when the same finding remains", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.asset.mockResolvedValue(asset({ id: 8 }));
    mocks.corrections.mockResolvedValue(
      corrections({
        proposals: [proposal({ attempts_used: 1, attempts_left: 1 })],
        attempts: [attempt({ outcome: "not_confirmed", output_asset_id: 8 })],
      }),
    );
    renderModal();
    expect(await screen.findByText("The same finding remains.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try this fix" })).toBeInTheDocument();
  });

  it("says when a fix failed", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.corrections.mockResolvedValue(
      corrections({
        proposals: [proposal({ attempts_used: 1, attempts_left: 1 })],
        attempts: [attempt({ outcome: "failed" })],
      }),
    );
    renderModal();
    expect(await screen.findByText("The fix did not finish, so nothing was measured.")).toBeInTheDocument();
  });

  it("stops at the limit and shows the server's refusal verbatim", async () => {
    const user = userEvent.setup();
    const { ApiError } = await import("../api/client");
    const refusal =
      "At most 2 fix attempts run per finding per source asset, and 2 have run for " +
      "sharpness:soft_face@100,100,200,200. The finding remains: soft face (Laplacian variance 1.2).";
    mocks.evaluations.mockResolvedValue(flagged());
    mocks.startCorrection.mockRejectedValue(new ApiError(409, { code: "correction_limit" }, refusal));
    renderModal();
    const button = await screen.findByRole("button", { name: "Try this fix" });
    mocks.corrections.mockResolvedValue(
      corrections({
        proposals: [proposal({ attempts_used: 2, attempts_left: 0 })],
        attempts: [
          attempt({ outcome: "not_confirmed" }),
          attempt({ id: 2, attempt: 2, outcome: "not_confirmed" }),
        ],
      }),
    );
    await user.click(button);
    expect(await screen.findByRole("alert")).toHaveTextContent(refusal);
    await waitFor(() => expect(screen.getByText("No attempts left")).toBeInTheDocument());
    expect(screen.queryByRole("button", { name: "Try this fix" })).toBeNull();
    expect(screen.getByRole("alert")).toHaveTextContent(refusal);
  });
});

describe("subscriptions", () => {
  it("does not redraw the viewer while an unrelated job progresses", async () => {
    mocks.evaluations.mockResolvedValue(flagged());
    renderModal();
    await screen.findByRole("region", { name: "Fixes" });
    const before = mocks.viewerRenders;
    for (const progress of [0.1, 0.2, 0.3]) {
      act(() =>
        useStore.setState({
          jobs: { 55: { ...job("running", progress), id: 55 } },
          previews: { 55: `blob:${progress}` },
        }),
      );
    }
    expect(mocks.viewerRenders).toBe(before);
  });
});
