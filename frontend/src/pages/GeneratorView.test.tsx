import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { GeneratorView } from "./GeneratorView";

const { MockApiError } = vi.hoisted(() => ({
  MockApiError: class MockApiError extends Error {
    field?: string;
    suggestions?: string[];
    constructor(message: string, field?: string, suggestions?: string[]) {
      super(message);
      this.field = field;
      this.suggestions = suggestions;
    }
  },
}));

const mocks = vi.hoisted(() => ({
  createJob: vi.fn(),
  importAsset: vi.fn(),
  history: vi.fn(),
  wildcards: vi.fn(),
  saveRecipe: vi.fn(),
  toast: vi.fn(),
  refreshJobs: vi.fn(),
  refreshPresets: vi.fn(),
  unavailableReason: "",
}));

vi.mock("../api/client", () => ({
  authHeaders: () => ({}),
  ApiError: MockApiError,
  api: {
    createJob: mocks.createJob,
    importAsset: mocks.importAsset,
    history: mocks.history,
    wildcards: mocks.wildcards,
    saveRecipe: mocks.saveRecipe,
    cancel: vi.fn(),
    createPreset: vi.fn(),
  },
}));

vi.mock("../store/useStore", () => ({
  useStore: (select: (state: unknown) => unknown) =>
    select({
      specById: (id: string) =>
        id === "image_local"
          ? {
              id: "image_local",
              kind: "image_local",
              title: "Local Image",
              subtitle: "Local image process",
              output: "image",
              needs_image: false,
              needs_remote: false,
              unavailable_reason: mocks.unavailableReason || undefined,
              controls: [
                { name: "prompt", label: "Prompt", type: "textarea", default: "" },
                { name: "batch", label: "Batch", type: "number", default: 1, min: 1, max: 4 },
                {
                  name: "seed_mode",
                  label: "Batch seed mode",
                  type: "select",
                  default: "increment",
                  options: ["increment", "fixed"],
                  section: "Advanced",
                },
              ],
            }
          : undefined,
      presets: null,
      system: { remote_gpu: { connected: false } },
      jobs: {},
      previews: {},
      assets: [],
      toast: mocks.toast,
      refreshPresets: mocks.refreshPresets,
      refreshJobs: mocks.refreshJobs,
    }),
}));

function renderGenerator() {
  return render(
    <MemoryRouter initialEntries={["/g/image_local"]}>
      <Routes>
        <Route path="/g/:id" element={<GeneratorView />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("GeneratorView workstation", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
    mocks.history.mockResolvedValue([]);
    mocks.wildcards.mockResolvedValue([]);
    mocks.createJob.mockResolvedValue({ job_id: 42, job_ids: [42], group_id: null, duplicate: false });
    mocks.unavailableReason = "";
  });

  it("starts in Compose and switches to Session after keyboard submission", async () => {
    const user = userEvent.setup();
    renderGenerator();

    expect(screen.getByRole("button", { name: "Compose" })).toHaveAttribute("aria-pressed", "true");
    await user.type(screen.getByLabelText("Prompt"), "A careful studio portrait");
    await user.keyboard("{Control>}{Enter}{/Control}");

    await waitFor(() => expect(mocks.createJob).toHaveBeenCalledTimes(1));
    expect(mocks.createJob).toHaveBeenCalledWith({
      kind: "image_local",
      params: { batch: 1, seed_mode: "increment" },
      composition: { subject: "A careful studio portrait", styles: [] },
      request_id: expect.stringMatching(/^[A-Za-z0-9_-]{16,128}$/),
    });
    expect(mocks.importAsset).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Session" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("A clear session canvas")).toBeInTheDocument();
  });

  it("copies the current settings as a POST /api/jobs request", async () => {
    const user = userEvent.setup(); // installs its own clipboard; spy on that one
    const writeText = vi.spyOn(navigator.clipboard, "writeText");
    renderGenerator();
    await user.type(screen.getByLabelText("Prompt"), "A glass teapot");
    await user.click(screen.getByRole("button", { name: "Copy as" }));
    expect(screen.getByRole("menuitem", { name: "MCP call" })).toBeInTheDocument();
    expect(screen.getByRole("menuitem", { name: "OpenAI SDK" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("menuitem", { name: "API request" })).toHaveFocus());
    await user.keyboard("{ArrowDown}");
    expect(screen.getByRole("menuitem", { name: "MCP call" })).toHaveFocus();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("menu", { name: "Copy as" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy as" })).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "Copy as" }));
    await user.click(screen.getByRole("menuitem", { name: "API request" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    const text: string = writeText.mock.calls[0][0];
    expect(text).toContain("curl -X POST http://localhost:3000/api/jobs");
    const body = JSON.parse(text.slice(text.indexOf("-d '") + 4, text.lastIndexOf("'")));
    // Only the generator's own settings: the strict API refuses anything else.
    expect(body).toEqual({
      kind: "image_local",
      params: { prompt: "A glass teapot", batch: 1, seed_mode: "increment" },
    });

    await user.click(screen.getByRole("button", { name: "Copy as" }));
    await user.click(screen.getByRole("menuitem", { name: "OpenAI SDK" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledTimes(2));
    const snippet: string = writeText.mock.calls[1][0];
    expect(snippet).toContain("client.images.generate(");
    expect(snippet).toContain('model="local/turbo"');
    expect(snippet).toContain("A glass teapot");
  });

  it("keeps the sticky submission action and exposes validation state", () => {
    renderGenerator();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    expect(screen.getByText("Ctrl / ⌘ + Enter")).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Session results" })).toBeInTheDocument();
  });

  it("admits only one request from a same-frame double click", async () => {
    let finish!: (value: { job_id: number; job_ids: number[] }) => void;
    mocks.createJob.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    const user = userEvent.setup();
    renderGenerator();
    await user.dblClick(screen.getByRole("button", { name: "Generate" }));
    expect(mocks.createJob).toHaveBeenCalledTimes(1);
    finish({ job_id: 42, job_ids: [42] });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
  });

  it("explains and blocks a generator whose live capability probe failed", () => {
    mocks.unavailableReason = "No CUDA GPU was detected. Connect Remote GPU instead.";
    renderGenerator();

    expect(screen.getByText("No CUDA GPU was detected. Connect Remote GPU instead.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save as recipe" })).toBeEnabled();
  });

  it("saves the current form as a recipe and exposes the prompt by default", async () => {
    const user = userEvent.setup();
    mocks.saveRecipe.mockResolvedValue({
      id: 4,
      name: "Studio cup",
      slug: "studio-cup",
      description: "",
      kind: "image_local",
      fields: [],
      input_schema: {},
      client: "ui",
      created_at: "",
      updated_at: "",
      params: {},
      inputs: { images: [], mask: null, last_frame: null },
    });
    renderGenerator();
    await user.type(screen.getByLabelText("Prompt"), "A ceramic cup");
    await user.click(screen.getByRole("button", { name: "Save as recipe" }));
    expect(screen.getByRole("dialog", { name: "Save as recipe" })).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: /Prompt/ })).toBeChecked();
    await user.type(screen.getByLabelText("Name"), "Studio cup");
    await user.click(screen.getByRole("button", { name: "Save recipe" }));
    await waitFor(() =>
      expect(mocks.saveRecipe).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "Studio cup",
          kind: "image_local",
          expose: ["prompt"],
          params: expect.objectContaining({ prompt: "A ceramic cup", batch: 1 }),
        }),
      ),
    );
    expect(mocks.toast).toHaveBeenCalledWith("Saved recipe Studio cup", "success");
  });

  it("shows a refusal beside the control it names and clears it on change", async () => {
    mocks.createJob.mockRejectedValueOnce(
      new MockApiError("batch 4 is more than this machine runs in one job; the most is 2", "batch", [
        "Use batch 2 or less.",
      ]),
    );
    const user = userEvent.setup();
    renderGenerator();
    await user.type(screen.getByLabelText("Prompt"), "A cup");
    await user.click(screen.getByRole("button", { name: "Generate" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("the most is 2 Use batch 2 or less.");
    expect(alert.closest("fieldset")).toContainElement(screen.getByLabelText("Batch"));
    expect(mocks.toast).not.toHaveBeenCalled();
    await user.clear(screen.getByLabelText("Batch"));
    await user.type(screen.getByLabelText("Batch"), "2");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("opens Full controls and Advanced to show a refused advanced setting", async () => {
    mocks.createJob.mockRejectedValueOnce(
      new MockApiError("seed_mode must be one of increment, fixed", "seed_mode"),
    );
    const user = userEvent.setup();
    renderGenerator();
    await user.click(screen.getByRole("button", { name: "Generate" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("seed_mode must be one of");
    expect(screen.getByLabelText("Batch seed mode")).toBeInTheDocument();
  });

  it("puts a refusal that names no control above Generate", async () => {
    mocks.createJob.mockRejectedValueOnce(new MockApiError("The Remote GPU is not connected", "kind"));
    const user = userEvent.setup();
    renderGenerator();
    await user.click(screen.getByRole("button", { name: "Generate" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The Remote GPU is not connected");
    expect(mocks.toast).toHaveBeenCalledWith("Failed: Error: The Remote GPU is not connected", "error");
  });

  it("clears legacy prompt drafts without touching unrelated preferences", () => {
    localStorage.setItem("gen-draft-image_local", JSON.stringify({ prompt: "old private prompt" }));
    localStorage.setItem("gen-control-depth", "full");

    renderGenerator();

    expect(screen.getByLabelText("Prompt")).toHaveValue("");
    expect(localStorage.getItem("gen-draft-image_local")).toBeNull();
    expect(localStorage.getItem("gen-control-depth")).toBe("full");
  });
});
