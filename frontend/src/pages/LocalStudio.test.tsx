import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Asset, PlanRequest } from "../api/types";
import { useStore } from "../store/useStore";
import { LocalStudio } from "./LocalStudio";

const mocks = vi.hoisted(() => ({
  targets: vi.fn(),
  preparePlan: vi.fn(),
  submitPlan: vi.fn(),
  importAsset: vi.fn(),
  waitJob: vi.fn(),
  markUsed: vi.fn(),
}));

vi.mock("../api/client", () => ({ api: mocks, isAbort: () => false, markUsed: mocks.markUsed }));

const turbo = {
  resource: "hf:mock/turbo@pinned",
  repo: "mock/turbo",
  operations: ["text_to_image"],
  installed: true,
};
const klein = {
  resource: "hf:mock/klein@pinned",
  repo: "mock/klein",
  operations: ["text_to_image", "edit"],
  installed: true,
};
const wan = {
  resource: "hf:mock/wan@pinned",
  repo: "mock/wan",
  operations: ["text_to_video", "image_to_video"],
  installed: true,
};
const asset = (id: number): Asset => ({
  id,
  kind: "image",
  filename: id === 1 ? "reference.png" : "result.png",
  url: "/files/" + id + ".png",
  thumb_url: "/thumbs/" + id + ".png",
  width: 1024,
  height: 1024,
  job_id: 10,
  generator: "image_local",
  meta: {},
  created_at: "",
  favorite: false,
  rating: 0,
  tags: [],
});

function visit() {
  return render(
    <MemoryRouter>
      <LocalStudio />
    </MemoryRouter>,
  );
}

beforeEach(() => {
  vi.resetAllMocks();
  useStore.setState({ system: null, jobs: {}, assetRevision: 0 });
  mocks.targets.mockResolvedValue({
    local: { models: [turbo, klein] },
    remote: { models: [{ ...turbo, resource: "remote", repo: "remote/gpu" }] },
  });
  mocks.preparePlan.mockImplementation((form: PlanRequest) =>
    Promise.resolve({
      dry_run: true,
      ready: true,
      submittable: true,
      seed: 777,
      plan: {
        hashes: { execution_plan_hash: "reviewed-" + form.operation },
        readiness: { ready: true, submittable: true, blockers: [] },
      },
    }),
  );
  mocks.submitPlan.mockResolvedValue({ job_id: 10 });
  mocks.importAsset.mockResolvedValue(asset(1));
  mocks.waitJob.mockResolvedValue({ settled: true, job: { status: "done" }, assets: [asset(2)] });
});

describe("Local Studio", () => {
  it("opens without a preset or remote model and saves a prompted result", async () => {
    const user = userEvent.setup();
    visit();
    expect(screen.getByRole("heading", { name: "Make an image" })).toBeVisible();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    expect(screen.queryByRole("combobox", { name: "Length" })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /remote\/gpu/ })).not.toBeInTheDocument();
    expect(mocks.preparePlan).not.toHaveBeenCalled();
    expect(mocks.submitPlan).not.toHaveBeenCalled();

    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "A ceramic vase on a desk");
    const generate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    expect(mocks.submitPlan).toHaveBeenCalledWith(
      {
        operation: "text_to_image",
        model: turbo.resource,
        seed: 777,
        prompt: "A ceramic vase on a desk",
        target: "local",
        allow_remote: false,
      },
      "reviewed-text_to_image",
      expect.any(String),
    );
    expect(await screen.findByRole("img", { name: "Generated image" })).toHaveAttribute("src", asset(2).url);
    const download = screen.getByRole("link", { name: "Download image" });
    await user.click(download);
    expect(download).toHaveAttribute("download", "result.png");
    expect(mocks.markUsed).toHaveBeenCalledWith(2);
    expect(screen.getByRole("link", { name: "Open Library" })).toHaveAttribute("href", "/library");
  });

  it("recovers an accepted job after the result check fails without generating again", async () => {
    mocks.waitJob.mockRejectedValueOnce(new Error("Temporary read failure"));
    visit();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    fireEvent.change(screen.getByRole("textbox", { name: "Prompt" }), { target: { value: "Green glass" } });
    const generate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    fireEvent.click(generate);
    await waitFor(() => expect(mocks.waitJob).toHaveBeenCalledWith(10, 0));
    await userEvent.click(screen.getByRole("button", { name: "Refresh result" }));
    expect(await screen.findByRole("img", { name: "Generated image" })).toBeVisible();
    expect(mocks.waitJob.mock.calls).toEqual([
      [10, 0],
      [10, 0],
    ]);
    expect(mocks.submitPlan).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: "Refresh result" })).not.toBeInTheDocument();
  });

  it.each(["success", "failure"])("preserves a newer retry after an older %s", async (outcome) => {
    let finishFirst!: () => void;
    mocks.submitPlan.mockImplementationOnce(
      () =>
        new Promise((resolve, reject) => {
          finishFirst = () =>
            outcome === "success" ? resolve({ job_id: 7 }) : reject(new Error("First response lost"));
        }),
    );
    mocks.submitPlan.mockRejectedValueOnce(new Error("Second response lost"));
    mocks.submitPlan.mockResolvedValueOnce({ job_id: 10, duplicate: true });
    visit();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    const prompt = screen.getByRole("textbox", { name: "Prompt" });
    const generate = screen.getByRole("button", { name: "Generate" });
    for (const value of ["First draft", "Second draft"]) {
      fireEvent.change(prompt, { target: { value } });
      await waitFor(() => expect(generate).toBeEnabled());
      fireEvent.click(generate);
    }
    await screen.findByText("Second response lost");
    await act(async () => finishFirst());
    expect(screen.getByText("Second response lost")).toBeVisible();
    expect(mocks.waitJob).not.toHaveBeenCalled();
    fireEvent.click(generate);
    await screen.findByRole("img", { name: "Generated image" });
    const [first, second, retry] = mocks.submitPlan.mock.calls;
    expect(first[2]).not.toEqual(second[2]);
    expect(retry).toEqual(second);
  });

  it("does not substitute a different model when an uploaded reference is unsupported", async () => {
    const user = userEvent.setup();
    visit();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    await user.upload(
      screen.getByLabelText("Upload image"),
      new File(["png"], "reference.png", {
        type: "image/png",
      }),
    );
    await screen.findByRole("img", { name: "Source image" });
    fireEvent.change(screen.getByRole("textbox", { name: "Prompt" }), {
      target: { value: "Make the shade green" },
    });
    expect(screen.getByText(/Choose a model that supports image references/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(mocks.preparePlan).not.toHaveBeenCalled();

    await user.selectOptions(screen.getByRole("combobox", { name: "Model" }), klein.resource);
    const generate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    expect(mocks.submitPlan).toHaveBeenCalledWith(
      {
        operation: "edit",
        model: klein.resource,
        seed: 777,
        inputs: { images: [1] },
        prompt: "Make the shade green",
        target: "local",
        allow_remote: false,
      },
      "reviewed-edit",
      expect.any(String),
    );
  });

  it("keeps an accepted submission's seed and request ID when checking again after a lost response", async () => {
    let nextSeed = 800;
    mocks.preparePlan.mockImplementation(async (form: PlanRequest) => ({
      dry_run: true,
      ready: true,
      submittable: true,
      seed: form.seed ?? nextSeed++,
      plan: {
        hashes: { execution_plan_hash: "reviewed-text_to_image" },
        readiness: { ready: true, submittable: true, blockers: [] },
      },
    }));
    mocks.submitPlan
      .mockRejectedValueOnce(new Error("Connection lost after submit"))
      .mockResolvedValueOnce({ job_id: 10, job_ids: [10], duplicate: true });
    const user = userEvent.setup();
    visit();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    fireEvent.change(screen.getByRole("textbox", { name: "Prompt" }), {
      target: { value: "A ceramic vase on a desk" },
    });
    const generate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    await screen.findByText("Connection lost after submit");
    const first = mocks.submitPlan.mock.calls[0];

    await user.click(screen.getByRole("button", { name: "Check again" }));
    expect(mocks.submitPlan).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);

    expect(mocks.submitPlan.mock.calls[1]).toEqual(first);
    expect(await screen.findByRole("img", { name: "Generated image" })).toBeVisible();
  });

  it("names a first-use download and does not queue on preview", async () => {
    mocks.targets.mockResolvedValue({ local: { models: [{ ...turbo, installed: false }] } });
    visit();
    await screen.findByRole("option", { name: /mock\/turbo/ });
    await userEvent.type(screen.getByRole("textbox", { name: "Prompt" }), "A blue cup");
    const generate = screen.getByRole("button", { name: "Download model and generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    expect(mocks.submitPlan).not.toHaveBeenCalled();
  });
});

describe("Local clip Studio", () => {
  it("uses the same local plan path, shows saved video, and never substitutes a remote worker", async () => {
    const user = userEvent.setup();
    const clip = { ...asset(3), kind: "video", filename: "clip.mp4", url: "/files/clip.mp4" };
    mocks.targets.mockResolvedValue({
      local: { models: [turbo, wan] },
      remote: { models: [{ ...wan, resource: "remote", repo: "remote/gpu" }] },
    });
    mocks.waitJob.mockResolvedValue({ settled: true, job: { status: "done" }, assets: [clip] });
    visit();
    await user.selectOptions(screen.getByRole("combobox", { name: "Create" }), "video");
    expect(screen.getByRole("heading", { name: "Make a clip" })).toBeVisible();
    await screen.findByRole("option", { name: /mock\/wan/ });
    expect(screen.queryByRole("option", { name: /remote/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /mock\/turbo/ })).not.toBeInTheDocument();

    await user.type(screen.getByRole("textbox", { name: "Prompt" }), "A cloud slowly moves");
    await user.selectOptions(screen.getByRole("combobox", { name: "Length" }), "25");
    await user.selectOptions(screen.getByRole("combobox", { name: "Framing" }), "landscape");
    const generate = screen.getByRole("button", { name: "Generate" });
    await waitFor(() => expect(generate).toBeEnabled());
    expect(mocks.submitPlan).not.toHaveBeenCalled();
    await user.click(generate);
    expect(mocks.submitPlan).toHaveBeenLastCalledWith(
      {
        operation: "text_to_video",
        model: wan.resource,
        seed: 777,
        prompt: "A cloud slowly moves",
        target: "local",
        allow_remote: false,
        settings: { resolution: "480p", num_frames: 25, fps: 24, orientation: "landscape" },
      },
      "reviewed-text_to_video",
      expect.any(String),
    );
    const player = await screen.findByLabelText("Generated clip");
    expect(player).toHaveAttribute("src", clip.url);
    expect(player).toHaveAttribute("controls");
    expect(screen.getByRole("link", { name: "Download clip" })).toHaveAttribute("download", "clip.mp4");

    await user.upload(
      screen.getByLabelText("Upload image"),
      new File(["png"], "reference.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "Source image" });
    expect(screen.queryByRole("combobox", { name: "Framing" })).not.toBeInTheDocument();
    await waitFor(() => expect(generate).toBeEnabled());
    await user.click(generate);
    expect(mocks.submitPlan).toHaveBeenLastCalledWith(
      {
        operation: "image_to_video",
        model: wan.resource,
        seed: 777,
        prompt: "A cloud slowly moves",
        target: "local",
        allow_remote: false,
        inputs: { images: [1] },
        settings: { resolution: "480p", num_frames: 25, fps: 24 },
      },
      "reviewed-image_to_video",
      expect.any(String),
    );
  });

  it("shows unavailable local video honestly even if a remote model exists", async () => {
    mocks.targets.mockResolvedValue({ local: { models: [] }, remote: { models: [wan] } });
    visit();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Create" }), "video");
    expect(await screen.findByText(/No supported local clip model/)).toBeVisible();
    await userEvent.type(screen.getByRole("textbox", { name: "Prompt" }), "A lantern glows");
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(mocks.preparePlan).not.toHaveBeenCalled();
    expect(mocks.submitPlan).not.toHaveBeenCalled();
  });
});
