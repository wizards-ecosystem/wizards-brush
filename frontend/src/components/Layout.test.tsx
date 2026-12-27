import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import type { Job, SystemStatus } from "../api/types";
import { useStore } from "../store/useStore";
import { Layout } from "./Layout";
import { NAVIGATION } from "./shell/navigation";

const mocks = vi.hoisted(() => ({ cancel: vi.fn() }));
vi.mock("../api/client", () => ({ api: { cancel: mocks.cancel } }));

const job = (id: number, status: Job["status"], progress = 0): Job => ({
  id,
  kind: "image_local",
  status,
  progress,
  message: "",
  params: {},
  result: {},
  error: "",
  created_at: "2026-12-12T10:00:00Z",
  started_at: null,
  finished_at: null,
});

const system = (over: Partial<SystemStatus["remote_gpu"]> = {}): SystemStatus => ({
  local_gpu: { available: true },
  remote_gpu: { connected: false, url: "https://gpu.example", ...over },
  models: { local_image: "", a100_image: "", video: "" },
});

const renderAt = (path = "/") =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="*" element={<Layout />}>
          <Route path="*" element={<div>page</div>} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );

const keysIn = (shell: string) =>
  Array.from(document.querySelectorAll(`[data-shell="${shell}"] [data-nav-key]`)).map((el) => ({
    key: el.getAttribute("data-nav-key"),
    href: el.getAttribute("href"),
  }));

describe("Shell navigation", () => {
  beforeEach(() => {
    mocks.cancel.mockReset().mockResolvedValue({ ok: true });
    useStore.setState({
      specs: [{ id: "image_local", title: "Local", output: "image", default_device: "local" } as never],
      system: system(),
      jobs: { 1: job(1, "running", 0.4), 2: job(2, "queued"), 3: job(3, "done", 1) },
      previews: {},
      toasts: [],
    });
  });

  it("renders the one navigation definition on the rail and on mobile", () => {
    renderAt();
    const expected = NAVIGATION.map((d) => ({ key: d.key, href: d.to })).sort((a, b) =>
      a.key.localeCompare(b.key),
    );
    const sorted = (list: ReturnType<typeof keysIn>) =>
      [...list].sort((a, b) => (a.key ?? "").localeCompare(b.key ?? ""));
    expect(sorted(keysIn("rail"))).toEqual(expected);
    expect(sorted(keysIn("mobile"))).toEqual(expected);
    // Each destination once per surface: no duplicate, nothing missing.
    expect(new Set(keysIn("mobile").map((k) => k.key)).size).toBe(NAVIGATION.length);
  });

  it("marks the current destination, including pages nested under it", () => {
    renderAt("/create/tools");
    for (const shell of ["rail", "mobile"]) {
      const current = document.querySelectorAll(`[data-shell="${shell}"] [aria-current="page"]`);
      expect(Array.from(current).map((el) => el.getAttribute("data-nav-key"))).toEqual(["workspaces"]);
    }
  });

  it("keeps legacy work out of the primary links and marks it under Workspaces", () => {
    renderAt("/system/queue");
    const [entry] = screen.getAllByRole("link", { name: "Workspaces" });
    expect(entry).toHaveAttribute("aria-current", "page");
    for (const label of ["Characters", "Collections", "Models and hardware"])
      expect(screen.queryByRole("link", { name: label })).not.toBeInTheDocument();
  });

  it("offers a skip link to the main content", () => {
    renderAt();
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#main");
    expect(document.getElementById("main")).toBeInTheDocument();
  });
});

describe("Activity", () => {
  beforeEach(() => {
    mocks.cancel.mockReset().mockResolvedValue({ ok: true });
    useStore.setState({
      specs: [],
      system: system({ url: "" }),
      jobs: { 1: job(1, "running", 0.4), 2: job(2, "queued"), 3: job(3, "done", 1) },
      previews: {},
      toasts: [],
    });
  });

  it("counts running and queued work and lists it with cancel and a way to the ledger", async () => {
    const user = userEvent.setup();
    renderAt();
    const [trigger] = screen.getAllByRole("button", { name: "Activity: 1 running, 1 queued" });
    await user.click(trigger);

    const panel = screen.getByRole("dialog", { name: "Activity" });
    expect(
      within(panel)
        .getAllByRole("progressbar")
        .map((bar) => bar.getAttribute("aria-label")),
    ).toEqual(["Job 1 progress", "Job 2 progress"]);
    await user.click(within(panel).getByRole("button", { name: "Cancel job 2" }));
    expect(mocks.cancel).toHaveBeenCalledWith(2);
    expect(within(panel).getByRole("link", { name: /Open the queue/ })).toHaveAttribute(
      "href",
      "/system/queue",
    );
  });

  it("closes on Escape and returns focus to its trigger", async () => {
    const user = userEvent.setup();
    renderAt();
    const [trigger] = screen.getAllByRole("button", { name: /^Activity:/ });
    await user.click(trigger);
    expect(screen.getByRole("dialog", { name: "Activity" })).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog", { name: "Activity" })).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
    expect(trigger).toHaveAttribute("aria-expanded", "false");
  });

  it("closes when the ledger link is followed", async () => {
    const user = userEvent.setup();
    renderAt();
    await user.click(screen.getAllByRole("button", { name: /^Activity:/ })[0]);
    await user.click(screen.getByRole("link", { name: /Open the queue/ }));
    expect(screen.queryByRole("dialog", { name: "Activity" })).not.toBeInTheDocument();
  });
});
