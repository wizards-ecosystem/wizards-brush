import { act, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job } from "../api/types";

// The real store, driven through its own socket handlers: the events arrive
// exactly as the server sends them and go through the same reducer.
const mocks = vi.hoisted(() => ({
  onEvent: (() => {}) as (e: unknown) => void,
  onFrame: (() => {}) as (f: unknown) => void,
  renders: new Map<number, number>(),
}));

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

vi.mock("../api/client", () => ({
  api: {
    models: () =>
      Promise.resolve([{ id: "image_local", title: "Local", output: "image", default_device: "local" }]),
    presets: () => Promise.resolve({}),
    system: () =>
      Promise.resolve({ local_gpu: { available: true }, remote_gpu: { connected: false, url: "" } }),
    jobs: () => Promise.resolve([job(1, "running", 0.1), job(2, "running", 0.1), job(3, "done", 1)]),
    assets: () => Promise.resolve({ items: [], total: 0 }),
    stats: () => Promise.resolve({}),
    nextPicks: () => Promise.resolve({ lanes: {} }),
    cancel: vi.fn(),
  },
  prepareBrowserSession: () => Promise.resolve(),
  jobSocket: (onEvent: (e: unknown) => void, onFrame: (f: unknown) => void) => {
    mocks.onEvent = onEvent;
    mocks.onFrame = onFrame;
    return { close() {}, onclose: null, onopen: null } as unknown as WebSocket;
  },
}));

// Each row draws its job through ProgressBar; counting its renders per job id
// counts the renders of that row.
vi.mock("../components/ProgressBar", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../components/ProgressBar")>();
  return {
    ...actual,
    ProgressBar: ({ job }: { job: Job }) => {
      mocks.renders.set(job.id, (mocks.renders.get(job.id) ?? 0) + 1);
      return <div>job {job.id}</div>;
    },
  };
});

import { ActivityPopover } from "../components/shell/Activity";
import { Queue } from "../pages/Queue";
import { useStore } from "./useStore";

const progress = (id: number, value: number) =>
  act(() => mocks.onEvent({ type: "job", id, kind: "image_local", status: "running", progress: value }));
const preview = (id: number) =>
  act(() => mocks.onFrame({ type: 1, jobId: id, payload: new Blob([new Uint8Array([1])]) }));

describe("per-job subscriptions", () => {
  beforeAll(async () => {
    globalThis.URL.createObjectURL = () => `blob:${Math.random()}`;
    globalThis.URL.revokeObjectURL = () => {};
    Element.prototype.scrollIntoView = vi.fn();
    await useStore.getState().boot();
  });

  beforeEach(() => mocks.renders.clear());

  it("re-renders only the activity row whose job moved", async () => {
    const trigger = { current: null };
    render(
      <MemoryRouter>
        <ActivityPopover onClose={() => {}} returnFocusTo={trigger} />
      </MemoryRouter>,
    );
    expect(await screen.findByText("job 1")).toBeInTheDocument();
    const before = mocks.renders.get(1);

    for (let step = 1; step <= 10; step += 1) {
      await progress(2, step / 10);
      await preview(2);
    }

    expect(mocks.renders.get(1)).toBe(before);
    // Job 2 drew every progress step and every preview frame.
    expect(mocks.renders.get(2)).toBeGreaterThanOrEqual(20);
  });

  it("re-renders only the ledger row whose job moved", async () => {
    render(
      <MemoryRouter>
        <Queue />
      </MemoryRouter>,
    );
    expect(await screen.findByText("job 3")).toBeInTheDocument();
    const before = { 1: mocks.renders.get(1), 3: mocks.renders.get(3) };

    for (let step = 1; step <= 10; step += 1) {
      await progress(2, step / 10);
      await preview(2);
    }

    expect(mocks.renders.get(1)).toBe(before[1]);
    expect(mocks.renders.get(3)).toBe(before[3]);
    expect(mocks.renders.get(2)).toBeGreaterThanOrEqual(10);
  });
});
