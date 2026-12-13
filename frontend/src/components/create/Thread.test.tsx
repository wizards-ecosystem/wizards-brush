import { act, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job, TurnSummary, TurnView } from "../../api/types";

// The real store, driven through its own socket handlers, as in store/selectors.test.
const mocks = vi.hoisted(() => ({
  onEvent: (() => {}) as (e: unknown) => void,
  onFrame: (() => {}) as (f: unknown) => void,
  renders: new Map<number, number>(),
  turns: new Map<number, unknown>(),
  turn: vi.fn(),
}));

const job = (id: number, status: Job["status"], progress = 0): Job => ({
  id,
  kind: "image_edit_local",
  status,
  progress,
  message: "",
  params: { batch: 2 },
  result: {},
  error: "",
  created_at: "2026-12-12T10:00:00Z",
  started_at: null,
  finished_at: null,
});

vi.mock("../../api/client", () => ({
  api: {
    models: () => Promise.resolve([]),
    presets: () => Promise.resolve({}),
    system: () =>
      Promise.resolve({ local_gpu: { available: true }, remote_gpu: { connected: false, url: "" } }),
    jobs: () => Promise.resolve([job(1, "running", 0.1), job(2, "running", 0.1)]),
    assets: () => Promise.resolve({ items: [], total: 0 }),
    stats: () => Promise.resolve({}),
    asset: () => new Promise(() => {}),
    turn: mocks.turn,
  },
  prepareBrowserSession: () => Promise.resolve(),
  jobSocket: (onEvent: (e: unknown) => void, onFrame: (f: unknown) => void) => {
    mocks.onEvent = onEvent;
    mocks.onFrame = onFrame;
    return { close() {}, onclose: null, onopen: null } as unknown as WebSocket;
  },
}));

// HowMade renders once per render of its turn, so its renders count the turn's.
vi.mock("./HowMade", () => ({
  HowMade: ({ view }: { view: TurnView }) => {
    mocks.renders.set(view.id, (mocks.renders.get(view.id) ?? 0) + 1);
    return null;
  },
}));

import { useStore } from "../../store/useStore";
import { Thread } from "./Thread";
import type { TurnHandlers } from "./TurnCard";
import { WorkspaceContext } from "./workspace";

const view = (id: number, patch: Partial<TurnView> = {}): TurnView => ({
  id,
  session_id: 5,
  parent_id: id === 1 ? null : id - 1,
  text: `turn ${id}`,
  intent: { operation: "generate", count: 2, keep: [], references: {} },
  state: { references: {}, settings: { aspect: "3:4" } },
  group_id: `turn-${id}`,
  status: "running",
  jobs: [job(id, "running", 0.1)],
  outputs: [],
  selected: [],
  missing: [],
  children: id === 1 ? [2] : [],
  client: "ui",
  created_at: "2026-12-12T10:00:00",
  ...patch,
});

const summaries: TurnSummary[] = [1, 2].map((id) => ({
  id,
  parent_id: id === 1 ? null : 1,
  text: `turn ${id}`,
  operation: "generate",
  status: "running",
  jobs: 1,
  selected: [],
  children: id === 1 ? [2] : [],
  created_at: "",
}));

const handlers: TurnHandlers = {
  actions: { onOpen() {}, onSelect() {}, onEdit() {}, onVariations() {}, onSelectIn() {} },
  onSwitchBranch() {},
  onContinueFrom() {},
  onRetry() {},
};

function renderThread() {
  return render(
    <MemoryRouter>
      <WorkspaceContext.Provider value={{ turns: new Map(), sets: new Map() }}>
        <Thread sessionId={5} turns={summaries} path={summaries} composerParentId={2} handlers={handlers} />
      </WorkspaceContext.Provider>
    </MemoryRouter>,
  );
}

const photo = (id: number, job_id: number) => ({
  id,
  kind: "image",
  url: `/files/${id}.png`,
  thumb_url: `/thumbs/${id}.png`,
  width: 768,
  height: 1024,
  job_id,
});

describe("the thread", () => {
  beforeAll(async () => {
    globalThis.URL.createObjectURL = () => `blob:${Math.random()}`;
    globalThis.URL.revokeObjectURL = () => {};
    await useStore.getState().boot();
  });

  beforeEach(() => {
    mocks.renders.clear();
    mocks.turns.clear();
    mocks.turns.set(1, view(1));
    mocks.turns.set(2, view(2));
    mocks.turn.mockImplementation((_s: number, id: number) => Promise.resolve(mocks.turns.get(id)));
  });

  it("re-renders only the turn whose job moved, never the others", async () => {
    renderThread();
    expect(await screen.findAllByTestId("pending-result")).toHaveLength(4);
    const before = { 1: mocks.renders.get(1), 2: mocks.renders.get(2) };

    for (let step = 1; step <= 10; step += 1) {
      await act(async () =>
        mocks.onEvent({
          type: "job",
          id: 2,
          kind: "image_edit_local",
          status: "running",
          progress: step / 10,
        }),
      );
      await act(async () => mocks.onFrame({ type: 1, jobId: 2, payload: new Blob([new Uint8Array([1])]) }));
    }

    expect(mocks.renders.get(1)).toBe(before[1]);
    expect(mocks.renders.get(2)).toBe(before[2]);
    const second = screen.getByRole("article", { name: "Turn: turn 2" });
    expect(within(second).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");
  });

  it("fills a turn's reserved tiles in place as its assets are announced", async () => {
    renderThread();
    const second = await screen.findByRole("article", { name: "Turn: turn 2" });
    expect(await within(second).findAllByTestId("pending-result")).toHaveLength(2);

    mocks.turns.set(2, view(2, { outputs: [photo(60, 2)] as TurnView["outputs"] }));
    await act(async () => mocks.onEvent({ type: "asset", job_id: 2 }));

    expect(await within(second).findByRole("button", { name: "Open image 1" })).toBeInTheDocument();
    expect(within(second).getAllByTestId("pending-result")).toHaveLength(1);
    expect(within(second).getByTestId("result")).toHaveStyle({ aspectRatio: String(3 / 4) });
  });

  it("says in words what a first model load is doing", async () => {
    renderThread();
    const first = await screen.findByRole("article", { name: "Turn: turn 1" });
    await within(first).findAllByTestId("pending-result");
    await act(async () =>
      mocks.onEvent({
        type: "model_load",
        id: 1,
        kind: "image_edit_local",
        stage: "downloading",
        detail: "FLUX.2 klein, 4 of 8 GB",
        beat: false,
        hint: "Only the first use downloads it.",
      }),
    );
    expect(within(first).getByText("Downloading weights: FLUX.2 klein, 4 of 8 GB")).toBeInTheDocument();
    expect(within(first).getByText("Only the first use downloads it.")).toBeInTheDocument();
  });
});
