import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Asset, SessionRead, TurnSummary, TurnView } from "../api/types";
import { characterHandoffState } from "../lib/characterHandoff";
import { useStore } from "../store/useStore";
import { Create } from "./Create";

const mocks = vi.hoisted(() => ({
  sessions: vi.fn(),
  session: vi.fn(),
  createSession: vi.fn(),
  updateSession: vi.fn(),
  turn: vi.fn(),
  createTurn: vi.fn(),
  dryRunTurn: vi.fn(),
  setTurnSelection: vi.fn(),
  referenceSets: vi.fn(),
  targets: vi.fn(),
}));

vi.mock("../api/client", () => ({
  isAbort: (e: unknown) => (e as { name?: string } | null)?.name === "AbortError",
  api: { ...mocks, asset: vi.fn(() => new Promise(() => {})) },
}));

vi.mock("../components/AssetModal", () => ({
  AssetModal: ({ asset }: { asset: { id: number } }) => <div role="dialog">viewing {asset.id}</div>,
}));

const refused = (status: number, field: string, message: string) =>
  Object.assign(new Error(message), { status, field });

const wren = {
  id: 1,
  name: "Wren",
  kind: "character",
  head_revision: 1,
  archived: false,
  description: "",
  roles: [],
  representatives: [1],
  updated_at: "",
};
const cape = { ...wren, id: 2, name: "Rain cape", kind: "outfit", representatives: [4] };

const photo = (id: number, job_id = 1): Asset => ({
  id,
  kind: "image",
  filename: `${id}.png`,
  url: `/files/${id}.png`,
  thumb_url: `/thumbs/${id}.png`,
  width: 768,
  height: 1024,
  job_id,
  generator: "image_edit_local",
  meta: {},
  created_at: "",
  favorite: false,
  rating: 0,
  tags: [],
});

const carried = {
  references: { identity: { reference_set: 1, revision: 1 }, outfit: { reference_set: 2, revision: 1 } },
  settings: {},
};

function view(id: number, patch: Partial<TurnView> = {}): TurnView {
  return {
    id,
    session_id: 5,
    parent_id: null,
    text: `turn ${id}`,
    intent: {
      operation: "generate",
      target: null,
      mask: null,
      count: 1,
      keep: [],
      references: {},
      prompt: "",
      notes: "",
    },
    state: carried,
    group_id: `turn-${id}`,
    status: "done",
    jobs: [
      {
        id,
        kind: "image_edit_local",
        status: "done",
        progress: 1,
        message: "",
        params: {},
        result: {},
        error: "",
        created_at: "",
        started_at: null,
        finished_at: null,
        model_key: "black-forest-labs/FLUX.2-klein-4B",
      },
    ],
    outputs: [],
    selected: [],
    missing: [],
    children: [],
    client: "ui",
    created_at: "2026-12-12T10:00:00",
    ...patch,
  };
}

const summary = (v: TurnView): TurnSummary => ({
  id: v.id,
  parent_id: v.parent_id,
  text: v.text,
  operation: v.intent.operation,
  status: v.status,
  jobs: v.jobs.length,
  selected: v.selected,
  children: v.children,
  created_at: v.created_at,
});

const read = (views: TurnView[], head: number | null, title = "Wren in Rain cape"): SessionRead => ({
  id: 5,
  title,
  head_turn_id: head,
  archived: false,
  client: "ui",
  created_at: "2026-12-12T10:00:00",
  updated_at: "2026-12-12T10:00:00",
  turns: views.map(summary),
});

const listItem = { ...read([], null), turn_count: 0, cover: null };

function serve(views: TurnView[], head: number | null) {
  mocks.sessions.mockResolvedValue({ sessions: [listItem], next_offset: null });
  mocks.session.mockResolvedValue(read(views, head));
  mocks.turn.mockImplementation((_s: number, id: number) => {
    const found = views.find((v) => v.id === id);
    return found ? Promise.resolve(found) : Promise.reject(new Error("no turn"));
  });
}

function Where() {
  const { pathname, search, state } = useLocation();
  return (
    <div data-testid="where" data-state={JSON.stringify(state ?? null)}>
      {pathname + search}
    </div>
  );
}

function renderAt(entry: string | { pathname: string; search?: string; state: unknown }) {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <Routes>
        <Route path="/create/conversations" element={<Create />} />
      </Routes>
      <Where />
    </MemoryRouter>,
  );
}

const composer = () => screen.getByRole("form", { name: "Compose" });
const textbox = () => screen.getByRole("textbox", { name: "Describe the image" });

beforeEach(() => {
  vi.clearAllMocks();
  localStorage.clear();
  useStore.setState({
    specs: [
      {
        id: "image_edit_local",
        kind: "image_edit_local",
        title: "FLUX.2 klein",
        subtitle: "",
        output: "image",
        needs_image: false,
        default_device: "local",
        controls: [
          {
            name: "aspect",
            label: "Aspect ratio",
            type: "aspect",
            default: "1:1",
            options: ["1:1", "3:4", "Custom"],
          },
        ],
      },
    ],
    system: null,
    jobs: {},
  });
  mocks.referenceSets.mockImplementation((_archived: boolean, kind?: string) =>
    Promise.resolve(kind === "character" ? [wren] : kind === "outfit" ? [cape] : [wren, cape]),
  );
  mocks.targets.mockResolvedValue({
    local: { models: [{ role: "image", repo: "klein" }] },
    remote: { connected: false, models: [] },
  });
  mocks.dryRunTurn.mockImplementation(() => new Promise(() => {}));
  mocks.createSession.mockResolvedValue(read([], null));
  mocks.updateSession.mockImplementation((_id: number, changes: { head_turn_id?: number }) =>
    Promise.resolve({ ...read([], null), head_turn_id: changes.head_turn_id ?? null }),
  );
});

describe("starting a conversation", () => {
  it("invites a first description and offers saved characters as one-click starts", async () => {
    mocks.sessions.mockResolvedValue({ sessions: [], next_offset: null });
    mocks.session.mockResolvedValue(read([], null, "Wren"));
    renderAt("/create/conversations");

    expect(await screen.findByText("Describe an image to begin")).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "Wren" }));

    await waitFor(() => expect(mocks.createSession).toHaveBeenCalledWith("Wren"));
    expect(await within(composer()).findByRole("button", { name: /Character: Wren/ })).toBeInTheDocument();
    expect(screen.getByTestId("where")).toHaveTextContent("/create/conversations?session=5");
  });

  it("shows a character's portrait on its start card when no representative is chosen", async () => {
    mocks.sessions.mockResolvedValue({ sessions: [], next_offset: null });
    mocks.referenceSets.mockResolvedValue([{ ...wren, representatives: [], portrait_asset_id: 7 }]);
    useStore.setState({ assets: [photo(7)] });
    renderAt("/create/conversations");

    const card = await screen.findByRole("button", { name: "Wren" });
    expect(card.querySelector("img")).toHaveAttribute("src", "/thumbs/7.png");
  });

  it("takes the Characters hand-off once: a new conversation with the character and outfit bound", async () => {
    serve([], null);
    renderAt({
      pathname: "/create/conversations",
      state: characterHandoffState(
        { id: 1, revision: 1, name: "Wren" },
        { id: 2, revision: 1, name: "Rain cape" },
      ),
    });

    await waitFor(() => expect(mocks.createSession).toHaveBeenCalledWith("Wren in Rain cape"));
    await waitFor(() =>
      expect(screen.getByTestId("where")).toHaveTextContent("/create/conversations?session=5"),
    );
    expect(screen.getByTestId("where")).toHaveAttribute("data-state", "null");
    expect(await within(composer()).findByRole("button", { name: /Character: Wren/ })).toBeInTheDocument();
    expect(within(composer()).getByRole("button", { name: /Outfit: Rain cape/ })).toBeInTheDocument();
    expect(mocks.createSession).toHaveBeenCalledTimes(1);

    const made = view(1, { text: "A woman reading in a sunlit cafe, film photograph", status: "queued" });
    mocks.createTurn.mockResolvedValue(made);
    serve([made], 1);
    await userEvent.type(textbox(), "A woman reading in a sunlit cafe, film photograph{Enter}");

    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalledTimes(1));
    const [sid, body] = mocks.createTurn.mock.calls[0];
    expect(sid).toBe(5);
    expect(body).toEqual({
      parent_id: null,
      text: "A woman reading in a sunlit cafe, film photograph",
      intent: {
        operation: "generate",
        count: 1,
        keep: [],
        references: {
          identity: { reference_set: 1, revision: 1 },
          outfit: { reference_set: 2, revision: 1 },
        },
      },
      state: { references: {}, settings: {} },
      request_id: expect.stringMatching(/^[A-Za-z0-9_-]{16,128}$/),
    });
  });
});

describe("a turn", () => {
  it("renders what it made and how it was made, in words", async () => {
    const turn = view(1, {
      text: "A woman reading in a sunlit cafe, film photograph",
      outputs: [photo(6)],
      compiled: {
        jobs: [{ kind: "image_edit_local", params: { prompt: "A woman reading" }, inputs: {} }],
        backend: "local",
        backend_reason: "No backend was asked for, and the local GPU can run image_edit_local.",
        prompt: { text: "A woman reading in a sunlit cafe, film photograph", source: "text" },
        reference_plan: [
          { index: 1, role: "identity", asset_id: 1, reference_set: 1, revision: 1 },
          { index: 2, role: "outfit", asset_id: 4, reference_set: 2, revision: 1 },
        ],
        model_prompt: "A woman reading in a sunlit cafe, film photograph. Use the person from image 1.",
        decisions: [
          {
            code: "generate_with_references",
            message: "Identity and outfit are bound, so the reference edit model makes the image.",
          },
        ],
        unused: [{ reason: "image_edit_local has no quality setting.", field: "state.settings.quality" }],
      },
    });
    serve([turn], 1);
    renderAt("/create/conversations?session=5");

    const article = await screen.findByRole("article", { name: /A woman reading/ });
    expect(await within(article).findByRole("button", { name: "Open image 1" })).toBeInTheDocument();
    expect(within(article).getByText("Wren")).toBeInTheDocument();

    fireEvent.click(within(article).getByText("How this was made"));
    const how = await within(article).findByTestId("how-made");
    expect(how).toHaveTextContent(
      "1 image on this computer with FLUX.2 klein, using 1 picture of Wren and 1 of Rain cape.",
    );
    expect(how).toHaveTextContent("No backend was asked for, and the local GPU can run image_edit_local.");
    expect(how).toHaveTextContent("FLUX.2-klein-4B");
    expect(how).toHaveTextContent("Use the person from image 1.");
    expect(how).not.toHaveTextContent(/as written/i);
    expect(how).toHaveTextContent("Identity and outfit are bound");
    expect(how).toHaveTextContent("image_edit_local has no quality setting.");
    expect(within(how).getByRole("img", { name: "Image 1: Character, Wren" })).toBeInTheDocument();
    expect(how.textContent).not.toContain("{");
  });

  it("says in words why it failed or was interrupted, and that its image is in the trash", async () => {
    const failed = view(1, {
      status: "canceled",
      intent: { ...view(1).intent, operation: "edit", target: 41 },
      missing: [41],
      jobs: [{ ...view(1).jobs[0], status: "canceled", message: "interrupted by restart" }],
    });
    serve([failed], 1);
    mocks.createTurn.mockResolvedValue(view(2));
    renderAt("/create/conversations?session=5");

    const problems = await screen.findByTestId("turn-problems");
    expect(problems).toHaveTextContent("Interrupted when the app restarted.");
    expect(problems).toHaveTextContent("The image this turn acted on is now in the trash.");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalled());
    expect(mocks.createTurn.mock.calls[0][1]).toMatchObject({ parent_id: null, text: "turn 1" });
  });
});

describe("acting on an image", () => {
  it("is reachable from the keyboard: select, edit, and six more of the same character and outfit", async () => {
    const turn = view(1, { outputs: [photo(6)] });
    serve([turn], 1);
    mocks.setTurnSelection.mockResolvedValue({ ...turn, selected: [6] });
    renderAt("/create/conversations?session=5");
    const article = await screen.findByRole("article", { name: /turn 1/ });

    const select = await within(article).findByRole("button", { name: "Select" });
    select.focus();
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(mocks.setTurnSelection).toHaveBeenCalledWith(5, 1, [6]));
    expect(
      await within(article).findByRole("button", { name: "Open image 1, selected" }),
    ).toBeInTheDocument();

    within(article).getByRole("button", { name: "Edit this" }).focus();
    await userEvent.keyboard("{Enter}");
    const mode = within(composer()).getByRole("group", { name: "What to do with this image" });
    expect(within(mode).getByRole("button", { name: "Edit" })).toHaveAttribute("aria-pressed", "true");
    expect(textbox()).toHaveFocus();
    expect(within(composer()).queryByText(/References and settings carry over/)).not.toBeInTheDocument();

    within(article).getByRole("button", { name: "More like this" }).focus();
    await userEvent.keyboard("{Enter}");
    expect(within(mode).getByRole("button", { name: "Variations" })).toHaveAttribute("aria-pressed", "true");
    const keep = within(composer()).getByRole("group", { name: "Keep from this image" });
    expect(within(keep).getByRole("button", { name: "Character" })).toHaveAttribute("aria-pressed", "true");
    expect(within(keep).getByRole("button", { name: "Outfit" })).toHaveAttribute("aria-pressed", "true");
    expect(within(keep).getByRole("button", { name: "Pose" })).toHaveAttribute("aria-pressed", "false");

    const more = within(composer()).getByRole("button", { name: "More images" });
    for (let i = 0; i < 5; i += 1) await userEvent.click(more);
    mocks.createTurn.mockResolvedValue(view(2, { parent_id: 1 }));
    await userEvent.type(textbox(), "Keep the same character and outfit. Give me six more photographs");
    await userEvent.keyboard("{Shift>}{Enter}{/Shift}");
    expect(mocks.createTurn).not.toHaveBeenCalled();
    await userEvent.keyboard("{Backspace}{Enter}");

    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalledTimes(1));
    expect(mocks.createTurn.mock.calls[0][1]).toEqual({
      parent_id: 1,
      text: "Keep the same character and outfit. Give me six more photographs",
      intent: { operation: "variations", target: 6, count: 6, keep: ["identity", "outfit"], references: {} },
      state: { references: {}, settings: {} },
      request_id: expect.any(String),
    });
  });

  it("shows a dry run's refusal beside the control it concerns, before Send", async () => {
    serve([view(1)], 1);
    mocks.dryRunTurn.mockRejectedValue(
      refused(400, "intent.references.outfit", "The outfit set has no pictures."),
    );
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });

    await userEvent.type(textbox(), "in the rain");
    const alert = await within(composer()).findByText(
      "The outfit set has no pictures.",
      {},
      { timeout: 3000 },
    );
    const chip = within(composer()).getByRole("button", { name: /Outfit: Rain cape/ });
    expect(chip).toHaveAttribute("aria-describedby", alert.id);
    expect(mocks.dryRunTurn.mock.calls[mocks.dryRunTurn.mock.calls.length - 1][1]).toMatchObject({
      parent_id: 1,
      text: "in the rain",
    });
    expect(within(composer()).getByTestId("plan-line")).not.toHaveTextContent("The outfit set");
  });

  it("puts a refusal about the references as a whole beside the references", async () => {
    serve([view(1)], 1);
    mocks.dryRunTurn.mockRejectedValue(
      refused(400, "state.references", "The edit model takes at most 3 images and this request needs 5."),
    );
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });

    await userEvent.type(textbox(), "in the rain");
    const alert = await within(composer()).findByText(/takes at most 3 images/, {}, { timeout: 3000 });
    const add = within(composer()).getByRole("button", { name: "Add reference" });
    expect(add).toHaveAttribute("aria-describedby", alert.id);
  });

  it("shows the dry run's plan as one quiet line", async () => {
    serve([view(1)], 1);
    mocks.dryRunTurn.mockResolvedValue({
      dry_run: true,
      state: carried,
      compiled: {
        jobs: [{ kind: "image_edit_local", params: { batch: 6 }, inputs: {} }],
        backend: "local",
        backend_reason: "",
        prompt: { text: "x", source: "target" },
        reference_plan: [{ index: 1, role: "identity", asset_id: 1, reference_set: 1, revision: 1 }],
        decisions: [],
        unused: [],
      },
    });
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.type(textbox(), "six more");
    expect(
      await within(composer()).findByText(
        "6 images on this computer with FLUX.2 klein, using 1 picture of Wren, reusing the prompt that made the chosen image.",
        {},
        { timeout: 3000 },
      ),
    ).toBeInTheDocument();
  });

  it("rebinds the saved character to the visible revision and replaces an inherited subset", async () => {
    const parent = view(1, {
      state: {
        ...carried,
        references: {
          ...carried.references,
          identity: { reference_set: 1, revision: 1, asset_ids: [1] },
        },
      },
    });
    serve([parent], 1);
    mocks.referenceSets.mockImplementation((_archived: boolean, kind?: string) =>
      Promise.resolve(kind === "character" ? [{ ...wren, head_revision: 2 }] : [wren, cape]),
    );
    mocks.createTurn.mockResolvedValue(view(2, { parent_id: 1 }));
    renderAt("/create/conversations?session=5");

    await userEvent.click(
      await within(composer()).findByRole("button", { name: /^Character: Wren.*Replace$/ }),
    );
    await userEvent.click(await within(screen.getByRole("dialog")).findByRole("button", { name: "Wren" }));
    await userEvent.type(textbox(), "Seated reading at the same cafe");
    await userEvent.click(within(composer()).getByRole("button", { name: "Send" }));
    await waitFor(() =>
      expect(mocks.createTurn.mock.calls[0][1].intent.references).toEqual({
        identity: { reference_set: 1, revision: 2 },
      }),
    );
  });

  it("does not send a revised plan until the person sees it and chooses Send again", async () => {
    const compiled = (hash: string, model_prompt: string) => ({
      jobs: [{ kind: "image_edit_local", params: {}, inputs: {} }],
      backend: "local",
      backend_reason: "",
      model_prompt,
      decisions: [],
      unused: [],
      execution_plan_hash: hash,
    });
    serve([view(1)], 1);
    mocks.dryRunTurn.mockResolvedValue({
      dry_run: true,
      state: carried,
      compiled: compiled("old-plan", "Use the green wool coat."),
    });
    mocks.createTurn
      .mockRejectedValueOnce(
        Object.assign(new Error("The rendering plan changed. Nothing was queued."), {
          status: 409,
          code: "plan_stale",
          field: "expected_plan_hash",
          state: { compiled: compiled("new-plan", "Use the gray linen jacket.") },
        }),
      )
      .mockResolvedValueOnce(view(2, { parent_id: 1 }));
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });

    fireEvent.change(textbox(), { target: { value: "Seated reading at the same cafe" } });
    const plan = within(composer()).getByTestId("plan-line");
    await userEvent.click(await within(plan).findByText("Planned prompt"));
    expect(await within(plan).findByText("Use the green wool coat.")).toBeVisible();
    await userEvent.click(within(composer()).getByRole("button", { name: "Send" }));

    expect(await within(plan).findByRole("alert")).toHaveTextContent("Nothing was queued");
    expect(within(plan).getByText("Use the gray linen jacket.")).toBeVisible();
    expect(mocks.createTurn).toHaveBeenCalledTimes(1);
    expect(mocks.createTurn.mock.calls[0][1].expected_plan_hash).toBe("old-plan");
    expect(textbox()).toHaveValue("Seated reading at the same cafe");

    await userEvent.click(within(composer()).getByRole("button", { name: "Send" }));
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalledTimes(2));
    expect(mocks.createTurn.mock.calls[1][1].expected_plan_hash).toBe("new-plan");
  });

  it("previews the first planned prompt, resolved model and reference order only for the current draft", async () => {
    serve([view(1)], 1);
    const prompt = "At dusk. Use the person from image 1 and the coat from image 2.";
    mocks.dryRunTurn.mockResolvedValueOnce({
      dry_run: true,
      state: carried,
      compiled: {
        jobs: [{ kind: "image_edit_local", params: {}, inputs: {} }],
        job_count: 2,
        execution: [{ model: "studio/Portrait-4B" }, { model: "studio/Portrait-4B" }],
        backend: "local",
        backend_reason: "",
        prompt: { text: "At {dusk|dawn}", source: "text" },
        model_prompt: prompt,
        reference_plan: [
          { index: 2, role: "outfit", asset_id: 4, reference_set: 2 },
          { index: 1, role: "identity", asset_id: 1, reference_set: 1 },
        ],
        reference_skipped: [{ role: "identity", asset_id: 7, reason: "missing" }],
        decisions: [],
        unused: [],
      },
    });
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    fireEvent.change(textbox(), { target: { value: "At {dusk|dawn}" } });
    const plan = within(within(composer()).getByTestId("plan-line"));
    const expand = await plan.findByText("Planned prompt", {}, { timeout: 3000 });
    expect(plan.queryByText(prompt)).not.toBeInTheDocument();
    await userEvent.click(expand);
    expect(await plan.findByText(prompt)).toBeVisible();
    expect(plan.getByText(/first job/i)).toBeVisible();
    expect(plan.getByText("studio/Portrait-4B")).toBeVisible();
    expect(plan.getAllByRole("img")).toEqual([
      plan.getByRole("img", { name: "Image 1: Character, Wren" }),
      plan.getByRole("img", { name: "Image 2: Outfit, Rain cape" }),
    ]);
    expect(plan.getByText(/Skipped.*7.*missing/)).toBeVisible();
    await userEvent.type(textbox(), " again");
    expect(plan.queryByText(prompt)).not.toBeInTheDocument();
    expect(mocks.createTurn).not.toHaveBeenCalled();
  });
});

describe("branches", () => {
  const tree = () => {
    const first = view(1, { children: [2, 3] });
    const second = view(2, { parent_id: 1, text: "older idea" });
    const third = view(3, { parent_id: 1, text: "newer idea" });
    return [first, second, third];
  };

  it("switches to a sibling's branch by moving the head", async () => {
    serve(tree(), 3);
    renderAt("/create/conversations?session=5");
    const newest = await screen.findByRole("article", { name: /newer idea/ });
    expect(within(newest).getByText("2 of 2")).toBeInTheDocument();
    expect(screen.queryByRole("article", { name: /older idea/ })).not.toBeInTheDocument();

    await userEvent.click(within(newest).getByRole("button", { name: "Previous version" }));
    await waitFor(() => expect(mocks.updateSession).toHaveBeenCalledWith(5, { head_turn_id: 2 }));
  });

  it("continues from an earlier turn", async () => {
    serve(tree(), 3);
    mocks.createTurn.mockResolvedValue(view(4, { parent_id: 1 }));
    renderAt("/create/conversations?session=5");
    const first = await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.click(within(first).getByRole("button", { name: "Continue from here" }));
    expect(within(composer()).getByText(/Continuing from an earlier turn: turn 1/)).toBeInTheDocument();
    expect(within(first).getByText("Continuing from here")).toBeInTheDocument();
    expect(textbox()).toHaveAccessibleDescription(
      /References and settings carry over.*previous image.*instructions/,
    );

    await userEvent.type(textbox(), "a third idea{Enter}");
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalled());
    expect(mocks.createTurn.mock.calls[0][1].parent_id).toBe(1);
  });

  it("opens a deep link at the turn it names", async () => {
    serve(tree(), 3);
    mocks.createTurn.mockResolvedValue(view(4, { parent_id: 2 }));
    renderAt("/create/conversations?session=5&turn=2");
    expect(await screen.findByRole("article", { name: /older idea/ })).toBeInTheDocument();
    expect(screen.queryByRole("article", { name: /newer idea/ })).not.toBeInTheDocument();
    await userEvent.type(textbox(), "go on{Enter}");
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalled());
    expect(mocks.createTurn.mock.calls[0][1].parent_id).toBe(2);
  });
});

describe("conditions", () => {
  it("says when nothing can run, and where to set something up", async () => {
    serve([view(1)], 1);
    mocks.targets.mockResolvedValue({ local: { models: [] }, remote: { connected: false, models: [] } });
    renderAt("/create/conversations?session=5");
    expect(
      await screen.findByText(/No image model is set up on this computer, and no Remote GPU is connected/),
    ).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Set one up in Models and hardware" })).toHaveAttribute(
      "href",
      "/system/models",
    );
    expect(within(composer()).queryByRole("option", { name: "Remote GPU" })).not.toBeInTheDocument();
  });

  it("says when the app is not answering, and keeps the draft", async () => {
    mocks.sessions.mockRejectedValue(new Error("Can't reach the backend"));
    renderAt("/create/conversations");
    expect(await screen.findByText("The app is not answering")).toBeInTheDocument();
    await userEvent.type(textbox(), "a fox");
    mocks.sessions.mockResolvedValue({ sessions: [], next_offset: null });
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("Describe an image to begin")).toBeInTheDocument();
    expect(textbox()).toHaveValue("a fox");
  });

  it("keeps the request id when a send fails on the network, so the retry cannot duplicate", async () => {
    serve([view(1)], 1);
    mocks.createTurn.mockRejectedValueOnce(new Error("Failed to fetch")).mockResolvedValueOnce(view(2));
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.type(textbox(), "again{Enter}");
    expect(await screen.findByText(/nothing was sent/)).toBeInTheDocument();
    await act(async () => {
      fireEvent.submit(composer());
    });
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalledTimes(2));
    expect(mocks.createTurn.mock.calls[1][1].request_id).toBe(mocks.createTurn.mock.calls[0][1].request_id);
  });

  it("keeps the request id when the server fails, so the next send completes the same turn", async () => {
    serve([view(1)], 1);
    mocks.createTurn
      .mockRejectedValueOnce(refused(500, "", "Internal Server Error"))
      .mockResolvedValueOnce(view(2));
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.type(textbox(), "again{Enter}");
    expect(await screen.findByText(/press Send to finish it/)).toBeInTheDocument();
    await act(async () => {
      fireEvent.submit(composer());
    });
    await waitFor(() => expect(mocks.createTurn).toHaveBeenCalledTimes(2));
    expect(mocks.createTurn.mock.calls[1][1].request_id).toBe(mocks.createTurn.mock.calls[0][1].request_id);
  });

  it("stays in the conversation the person moved to when a send or retry finishes later", async () => {
    const other = { ...listItem, id: 6, title: "Lighthouses" };
    serve([view(1, { status: "failed" })], 1);
    mocks.sessions.mockResolvedValue({ sessions: [listItem, other], next_offset: null });
    mocks.session.mockImplementation((id: number) =>
      Promise.resolve(
        id === 6 ? { ...read([], null, "Lighthouses"), id: 6 } : read([view(1, { status: "failed" })], 1),
      ),
    );
    const answers: Array<(v: TurnView) => void> = [];
    mocks.createTurn.mockImplementation(() => new Promise<TurnView>((resolve) => answers.push(resolve)));
    const switchAway = async () => {
      const nav = (await screen.findAllByRole("navigation", { name: "Conversations" }))[0];
      await userEvent.click(await within(nav).findByRole("button", { name: /^Lighthouses/ }));
      await waitFor(() => expect(screen.getByTestId("where")).toHaveTextContent("session=6"));
    };

    renderAt("/create/conversations?session=5");
    await userEvent.click(await screen.findByRole("button", { name: "Retry" }));
    await waitFor(() => expect(answers).toHaveLength(1));
    await switchAway();
    await act(async () => answers[0](view(2)));
    expect(screen.getByTestId("where")).toHaveTextContent("session=6");

    const nav = (await screen.findAllByRole("navigation", { name: "Conversations" }))[0];
    await userEvent.click(within(nav).getByRole("button", { name: /^Wren in Rain cape/ }));
    await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.type(textbox(), "again{Enter}");
    await waitFor(() => expect(answers).toHaveLength(2));
    await switchAway();
    await act(async () => answers[1](view(3)));
    expect(screen.getByTestId("where")).toHaveTextContent("session=6");
  });

  it("lists conversations, renames inline and archives", async () => {
    serve([view(1)], 1);
    renderAt("/create/conversations?session=5");
    const nav = (await screen.findAllByRole("navigation", { name: "Conversations" }))[0];
    expect(await within(nav).findByRole("button", { name: /^Wren in Rain cape/ })).toHaveAttribute(
      "aria-current",
      "true",
    );
    await userEvent.click(within(nav).getByRole("button", { name: "Rename Wren in Rain cape" }));
    const field = within(nav).getByRole("textbox", { name: "Conversation title" });
    await userEvent.clear(field);
    await userEvent.type(field, "Cafe series{Enter}");
    await waitFor(() => expect(mocks.updateSession).toHaveBeenCalledWith(5, { title: "Cafe series" }));
    await userEvent.click(within(nav).getByRole("button", { name: "Archive Wren in Rain cape" }));
    await waitFor(() => expect(mocks.updateSession).toHaveBeenCalledWith(5, { archived: true }));
    await userEvent.click(within(nav).getByRole("checkbox", { name: "Show archived" }));
    await waitFor(() => expect(mocks.sessions).toHaveBeenLastCalledWith(true));
  });

  it("keeps the draft of each conversation across navigation", async () => {
    serve([view(1)], 1);
    const first = renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    await userEvent.type(textbox(), "half a thought");
    first.unmount();
    renderAt("/create/conversations?session=5");
    await screen.findByRole("article", { name: /turn 1/ });
    expect(textbox()).toHaveValue("half a thought");
  });
});
