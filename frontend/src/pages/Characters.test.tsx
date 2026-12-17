import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { readCharacterHandoff } from "../lib/characterHandoff";
import { Characters } from "./Characters";

const mocks = vi.hoisted(() => {
  class ApiError extends Error {
    status: number;
    code?: string;
    state?: Record<string, unknown>;
    constructor(message: string, status: number, code?: string, state?: Record<string, unknown>) {
      super(message);
      this.status = status;
      this.code = code;
      this.state = state;
    }
  }
  const asset = (id: number) => ({
    id,
    kind: "image",
    generator: "local_image",
    width: 64,
    height: 64,
    url: `/a${id}`,
    thumb_url: `/t${id}`,
  });
  return {
    ApiError,
    referenceSets: vi.fn(),
    referenceSet: vi.fn(),
    createReferenceSet: vi.fn(),
    updateReferenceSet: vi.fn(),
    archiveReferenceSet: vi.fn(),
    referenceSetIdentity: vi.fn(),
    scoreReferenceSetIdentity: vi.fn(),
    toast: vi.fn(),
    assets: [1, 2, 3, 4, 5, 6, 7, 8, 9].map(asset),
  };
});

vi.mock("../api/client", () => ({
  ApiError: mocks.ApiError,
  isAbort: (e: unknown) => (e as { name?: string } | null)?.name === "AbortError",
  api: {
    referenceSets: mocks.referenceSets,
    referenceSet: mocks.referenceSet,
    createReferenceSet: mocks.createReferenceSet,
    updateReferenceSet: mocks.updateReferenceSet,
    archiveReferenceSet: mocks.archiveReferenceSet,
    referenceSetIdentity: mocks.referenceSetIdentity,
    scoreReferenceSetIdentity: mocks.scoreReferenceSetIdentity,
    asset: vi.fn(() => new Promise(() => {})),
  },
}));

// The picker's own behaviour is GalleryPicker.test's; here it hands back fixed choices.
vi.mock("../components/GalleryPicker", () => ({
  GalleryPicker: ({
    onPick,
    many,
  }: {
    onPick?: (a: unknown) => void;
    many?: { onConfirm: (assets: unknown[]) => void };
  }) => (
    <div>
      {many ? (
        <button type="button" onClick={() => many.onConfirm([mocks.assets[1], mocks.assets[0]])}>
          confirm 2 then 1
        </button>
      ) : (
        <button type="button" onClick={() => onPick?.(mocks.assets[8])}>
          pick 9
        </button>
      )}
    </div>
  ),
}));

vi.mock("../store/useStore", () => {
  const state = { toast: mocks.toast, assets: mocks.assets };
  const useStore = (select: (s: unknown) => unknown) => select(state);
  useStore.getState = () => state;
  return { useStore };
});

const character = (entries: number[], extra: Record<string, unknown> = {}) => ({
  id: 7,
  name: "Wren",
  kind: "character",
  revision: 2,
  head_revision: 2,
  digest: "sha256:0123",
  archived: false,
  roles: [{ role: "identity", label: "", count: entries.length }],
  client: "ui",
  created_at: "",
  updated_at: "",
  definition: {
    roles: [{ role: "identity", label: "", entries: entries.map((asset_id) => ({ asset_id })) }],
    representatives: [],
    profile: { prompt: "short grey hair, freckles" },
  },
  ...extra,
});

const summary = (extra: Record<string, unknown>) => ({
  head_revision: 2,
  archived: false,
  description: "",
  roles: [],
  representatives: [],
  updated_at: "",
  portrait_asset_id: null,
  character: null,
  counts: { references: 0 },
  ...extra,
});

const okReport = (ids: number[]) => ({
  id: 7,
  name: "Wren",
  revision: 2,
  digest: "sha256:0123",
  embedding_model: "sface",
  threshold: { value: 0.363, source: "general" },
  entries: ids.map((asset_id) => ({ asset_id, status: "ok", face_count: 1, face_px: 180 })),
  usable: ids.length,
  agreement: {
    leave_one_out: ids.map((asset_id) => ({ asset_id, similarity: 0.7 })),
    leave_one_out_distribution: { n: ids.length },
    pairwise_distribution: { n: 1, median: 0.6 },
    outlier_rule: "rule",
  },
  outliers: [],
});

function Create() {
  const handoff = readCharacterHandoff(useLocation().state);
  return <div data-testid="create">{handoff ? JSON.stringify(handoff) : "none"}</div>;
}

function renderAt(path: string) {
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/characters" element={<Characters />} />
        <Route path="/create/conversations" element={<Create />} />
      </Routes>
    </MemoryRouter>,
  );
}

const order = () =>
  screen.getAllByTestId("reference-tile").map((tile) => Number(tile.getAttribute("data-asset")));
const canonical = () =>
  screen
    .getAllByTestId("reference-tile")
    .filter((tile) => tile.hasAttribute("data-canonical"))
    .map((tile) => Number(tile.getAttribute("data-asset")));

beforeEach(() => {
  vi.clearAllMocks();
  mocks.referenceSets.mockResolvedValue([]);
  mocks.referenceSet.mockResolvedValue(character([1, 2, 3, 4]));
  mocks.referenceSetIdentity.mockResolvedValue(okReport([1, 2, 3, 4]));
});

describe("Characters overview", () => {
  it("explains what a character is when there are none", async () => {
    renderAt("/characters");
    const empty = await screen.findByTestId("characters-empty");
    expect(empty).toHaveTextContent("A character is a named set of reference pictures");
    expect(within(empty).getByRole("button", { name: "New character" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /open reference sets/i })).toHaveAttribute(
      "href",
      "/characters/sets",
    );
  });

  it("creates a character with an identity role in the order the images were chosen", async () => {
    mocks.createReferenceSet.mockResolvedValue(character([2, 1]));
    renderAt("/characters");
    fireEvent.click(
      within(await screen.findByTestId("characters-empty")).getByRole("button", { name: "New character" }),
    );
    const dialog = await screen.findByRole("dialog", { name: "New character" });
    const save = within(dialog).getByRole("button", { name: "Save character" });
    expect(save).toBeDisabled();
    fireEvent.change(within(dialog).getByLabelText("Name"), { target: { value: "  Wren " } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Choose images" }));
    fireEvent.click(screen.getByRole("button", { name: "confirm 2 then 1" }));
    fireEvent.change(within(dialog).getByLabelText(/description/i), { target: { value: "short grey hair" } });
    fireEvent.click(save);
    await waitFor(() => expect(mocks.createReferenceSet).toHaveBeenCalledTimes(1));
    expect(mocks.createReferenceSet).toHaveBeenCalledWith(
      "Wren",
      {
        roles: [{ role: "identity", label: "", entries: [{ asset_id: 2 }, { asset_id: 1 }] }],
        profile: { prompt: "short grey hair" },
      },
      "character",
    );
    expect(await screen.findByRole("heading", { name: "Wren" })).toBeInTheDocument();
  });

  it("draws every card from the list alone: portraits, counts, owners and cached health", async () => {
    mocks.referenceSets.mockResolvedValue([
      summary({
        id: 7,
        name: "Wren",
        kind: "character",
        portrait_asset_id: 3,
        counts: { references: 4, outfits: 1 },
        health: { state: "ok", usable: 4, total: 4, outliers: 0 },
      }),
      summary({
        id: 8,
        name: "Moss",
        kind: "character",
        counts: { references: 5, outfits: 0 },
        health: { state: "review", usable: 5, total: 5, outliers: 1 },
      }),
      summary({
        id: 9,
        name: "Rain coat",
        kind: "outfit",
        portrait_asset_id: 5,
        counts: { references: 2 },
        character: { id: 7, name: "Wren", archived: false },
      }),
    ]);
    renderAt("/characters");
    const cards = await screen.findAllByTestId("character-card");
    expect(cards[0]).toHaveTextContent("Wren");
    expect(cards[0]).toHaveTextContent("4 references, 1 outfit");
    expect(within(cards[0]).getByTestId("card-health")).toHaveTextContent("References agree");
    expect(within(cards[0]).getByRole("presentation")).toHaveAttribute("src", "/t3");
    expect(cards[1]).toHaveTextContent("Moss");
    expect(within(cards[1]).getByTestId("card-health")).toHaveTextContent("1 reference to review");
    const outfit = within(await screen.findByTestId("outfit-cards")).getByTestId("outfit-card");
    expect(outfit).toHaveTextContent("Wren, 2 images");
    expect(outfit.closest("a")).toHaveAttribute("href", "/characters?id=7&outfit=9");
    expect(mocks.referenceSet).not.toHaveBeenCalled();
    expect(mocks.referenceSetIdentity).not.toHaveBeenCalled();
  });

  it("says a character was not checked yet and still names an archived owner", async () => {
    mocks.referenceSets.mockResolvedValue([
      summary({
        id: 7,
        name: "Wren",
        kind: "character",
        counts: { references: 4, outfits: 0 },
        health: { state: "unknown", usable: 0, total: 4, outliers: 0 },
      }),
      summary({
        id: 9,
        name: "Rain coat",
        kind: "outfit",
        counts: { references: 2 },
        character: { id: 3, name: "Fern", archived: true },
      }),
    ]);
    renderAt("/characters");
    expect(await screen.findByTestId("card-health")).toHaveTextContent("Not checked yet");
    const outfit = screen.getByTestId("outfit-card");
    expect(outfit).toHaveTextContent("Fern (archived), 2 images");
    expect(outfit.closest("a")).toHaveAttribute("href", "/characters?id=3&outfit=9");
    expect(mocks.referenceSetIdentity).not.toHaveBeenCalled();
  });
});

describe("Character detail", () => {
  it("reorders with the buttons, marks the first three canonical and saves that order", async () => {
    mocks.updateReferenceSet.mockResolvedValue(character([1, 2, 4, 3], { revision: 3, head_revision: 3 }));
    renderAt("/characters?id=7");
    await screen.findAllByTestId("reference-tile");
    expect(canonical()).toEqual([1, 2, 3]);
    expect(
      screen.getByText(/a model that takes only a few images receives the first ones/i),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Move reference 4 earlier" }));
    expect(order()).toEqual([1, 2, 4, 3]);
    expect(canonical()).toEqual([1, 2, 4]);
    expect(screen.getByTestId("revision")).toHaveTextContent("Saving writes revision 3");
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
    await waitFor(() => expect(mocks.updateReferenceSet).toHaveBeenCalled());
    const [id, definition, base, name] = mocks.updateReferenceSet.mock.calls[0];
    expect([id, base, name]).toEqual([7, 2, undefined]);
    expect(definition.roles[0].role).toBe("identity");
    expect(definition.roles[0].entries.map((e: { asset_id: number }) => e.asset_id)).toEqual([1, 2, 4, 3]);
    expect(definition.profile.prompt).toBe("short grey hair, freckles");
    expect(await screen.findByTestId("revision")).toHaveTextContent("Saved, revision 3");
  });

  it("reorders from the keyboard and keeps focus on the moved reference", async () => {
    renderAt("/characters?id=7");
    await screen.findAllByTestId("reference-tile");
    const first = screen.getByRole("button", { name: /^Reference 1 of 4, canonical/ });
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowRight" });
    expect(order()).toEqual([2, 1, 3, 4]);
    expect(document.activeElement).toHaveAccessibleName(/^Reference 2 of 4, canonical/);
    expect(screen.getByTestId("reference-announcer")).toHaveTextContent(
      "Reference moved to position 2 of 4.",
    );
    fireEvent.keyDown(document.activeElement as Element, { key: "End" });
    expect(order()).toEqual([2, 3, 4, 1]);
    expect(canonical()).toEqual([2, 3, 4]);
    fireEvent.keyDown(document.activeElement as Element, { key: "Home" });
    expect(order()).toEqual([1, 2, 3, 4]);
  });

  it("describes each reference problem in words and offers to remove the outlier", async () => {
    mocks.referenceSet.mockResolvedValue(character([1, 2, 3, 4, 5, 6, 7]));
    mocks.referenceSetIdentity.mockResolvedValue({
      ...okReport([1, 2, 3]),
      entries: [
        { asset_id: 1, status: "ok", face_count: 1, face_px: 200 },
        { asset_id: 2, status: "ok", face_count: 1, face_px: 190 },
        { asset_id: 3, status: "ok", face_count: 1, face_px: 150 },
        { asset_id: 4, status: "no_face", face_count: 0 },
        { asset_id: 5, status: "multiple_faces", face_count: 2 },
        { asset_id: 6, status: "too_small", face_count: 1, face_px: 30 },
        { asset_id: 7, status: "unreadable", face_count: 0 },
      ],
      usable: 3,
      outliers: [3],
    });
    renderAt("/characters?id=7");
    expect(await screen.findByTestId("health-headline")).toHaveTextContent(
      "2 of 7 references agree with each other. 4 could not be checked.",
    );
    const issues = screen.getAllByTestId("health-issue");
    expect(issues.map((i) => i.getAttribute("data-kind"))).toEqual([
      "outlier",
      "no_face",
      "multiple_faces",
      "too_small",
      "unreadable",
    ]);
    expect(issues[0]).toHaveTextContent("Reference 3: Differs from the others");
    expect(issues[0]).toHaveTextContent("remove or replace it");
    expect(issues[1]).toHaveTextContent("No face was found");
    expect(issues[2]).toHaveTextContent("More than one face");
    expect(issues[3]).toHaveTextContent("too small to measure");
    expect(issues[4]).toHaveTextContent("could not be read");
    expect(screen.getByText(/compares faces only/i)).toHaveTextContent("not one measured for this character");
    expect(screen.getByTestId("health-numbers")).toHaveTextContent("(outlier)");
    // The tile carries the same finding.
    expect(
      screen.getByRole("button", { name: /^Reference 3 of 7, canonical, Differs from the others/ }),
    ).toBeInTheDocument();

    fireEvent.click(within(issues[0]).getByRole("button", { name: "Remove reference 3" }));
    expect(order()).toEqual([1, 2, 4, 5, 6, 7]);
    expect(screen.getByText(/describes the saved revision/i)).toBeInTheDocument();
  });

  it("shows progress while a cold cache is scanned and never blocks editing", async () => {
    let finish: (value: unknown) => void = () => {};
    mocks.referenceSetIdentity.mockReturnValue(new Promise((resolve) => (finish = resolve)));
    renderAt("/characters?id=7");
    const loading = await screen.findByTestId("health-loading");
    expect(loading).toHaveTextContent("Checking the faces in 4 references");
    expect(loading).toHaveTextContent("You can keep editing meanwhile");
    const name = screen.getByLabelText("Name");
    expect(name).toBeEnabled();
    fireEvent.change(name, { target: { value: "Wren Hollis" } });
    expect(screen.getByRole("button", { name: "Save changes" })).toBeEnabled();
    await act(async () => finish(okReport([1, 2, 3, 4])));
    expect(await screen.findByTestId("health-headline")).toHaveTextContent("4 of 4 references agree");
    expect(screen.queryByTestId("health-loading")).not.toBeInTheDocument();
  });

  it("a stale save says which revision won, overwrites nothing and offers to reload", async () => {
    mocks.updateReferenceSet.mockRejectedValue(
      new mocks.ApiError("conflict", 409, "revision_conflict", { current_revision: 5 }),
    );
    renderAt("/characters?id=7");
    await screen.findAllByTestId("reference-tile");
    fireEvent.click(screen.getByRole("button", { name: "Move reference 2 earlier" }));
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
    const conflict = await screen.findByTestId("save-conflict");
    expect(conflict).toHaveTextContent("saved elsewhere as revision 5");
    expect(conflict).toHaveTextContent("Nothing was overwritten");
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled();
    mocks.referenceSet.mockResolvedValue(character([4, 3, 2, 1], { revision: 5, head_revision: 5 }));
    fireEvent.click(within(conflict).getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(order()).toEqual([4, 3, 2, 1]));
    expect(screen.queryByTestId("save-conflict")).not.toBeInTheDocument();
    expect(screen.getByTestId("revision")).toHaveTextContent("Saved, revision 5");
  });

  it("creates an outfit that belongs to this character", async () => {
    mocks.createReferenceSet.mockResolvedValue({
      ...character([2, 1]),
      id: 11,
      name: "Field jacket",
      kind: "outfit",
    });
    renderAt("/characters?id=7");
    await screen.findAllByTestId("reference-tile");
    expect(await screen.findByText(/No outfits yet/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New outfit" }));
    const dialog = await screen.findByRole("dialog", { name: "New outfit for Wren" });
    expect(dialog).toHaveTextContent("Describe the garments");
    fireEvent.change(within(dialog).getByLabelText("Name"), { target: { value: "Field jacket" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Choose images" }));
    fireEvent.click(screen.getByRole("button", { name: "confirm 2 then 1" }));
    fireEvent.click(within(dialog).getByRole("button", { name: "Save outfit" }));
    await waitFor(() => expect(mocks.createReferenceSet).toHaveBeenCalled());
    expect(mocks.createReferenceSet).toHaveBeenCalledWith(
      "Field jacket",
      {
        roles: [{ role: "outfit", label: "", entries: [{ asset_id: 2 }, { asset_id: 1 }] }],
        profile: { character: 7 },
      },
      "outfit",
    );
  });

  it("checks a library image against the character and says what the score means", async () => {
    mocks.scoreReferenceSetIdentity.mockResolvedValue({
      id: 7,
      revision: 2,
      threshold: { value: 0.363, source: "general" },
      usable: 4,
      scores: [
        {
          asset_id: 9,
          status: "ok",
          face_count: 1,
          similarity: 0.58,
          passes: true,
          nearest_reference: 2,
          nearest_similarity: 0.81,
          near_copy: true,
        },
      ],
    });
    renderAt("/characters?id=7");
    await screen.findByTestId("health-headline");
    fireEvent.click(screen.getByRole("button", { name: "Choose an image" }));
    fireEvent.click(screen.getByRole("button", { name: "pick 9" }));
    await waitFor(() => expect(mocks.scoreReferenceSetIdentity).toHaveBeenCalledWith(7, [9], 2));
    expect(await screen.findByTestId("check-verdict")).toHaveTextContent("scores as this character");
    const result = screen.getByTestId("check-result");
    expect(result).toHaveTextContent("closer to reference 2 than any two references are to each other");
    expect(result).toHaveTextContent("similarity 0.58, bound 0.36");
  });

  it("groups references that share a problem and will not check images without a usable face", async () => {
    mocks.referenceSetIdentity.mockResolvedValue({
      ...okReport([]),
      entries: [1, 2, 3].map((asset_id) => ({ asset_id, status: "no_face", face_count: 0 })),
      usable: 0,
      agreement: null,
    });
    mocks.referenceSet.mockResolvedValue(character([1, 2, 3]));
    renderAt("/characters?id=7");
    expect(await screen.findByTestId("health-headline")).toHaveTextContent(
      "None of the 3 references has one clear face the check can use.",
    );
    const [group] = screen.getAllByTestId("health-issue");
    expect(group).toHaveTextContent("References 1, 2 and 3: No face found");
    expect(group).toHaveTextContent("the face check leaves them out");
    expect(screen.getByRole("button", { name: "Choose an image" })).toBeDisabled();
  });

  it("hands the character to Create through router state", async () => {
    renderAt("/characters?id=7");
    fireEvent.click(await screen.findByRole("button", { name: "Use in Create" }));
    const create = await screen.findByTestId("create");
    expect(JSON.parse(create.textContent ?? "")).toEqual({
      version: 1,
      character: { id: 7, revision: 2, name: "Wren" },
    });
  });
});
