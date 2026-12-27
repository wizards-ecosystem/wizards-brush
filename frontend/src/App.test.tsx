import { render, screen } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

// Pages stand in as their names: this checks where each URL lands, not what
// the pages do (their own tests cover that).
vi.mock("./routes/lazyPage", () => ({
  lazyPage: (_load: unknown, name: string) =>
    function Page() {
      return <div data-testid="page">{name}</div>;
    },
}));
vi.mock("./api/client", () => ({ api: {} }));

import { AppRoutes } from "./App";
import { LEGACY_REDIRECTS } from "./routes/paths";

function Where() {
  const { pathname, search, hash, state } = useLocation();
  return (
    <div data-testid="where" data-state={JSON.stringify(state ?? null)}>
      {pathname + search + hash}
    </div>
  );
}

function visit(entry: string | { pathname: string; state: unknown }) {
  render(
    <MemoryRouter initialEntries={[entry]}>
      <AppRoutes />
      <Where />
    </MemoryRouter>,
  );
}

/** Every route the old navigation had, with an example URL, where it must land
 *  and which page shows there. Written out by hand on purpose. */
const OLD_ROUTES: Array<[pattern: string, url: string, lands: string, page: string]> = [
  ["/processes", "/processes", "/create/processes", "Dashboard"],
  ["/g/:id", "/g/image_local", "/create/process/image_local", "GeneratorView"],
  ["/tools", "/tools", "/create/tools", "Tools"],
  ["/gallery", "/gallery?collection=4", "/library?collection=4", "Gallery"],
  ["/trash", "/trash", "/library/trash", "Trash"],
  ["/queue", "/queue", "/system/queue", "Queue"],
  ["/grid/:groupId", "/grid/abc-123", "/create/grid/abc-123", "GridView"],
  ["/recipes", "/recipes", "/collections/recipes", "Recipes"],
  ["/recipes/:key", "/recipes/ceramic-cup", "/collections/recipes/ceramic-cup", "Recipes"],
  ["/presets/*", "/presets/custom/my-look", "/collections/presets/custom/my-look", "PresetLibrary"],
  ["/variants", "/variants", "/collections", "VariantSets"],
  ["/variants/new", "/variants/new?from_set=9", "/collections/new?from_set=9", "VariantDraftRecovery"],
  ["/variants/:id", "/variants/9", "/collections/9", "VariantSetDetail"],
  ["/resources", "/resources", "/system/models", "Resources"],
  ["/references", "/references", "/characters/sets", "ReferenceSets"],
  ["/references/:id", "/references/7", "/characters/sets/7", "ReferenceSets"],
  ["/canvas", "/canvas", "/create/canvas", "Canvas"],
  ["/canvas/:id", "/canvas/3", "/create/canvas/3", "Canvas"],
  ["/diagnosis", "/diagnosis#hardware", "/system/diagnosis#hardware", "Diagnosis"],
];

describe("routes", () => {
  it.each(OLD_ROUTES)("redirects %s to its new place", async (_pattern, url, lands, page) => {
    visit(url);
    expect(await screen.findByTestId("page")).toHaveTextContent(page);
    expect(screen.getByTestId("where")).toHaveTextContent(lands);
  });

  it("leaves no legacy redirect untested", () => {
    expect(LEGACY_REDIRECTS.map((r) => r.from).sort()).toEqual(OLD_ROUTES.map(([pattern]) => pattern).sort());
  });

  it("carries navigation state through a redirect", async () => {
    visit({ pathname: "/g/image_local", state: { prefillValues: { prompt: "a fox" } } });
    expect(await screen.findByTestId("page")).toHaveTextContent("GeneratorView");
    expect(screen.getByTestId("where")).toHaveAttribute(
      "data-state",
      JSON.stringify({ prefillValues: { prompt: "a fox" } }),
    );
  });

  it("passes a Studio hand-over sent to the old Studio address on to the Studio", async () => {
    visit({ pathname: "/", state: { presetId: "custom/ink", revision: 2 } });
    expect(await screen.findByTestId("page")).toHaveTextContent("Studio");
    expect(screen.getByTestId("where")).toHaveTextContent("/create/studio");
    expect(screen.getByTestId("where")).toHaveAttribute(
      "data-state",
      JSON.stringify({ presetId: "custom/ink", revision: 2 }),
    );
  });

  it("keeps old character hand-overs working on the conversations workspace", async () => {
    const state = { characterHandoff: { version: 1, character: { id: 7, revision: 2, name: "Wren" } } };
    visit({ pathname: "/", state });
    expect(await screen.findByTestId("page")).toHaveTextContent("Create");
    expect(screen.getByTestId("where")).toHaveTextContent("/create/conversations");
    expect(screen.getByTestId("where")).toHaveAttribute("data-state", JSON.stringify(state));
  });

  it("keeps deep links to previous conversations, including the selected turn", async () => {
    visit("/?session=12&turn=40#preview");
    expect(await screen.findByTestId("page")).toHaveTextContent("Create");
    expect(screen.getByTestId("where")).toHaveTextContent("/create/conversations?session=12&turn=40#preview");
  });

  it.each([
    ["/", "LocalStudio"],
    ["/create/conversations", "Create"],
    ["/workspaces", "Workspaces"],
    ["/create/studio", "Studio"],
    ["/library", "Gallery"],
    ["/characters", "Characters"],
    ["/characters/sets", "ReferenceSets"],
    ["/collections", "VariantSets"],
    ["/system", "SystemOverview"],
    ["/system/connection", "SystemConnection"],
    ["/settings", "Settings"],
    ["/nowhere", "NotFound"],
  ])("serves %s", async (url, page) => {
    visit(url);
    expect(await screen.findByTestId("page")).toHaveTextContent(page);
    expect(screen.getByTestId("where")).toHaveTextContent(url);
  });
});
