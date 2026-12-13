import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useMemo } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Asset, AssetPage, AssetQuery } from "../api/types";
import { useAssetFeed } from "../lib/assetFeed";
import { AssetBrowser, gridLayout, type AssetSelection } from "./AssetBrowser";

const make = (id: number, prompt = `asset ${id}`): Asset => ({
  id,
  kind: "image",
  filename: `${id}.png`,
  url: `/files/${id}.png`,
  thumb_url: null,
  width: 64,
  height: 64,
  job_id: null,
  generator: "local",
  meta: { prompt },
  created_at: "2026-10-01T00:00:00Z",
  favorite: false,
  rating: 0,
  tags: [],
});

const mocks = vi.hoisted(() => ({
  assets: vi.fn(),
  asset: vi.fn(),
  evaluations: vi.fn(),
  corrections: vi.fn(),
  revision: 0,
}));
vi.mock("../api/client", () => ({
  api: {
    assets: mocks.assets,
    asset: mocks.asset,
    evaluations: mocks.evaluations,
    corrections: mocks.corrections,
  },
}));
vi.mock("../store/useStore", () => ({
  useStore: (select: (state: unknown) => unknown) => select({ assetRevision: mocks.revision }),
}));

/** A server over `library` (newest first) that pages by an index cursor. */
function serve(library: () => Asset[], limit = 60) {
  return async (query: AssetQuery): Promise<AssetPage> => {
    const rows = library().filter((asset) => !query.q || String(asset.meta.prompt).includes(query.q));
    const from = query.cursor ? rows.findIndex((asset) => asset.id === Number(query.cursor)) + 1 : 0;
    const items = rows.slice(from, from + (query.limit ?? limit));
    const more = from + items.length < rows.length;
    return {
      items,
      total: query.cursor ? null : rows.length,
      limit: query.limit ?? limit,
      offset: 0,
      next_cursor: more ? String(items[items.length - 1].id) : null,
    };
  };
}

function Harness({ q, selection }: { q?: string; selection?: AssetSelection }) {
  const query = useMemo(() => ({ q }), [q]);
  const feed = useAssetFeed(query);
  return (
    <AssetBrowser
      feed={feed}
      label="Library"
      onActivate={() => {}}
      selection={selection}
      ownScroll
      empty={<p>Nothing here</p>}
    />
  );
}

const scroller = () => screen.getByRole("feed").parentElement as HTMLElement;
const mounted = () => document.querySelectorAll("article").length;

async function scrollTo(top: number) {
  const port = scroller();
  Object.defineProperty(port, "scrollTop", { value: top, writable: true, configurable: true });
  // jsdom has no layout: the grid's box must move up as its container scrolls.
  screen.getByRole("feed").getBoundingClientRect = () => ({ top: -port.scrollTop }) as DOMRect;
  await act(async () => {
    fireEvent.scroll(port);
  });
}

describe("AssetBrowser", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.revision = 0;
  });

  it("pages by cursor while scrolling and keeps the DOM bounded", async () => {
    const library = Array.from({ length: 2500 }, (_, n) => make(2500 - n));
    mocks.assets.mockImplementation(serve(() => library));
    render(<Harness />);
    await screen.findByRole("button", { name: "Open image: asset 2500" });

    const { row } = gridLayout(1024, 1, 150, 8);
    let loaded = 0;
    let peak = 0;
    for (let step = 0; loaded < 2400 && step < 400; step++) {
      loaded = mocks.assets.mock.calls.length * 60;
      await scrollTo(Math.max(0, Math.ceil(loaded / 6) * row - 800));
      await waitFor(() => expect(screen.getByRole("feed")).toHaveAttribute("aria-busy", "false"));
      peak = Math.max(peak, mounted());
    }
    await screen.findByRole("button", { name: "Open image: asset 101" });

    const cursors = mocks.assets.mock.calls.map(([query]) => (query as AssetQuery).cursor);
    expect(cursors[0]).toBeUndefined();
    expect(new Set(cursors).size).toBe(cursors.length);
    expect(cursors.length).toBeGreaterThanOrEqual(40);
    // Viewport rows plus three rows of overscan on each side, six across.
    expect(peak).toBeLessThanOrEqual(84);
    expect(mounted()).toBeLessThanOrEqual(84);
  });

  it("ignores a first page that answers after a newer query", async () => {
    let answerOld: (page: AssetPage) => void = () => {};
    mocks.assets.mockImplementation((query: AssetQuery) =>
      query.q === "old"
        ? new Promise<AssetPage>((resolve) => {
            answerOld = resolve;
          })
        : serve(() => [make(2, "new result")])(query),
    );
    const view = render(<Harness q="old" />);
    await waitFor(() => expect(mocks.assets).toHaveBeenCalledTimes(1));
    view.rerender(<Harness q="new" />);
    await screen.findByRole("button", { name: "Open image: new result" });

    await act(async () => answerOld({ items: [make(1, "stale result")], total: 1, limit: 60, offset: 0 }));
    expect(screen.queryByRole("button", { name: "Open image: stale result" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open image: new result" })).toBeInTheDocument();
  });

  it("asks for each next page once, however many scroll events arrive", async () => {
    const library = Array.from({ length: 200 }, (_, n) => make(200 - n));
    const answers: (() => void)[] = [];
    const real = serve(() => library);
    mocks.assets.mockImplementation(
      (query: AssetQuery) =>
        new Promise<AssetPage>((resolve) => {
          answers.push(() => void real(query).then(resolve));
        }),
    );
    render(<Harness />);
    await waitFor(() => expect(answers).toHaveLength(1));
    await act(async () => answers[0]());
    await waitFor(() => expect(answers).toHaveLength(2));
    for (const top of [100, 300, 500, 700]) await scrollTo(top);
    expect(answers).toHaveLength(2);
    await act(async () => answers[1]());
    const cursors = mocks.assets.mock.calls.map(([query]) => (query as AssetQuery).cursor);
    expect(cursors.slice(0, 2)).toEqual([undefined, "141"]);
  });

  it("holds new arrivals while the reader is scrolled away and shows them on request", async () => {
    let library = Array.from({ length: 300 }, (_, n) => make(300 - n));
    mocks.assets.mockImplementation(serve(() => library));
    const view = render(<Harness />);
    await screen.findByRole("button", { name: "Open image: asset 300" });
    await scrollTo(1500);

    library = [make(301, "fresh arrival"), ...library];
    mocks.revision = 1;
    view.rerender(<Harness />);
    const show = await screen.findByRole("button", { name: "Show 1 new" });
    expect(screen.queryByRole("button", { name: "Open image: fresh arrival" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open image: asset 240" })).toBeInTheDocument();

    fireEvent.click(show);
    await screen.findByRole("button", { name: "Open image: fresh arrival" });
    expect(screen.getByRole("button", { name: "Open image: asset 300" })).toBeInTheDocument();
  });

  it("marks findings from the list response alone, with no request per tile", async () => {
    const findings = [
      { check: "exposure", issue: "clipped", tier: "objective" as const, status: "warn" as const, count: 1 },
    ];
    const library = Array.from({ length: 40 }, (_, n) => ({
      ...make(40 - n),
      evaluation:
        n % 2
          ? { counts: { pass: 4 }, worst: "pass" as const, findings: [] }
          : { counts: { pass: 3, warn: 1 }, worst: "warn" as const, findings },
    }));
    mocks.assets.mockImplementation(serve(() => library));
    render(<Harness />);
    await screen.findByRole("button", { name: "Open image: asset 40" });
    const marks = screen.getAllByRole("img", { name: "Clipped pixels" });
    expect(marks.length).toBe(Math.ceil(mounted() / 2));
    expect(mocks.assets).toHaveBeenCalledTimes(1);
    expect(mocks.asset).not.toHaveBeenCalled();
    expect(mocks.evaluations).not.toHaveBeenCalled();
    expect(mocks.corrections).not.toHaveBeenCalled();
  });

  it("updates a loaded tile in place when its checks land", async () => {
    let library = Array.from({ length: 5 }, (_, n) => make(5 - n));
    mocks.assets.mockImplementation(serve(() => library));
    const view = render(<Harness />);
    await screen.findByRole("button", { name: "Open image: asset 5" });
    expect(screen.queryByRole("img", { name: "Soft face" })).toBeNull();

    library = library.map((asset) =>
      asset.id === 4
        ? {
            ...asset,
            evaluation: {
              counts: { warn: 1 },
              worst: "warn" as const,
              findings: [
                {
                  check: "sharpness",
                  issue: "soft_face",
                  tier: "objective" as const,
                  status: "warn" as const,
                  count: 1,
                },
              ],
            },
          }
        : asset,
    );
    mocks.revision = 1;
    view.rerender(<Harness />);
    expect(await screen.findByRole("img", { name: "Soft face" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Show \d+ new/ })).toBeNull();
  });

  it("moves one roving tab stop with the arrow keys and toggles with Space", async () => {
    mocks.assets.mockImplementation(serve(() => Array.from({ length: 30 }, (_, n) => make(30 - n))));
    const onToggle = vi.fn();
    render(<Harness selection={{ mode: "multiple", selected: new Set(), onToggle }} />);
    const first = await screen.findByRole("button", { name: "Open image: asset 30" });
    expect(first).toHaveAttribute("tabindex", "0");
    expect(screen.getByRole("button", { name: "Open image: asset 29" })).toHaveAttribute("tabindex", "-1");

    first.focus();
    fireEvent.keyDown(first, { key: "ArrowDown" });
    const below = screen.getByRole("button", { name: "Open image: asset 24" });
    await waitFor(() => expect(below).toHaveFocus());
    expect(below).toHaveAttribute("tabindex", "0");

    fireEvent.keyDown(below, { key: "End" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Open image: asset 1" })).toHaveFocus());

    fireEvent.keyDown(document.activeElement as HTMLElement, { key: " " });
    expect(onToggle).toHaveBeenCalledWith(expect.objectContaining({ id: 1 }));
  });
});
