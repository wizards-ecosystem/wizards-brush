import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Asset, AssetQuery } from "../api/types";
import { GalleryPicker } from "./GalleryPicker";

const make = (id: number): Asset => ({
  id,
  kind: "image",
  filename: `${id}.png`,
  url: `/files/${id}.png`,
  thumb_url: null,
  width: 64,
  height: 64,
  job_id: null,
  generator: "local",
  meta: { prompt: `portrait number ${id}` },
  created_at: "2026-10-01T00:00:00Z",
  favorite: false,
  rating: 0,
  tags: [],
});

// 1,000 images, newest first: id 100 is the 901st newest, far past the 300
// the app's recent-assets snapshot holds.
const library = Array.from({ length: 1000 }, (_, n) => make(1000 - n));

const mocks = vi.hoisted(() => ({ assets: vi.fn() }));
vi.mock("../api/client", () => ({ api: { assets: mocks.assets } }));
vi.mock("../store/useStore", () => ({
  useStore: (select: (state: unknown) => unknown) => select({ assetRevision: 0, assets: [] }),
}));

describe("GalleryPicker", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.assets.mockImplementation(async (query: AssetQuery) => {
      const rows = library.filter((a) => !query.q || `${a.meta.prompt} `.includes(`${query.q} `));
      const from = query.cursor ? rows.findIndex((a) => a.id === Number(query.cursor)) + 1 : 0;
      const items = rows.slice(from, from + (query.limit ?? 60));
      const more = from + items.length < rows.length;
      return {
        items,
        total: query.cursor ? null : rows.length,
        limit: 60,
        offset: 0,
        next_cursor: more ? String(items[items.length - 1].id) : null,
      };
    });
  });

  it("finds and picks an image older than the 300 newest", async () => {
    const onPick = vi.fn();
    const user = userEvent.setup();
    render(<GalleryPicker onPick={onPick} onClose={() => {}} />);
    await screen.findByRole("button", { name: "Open image: portrait number 1000" });
    expect(screen.queryByRole("button", { name: "Open image: portrait number 100" })).not.toBeInTheDocument();

    await user.type(screen.getByRole("textbox", { name: "Search the library" }), "number 100");
    await user.click(await screen.findByRole("button", { name: "Open image: portrait number 100" }));

    expect(onPick).toHaveBeenCalledWith(expect.objectContaining({ id: 100 }));
    const searched = mocks.assets.mock.calls.map(([query]) => query as AssetQuery).find((q) => q.q);
    expect(searched).toMatchObject({ q: "number 100", kind: "image", exclude_generator: "mask" });
    expect(screen.getByText("1 image")).toBeInTheDocument();
  });

  it("asks the server for masks rather than filtering a loaded slice", async () => {
    render(<GalleryPicker masks onPick={() => {}} onClose={() => {}} />);
    await waitFor(() => expect(mocks.assets).toHaveBeenCalled());
    expect(mocks.assets.mock.calls[0][0]).toMatchObject({ kind: "image", generator: "mask" });
  });

  it("with many, toggles images and returns them in the order chosen, up to the limit", async () => {
    const onConfirm = vi.fn();
    const user = userEvent.setup();
    render(<GalleryPicker onClose={() => {}} many={{ onConfirm, max: 2 }} />);
    const add = screen.getByRole("button", { name: "Add images" });
    expect(add).toBeDisabled();
    await user.click(await screen.findByRole("button", { name: "Open image: portrait number 998" }));
    await user.click(screen.getByRole("button", { name: "Open image: portrait number 1000" }));
    await user.click(screen.getByRole("button", { name: "Open image: portrait number 999" }));
    expect(screen.getByText("2 selected, the most this can take")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Open image: portrait number 998" }));
    await user.click(screen.getByRole("button", { name: "Open image: portrait number 999" }));
    await user.click(screen.getByRole("button", { name: "Add 2 images" }));
    expect(onConfirm.mock.calls[0][0].map((a: Asset) => a.id)).toEqual([1000, 999]);
  });
});
