import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";
import { VariantDraftRecovery } from "./VariantDraftRecovery";

const mocked = vi.hoisted(() => ({ variantSet: vi.fn(), variantRecipe: vi.fn(), createVariantSet: vi.fn() }));
vi.mock("../api/client", () => ({ api: mocked }));

const draftKey = "variant-set-draft-v1";
const example = { sources: [12], stages: [{ operation: "edit", instruction: "{{finish}}" }] };

function visit(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <VariantDraftRecovery />
    </MemoryRouter>,
  );
}

function downloadedText(link: HTMLElement): string {
  const href = link.getAttribute("href")!;
  return decodeURIComponent(href.slice(href.indexOf(",") + 1));
}

beforeEach(() => {
  vi.resetAllMocks();
  localStorage.clear();
});

it("exports original browser draft bytes without mutating or queuing", () => {
  const original = ' { "old_format": true, "unsaved_note": "Keep this" } ';
  localStorage.setItem(draftKey, original);
  visit("/collections/new");
  const download = screen.getByRole("link", { name: "Download this browser's draft" });
  expect(download).toHaveAttribute("download", "brush-variant-draft.json");
  expect(downloadedText(download)).toBe(original);
  expect(localStorage.getItem(draftKey)).toBe(original);
  expect(mocked.createVariantSet).not.toHaveBeenCalled();
});

it("keeps old deep links useful by exporting a set's exact frozen recipe", async () => {
  mocked.variantSet.mockResolvedValue({ id: 7, recipe: example });
  visit("/collections/new?from_set=7");
  const download = await screen.findByRole("link", { name: "Download saved recipe" });
  expect(mocked.variantSet).toHaveBeenCalledWith(7);
  expect(JSON.parse(downloadedText(download))).toEqual(example);
  expect(mocked.createVariantSet).not.toHaveBeenCalled();
});

it("opens a previously saved recipe without updating it", async () => {
  mocked.variantRecipe.mockResolvedValue({ id: 3, recipe: example });
  visit("/collections/new?recipe=3");
  expect(
    JSON.parse(downloadedText(await screen.findByRole("link", { name: "Download saved recipe" }))),
  ).toEqual(example);
  expect(mocked.variantRecipe).toHaveBeenCalledWith(3);
});
