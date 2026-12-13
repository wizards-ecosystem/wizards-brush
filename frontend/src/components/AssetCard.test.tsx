import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { Asset } from "../api/types";
import { AssetCard } from "./AssetCard";

const asset: Asset = {
  id: 7,
  kind: "image",
  filename: "study.png",
  url: "/study.png",
  thumb_url: null,
  width: 1024,
  height: 1024,
  job_id: 1,
  generator: "txt2img",
  meta: { prompt: "A quiet lighthouse" },
  created_at: "2026-01-01T00:00:00Z",
  favorite: true,
  rating: 4,
  tags: [],
};

describe("AssetCard", () => {
  it("separates opening an asset from its accessible selection control", async () => {
    const user = userEvent.setup();
    const open = vi.fn();
    const select = vi.fn();
    render(<AssetCard asset={asset} onClick={open} selectable selected={false} onToggleSelect={select} />);

    await user.click(screen.getByRole("button", { name: /open image/i }));
    expect(open).toHaveBeenCalledWith(asset);
    expect(select).not.toHaveBeenCalled();

    const selection = screen.getByRole("button", { name: "Select asset" });
    expect(selection).toHaveAttribute("aria-pressed", "false");
    await user.click(selection);
    expect(select).toHaveBeenCalledWith(asset);
  });
});

describe("AssetCard signals", () => {
  const base = {
    id: 1,
    kind: "image" as const,
    filename: "a.png",
    url: "/f/a.png",
    thumb_url: "/t/a.jpg",
    width: 512,
    height: 512,
    job_id: 1,
    generator: "local",
    meta: {},
    created_at: "",
    favorite: false,
    rating: 0,
    tags: [],
  };

  it("badges an asset that has a pixel-identical twin", () => {
    render(<AssetCard asset={{ ...base, copies: 2 }} onClick={vi.fn()} />);
    expect(screen.getByTitle(/2 images .*identical/)).toBeInTheDocument();
  });

  it("shows no badge for a unique asset", () => {
    render(<AssetCard asset={{ ...base, copies: 1 }} onClick={vi.fn()} />);
    expect(screen.queryByTitle(/identical/)).not.toBeInTheDocument();
  });

  it("treats a missing copies field as unique", () => {
    // An older backend that does not send the field must not badge everything.
    render(<AssetCard asset={base} onClick={vi.fn()} />);
    expect(screen.queryByTitle(/copies/)).not.toBeInTheDocument();
  });

  it("flags an asset whose file has gone from disk", () => {
    render(<AssetCard asset={{ ...base, is_missing: true }} onClick={vi.fn()} />);
    expect(screen.getByTitle(/missing from disk/)).toBeInTheDocument();
  });
});

describe("AssetCard check marks", () => {
  const base: Asset = { ...asset, favorite: false, rating: 0 };
  const soft = {
    check: "sharpness",
    issue: "soft_face",
    tier: "objective" as const,
    status: "warn" as const,
    count: 1,
  };
  const identity = {
    check: "identity",
    issue: "warn",
    tier: "estimate" as const,
    status: "warn" as const,
    count: 1,
  };

  it("shows no mark for a clean, unevaluated or could-not-run image", () => {
    const { rerender } = render(<AssetCard asset={base} />);
    expect(screen.queryByRole("img")).toBeNull();
    rerender(
      <AssetCard asset={{ ...base, evaluation: { counts: { pass: 5 }, worst: "pass", findings: [] } }} />,
    );
    expect(screen.queryByRole("img")).toBeNull();
    rerender(
      <AssetCard
        asset={{
          ...base,
          evaluation: { counts: { pass: 4, unavailable: 1 }, worst: "unavailable", findings: [] },
        }}
      />,
    );
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByRole("button", { name: /open image/i })).not.toHaveAttribute("aria-describedby");
  });

  it("names a measured finding in one quiet mark and describes it to the open button", () => {
    render(
      <AssetCard
        asset={{ ...base, evaluation: { counts: { warn: 1, pass: 4 }, worst: "warn", findings: [soft] } }}
      />,
    );
    expect(screen.getAllByRole("img")).toHaveLength(1);
    expect(screen.getByRole("img", { name: "Soft face" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /open image/i })).toHaveAccessibleDescription(
      "A face measures below the softness bound.",
    );
  });

  it("gives an estimate its own mark, apart from measurements", () => {
    render(
      <AssetCard
        asset={{
          ...base,
          evaluation: { counts: { warn: 2, pass: 3 }, worst: "warn", findings: [soft, identity] },
        }}
      />,
    );
    expect(screen.getByRole("img", { name: "Soft face" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "May not match the reference face" })).toBeInTheDocument();
  });
});
