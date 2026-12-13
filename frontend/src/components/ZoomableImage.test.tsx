import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { fireEvent } from "@testing-library/react";
import { ZoomableImage } from "./ZoomableImage";

function stubPaintedSize(img: HTMLImageElement, width: number, height: number, left = 0, top = 0) {
  Object.defineProperty(img, "naturalWidth", { configurable: true, value: width });
  Object.defineProperty(img, "naturalHeight", { configurable: true, value: height });
  img.getBoundingClientRect = () =>
    ({
      x: left,
      y: top,
      left,
      top,
      right: left + width,
      bottom: top + height,
      width,
      height,
      toJSON() {
        return {};
      },
    }) as DOMRect;
}

const style = (el: HTMLElement) => el.getAttribute("style") || "";

describe("ZoomableImage", () => {
  it("starts fitted at 1x", () => {
    render(<ZoomableImage src="/a.png" alt="a" />);
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(1)");
  });

  it("zooms in on wheel up and never below fit", () => {
    const { container } = render(<ZoomableImage src="/a.png" alt="a" />);
    const box = container.firstChild as HTMLElement;

    fireEvent.wheel(box, { deltaY: -500, clientX: 100, clientY: 100 });
    const zoomed = style(screen.getByAltText("a").parentElement!);
    expect(zoomed).not.toContain("scale(1)");

    // scrolling back out clamps at fit rather than inverting the image
    fireEvent.wheel(box, { deltaY: 5000, clientX: 100, clientY: 100 });
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(1)");
  });

  it("offers a way back to fit once zoomed", () => {
    const { container } = render(<ZoomableImage src="/a.png" alt="a" />);
    fireEvent.wheel(container.firstChild as HTMLElement, {
      deltaY: -800,
      clientX: 50,
      clientY: 50,
    });
    const fit = screen.getByLabelText("Reset zoom");
    fireEvent.click(fit);
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(1)");
  });

  it("double-click toggles between fit and zoomed", () => {
    const { container } = render(<ZoomableImage src="/a.png" alt="a" />);
    const box = container.firstChild as HTMLElement;
    fireEvent.doubleClick(box, { clientX: 10, clientY: 10 });
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(2)");
    fireEvent.doubleClick(box, { clientX: 10, clientY: 10 });
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(1)");
  });

  it("resets when the image changes", () => {
    /* Arrowing through the gallery while zoomed would otherwise land on an
       arbitrary crop of the next image. */
    const { container, rerender } = render(<ZoomableImage src="/a.png" alt="a" />);
    fireEvent.doubleClick(container.firstChild as HTMLElement, { clientX: 10, clientY: 10 });
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(2)");

    rerender(<ZoomableImage src="/b.png" alt="b" />);
    expect(style(screen.getByAltText("b").parentElement!)).toContain("scale(1)");
  });

  it("maps a pick-mode click onto image pixels, not the letterbox", () => {
    const onPick = vi.fn();
    const { container } = render(<ZoomableImage src="/a.png" alt="a" pickMode onPick={onPick} />);
    stubPaintedSize(screen.getByAltText("a") as HTMLImageElement, 200, 100, 40, 10);
    fireEvent.pointerDown(container.firstChild as HTMLElement, { clientX: 90, clientY: 35 });
    expect(onPick).toHaveBeenCalledWith(50, 25);
  });

  it("does not zoom on wheel or double-click while picking a region", () => {
    const { container } = render(<ZoomableImage src="/a.png" alt="a" pickMode />);
    const box = container.firstChild as HTMLElement;
    fireEvent.wheel(box, { deltaY: -500, clientX: 100, clientY: 100 });
    fireEvent.doubleClick(box, { clientX: 10, clientY: 10 });
    expect(style(screen.getByAltText("a").parentElement!)).toContain("scale(1)");
  });
});
