import { memo, useId } from "react";
import type { Asset } from "../api/types";
import { tileMarks } from "../lib/evaluations";
import { Icon } from "./icons";

function AssetCardImpl({
  asset,
  onClick,
  selectable,
  selected,
  onToggleSelect,
  tabIndex,
  position,
}: {
  asset: Asset;
  onClick?: (asset: Asset) => void;
  selectable?: boolean;
  selected?: boolean;
  onToggleSelect?: (asset: Asset) => void;
  /** Roving focus: a windowed grid leaves one tile in the tab order. */
  tabIndex?: number;
  /** Place in a feed of unknown or partly loaded length (-1 = unknown). */
  position?: { index: number; size: number };
}) {
  const description = asset.meta?.prompt || asset.generator || asset.filename;
  const { measured, estimated } = tileMarks(asset.evaluation);
  const findingsId = useId();
  const findingLines = [measured?.line, estimated?.line].filter(Boolean);
  return (
    <article
      className={`media-tile group aspect-square transition-transform duration-150 ${selected ? "media-tile-selected" : "hover:-translate-y-0.5"}`}
      style={{ contentVisibility: "auto", containIntrinsicSize: "180px 180px" }}
      aria-posinset={position ? position.index + 1 : undefined}
      aria-setsize={position?.size}
    >
      <img src={asset.thumb_url || asset.url} alt="" className="h-full w-full object-cover" loading="lazy" />
      <button
        className="absolute inset-0 z-[1] text-left"
        onClick={() => onClick?.(asset)}
        tabIndex={tabIndex}
        aria-label={`Open ${asset.kind}: ${description}`}
        aria-describedby={findingLines.length ? findingsId : undefined}
        title={description}
      />

      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-[2] translate-y-full border-t border-white/10 bg-black/76 px-2 py-1.5 transition-transform duration-150 group-hover:translate-y-0 group-focus-within:translate-y-0">
        <div className="flex items-center justify-between gap-2">
          <span className="truncate text-[10px] text-white/88">{asset.generator}</span>
          {asset.rating > 0 && (
            <span className="flex shrink-0 items-center gap-0.5 text-[9px] text-warn">
              <Icon name="star" size={11} />
              {asset.rating}
            </span>
          )}
        </div>
        {findingLines.length > 0 && (
          <div id={findingsId} className="mt-0.5 text-3xs leading-snug text-fg-muted">
            {findingLines.join(" ")}
          </div>
        )}
      </div>

      <div className="pointer-events-none absolute left-2 top-2 z-[2] flex items-center gap-1.5">
        {asset.favorite && (
          <span className="flex size-6 items-center justify-center rounded-[5px] bg-black/70 text-accent">
            <Icon name="heart" size={14} />
          </span>
        )}
        {asset.kind === "video" && (
          <span className="flex size-6 items-center justify-center rounded-[5px] bg-black/70 text-white">
            <Icon name="video" size={14} />
          </span>
        )}
        {/* Both tiles stay visible. If you deliberately reran something, seeing
            it vanish from the gallery reads as a bug — telling you two results
            came out identical is useful, hiding one of them is not. Each copy is
            still its own file on disk, so deleting one leaves the other whole. */}
        {(asset.copies ?? 1) > 1 && (
          <span
            className="technical flex h-6 items-center gap-1 rounded-[5px] bg-black/70 px-1.5 text-[10px] text-white/80"
            title={`${asset.copies} images in your gallery are pixel-identical to this one`}
          >
            <Icon name="copy" size={11} />
            {asset.copies}
          </span>
        )}
        {measured && (
          <span
            role="img"
            aria-label={measured.name}
            className="flex size-5 items-center justify-center rounded-control bg-black/70 text-warn"
          >
            <Icon name="alert" size={12} />
          </span>
        )}
        {estimated && (
          <span
            role="img"
            aria-label={estimated.name}
            className="flex size-5 items-center justify-center rounded-control bg-black/70 text-accent2"
          >
            <Icon name="character" size={12} />
          </span>
        )}
        {asset.is_missing && (
          <span
            className="flex size-6 items-center justify-center rounded-[5px] bg-black/70 text-warn"
            title="The file for this asset is missing from disk"
          >
            <Icon name="alert" size={14} />
          </span>
        )}
      </div>

      {selectable && (
        <button
          className={`absolute right-2 top-2 z-[3] flex size-7 items-center justify-center rounded-[5px] border transition-all ${
            selected
              ? "border-accent bg-accent text-[#17100d]"
              : "border-white/40 bg-black/66 text-transparent opacity-100 hover:border-white hover:text-white md:opacity-0 md:group-hover:opacity-100 md:group-focus-within:opacity-100"
          }`}
          onClick={(event) => {
            event.stopPropagation();
            onToggleSelect?.(asset);
          }}
          aria-label={selected ? "Deselect asset" : "Select asset"}
          aria-pressed={selected}
          tabIndex={tabIndex}
        >
          <Icon name="check" size={14} />
        </button>
      )}

      {selected && (
        <>
          <span className="pointer-events-none absolute bottom-0 left-0 z-[3] h-8 w-[3px] bg-accent" />
          <span className="pointer-events-none absolute bottom-0 left-0 z-[3] h-[3px] w-8 bg-accent" />
        </>
      )}
    </article>
  );
}

export const AssetCard = memo(AssetCardImpl);
