import { useEffect, useState } from "react";
import { api } from "../../api/client";
import type { Asset } from "../../api/types";
import { useStore } from "../../store/useStore";
import { Icon } from "../icons";

/** A gallery asset by id, from the recent-assets snapshot when it is there. */
export function AssetThumb({
  id,
  alt = "",
  className = "",
  fit = "cover",
}: {
  id: number | null;
  alt?: string;
  className?: string;
  fit?: "cover" | "contain";
}) {
  const cached = useStore((s) => (id === null ? undefined : s.assets.find((a) => a.id === id)));
  const [fetched, setFetched] = useState<{ id: number; asset: Asset | null } | null>(null);
  useEffect(() => {
    if (id === null || cached) return;
    let alive = true;
    api
      .asset(id)
      .then((asset) => alive && setFetched({ id, asset }))
      .catch(() => alive && setFetched({ id, asset: null }));
    return () => {
      alive = false;
    };
  }, [id, cached]);
  const asset = cached ?? (fetched?.id === id ? fetched.asset : null);
  const src = asset?.thumb_url || asset?.url;
  return (
    <div className={`overflow-hidden bg-panel3 ${className}`}>
      {src ? (
        <img
          src={src}
          alt={alt}
          draggable={false}
          className={`size-full ${fit === "cover" ? "object-cover" : "object-contain"}`}
        />
      ) : (
        <span
          className="flex size-full items-center justify-center text-muted"
          role={alt ? "img" : undefined}
          aria-label={alt || undefined}
        >
          <Icon name="image" size={20} />
        </span>
      )}
    </div>
  );
}
