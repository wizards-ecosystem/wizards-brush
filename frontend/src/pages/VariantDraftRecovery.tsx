import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { VariantRecipeSpec } from "../api/types";
import { jsonDataUrl, rawJsonDataUrl } from "../lib/jsonDownload";
import { paths } from "../routes/paths";

export function VariantDraftRecovery() {
  const [query] = useSearchParams();
  const fromSet = Number(query.get("from_set")) || null;
  const recipeId = Number(query.get("recipe")) || null;
  const [draft] = useState(() => {
    try {
      return localStorage.getItem("variant-set-draft-v1");
    } catch {
      return null;
    }
  });
  const [loaded, setLoaded] = useState<{ key: string; recipe?: VariantRecipeSpec; error?: string } | null>(
    null,
  );
  const key = [fromSet, recipeId].join(":");

  useEffect(() => {
    if (!fromSet && !recipeId) return;
    let active = true;
    const saved = fromSet ? api.variantSet(fromSet) : api.variantRecipe(recipeId!);
    saved.then(
      ({ recipe }) => active && setLoaded({ key, recipe }),
      (error) => active && setLoaded({ key, error: String(error) }),
    );
    return () => {
      active = false;
    };
  }, [fromSet, recipeId, key]);

  const current = loaded?.key === key ? loaded : null;
  return (
    <section className="mx-auto max-w-3xl space-y-4 p-4 sm:p-8">
      <h1 className="text-2xl font-semibold">Variant set recovery</h1>
      <p className="text-sm text-fg-muted">
        The visual batch editor is no longer part of Studio. Existing sets, outputs and recipes are unchanged.
        For visual batch authoring, use ComfyUI or open this project with Brush 0.5.0.
      </p>
      <div className="flex flex-wrap gap-2">
        <Link to={paths.collections} className="btn">
          Open existing variant sets
        </Link>
        {draft && (
          <a href={rawJsonDataUrl(draft)} download="brush-variant-draft.json" className="btn">
            Download this browser's draft
          </a>
        )}
        {current?.recipe && (
          <a href={jsonDataUrl(current.recipe)} download="brush-variant-recipe.json" className="btn">
            Download saved recipe
          </a>
        )}
      </div>
      {current?.error && (
        <p role="alert" className="text-sm text-danger">
          {current.error}
        </p>
      )}
      {(fromSet || recipeId) && !current && (
        <p role="status" className="text-sm text-fg-muted">
          Looking up the saved recipe…
        </p>
      )}
      {current && !current.recipe && !current.error && (
        <p className="text-sm text-fg-muted">No recipe was saved for this item.</p>
      )}
    </section>
  );
}
