import { useState } from "react";
import { ApiError, api } from "../../api/client";
import type { Asset, IdentityScoreResult } from "../../api/types";
import { describeScore, formatSimilarity } from "../../lib/characters";
import { GalleryPicker } from "../GalleryPicker";
import { Button, Spinner } from "../ui";
import { AssetThumb } from "./AssetThumb";
import { ToneDot } from "./ReferenceHealth";

type Check =
  | { state: "checking"; asset: Asset }
  | { state: "done"; asset: Asset; result: IdentityScoreResult }
  | { state: "error"; asset: Asset; message: string };

/** Score any library image against the saved character, in words first. */
export function CheckImage({
  setId,
  revision,
  usable,
  referenceIds,
}: {
  setId: number;
  revision: number;
  /** Usable references in the saved revision; null while unknown. */
  usable: number | null;
  referenceIds: number[];
}) {
  const [picking, setPicking] = useState(false);
  const [check, setCheck] = useState<Check | null>(null);

  const run = async (asset: Asset) => {
    setPicking(false);
    setCheck({ state: "checking", asset });
    try {
      const result = await api.scoreReferenceSetIdentity(setId, [asset.id], revision);
      setCheck({ state: "done", asset, result });
    } catch (error) {
      const message =
        error instanceof ApiError && error.code === "no_usable_references"
          ? "Add at least one reference with one clear face first."
          : `${error instanceof Error ? error.message : error}`;
      setCheck({ state: "error", asset, message });
    }
  };

  const blocked = usable === 0;
  return (
    <section aria-labelledby="check-title" className="space-y-3" data-testid="check-image">
      <div>
        <h2 id="check-title" className="text-base font-semibold">
          Check an image
        </h2>
        <p className="mt-0.5 text-xs text-muted">
          See whether the face in any picture scores as this character.
        </p>
      </div>
      {check && (
        <div className="flex gap-3 rounded-[8px] bg-panel2 p-2" aria-live="polite" data-testid="check-result">
          <AssetThumb id={check.asset.id} className="size-20 shrink-0 rounded-[5px]" />
          <div className="min-w-0 flex-1 text-sm">
            {check.state === "checking" ? (
              <span role="status" className="flex items-center gap-2 text-muted">
                <Spinner /> Checking. The first look at an image can take a few seconds.
              </span>
            ) : check.state === "error" ? (
              <p className="text-danger">{check.message}</p>
            ) : (
              <ScoreView result={check.result} referenceIds={referenceIds} />
            )}
          </div>
        </div>
      )}
      <Button
        size="sm"
        icon="search"
        disabled={blocked || check?.state === "checking"}
        onClick={() => setPicking(true)}
      >
        {check ? "Check another image" : "Choose an image"}
      </Button>
      {blocked && (
        <p className="text-xs text-muted">This needs at least one reference with one clear face.</p>
      )}
      {picking && (
        <GalleryPicker
          title="Choose an image to check"
          onClose={() => setPicking(false)}
          onPick={(a) => void run(a)}
        />
      )}
    </section>
  );
}

function ScoreView({ result, referenceIds }: { result: IdentityScoreResult; referenceIds: number[] }) {
  const score = result.scores[0];
  if (!score) return <p className="text-muted">No result came back.</p>;
  const nearest = score.nearest_reference ? referenceIds.indexOf(score.nearest_reference) + 1 : 0;
  const words = describeScore(score, nearest || undefined);
  return (
    <div className="space-y-1.5">
      <p className="flex items-start gap-2 font-medium" data-testid="check-verdict">
        <span className="pt-1.5">
          <ToneDot tone={words.tone} />
        </span>
        <span>{words.verdict}</span>
      </p>
      {words.notes.map((note) => (
        <p key={note} className="text-xs text-muted">
          {note}
        </p>
      ))}
      {score.similarity !== null && (
        <details className="text-xs text-muted">
          <summary className="cursor-pointer hover:text-ink">Show the numbers</summary>
          <p className="technical mt-1">
            similarity {formatSimilarity(score.similarity)}, bound {formatSimilarity(result.threshold.value)}
            {nearest ? `, nearest reference ${nearest} at ${formatSimilarity(score.nearest_similarity)}` : ""}
          </p>
          <p className="mt-1">
            Compared with the average of {result.usable} usable reference{result.usable === 1 ? "" : "s"}.
            Faces only: hair, build and clothes are not measured.
          </p>
        </details>
      )}
    </div>
  );
}
