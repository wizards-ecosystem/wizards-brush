import type { CompiledTurn } from "../../api/types";
import { ROLE_LABEL } from "../../lib/conversation";
import { AssetThumb } from "../characters/AssetThumb";
import { useWorkspace } from "./workspace";

export function PromptPlan({ compiled, preview = false }: { compiled: CompiledTurn; preview?: boolean }) {
  const { sets } = useWorkspace();
  const first = compiled.execution?.[0];
  const original = compiled.prompt?.text;
  const prompt = compiled.model_prompt || first?.params?.prompt || original;
  const references = compiled.reference_plan ?? [];
  const multiple = (compiled.job_count ?? compiled.jobs.length) > 1;
  return (
    <>
      {multiple && <p className="text-xs text-fg-muted">Showing the first job only.</p>}
      {preview && first?.model && (
        <p className="text-xs text-fg-subtle">
          Model <span className="text-fg wrap-anywhere">{first.model}</span>
        </p>
      )}
      {prompt && (preview || prompt.trim() !== original?.trim()) && (
        <div>
          {!preview && <div className="mb-1 text-xs text-fg-subtle">Planned prompt</div>}
          <blockquote className="border-l-2 border-accent/60 pl-3 text-sm leading-relaxed whitespace-pre-wrap wrap-anywhere text-fg">
            {prompt}
          </blockquote>
        </div>
      )}
      {references.length > 0 && (
        <div>
          <div className="mb-2 text-xs text-fg-subtle">Reference images in order</div>
          <ol className="flex flex-wrap gap-3">
            {[...references]
              .sort((a, b) => a.index - b.index)
              .map((entry) => {
                const from = entry.reference_set != null ? sets.get(entry.reference_set)?.name : undefined;
                const label = `Image ${entry.index}: ${ROLE_LABEL[entry.role]}${from ? `, ${from}` : ""}`;
                return (
                  <li key={`${entry.index}-${entry.asset_id}`} className="w-20">
                    <div className="relative">
                      <AssetThumb id={entry.asset_id} alt={label} className="aspect-square rounded-control" />
                      <span className="technical absolute top-1 left-1 rounded-control bg-bg/85 px-1.5 text-2xs text-fg">
                        {entry.index}
                      </span>
                    </div>
                    <div className="mt-1 text-2xs leading-tight text-fg-muted">
                      {ROLE_LABEL[entry.role]}
                      {from && <div className="truncate text-fg-subtle">{from}</div>}
                    </div>
                  </li>
                );
              })}
          </ol>
        </div>
      )}
      {compiled.reference_skipped?.map((entry) => (
        <p key={`${entry.role}-${entry.asset_id}`} className="text-xs text-fg-muted">
          Skipped {ROLE_LABEL[entry.role].toLowerCase()} image #{entry.asset_id} ({entry.reason}).
        </p>
      ))}
    </>
  );
}
