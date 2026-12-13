import { useState } from "react";
import type { CompiledUnused, TurnView } from "../../api/types";
import { ROLE_LABEL, describePlan, imageCount, promptSourceWords } from "../../lib/conversation";
import { useStore } from "../../store/useStore";
import { AssetThumb } from "../characters/AssetThumb";
import { Icon } from "../icons";
import { useWorkspace } from "./workspace";

const RAN_ON: Record<string, string> = { local: "This computer", remote: "Remote GPU" };

function unusedWords(item: CompiledUnused, setName: (id: number) => string | undefined): string {
  const what =
    item.reference_set != null
      ? (setName(item.reference_set) ?? `Reference set ${item.reference_set}`)
      : item.asset_id != null
        ? `Picture ${item.asset_id}`
        : item.role
          ? (ROLE_LABEL[item.role as keyof typeof ROLE_LABEL] ?? item.role)
          : "";
  return what ? `${what}: ${item.reason}` : item.reason;
}

/**
 * "How this was made": where it ran and why, what the model was told, which
 * pictures it saw in which order, and every decision and omission, in words.
 * The body mounts only while open, so a long thread does not hold the
 * reference thumbnails of every turn.
 */
export function HowMade({ view }: { view: TurnView }) {
  const [open, setOpen] = useState(false);
  const { sets } = useWorkspace();
  const specs = useStore((s) => s.specs);
  const compiled = view.compiled;
  const jobCount = compiled?.job_count ?? compiled?.jobs.length ?? 0;
  const setName = (id: number) => sets.get(id)?.name;
  const kindName = (kind: string) => specs.find((s) => s.kind === kind || s.id === kind)?.title;
  const modelKey = view.jobs.find((j) => j.model_key)?.model_key;
  const modelName = modelKey ? modelKey.split("/").pop() : undefined;

  return (
    <details
      className="group/how rounded-control border border-edge bg-panel"
      open={open}
      onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}
    >
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-control px-3 py-2 text-xs text-fg-muted hover:text-fg [&::-webkit-details-marker]:hidden">
        <Icon name="chevron-right" size={14} className="transition-transform group-open/how:rotate-90" />
        How this was made
      </summary>
      {open && (
        <div className="space-y-4 border-t border-edge px-4 py-3 text-sm" data-testid="how-made">
          {compiled ? (
            <>
              <p className="text-fg">{describePlan(compiled, { set: setName, kind: kindName })}.</p>
              <dl className="grid gap-x-4 gap-y-2 text-xs sm:grid-cols-[8rem_minmax(0,1fr)]">
                <dt className="text-fg-subtle">Ran on</dt>
                <dd className="text-fg">
                  {RAN_ON[compiled.backend] ?? compiled.backend}
                  {compiled.backend_reason && (
                    <span className="text-fg-muted">. {compiled.backend_reason}</span>
                  )}
                </dd>
                {modelName && (
                  <>
                    <dt className="text-fg-subtle">Model</dt>
                    <dd className="text-fg">{modelName}</dd>
                  </>
                )}
                <dt className="text-fg-subtle">Images</dt>
                <dd className="text-fg">
                  {imageCount(compiled)} in {jobCount}{" "}
                  {jobCount === 1 ? "job" : "jobs"}
                  {compiled.jobs.length > 0 && (
                    <span className="text-fg-muted">
                      {" "}
                      ({compiled.jobs.map((job) => kindName(job.kind) ?? job.kind).join(", ")})
                    </span>
                  )}
                </dd>
              </dl>
              {compiled.prompt &&
                compiled.prompt.source !== "none" &&
                compiled.prompt.text.trim() !== view.text.trim() && (
                  <div>
                    <div className="mb-1 text-xs text-fg-subtle">Prompt</div>
                    <blockquote className="border-l-2 border-edge pl-3 text-sm leading-relaxed whitespace-pre-wrap text-fg">
                      {compiled.prompt.text}
                    </blockquote>
                    <p className="mt-1 text-xs text-fg-muted">{promptSourceWords(compiled.prompt.source)}</p>
                  </div>
                )}
              {compiled.prompt?.source === "text" && (
                <p className="text-xs text-fg-muted">The prompt was your words, as written.</p>
              )}
              {compiled.model_prompt &&
                compiled.model_prompt.trim() !== (compiled.prompt?.text ?? view.text).trim() && (
                  <div>
                    <div className="mb-1 text-xs text-fg-subtle">The model was told</div>
                    <blockquote className="border-l-2 border-accent/60 pl-3 text-sm leading-relaxed whitespace-pre-wrap text-fg">
                      {compiled.model_prompt}
                    </blockquote>
                  </div>
                )}
              {(compiled.reference_plan?.length ?? 0) > 0 && (
                <div>
                  <div className="mb-2 text-xs text-fg-subtle">Pictures the model saw, in order</div>
                  <ol className="flex flex-wrap gap-3">
                    {[...compiled.reference_plan!]
                      .sort((a, b) => a.index - b.index)
                      .map((entry) => {
                        const from = entry.reference_set != null ? setName(entry.reference_set) : undefined;
                        const label = `Image ${entry.index}: ${ROLE_LABEL[entry.role]}${from ? `, ${from}` : ""}`;
                        return (
                          <li key={`${entry.index}-${entry.asset_id}`} className="w-20">
                            <div className="relative">
                              <AssetThumb
                                id={entry.asset_id}
                                alt={label}
                                className="aspect-square rounded-control"
                              />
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
              {compiled.decisions.length > 0 && (
                <div>
                  <div className="mb-1 text-xs text-fg-subtle">Decisions</div>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-fg">
                    {compiled.decisions.map((d, i) => (
                      <li key={`${d.code}-${i}`}>{d.message}</li>
                    ))}
                  </ul>
                </div>
              )}
              {compiled.unused.length > 0 && (
                <div>
                  <div className="mb-1 text-xs text-fg-subtle">Not used</div>
                  <ul className="list-disc space-y-1 pl-5 text-sm text-fg-muted">
                    {compiled.unused.map((item, i) => (
                      <li key={i}>{unusedWords(item, setName)}</li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          ) : (
            <div className="space-y-2 text-xs text-fg-muted">
              <p>This turn has no recorded explanation; it was made before turns kept one.</p>
              {view.jobs.length > 0 && (
                <p>It ran {view.jobs.map((job) => kindName(job.kind) ?? job.kind).join(", ")}.</p>
              )}
            </div>
          )}
        </div>
      )}
    </details>
  );
}
