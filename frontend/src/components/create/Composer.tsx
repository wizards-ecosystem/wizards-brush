import { useId, useLayoutEffect, useState, type ReactNode, type RefObject } from "react";
import type { Binding, CompiledTurn, Control, ProfileRole, SessionState } from "../../api/types";
import { ROLE_LABEL } from "../../lib/conversation";
import {
  IMAGE_ROLES,
  MAX_COUNT,
  MIN_COUNT,
  clampCount,
  effectiveState,
  isSetBinding,
  type Composer as ComposerState,
  type RefusalSlot,
} from "../../lib/intent";
import { AssetThumb } from "../characters/AssetThumb";
import { Icon } from "../icons";
import { Button, SegmentedControl } from "../ui";
import { AddReference } from "./AddReference";
import { PromptPlan } from "./PromptPlan";
import { useWorkspace } from "./workspace";

export interface Problem {
  detail: string;
  slot: RefusalSlot;
}

export type PlanLine =
  | { status: "idle" }
  | { status: "pending" }
  | { status: "ready"; line: string; compiled: CompiledTurn; review?: string }
  | { status: "refused"; problem: Problem }
  | { status: "failed"; detail: string };

export const BACKEND_KEY = "backend";

function PlanPreview({ line, compiled, review }: { line: string; compiled: CompiledTurn; review?: string }) {
  const [open, setOpen] = useState(!!review);
  return (
    <details className="group/plan" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="flex cursor-pointer list-none flex-wrap items-center gap-x-3 gap-y-1 text-fg-muted hover:text-fg [&::-webkit-details-marker]:hidden">
        <span>{line}</span>
        <span className="inline-flex items-center gap-1 text-fg">
          <Icon name="chevron-right" size={13} className="transition-transform group-open/plan:rotate-90" />
          Planned prompt
        </span>
      </summary>
      {open && (
        <div className="mt-2 max-h-[30dvh] space-y-2 overflow-y-auto rounded-control border border-edge bg-panel2 p-3">
          <PromptPlan compiled={compiled} preview />
        </div>
      )}
    </details>
  );
}

function RefusalNote({ id, problem }: { id: string; problem: Problem | null }) {
  if (!problem) return null;
  return (
    <p id={id} role="alert" className="mt-1 text-xs text-danger">
      {problem.detail}
    </p>
  );
}

function Stepper({
  value,
  onChange,
  describedBy,
}: {
  value: number;
  onChange: (n: number) => void;
  describedBy?: string;
}) {
  return (
    <div
      className="inline-flex items-center rounded-control border border-edge bg-panel2"
      role="group"
      aria-label="Number of images"
      aria-describedby={describedBy}
    >
      <button
        type="button"
        className="flex size-9 items-center justify-center rounded-control text-fg-muted hover:text-fg disabled:opacity-40"
        aria-label="Fewer images"
        disabled={value <= MIN_COUNT}
        onClick={() => onChange(clampCount(value - 1))}
      >
        <span aria-hidden="true" className="text-base leading-none">
          -
        </span>
      </button>
      <output className="technical min-w-8 text-center text-sm text-fg" aria-live="polite">
        {value}
      </output>
      <button
        type="button"
        className="flex size-9 items-center justify-center rounded-control text-fg-muted hover:text-fg disabled:opacity-40"
        aria-label="More images"
        disabled={value >= MAX_COUNT}
        onClick={() => onChange(clampCount(value + 1))}
      >
        <Icon name="plus" size={14} />
      </button>
    </div>
  );
}

function SettingSelect({
  label,
  value,
  options,
  defaultLabel,
  onChange,
  describedBy,
}: {
  label: string;
  value: string;
  options: Array<{ value: string; label: string }>;
  defaultLabel: string;
  onChange: (value: string) => void;
  describedBy?: string;
}) {
  const id = useId();
  return (
    <div className="flex items-center gap-1.5">
      <label htmlFor={id} className="text-2xs text-fg-subtle">
        {label}
      </label>
      <select
        id={id}
        className="min-h-9 rounded-control border border-edge bg-panel2 px-2 text-xs text-fg"
        value={value}
        aria-describedby={describedBy}
        onChange={(event) => onChange(event.target.value)}
      >
        <option value="">{defaultLabel}</option>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

function controlOptions(control: Control | undefined): Array<{ value: string; label: string }> {
  return (control?.options ?? [])
    .filter((o) => o !== "Custom")
    .map((o) => ({ value: o, label: control?.option_labels?.[o] ?? o }));
}

/**
 * The composer: words, what the turn acts on, the references and settings the
 * conversation carries, and one quiet line of what will run. Everything here
 * is explicit; nothing is guessed from the words.
 */
export function Composer({
  composer,
  onChange,
  inherited,
  hasParent,
  continuing,
  onStopContinuing,
  plan,
  sendProblem,
  sending,
  blocked,
  onSend,
  controls,
  remoteAvailable,
  textareaRef,
  notice,
}: {
  composer: ComposerState;
  onChange: (update: (c: ComposerState) => ComposerState) => void;
  inherited: SessionState;
  hasParent: boolean;
  continuing: string | null;
  onStopContinuing: () => void;
  plan: PlanLine;
  sendProblem: Problem | null;
  sending: boolean;
  blocked: boolean;
  onSend: () => void;
  controls: { aspect?: Control; quality?: Control };
  remoteAvailable: boolean;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  notice?: ReactNode;
}) {
  const { sets } = useWorkspace();
  const [adding, setAdding] = useState<{ role?: ProfileRole } | null>(null);
  const ids = useId();
  const effective = effectiveState(inherited, composer);
  const problem = (slot: RefusalSlot): Problem | null => {
    if (sendProblem?.slot === slot) return sendProblem;
    if (plan.status === "refused" && plan.problem.slot === slot) return plan.problem;
    return null;
  };
  const noteId = (slot: string) => `${ids}-${slot.replace(/[^a-z0-9]/gi, "-")}`;
  const describe = (slot: RefusalSlot) => (problem(slot) ? noteId(slot) : undefined);

  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 320)}px`;
  }, [composer.text, textareaRef]);

  const setRole = (role: ProfileRole, binding: Binding | null) =>
    onChange((c) => {
      const references = { ...c.references };
      if (binding === null && inherited.references[role] === undefined) delete references[role];
      else references[role] = binding;
      return { ...c, references };
    });

  const setSetting = (key: string, raw: string) =>
    onChange((c) => {
      const settings = { ...c.settings };
      const has = Object.prototype.hasOwnProperty.call(inherited.settings, key);
      if (raw === "") {
        if (has) settings[key] = null;
        else delete settings[key];
      } else if (has && inherited.settings[key] === raw) {
        delete settings[key];
      } else {
        settings[key] = raw;
      }
      return { ...c, settings };
    });

  const settingValue = (key: string) => {
    const value = effective.settings[key];
    return value == null ? "" : String(value);
  };

  const bindingLabel = (binding: Binding) => {
    if (!isSetBinding(binding)) return binding.length === 1 ? "1 picture" : `${binding.length} pictures`;
    const name = sets.get(binding.reference_set)?.name ?? `Saved set ${binding.reference_set}`;
    const count = binding.asset_ids?.length ?? 0;
    return count ? `${name} · ${count} selected ${count === 1 ? "view" : "views"}` : name;
  };

  const bound = IMAGE_ROLES.filter((role) => effective.references[role]);
  const canSend = !blocked && !sending && (composer.text.trim() !== "" || composer.target != null);
  const variations = composer.target != null && composer.mode === "variations";
  const fresh = hasParent && composer.target == null;
  const textNote = describe(variations || problem("text") ? "text" : "prompt");
  const placed = new Set<RefusalSlot>([
    "references",
    "text",
    "prompt",
    "count",
    `setting:${BACKEND_KEY}`,
    ...IMAGE_ROLES.map((role) => `role:${role}` as const),
    ...(composer.target != null ? (["target"] as const) : []),
    ...(composer.target != null && composer.mode === "variations" ? (["keep"] as const) : []),
    ...(controls.aspect ? (["setting:aspect"] as const) : []),
    ...(controls.quality ? (["setting:quality"] as const) : []),
  ]);
  const active = sendProblem ?? (plan.status === "refused" ? plan.problem : null);
  const general = active && !placed.has(active.slot) ? active : null;
  const where = [
    { value: "local", label: "This computer" },
    ...(remoteAvailable || effective.settings[BACKEND_KEY] === "remote"
      ? [{ value: "remote", label: "Remote GPU" }]
      : []),
  ];

  return (
    <form
      className="max-h-[85%] shrink-0 overflow-y-auto border-t border-edge bg-panel px-3 pt-3 pb-3 sm:px-6"
      aria-label="Compose"
      onSubmit={(event) => {
        event.preventDefault();
        if (canSend) onSend();
      }}
    >
      <div className="mx-auto w-full max-w-5xl space-y-2.5">
        {notice}
        {continuing !== null && (
          <div className="flex items-center gap-2 text-xs text-fg-muted">
            <Icon name="history" size={14} className="text-accent" />
            <span className="min-w-0 truncate">
              Continuing from an earlier turn{continuing ? `: ${continuing}` : ""}
            </span>
            <button type="button" className="shrink-0 text-fg underline" onClick={onStopContinuing}>
              Back to the latest
            </button>
          </div>
        )}

        {composer.target != null && (
          <div className="flex flex-wrap items-start gap-3 rounded-panel border border-edge bg-panel2 p-2">
            <div className="flex items-center gap-2">
              <AssetThumb
                id={composer.target}
                alt="The image this turn acts on"
                className="size-14 rounded-control"
              />
              <div className="space-y-1">
                <SegmentedControl
                  label="What to do with this image"
                  value={composer.mode === "variations" ? "variations" : "edit"}
                  onChange={(mode) => onChange((c) => ({ ...c, mode }))}
                  options={[
                    { value: "edit", label: "Edit" },
                    { value: "variations", label: "Variations" },
                  ]}
                />
                <RefusalNote id={noteId("target")} problem={problem("target")} />
              </div>
            </div>
            {composer.mode === "variations" && (
              <div className="min-w-0 flex-1">
                <div
                  className="flex flex-wrap items-center gap-1"
                  role="group"
                  aria-label="Keep from this image"
                  aria-describedby={describe("keep")}
                >
                  <span className="mr-1 text-2xs text-fg-subtle">Keep</span>
                  {IMAGE_ROLES.map((role) => {
                    const on = composer.keep.includes(role);
                    return (
                      <button
                        key={role}
                        type="button"
                        className={`chip min-h-8 px-2 text-2xs ${on ? "chip-active" : ""}`}
                        aria-pressed={on}
                        onClick={() =>
                          onChange((c) => ({
                            ...c,
                            keep: on
                              ? c.keep.filter((r) => r !== role)
                              : IMAGE_ROLES.filter((r) => r === role || c.keep.includes(r)),
                          }))
                        }
                      >
                        {ROLE_LABEL[role]}
                      </button>
                    );
                  })}
                </div>
                <RefusalNote id={noteId("keep")} problem={problem("keep")} />
                <label htmlFor={`${ids}-prompt`} className="mt-2 block text-2xs text-fg-subtle">
                  New description, optional
                </label>
                <input
                  id={`${ids}-prompt`}
                  className="input mt-1 min-h-9 py-1.5 text-sm"
                  placeholder="Empty reuses the prompt that made this image"
                  value={composer.prompt}
                  maxLength={8000}
                  aria-describedby={describe("prompt")}
                  onChange={(event) => onChange((c) => ({ ...c, prompt: event.target.value }))}
                />
                <RefusalNote id={noteId("prompt")} problem={problem("prompt")} />
              </div>
            )}
            <button
              type="button"
              className="ml-auto inline-flex items-center gap-1 rounded-control px-2 py-1 text-xs text-fg-muted hover:text-fg"
              onClick={() => onChange((c) => ({ ...c, target: null, mode: "generate" }))}
            >
              <Icon name="close" size={13} />
              Stop using this image
            </button>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-1.5" aria-label="References this turn carries">
          {bound.map((role) => {
            const id = noteId(`role:${role}`);
            const refused = problem(`role:${role}`);
            return (
              <div key={role} className="flex flex-col">
                <span
                  className={`inline-flex items-center rounded-control border bg-panel2 text-xs ${
                    refused ? "border-danger" : "border-edge"
                  }`}
                >
                  <button
                    type="button"
                    className="inline-flex min-h-8 items-center gap-1.5 rounded-l-control py-1 pr-1 pl-2 hover:text-fg"
                    aria-label={`${ROLE_LABEL[role]}: ${bindingLabel(effective.references[role]!)}. Replace`}
                    aria-describedby={refused ? id : undefined}
                    onClick={() => setAdding({ role })}
                  >
                    <span className="text-fg-subtle">{ROLE_LABEL[role]}</span>
                    <span className="text-fg">{bindingLabel(effective.references[role]!)}</span>
                  </button>
                  <button
                    type="button"
                    className="flex size-8 items-center justify-center rounded-r-control text-fg-subtle hover:text-fg"
                    aria-label={`Remove ${ROLE_LABEL[role].toLowerCase()}`}
                    onClick={() => setRole(role, null)}
                  >
                    <Icon name="close" size={12} />
                  </button>
                </span>
                <RefusalNote id={id} problem={refused} />
              </div>
            );
          })}
          <button
            type="button"
            className="inline-flex min-h-8 items-center gap-1 rounded-control border border-dashed border-edge px-2 text-xs text-fg-muted hover:border-fg-subtle hover:text-fg"
            aria-describedby={describe("references")}
            onClick={() => setAdding({})}
          >
            <Icon name="plus" size={13} />
            Add reference
          </button>
          <RefusalNote id={noteId("references")} problem={problem("references")} />
          {IMAGE_ROLES.filter((role) => !bound.includes(role) && problem(`role:${role}`)).map((role) => (
            <RefusalNote key={role} id={noteId(`role:${role}`)} problem={problem(`role:${role}`)} />
          ))}
        </div>

        <div className="flex items-end gap-2">
          <div className="min-w-0 flex-1">
            <label htmlFor={`${ids}-text`} className="sr-only">
              Describe the image
            </label>
            <textarea
              id={`${ids}-text`}
              ref={textareaRef}
              rows={1}
              className="input max-h-80 min-h-11 resize-none py-2.5 text-[15px] leading-relaxed"
              placeholder={
                composer.target != null
                  ? composer.mode === "variations"
                    ? "Your request, kept with the turn and not sent to the model"
                    : "Describe the change"
                  : "Describe the image you want"
              }
              value={composer.text}
              aria-describedby={textNote ?? (fresh ? `${ids}-fresh` : undefined)}
              onChange={(event) => onChange((c) => ({ ...c, text: event.target.value }))}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  if (canSend) onSend();
                }
              }}
            />
            <RefusalNote id={noteId("text")} problem={problem("text")} />
            {!variations && <RefusalNote id={noteId("prompt")} problem={problem("prompt")} />}
          </div>
          <Button type="submit" variant="primary" icon="arrow-up" loading={sending} disabled={!canSend}>
            Send
          </Button>
        </div>
        {fresh && (
          <p id={`${ids}-fresh`} className="text-xs text-fg-muted">
            References and settings carry over. To change a previous image, choose “Edit this”. Repeat any
            instructions you want to keep.
          </p>
        )}

        <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
          <div>
            <div className="flex items-center gap-1.5">
              <span className="text-2xs text-fg-subtle" aria-hidden="true">
                Images
              </span>
              <Stepper
                value={composer.count}
                onChange={(count) => onChange((c) => ({ ...c, count }))}
                describedBy={describe("count")}
              />
            </div>
            <RefusalNote id={noteId("count")} problem={problem("count")} />
          </div>
          {controls.aspect && (
            <div>
              <SettingSelect
                label="Shape"
                value={settingValue("aspect")}
                options={controlOptions(controls.aspect)}
                defaultLabel="Default"
                onChange={(v) => setSetting("aspect", v)}
                describedBy={describe("setting:aspect")}
              />
              <RefusalNote id={noteId("setting:aspect")} problem={problem("setting:aspect")} />
            </div>
          )}
          {controls.quality && (
            <div>
              <SettingSelect
                label="Quality"
                value={settingValue("quality")}
                options={controlOptions(controls.quality)}
                defaultLabel="Default"
                onChange={(v) => setSetting("quality", v)}
                describedBy={describe("setting:quality")}
              />
              <RefusalNote id={noteId("setting:quality")} problem={problem("setting:quality")} />
            </div>
          )}
          <div>
            <SettingSelect
              label="Runs on"
              value={settingValue(BACKEND_KEY)}
              options={where}
              defaultLabel="Automatic"
              onChange={(v) => setSetting(BACKEND_KEY, v)}
              describedBy={describe(`setting:${BACKEND_KEY}`)}
            />
            <RefusalNote id={noteId(`setting:${BACKEND_KEY}`)} problem={problem(`setting:${BACKEND_KEY}`)} />
          </div>
        </div>
        <div className="min-h-5 text-xs" data-testid="plan-line">
          {general ? (
            <p role="alert" className="text-danger">
              {general.detail}
            </p>
          ) : plan.status === "ready" ? (
            <>
              {plan.review && (
                <p role="alert" className="mb-2 text-danger">
                  {plan.review}
                </p>
              )}
              <PlanPreview
                key={plan.compiled.execution_plan_hash}
                line={plan.line}
                compiled={plan.compiled}
                review={plan.review}
              />
            </>
          ) : plan.status === "pending" ? (
            <p className="text-fg-subtle">Checking what will run</p>
          ) : plan.status === "failed" ? (
            <p className="text-fg-subtle">Could not check what will run: {plan.detail}</p>
          ) : null}
        </div>
      </div>

      {adding && (
        <AddReference
          initialRole={adding.role}
          onClose={() => setAdding(null)}
          onBind={(role, binding) => {
            setRole(role, binding);
            setAdding(null);
          }}
        />
      )}
    </form>
  );
}
