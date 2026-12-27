import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { PresetRead, PresetSummary, Target } from "../api/types";
import { EffectiveSetup } from "../components/studio/EffectiveSetup";
import { InputPickers } from "../components/studio/InputPickers";
import { jsonDataUrl } from "../lib/jsonDownload";
import { OriginBadge } from "../components/studio/PresetPicker";
import { Button } from "../components/ui";
import {
  customizations,
  loadDraft,
  resetToPreset,
  saveDraft,
  switchPreset,
  toRequest,
  type StudioDraft,
} from "../lib/studioDraft";
import { usePreparedRun } from "../lib/usePreparedRun";
import { useSessionResults } from "../lib/useSessionResults";
import { paths } from "../routes/paths";

export function Studio() {
  const location = useLocation();
  const navigate = useNavigate();
  const [initial] = useState(() => loadDraft(localStorage));
  const [{ draft, undo }, setEditor] = useState<{
    draft: StudioDraft;
    undo: { draft: StudioDraft; dropped: string[] } | null;
  }>({ draft: initial.draft, undo: null });
  const [choosing, setChoosing] = useState<string | null>(null);
  const [presets, setPresets] = useState<PresetSummary[] | null>(null);
  const [definition, setDefinition] = useState<PresetRead | null>(null);
  const [error, setError] = useState("");
  const [ids, setIds] = useState<number[]>([]);
  const selecting = useRef(0);
  const request = toRequest(draft);
  const run = usePreparedRun(request);
  const current =
    definition?.id === draft.presetId && definition?.revision === draft.revision ? definition : null;
  const summary = presets?.find((preset) => preset.id === draft.presetId) ?? current;
  const handed = location.state as { presetId?: string; revision?: number } | null;
  const pendingPreset = choosing ?? handed?.presetId ?? null;
  const update = (changes: Partial<StudioDraft>) =>
    setEditor((previous) => ({ ...previous, draft: { ...previous.draft, ...changes } }));

  useEffect(() => {
    saveDraft(localStorage, draft);
  }, [draft]);

  useEffect(() => {
    let active = true;
    api.studioPresets().then(
      (rows) => active && setPresets(rows),
      (err) => active && setError(String(err)),
    );
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!draft.presetId) return;
    let active = true;
    api.studioPreset(draft.presetId, draft.revision ?? undefined).then(
      (found) => active && setDefinition(found),
      (err) => active && setError(String(err)),
    );
    return () => {
      active = false;
    };
  }, [draft.presetId, draft.revision]);

  useEffect(() => {
    if (!handed?.presetId) return;
    const attempt = ++selecting.current;
    let active = true;
    api.studioPreset(handed.presetId, handed.revision).then(
      (picked) => {
        if (!active || attempt !== selecting.current) return;
        setDefinition(picked);
        setEditor((previous) => ({ draft: switchPreset(previous.draft, picked).draft, undo: null }));
        navigate(paths.studio, { replace: true, state: null });
      },
      (err) => {
        if (!active || attempt !== selecting.current) return;
        setError(String(err));
        navigate(paths.studio, { replace: true, state: null });
      },
    );
    return () => {
      active = false;
    };
  }, [handed?.presetId, handed?.revision, navigate]);

  async function choose(id: string, revision?: number) {
    const attempt = ++selecting.current;
    setChoosing(id);
    if (handed?.presetId) navigate(paths.studio, { replace: true, state: null });
    setError("");
    try {
      const picked = await api.studioPreset(id, revision);
      if (attempt !== selecting.current) return;
      setDefinition(picked);
      setEditor(({ draft }) => {
        const next = switchPreset(draft, picked);
        return { draft: next.draft, undo: draft.presetId ? { draft, dropped: next.dropped } : null };
      });
    } catch (err) {
      if (attempt === selecting.current) setError(String(err));
    } finally {
      if (attempt === selecting.current) setChoosing(null);
    }
  }

  async function generate() {
    const submitted = await run.submit();
    if (!submitted) return;
    setIds((previous) =>
      Array.from(
        new Set([...previous, ...(submitted.job_ids?.length ? submitted.job_ids : [submitted.job_id])]),
      ),
    );
    if (submitted.currentDraft && draft.seed == null) run.newSeed();
  }

  const changed = customizations(draft);
  const styles = current?.definition.prompt?.styles ?? [];
  const pickedStyles = draft.styles ?? current?.definition.prompt?.default_styles ?? [];
  const ready = pendingPreset === null && run.canSubmit && !!draft.prompt.trim() && current !== null;

  return (
    <div className="mx-auto max-w-5xl space-y-4 p-4 sm:p-8">
      <header>
        <h1 className="text-2xl font-semibold">Run a saved preset</h1>
        <p className="text-sm text-fg-muted">
          For a new image or clip without a preset, open the{" "}
          <Link className="underline" to={paths.home}>
            local Studio
          </Link>
          .
        </p>
      </header>
      {initial.warning && (
        <p role="status" className="text-sm text-warn">
          {initial.warning}
        </p>
      )}
      {error && (
        <p role="alert" className="text-sm text-danger">
          {error}
        </p>
      )}
      <form
        className="space-y-4 rounded-panel border border-edge bg-panel p-4"
        onSubmit={(event) => {
          event.preventDefault();
          if (ready) void generate();
        }}
        onKeyDown={(event) => {
          if (
            (event.ctrlKey || event.metaKey) &&
            event.key === "Enter" &&
            !event.nativeEvent.isComposing &&
            ready
          ) {
            event.preventDefault();
            void generate();
          }
        }}
      >
        <label className="block">
          <span className="label">Preset</span>
          <select
            className="input mt-1"
            value={pendingPreset ?? draft.presetId ?? ""}
            onChange={(event) => void choose(event.target.value)}
          >
            <option value="" disabled>
              Choose a preset
            </option>
            {current && !presets?.some((preset) => preset.id === current.id) && (
              <option value={current.id}>{current.name}</option>
            )}
            {presets?.map((preset) => (
              <option key={preset.id} value={preset.id}>
                {preset.name}
              </option>
            ))}
          </select>
        </label>
        {pendingPreset && <p role="status">Loading preset…</p>}
        {summary && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span data-testid="preset-name">{summary.name}</span>
            <OriginBadge preset={summary} />
            {draft.revision != null && <span>Revision {draft.revision}</span>}
            {draft.revision != null && summary.head_revision > draft.revision && (
              <Button size="sm" type="button" onClick={() => void choose(summary.id, summary.head_revision)}>
                Upgrade to revision {summary.head_revision}
              </Button>
            )}
          </div>
        )}
        <div className="flex flex-wrap gap-3 text-xs">
          <Link to={draft.presetId ? paths.preset(draft.presetId) : paths.presets} className="underline">
            Browse or edit preset definitions
          </Link>
          {request && (
            <a className="underline" href={jsonDataUrl(request)} download="brush-preset-request.json">
              Export this request
            </a>
          )}
        </div>
        {undo && (
          <p data-testid="switch-summary" className="text-xs text-fg-muted">
            {undo.dropped.length ? "Not carried over: " + undo.dropped.join(", ") + ". " : ""}
            <button
              type="button"
              className="underline"
              onClick={() => {
                selecting.current++;
                setChoosing(null);
                if (handed?.presetId) navigate(paths.studio, { replace: true, state: null });
                setEditor((previous) => ({
                  draft: { ...undo.draft, allowRemote: undo.draft.allowRemote && previous.draft.allowRemote },
                  undo: null,
                }));
              }}
            >
              Undo preset switch
            </button>
          </p>
        )}
        {changed.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span data-testid="customized">Saved overrides: {changed.join(", ")}</span>
            <Button
              type="button"
              size="sm"
              onClick={() => setEditor((previous) => ({ ...previous, draft: resetToPreset(previous.draft) }))}
            >
              Reset to preset
            </Button>
          </div>
        )}

        <label className="block">
          <span className="label">Prompt</span>
          <textarea
            className="input mt-1"
            value={draft.prompt}
            rows={4}
            maxLength={8000}
            onChange={(event) => update({ prompt: event.target.value })}
          />
        </label>
        {styles.length > 0 && (
          <fieldset className="flex flex-wrap gap-2">
            <legend className="label">Preset styles</legend>
            {styles.map((style) => (
              <button
                key={style.id}
                type="button"
                className="chip"
                aria-pressed={pickedStyles.includes(style.id)}
                onClick={() =>
                  update({
                    styles: pickedStyles.includes(style.id)
                      ? pickedStyles.filter((id) => id !== style.id)
                      : [...pickedStyles, style.id],
                  })
                }
              >
                {style.label}
              </button>
            ))}
          </fieldset>
        )}
        {current && (
          <InputPickers
            operation={current.definition.operation}
            definition={current.definition}
            images={draft.images}
            mask={draft.mask}
            references={draft.references}
            referenceSets={draft.referenceSets}
            onImages={(images) => update({ images })}
            onMask={(mask) => update({ mask })}
            onReferences={(references) => update({ references })}
            onReferenceSets={(referenceSets) => update({ referenceSets })}
          />
        )}
        <div className="flex flex-wrap items-end gap-3">
          <label>
            <span className="label">Runs on</span>
            <select
              className="input mt-1"
              value={draft.target}
              onChange={(event) => update({ target: event.target.value as Target })}
            >
              <option value="auto">Automatic</option>
              <option value="local">This computer</option>
              <option value="remote">Remote GPU</option>
            </select>
          </label>
          {draft.target !== "local" && (
            <label className="text-sm">
              <input
                type="checkbox"
                checked={draft.allowRemote}
                onChange={(event) => update({ allowRemote: event.target.checked })}
              />{" "}
              Allow remote use and input transfer
            </label>
          )}
        </div>
        {request && (
          <EffectiveSetup
            plan={run.state.preview.plan}
            stale={run.stale}
            error={run.state.submit.error ?? run.state.preview.error}
          />
        )}
        <Button
          type="submit"
          variant="primary"
          disabled={!ready}
          loading={run.state.submit.status === "submitting"}
        >
          Generate
        </Button>
      </form>

      <section className="space-y-3" aria-label="Results">
        <Link to={paths.library} className="text-sm underline">
          Open Library
        </Link>
        {ids.map((id) => (
          <PresetJobResult key={id} id={id} />
        ))}
      </section>
    </div>
  );
}

function PresetJobResult({ id }: { id: number }) {
  const [refresh, setRefresh] = useState(0);
  const result = useSessionResults([id], refresh)[id];
  if (!result?.settled) {
    return (
      <div className="flex items-center gap-2">
        <p role="status" className="text-sm text-fg-muted">
          Job #{id} {result ? "is queued or running" : "is waiting for a status update"}.
        </p>
        <Button
          type="button"
          size="sm"
          aria-label={`Refresh result for job #${id}`}
          onClick={() => setRefresh((version) => version + 1)}
        >
          Refresh result
        </Button>
      </div>
    );
  }
  if (result.job.status === "error" || result.job.status === "canceled") {
    return (
      <p role="alert" data-testid="session-failures" className="text-sm text-danger">
        #{id} {result.job.status === "error" ? "failed" : "canceled"}:{" "}
        {result.job.tip || result.job.error.split("\n", 1)[0] || result.job.message}
      </p>
    );
  }
  return result.assets.map((asset) => (
    <figure key={asset.id} className="space-y-2">
      {asset.kind === "video" ? (
        <video className="max-h-96" controls src={asset.url} />
      ) : (
        <img className="max-h-96 object-contain" alt={asset.filename} src={asset.url} />
      )}
      <figcaption>
        <a href={asset.url} className="btn" download={asset.filename}>
          Download
        </a>
      </figcaption>
    </figure>
  ));
}
