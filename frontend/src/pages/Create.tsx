import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { api, isAbort, type ApiError } from "../api/client";
import type {
  Asset,
  CompiledTurn,
  ReferenceSetSummary,
  SessionListItem,
  SessionRead,
  SessionState,
  TargetsView,
  TurnRequest,
  TurnView,
} from "../api/types";
import { AssetModal } from "../components/AssetModal";
import { AssetThumb } from "../components/characters/AssetThumb";
import { Composer, type PlanLine, type Problem } from "../components/create/Composer";
import { SessionList, UNTITLED } from "../components/create/SessionList";
import { Thread } from "../components/create/Thread";
import type { TurnHandlers } from "../components/create/TurnCard";
import { WorkspaceContext, turnKey, type Workspace } from "../components/create/workspace";
import { Icon } from "../components/icons";
import { Button, EmptyState } from "../components/ui";
import { readCharacterHandoff, type CharacterHandoff } from "../lib/characterHandoff";
import { branchLeaf, describePlan, pathTo } from "../lib/conversation";
import {
  DEFAULT_KEEP,
  assembleTurn,
  emptyComposer,
  emptyState,
  parseComposer,
  refusalSlot,
  retryTurn,
  type Composer as ComposerState,
} from "../lib/intent";
import { newRequestId } from "../lib/usePreparedRun";
import { paths } from "../routes/paths";
import { useStore } from "../store/useStore";

const DRAFT_PREFIX = "wb.create.draft.";
const NEW_DRAFT = "new";
const DRY_RUN_DELAY_MS = 450;

function readDraft(key: string): ComposerState {
  try {
    return parseComposer(JSON.parse(localStorage.getItem(DRAFT_PREFIX + key) ?? "null")) ?? emptyComposer();
  } catch {
    return emptyComposer();
  }
}

function writeDraft(key: string, composer: ComposerState) {
  try {
    if (JSON.stringify(composer) === JSON.stringify(emptyComposer()))
      localStorage.removeItem(DRAFT_PREFIX + key);
    else localStorage.setItem(DRAFT_PREFIX + key, JSON.stringify(composer));
  } catch {
    /* storage full or blocked: the draft lives as long as the page */
  }
}

/** The composer's draft for one conversation, kept across navigation. */
function useDraft(key: string) {
  const [state, setState] = useState(() => ({ key, composer: readDraft(key) }));
  let current = state;
  if (state.key !== key) {
    current = { key, composer: readDraft(key) };
    setState(current);
  }
  useEffect(() => writeDraft(current.key, current.composer), [current.key, current.composer]);
  const update = useCallback(
    (fn: (c: ComposerState) => ComposerState) => setState((s) => ({ key: s.key, composer: fn(s.composer) })),
    [],
  );
  return [current.composer, update] as const;
}

/**
 * A refusal's words and the control it concerns. A network failure or a server error is not a
 * refusal: the request may have been recorded, so sending it again must reuse its request id.
 */
function problemOf(error: unknown): { refused: boolean; problem: Problem } {
  const e = error as { status?: unknown; field?: string; message?: string };
  if (typeof e?.status === "number" && e.status < 500) {
    return { refused: true, problem: { detail: e.message || String(error), slot: refusalSlot(e.field) } };
  }
  return { refused: false, problem: { detail: e?.message || String(error), slot: "general" } };
}

type DryRun =
  | { key: string; status: "ready"; compiled: CompiledTurn }
  | { key: string; status: "refused"; problem: Problem }
  | { key: string; status: "failed"; detail: string };

/**
 * What the turn would run, asked of the server a moment after the person stops
 * changing it. A newer draft aborts the older request, and an answer for an
 * older draft is never shown. Typing never waits on it.
 */
function useDryRun(sessionId: number | null, body: (TurnRequest & { parent_id: number | null }) | null) {
  const key = sessionId != null && body ? JSON.stringify([sessionId, body]) : "";
  const [result, setResult] = useState<DryRun | null>(null);
  const [lastCompiled, setLastCompiled] = useState<CompiledTurn | null>(null);
  useEffect(() => {
    if (!key) return;
    const [sid, request] = JSON.parse(key) as [number, TurnRequest & { parent_id: number | null }];
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api
        .dryRunTurn(sid, request, controller.signal)
        .then((answer) => {
          setResult({ key, status: "ready", compiled: answer.compiled });
          setLastCompiled(answer.compiled);
        })
        .catch((error) => {
          if (isAbort(error)) return;
          const { refused, problem } = problemOf(error);
          setResult(
            refused ? { key, status: "refused", problem } : { key, status: "failed", detail: problem.detail },
          );
        });
    }, DRY_RUN_DELAY_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key]);
  const current = key && result?.key === key ? result : null;
  return { key, result: current, pending: !!key && !current, lastCompiled };
}

function titleFrom(text: string): string {
  const words = text.trim().replace(/\s+/g, " ");
  return words.length > 60 ? `${words.slice(0, 57).trimEnd()}...` : words;
}

/** The conversational Create workspace: conversations, the thread, and the composer. */
export function Create() {
  const location = useLocation();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const toast = useStore((s) => s.toast);
  const specs = useStore((s) => s.specs);
  const system = useStore((s) => s.system);
  const controlsRevision = useStore((s) => s.controlsRevision);

  const sessionId = Number(params.get("session")) || null;
  const turnParam = Number(params.get("turn")) || null;

  const [turnCache] = useState(() => new Map<string, TurnView>());
  const [sets, setSets] = useState<Map<number, ReferenceSetSummary>>(() => new Map());
  const workspace = useMemo<Workspace>(() => ({ turns: turnCache, sets }), [turnCache, sets]);

  const [showArchived, setShowArchived] = useState(false);
  const [list, setList] = useState<{ items: SessionListItem[] | null; offline: boolean }>({
    items: null,
    offline: false,
  });
  const [listTick, setListTick] = useState(0);
  const reloadList = useCallback(() => setListTick((n) => n + 1), []);
  const [session, setSession] = useState<{ id: number; read: SessionRead | null; missing: boolean } | null>(
    null,
  );
  const [sessionTick, setSessionTick] = useState(0);
  const [override, setOverride] = useState<{ sessionId: number; turnId: number } | null>(null);
  const [targets, setTargets] = useState<TargetsView | null>(null);
  const [characters, setCharacters] = useState<ReferenceSetSummary[] | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [open, setOpen] = useState<{ asset: Asset; list: Asset[] } | null>(null);
  const [sending, setSending] = useState(false);
  const [sendProblem, setSendProblem] = useState<Problem | null>(null);
  const [changedPlan, setChangedPlan] = useState<{
    key: string;
    compiled: CompiledTurn;
    review: string;
  } | null>(null);
  const pendingSend = useRef<{ signature: string; requestId: string } | null>(null);
  // The conversation on screen, read after an await: a send or retry that finishes once the
  // person has moved to another conversation must not take them back.
  const shown = useRef(sessionId);
  useLayoutEffect(() => {
    shown.current = sessionId;
  }, [sessionId]);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const [composer, updateComposer] = useDraft(sessionId != null ? String(sessionId) : NEW_DRAFT);

  useEffect(() => {
    let alive = true;
    api
      .sessions(showArchived)
      .then((answer) => alive && setList({ items: answer.sessions, offline: false }))
      .catch(() => alive && setList((l) => ({ items: l.items ?? [], offline: true })));
    return () => {
      alive = false;
    };
  }, [showArchived, listTick]);

  useEffect(() => {
    if (sessionId == null) return;
    let alive = true;
    api
      .session(sessionId)
      .then((read) => alive && setSession({ id: sessionId, read, missing: false }))
      .catch((error) => {
        if (!alive) return;
        const missing = (error as { status?: number }).status === 404;
        setSession((s) => (s?.id === sessionId && !missing ? s : { id: sessionId, read: null, missing }));
      });
    return () => {
      alive = false;
    };
  }, [sessionId, sessionTick]);

  useEffect(() => {
    let alive = true;
    api
      .referenceSets(true)
      .then((all) => alive && setSets(new Map(all.map((s) => [s.id, s]))))
      .catch(() => {});
    api
      .targets()
      .then((t) => alive && setTargets(t))
      .catch(() => alive && setTargets(null));
    return () => {
      alive = false;
    };
  }, [controlsRevision, listTick]);

  const read = session?.id === sessionId ? session.read : null;
  const turns = useMemo(() => read?.turns ?? [], [read]);
  const viewHead =
    turnParam != null && turns.some((t) => t.id === turnParam) ? turnParam : (read?.head_turn_id ?? null);
  const path = useMemo(() => pathTo(turns, viewHead), [turns, viewHead]);
  const continuing =
    override && override.sessionId === sessionId && turns.some((t) => t.id === override.turnId)
      ? override.turnId
      : null;
  const parentId = continuing ?? viewHead;
  const empty =
    sessionId == null ? list.items !== null && !list.items.some((s) => !s.archived) : !!read && !turns.length;

  useEffect(() => {
    if (!empty) return;
    let alive = true;
    api
      .referenceSets(false, "character")
      .then((found) => alive && setCharacters(found))
      .catch(() => alive && setCharacters([]));
    return () => {
      alive = false;
    };
  }, [empty]);

  // Opening the app resumes the most recent open conversation.
  const handoff = readCharacterHandoff(location.state);
  useEffect(() => {
    if (sessionId != null || handoff || !list.items) return;
    const latest = list.items.find((s) => !s.archived);
    if (latest) setParams({ session: String(latest.id) }, { replace: true });
  }, [sessionId, handoff, list.items, setParams]);

  // A deep link or a stale URL to a session that no longer exists falls back to the list.
  useEffect(() => {
    if (session?.missing && session.id === sessionId) setParams({}, { replace: true });
  }, [session, sessionId, setParams]);

  // The inherited state: what the composer's parent turn carries.
  const parentKey = sessionId != null && parentId != null ? turnKey(sessionId, parentId) : null;
  const [parentState, setParentState] = useState<{ key: string; state: SessionState } | null>(null);
  const cachedParent = parentKey ? turnCache.get(parentKey) : undefined;
  useEffect(() => {
    if (!parentKey || cachedParent || sessionId == null || parentId == null) return;
    let alive = true;
    api
      .turn(sessionId, parentId)
      .then((view) => {
        turnCache.set(parentKey, view);
        if (alive) setParentState({ key: parentKey, state: view.state });
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [parentKey, cachedParent, sessionId, parentId, turnCache]);
  const inherited: SessionState | null = !parentKey
    ? EMPTY_STATE
    : (cachedParent?.state ?? (parentState?.key === parentKey ? parentState.state : null));

  const request = useMemo(
    () => (inherited ? assembleTurn(composer, inherited) : null),
    [composer, inherited],
  );
  const wantsPlan = !!request && (request.text !== "" || composer.target != null);
  const dry = useDryRun(sessionId, wantsPlan && request ? { parent_id: parentId, ...request } : null);

  const kindName = useCallback(
    (kind: string) => specs.find((s) => s.kind === kind || s.id === kind)?.title,
    [specs],
  );
  const updated = changedPlan?.key === dry.key ? changedPlan : null;
  const compiled = updated?.compiled ?? (dry.result?.status === "ready" ? dry.result.compiled : null);
  const planHash = compiled?.execution_plan_hash;
  const plan: PlanLine = !wantsPlan
    ? { status: "idle" }
    : compiled
      ? {
          status: "ready",
          compiled,
          review: updated?.review,
          line: `${describePlan(compiled, { set: (id) => sets.get(id)?.name, kind: kindName })}.`,
        }
      : dry.pending
        ? { status: "pending" }
        : dry.result?.status === "refused"
          ? { status: "refused", problem: dry.result.problem }
          : dry.result?.status === "failed"
            ? { status: "failed", detail: dry.result.detail }
            : { status: "idle" };

  const quickControls = useMemo(() => {
    const kind = dry.lastCompiled?.jobs[0]?.kind;
    const spec =
      (kind && specs.find((s) => s.kind === kind || s.id === kind)) ||
      specs.find((s) => s.output === "image" && s.controls.some((c) => c.name === "aspect"));
    const pick = (name: string) =>
      spec?.controls.find((c) => c.name === name && (c.options?.length ?? 0) > 0);
    return { aspect: pick("aspect"), quality: pick("quality") };
  }, [dry.lastCompiled, specs]);

  const remoteAvailable = !!targets?.remote.connected || !!system?.remote_gpu?.url;
  const nothingRuns = !!targets && !targets.local.models.some((m) => m.role === "image") && !remoteAvailable;

  const openSession = useCallback(
    (id: number | null) => {
      setParams(id == null ? {} : { session: String(id) });
      setOverride(null);
      setSendProblem(null);
      setChangedPlan(null);
    },
    [setParams],
  );

  /** Start a conversation with a character (and outfit) already bound. */
  const startWith = useCallback(
    async (
      character: CharacterHandoff["character"] | ReferenceSetSummary,
      outfit?: CharacterHandoff["outfit"],
      intoEmptyConversation = false,
    ) => {
      const revision = "revision" in character ? character.revision : character.head_revision;
      const references: ComposerState["references"] = { identity: { reference_set: character.id, revision } };
      if (outfit) references.outfit = { reference_set: outfit.id, revision: outfit.revision };
      if (intoEmptyConversation && read && !turns.length) {
        updateComposer((c) => ({ ...c, references: { ...c.references, ...references } }));
        textareaRef.current?.focus();
        return null;
      }
      const created = await api.createSession(
        outfit ? `${character.name} in ${outfit.name}` : character.name,
      );
      writeDraft(String(created.id), { ...emptyComposer(), references });
      reloadList();
      return created.id;
    },
    [read, turns.length, updateComposer, reloadList],
  );

  // "Use in Create" from Characters: a new conversation with that character bound.
  const handled = useRef<string | null>(null);
  useEffect(() => {
    if (!handoff || handled.current === location.key) return;
    handled.current = location.key;
    startWith(handoff.character, handoff.outfit)
      .then((id) =>
        navigate(
          { pathname: paths.create, search: id ? `?session=${id}` : location.search },
          { replace: true, state: null },
        ),
      )
      .catch((error) => {
        toast(`Couldn't start a conversation: ${error}`, "error");
        navigate({ pathname: paths.create, search: location.search }, { replace: true, state: null });
      });
  }, [handoff, location.key, location.search, navigate, startWith, toast]);

  const send = useCallback(async () => {
    if (!request || sending) return;
    setSending(true);
    setSendProblem(null);
    try {
      let sid = sessionId;
      if (sid == null) {
        const created = await api.createSession(titleFrom(request.text));
        sid = created.id;
        writeDraft(String(sid), composer);
        writeDraft(NEW_DRAFT, emptyComposer());
        if (shown.current == null) {
          shown.current = sid;
          setParams({ session: String(sid) }, { replace: true });
        }
      } else if (read && !read.title && !turns.length && request.text) {
        void api.updateSession(sid, { title: titleFrom(request.text) }).catch(() => {});
      }
      const signature = JSON.stringify([sid, parentId, request]);
      if (pendingSend.current?.signature !== signature) {
        pendingSend.current = { signature, requestId: newRequestId() };
      }
      const view = await api.createTurn(sid, {
        parent_id: parentId,
        ...request,
        request_id: pendingSend.current.requestId,
        ...(planHash ? { expected_plan_hash: planHash } : {}),
      });
      pendingSend.current = null;
      setChangedPlan(null);
      turnCache.set(turnKey(sid, view.id), view);
      if (shown.current === sid) {
        updateComposer((c) => ({ ...emptyComposer(), count: c.mode === "generate" ? c.count : 1 }));
        setOverride(null);
        setParams({ session: String(sid) }, { replace: turnParam == null });
      } else {
        writeDraft(String(sid), emptyComposer());
      }
      setSessionTick((n) => n + 1);
      reloadList();
    } catch (error) {
      const { refused, problem } = problemOf(error);
      if (refused) {
        pendingSend.current = null;
        const conflict = error as ApiError;
        const fresh = conflict.state?.compiled as CompiledTurn | undefined;
        if (conflict.code === "plan_stale" && typeof fresh?.execution_plan_hash === "string") {
          setChangedPlan({ key: dry.key, compiled: fresh, review: problem.detail });
        } else {
          setSendProblem(problem);
        }
      } else if (typeof (error as { status?: unknown }).status === "number") {
        setSendProblem({
          detail: "The app hit an error while sending. Your words are kept; press Send to finish it.",
          slot: "general",
        });
      } else {
        setSendProblem({
          detail:
            "The app did not answer, so nothing was sent. Your words are kept; press Send to try again.",
          slot: "general",
        });
      }
    } finally {
      setSending(false);
    }
  }, [
    request,
    sending,
    planHash,
    dry.key,
    sessionId,
    read,
    turns.length,
    parentId,
    composer,
    setParams,
    turnCache,
    updateComposer,
    turnParam,
    reloadList,
  ]);

  // Handlers the thread's turns share. They are stable, so a turn re-renders only for its own
  // reasons; each reads the latest page state through `latest`.
  const latest = useRef({
    sessionId,
    turns,
    open: (() => {}) as (asset: Asset, list: Asset[]) => void,
  });
  useLayoutEffect(() => {
    latest.current = {
      sessionId,
      turns,
      open: (asset: Asset, list: Asset[]) => setOpen({ asset, list }),
    };
  });

  const handlers = useMemo<TurnHandlers>(() => {
    const actOn = (asset: Asset, mode: "edit" | "variations") => {
      updateComposer((c) => ({
        ...c,
        target: asset.id,
        mode,
        keep: c.target === asset.id ? c.keep : [...DEFAULT_KEEP],
        prompt: c.target === asset.id ? c.prompt : "",
      }));
      textareaRef.current?.focus();
    };
    return {
      actions: {
        onOpen: (asset, list) => latest.current.open(asset, list),
        onSelect: () => {},
        onEdit: (asset) => actOn(asset, "edit"),
        onVariations: (asset) => actOn(asset, "variations"),
        onSelectIn: (view, asset, replace) => {
          const sid = latest.current.sessionId;
          if (sid == null) return;
          const next = view.selected.includes(asset.id)
            ? view.selected.filter((id) => id !== asset.id)
            : [...view.selected, asset.id];
          replace({ ...view, selected: next });
          api
            .setTurnSelection(sid, view.id, next)
            .then(replace)
            .catch((error) => {
              replace(view);
              toast(`Couldn't change the selection: ${error}`, "error");
            });
        },
      },
      onSwitchBranch: (siblingId) => {
        const sid = latest.current.sessionId;
        if (sid == null) return;
        const leaf = branchLeaf(latest.current.turns, siblingId);
        api
          .updateSession(sid, { head_turn_id: leaf })
          .then((next) => {
            if (shown.current !== sid) return;
            setSession({ id: sid, read: next, missing: false });
            setOverride(null);
            setParams({ session: String(sid) });
          })
          .catch((error) => toast(`Couldn't switch to that version: ${error}`, "error"));
      },
      onContinueFrom: (turnId) => {
        const sid = latest.current.sessionId;
        if (sid == null) return;
        setOverride({ sessionId: sid, turnId });
        textareaRef.current?.focus();
      },
      onRetry: async (view) => {
        const sid = latest.current.sessionId;
        if (sid == null) return;
        try {
          const parent =
            view.parent_id == null
              ? emptyState()
              : (turnCache.get(turnKey(sid, view.parent_id)) ?? (await api.turn(sid, view.parent_id))).state;
          const created = await api.createTurn(sid, {
            parent_id: view.parent_id,
            ...retryTurn(view, parent),
            request_id: newRequestId(),
          });
          turnCache.set(turnKey(sid, created.id), created);
          if (shown.current === sid) {
            setOverride(null);
            setParams({ session: String(sid) });
          }
          setSessionTick((n) => n + 1);
        } catch (error) {
          toast(`Couldn't retry: ${problemOf(error).problem.detail}`, "error");
        }
      },
    };
  }, [updateComposer, toast, setParams, turnCache]);

  const newConversation = async () => {
    try {
      const created = await api.createSession("");
      openSession(created.id);
      reloadList();
      setDrawer(false);
    } catch (error) {
      toast(`Couldn't start a conversation: ${error}`, "error");
    }
  };

  const rename = (id: number, title: string) =>
    api
      .updateSession(id, { title })
      .then((next) => {
        reloadList();
        if (id === sessionId) setSession({ id, read: next, missing: false });
      })
      .catch((error) => toast(`Couldn't rename it: ${error}`, "error"));

  const archive = (id: number, archived: boolean) =>
    api
      .updateSession(id, { archived })
      .then(() => {
        reloadList();
        if (archived && id === sessionId && !showArchived) openSession(null);
      })
      .catch((error) => toast(`Couldn't ${archived ? "archive" : "restore"} it: ${error}`, "error"));

  const retryConnection = () => {
    reloadList();
    setSessionTick((n) => n + 1);
  };

  const sessionList = (
    <SessionList
      items={list.items}
      activeId={sessionId}
      showArchived={showArchived}
      onToggleArchived={setShowArchived}
      onOpen={(id) => {
        openSession(id);
        setDrawer(false);
      }}
      onNew={() => void newConversation()}
      onRename={(id, title) => void rename(id, title)}
      onArchive={(id, archived) => void archive(id, archived)}
    />
  );

  const title = read ? read.title || titleFrom(path[0]?.text ?? "") || UNTITLED : "Create";
  const continuingText = continuing != null ? (turns.find((t) => t.id === continuing)?.text ?? "") : null;

  const notice = nothingRuns ? (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-control border border-warn/50 bg-warn/8 px-3 py-2 text-xs text-fg"
      role="status"
    >
      <Icon name="alert" size={14} className="text-warn" />
      <span>
        No image model is set up on this computer, and no Remote GPU is connected, so nothing can run yet.
      </span>
      <Link to={paths.models} className="text-fg underline">
        Set one up in Models and hardware
      </Link>
    </div>
  ) : null;

  const welcome = (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-8 px-4 py-10 sm:px-6">
      <EmptyState
        icon="spark"
        title={read ? "Describe the first image" : "Describe an image to begin"}
        description="Write what you want to see in ordinary sentences, then press Send. Every image keeps an exact account of how it was made, and you can go back to any turn and take it somewhere else."
      />
      {characters && characters.length > 0 && (
        <section aria-label="Start with a character">
          <h2 className="label">Start with a character</h2>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {characters.map((character) => (
              <li key={character.id}>
                <button
                  type="button"
                  className="group/char w-full rounded-panel border border-edge bg-panel p-2 text-left hover:border-fg-subtle"
                  onClick={() =>
                    void startWith(character, undefined, true)
                      .then((id) => id && openSession(id))
                      .catch((error) => toast(`Couldn't start a conversation: ${error}`, "error"))
                  }
                >
                  <AssetThumb
                    id={character.portrait_asset_id ?? character.representatives[0] ?? null}
                    className="aspect-square w-full rounded-control"
                  />
                  <span className="mt-2 block truncate text-sm text-fg">{character.name}</span>
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );

  let body;
  if (list.offline && !read) {
    body = (
      <div className="mx-auto flex max-w-xl flex-1 flex-col justify-center px-6">
        <EmptyState
          icon="alert"
          title="The app is not answering"
          description="The Wizard's Brush server did not respond. Your draft is kept here. When the server is running again, try once more."
          action={<Button onClick={retryConnection}>Try again</Button>}
        />
      </div>
    );
  } else if (sessionId != null && read) {
    body = path.length ? (
      <Thread
        key={sessionId}
        sessionId={sessionId}
        turns={turns}
        path={path}
        composerParentId={parentId}
        handlers={handlers}
      />
    ) : (
      welcome
    );
  } else if (empty && sessionId == null) {
    body = welcome;
  } else {
    body = <div className="flex-1" aria-busy="true" />;
  }

  return (
    <WorkspaceContext.Provider value={workspace}>
      <div className="grid h-full min-h-0 grid-cols-1 bg-bg lg:grid-cols-[17rem_minmax(0,1fr)]">
        <aside className="hidden min-h-0 flex-col border-r border-edge bg-panel lg:flex">{sessionList}</aside>
        <section className="flex min-h-0 min-w-0 flex-col" aria-label="Conversation">
          <header className="flex shrink-0 items-center gap-2 border-b border-edge px-3 py-2 sm:px-6">
            <button
              type="button"
              className="icon-btn lg:hidden"
              aria-label="Show conversations"
              aria-expanded={drawer}
              onClick={() => setDrawer(true)}
            >
              <Icon name="history" />
            </button>
            <h1 className="display-title min-w-0 truncate text-xl text-fg">{title}</h1>
          </header>
          {list.offline && read && (
            <p
              className="shrink-0 border-b border-edge bg-panel2 px-4 py-2 text-xs text-fg-muted"
              role="status"
            >
              The app is not answering right now. What is shown may be out of date.{" "}
              <button type="button" className="text-fg underline" onClick={retryConnection}>
                Try again
              </button>
            </p>
          )}
          {body}
          <Composer
            composer={composer}
            onChange={updateComposer}
            inherited={inherited ?? EMPTY_STATE}
            hasParent={parentId != null}
            continuing={continuingText}
            onStopContinuing={() => setOverride(null)}
            plan={plan}
            sendProblem={sendProblem}
            sending={sending}
            blocked={!inherited}
            onSend={() => void send()}
            controls={quickControls}
            remoteAvailable={remoteAvailable}
            textareaRef={textareaRef}
            notice={notice}
          />
        </section>
      </div>

      {drawer && <Drawer onClose={() => setDrawer(false)}>{sessionList}</Drawer>}
      {open && (
        <AssetModal
          asset={open.asset}
          list={open.list}
          onNavigate={(asset) => setOpen((o) => (o ? { ...o, asset } : o))}
          onClose={() => setOpen(null)}
        />
      )}
    </WorkspaceContext.Provider>
  );
}

const EMPTY_STATE: SessionState = { references: {}, settings: {} };

/** The conversations list on narrow screens. */
function Drawer({ children, onClose }: { children: ReactNode; onClose: () => void }) {
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const restore = document.activeElement as HTMLElement | null;
    panel.current?.querySelector<HTMLElement>("button")?.focus();
    return () => restore?.focus();
  }, []);
  return (
    <div
      className="fixed inset-0 z-50 flex lg:hidden"
      role="dialog"
      aria-modal="true"
      aria-label="Conversations"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          onClose();
        }
      }}
    >
      <button
        type="button"
        className="absolute inset-0 bg-black/70"
        aria-label="Close conversations"
        onClick={onClose}
      />
      <div
        ref={panel}
        className="sheet-in relative flex w-[min(20rem,88vw)] flex-col border-r border-edge bg-panel"
      >
        <div className="flex shrink-0 items-center justify-between px-3 pt-3">
          <span className="text-sm font-medium text-fg">Conversations</span>
          <button type="button" className="icon-btn" aria-label="Close conversations" onClick={onClose}>
            <Icon name="close" />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}
