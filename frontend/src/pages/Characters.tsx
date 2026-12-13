import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import type { ReferenceSetRead, ReferenceSetSummary } from "../api/types";
import { CharacterCard, SetCard } from "../components/characters/Cards";
import { CheckImage } from "../components/characters/CheckImage";
import { NewSetDialog } from "../components/characters/NewSetDialog";
import { ProfileForm, useProfileDraft } from "../components/characters/ProfileEditor";
import { ReferenceHealth, issueTitle, useIdentityReport } from "../components/characters/ReferenceHealth";
import type { TileMark } from "../components/characters/ReferenceStrip";
import { Icon } from "../components/icons";
import { Button, EmptyState, PageHeader, Spinner } from "../components/ui";
import { CREATE_PATH, characterHandoffState } from "../lib/characterHandoff";
import { roleEntries, type ProfileKind } from "../lib/characters";
import { paths } from "../routes/paths";
import { useStore } from "../store/useStore";

type Details = Map<number, ReferenceSetRead>;

/** Every profile set, plus the full read of each character and outfit (portraits and owners). */
function useLibrary(showArchived: boolean) {
  const [sets, setSets] = useState<ReferenceSetSummary[] | null>(null);
  const [details, setDetails] = useState<Details>(new Map());
  const [error, setError] = useState("");
  useEffect(() => {
    let alive = true;
    api
      .referenceSets(showArchived)
      .then((list) => {
        if (!alive) return;
        setSets(list);
        setError("");
        const profiles = list.filter((s) => s.kind !== "generic");
        return Promise.allSettled(profiles.map((s) => api.referenceSet(s.id))).then((reads) => {
          if (!alive) return;
          setDetails(
            new Map(
              reads.flatMap((r) =>
                r.status === "fulfilled" ? [[r.value.id, r.value] as [number, ReferenceSetRead]] : [],
              ),
            ),
          );
        });
      })
      .catch((e) => alive && setError(`${e instanceof Error ? e.message : e}`));
    return () => {
      alive = false;
    };
  }, [showArchived]);
  return { sets, details, error };
}

function ownerOf(read: ReferenceSetRead | undefined): number | null {
  return read?.definition.profile?.character ?? null;
}

/**
 * Characters: the people and creatures a person returns to, each with its
 * ordered references, a description sent with every image, and its outfits.
 * Generic reference sets stay on their own page.
 */
export function Characters() {
  const [params] = useSearchParams();
  const id = Number(params.get("id")) || null;
  const outfit = Number(params.get("outfit")) || null;
  if (id !== null && outfit !== null)
    return <OutfitDetail key={`o${outfit}`} characterId={id} outfitId={outfit} />;
  if (id !== null) return <SetDetail key={`s${id}`} id={id} />;
  return <Overview />;
}

function Overview() {
  const navigate = useNavigate();
  const [showArchived, setShowArchived] = useState(false);
  const [creating, setCreating] = useState<ProfileKind | null>(null);
  const { sets, details, error } = useLibrary(showArchived);

  const byKind = useMemo(() => {
    const groups: Record<string, ReferenceSetSummary[]> = {};
    for (const set of sets ?? []) (groups[set.kind] ??= []).push(set);
    return groups;
  }, [sets]);
  const characters = byKind.character ?? [];
  const outfits = byKind.outfit ?? [];
  const looks = [...(byKind.style ?? []), ...(byKind.scene ?? [])];
  const generic = byKind.generic ?? [];
  const names = new Map((sets ?? []).map((s) => [s.id, s.name]));
  const outfitCount = (characterId: number) =>
    outfits.filter((o) => ownerOf(details.get(o.id)) === characterId).length;

  return (
    <div className="page-shell page-pad mx-auto max-w-6xl">
      <PageHeader
        kicker="Library"
        title="Characters"
        description="The people and creatures you return to: their reference pictures, how they are described, and what they wear."
        actions={
          characters.length > 0 && (
            <Button variant="primary" icon="plus" onClick={() => setCreating("character")}>
              New character
            </Button>
          )
        }
      />
      {error && (
        <p className="mt-4 border-l-2 border-danger pl-2 text-xs text-danger" role="alert">
          {error}
        </p>
      )}
      {sets === null && !error ? (
        <div className="mt-8 flex items-center gap-2 text-sm text-muted" role="status">
          <Spinner /> Loading characters
        </div>
      ) : sets !== null ? (
        <div className="mt-8 space-y-12">
          <section aria-labelledby="characters-title">
            <h2 id="characters-title" className="sr-only">
              Characters
            </h2>
            {characters.length === 0 ? (
              <div
                className="rounded-[12px] border border-edge/60 bg-panel p-6 sm:p-8"
                data-testid="characters-empty"
              >
                <EmptyState
                  icon="spark"
                  title={showArchived ? "No characters, archived or not" : "No characters yet"}
                  description="A character is a named set of reference pictures of one person or creature, with a short description of how they look. Save one once and use it again whenever you make images of them."
                  action={
                    <Button variant="primary" icon="plus" onClick={() => setCreating("character")}>
                      New character
                    </Button>
                  }
                />
              </div>
            ) : (
              <ul
                className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-5"
                data-testid="character-cards"
              >
                {characters.map((set) => (
                  <CharacterCard
                    key={set.id}
                    set={set}
                    detail={details.get(set.id)}
                    outfits={outfitCount(set.id)}
                  />
                ))}
              </ul>
            )}
          </section>

          {outfits.length > 0 && (
            <section aria-labelledby="outfits-title" className="space-y-3">
              <h2 id="outfits-title" className="text-lg font-semibold">
                Outfits
              </h2>
              <ul className="grid grid-cols-3 gap-3 sm:grid-cols-4 lg:grid-cols-6" data-testid="outfit-cards">
                {outfits.map((set) => {
                  const owner = ownerOf(details.get(set.id));
                  return (
                    <SetCard
                      key={set.id}
                      set={set}
                      detail={details.get(set.id)}
                      subtitle={owner ? (names.get(owner) ?? "") : "No character"}
                      to={owner ? `?id=${owner}&outfit=${set.id}` : `?id=${set.id}`}
                    />
                  );
                })}
              </ul>
            </section>
          )}

          <div className="grid gap-10 md:grid-cols-2">
            <section aria-labelledby="looks-title" className="space-y-2">
              <div className="flex items-baseline justify-between gap-2">
                <h2 id="looks-title" className="text-base font-semibold">
                  Styles and scenes
                </h2>
                <span className="flex gap-1">
                  <Button size="sm" variant="quiet" icon="plus" onClick={() => setCreating("style")}>
                    New style
                  </Button>
                  <Button size="sm" variant="quiet" icon="plus" onClick={() => setCreating("scene")}>
                    New scene
                  </Button>
                </span>
              </div>
              {looks.length === 0 ? (
                <p className="text-sm text-muted">
                  None yet. A style holds pictures of a look; a scene, of a place.
                </p>
              ) : (
                <ul className="space-y-0.5">
                  {looks.map((set) => (
                    <SetCard
                      key={set.id}
                      compact
                      set={set}
                      detail={details.get(set.id)}
                      subtitle={set.kind === "style" ? "Style" : "Scene"}
                      to={`?id=${set.id}`}
                    />
                  ))}
                </ul>
              )}
            </section>
            <section aria-labelledby="generic-title" className="space-y-2">
              <h2 id="generic-title" className="text-base font-semibold">
                Reference sets
              </h2>
              <p className="text-sm text-muted">
                {generic.length
                  ? `${generic.length} general reference set${generic.length === 1 ? "" : "s"}, with roles of your own naming.`
                  : "General sets with roles of your own naming, for presets that take them."}
              </p>
              <Link
                to={paths.referenceSets}
                className="inline-flex items-center gap-1 text-sm text-accent hover:underline"
              >
                Open reference sets <Icon name="arrow-right" size={14} />
              </Link>
            </section>
          </div>

          <label className="flex items-center gap-2 text-xs text-muted">
            <input
              type="checkbox"
              checked={showArchived}
              onChange={(event) => setShowArchived(event.target.checked)}
            />
            Show archived
          </label>
        </div>
      ) : null}

      {creating && (
        <NewSetDialog
          kind={creating}
          onClose={() => setCreating(null)}
          onCreated={(read) => {
            setCreating(null);
            navigate({ search: `?id=${read.id}` });
          }}
        />
      )}
    </div>
  );
}

function useSet(id: number) {
  const [read, setRead] = useState<ReferenceSetRead | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(
    () =>
      api
        .referenceSet(id)
        .then((next) => {
          setRead(next);
          setError("");
        })
        .catch((e) => setError(`${e instanceof Error ? e.message : e}`)),
    [id],
  );
  useEffect(() => {
    void load();
  }, [load]);
  return { read, setRead, error, reload: load };
}

function BackLink({ to, label }: { to: string; label: string }) {
  return (
    <Link
      to={{ search: to }}
      className="mb-4 inline-flex items-center gap-1 text-sm text-muted hover:text-ink"
      data-testid="back-link"
    >
      <Icon name="chevron-left" size={15} /> {label}
    </Link>
  );
}

function Loading({ error }: { error: string }) {
  return (
    <div className="page-shell page-pad mx-auto max-w-6xl">
      <BackLink to="" label="Characters" />
      {error ? (
        <p className="border-l-2 border-danger pl-2 text-sm text-danger" role="alert">
          {error}
        </p>
      ) : (
        <div className="flex items-center gap-2 text-sm text-muted" role="status">
          <Spinner /> Loading
        </div>
      )}
    </div>
  );
}

function useArchive(read: ReferenceSetRead | null, onDone: (read: ReferenceSetRead) => void) {
  const toast = useStore((s) => s.toast);
  return async () => {
    if (!read) return;
    try {
      const next = await api.archiveReferenceSet(read.id, !read.archived);
      onDone(next);
      toast(next.archived ? "Archived. Work that already used it can still read it." : "Restored", "info");
    } catch (e) {
      toast(`${e instanceof Error ? e.message : e}`, "error");
    }
  };
}

function ArchivedNote({ read, onRestore }: { read: ReferenceSetRead; onRestore: () => void }) {
  if (!read.archived) return null;
  return (
    <div className="mt-4 flex flex-wrap items-center gap-3 rounded-[8px] bg-panel2 px-3 py-2 text-sm text-muted">
      Archived. It is hidden from pickers; work that already used it can still read it.
      <Button size="sm" onClick={onRestore}>
        Unarchive
      </Button>
    </div>
  );
}

/** A character, or a style or scene (references and description only). */
function SetDetail({ id }: { id: number }) {
  const { read, setRead, error, reload } = useSet(id);
  if (!read) return <Loading error={error} />;
  if (read.kind === "generic")
    return (
      <div className="page-shell page-pad mx-auto max-w-6xl">
        <BackLink to="" label="Characters" />
        <p className="text-sm text-muted">
          {read.name} is a general reference set.{" "}
          <Link to={paths.referenceSet(read.id)} className="text-accent hover:underline">
            Open it in reference sets
          </Link>
          .
        </p>
      </div>
    );
  if (read.kind === "outfit") {
    const owner = ownerOf(read);
    return owner ? (
      <OutfitDetail characterId={owner} outfitId={read.id} />
    ) : (
      <PlainDetail read={read} setRead={setRead} reload={reload} />
    );
  }
  if (read.kind !== "character") return <PlainDetail read={read} setRead={setRead} reload={reload} />;
  return <CharacterDetail read={read} setRead={setRead} reload={reload} />;
}

interface DetailProps {
  read: ReferenceSetRead;
  setRead: (read: ReferenceSetRead) => void;
  reload: () => void;
}

const KIND_LABEL = {
  character: "Character",
  outfit: "Outfit",
  style: "Style",
  scene: "Scene",
  generic: "Reference set",
};

function PlainDetail({ read, setRead, reload }: DetailProps) {
  const toast = useStore((s) => s.toast);
  const draft = useProfileDraft(read, (next) => {
    setRead(next);
    toast(`Saved revision ${next.revision}`, "success");
  });
  const archive = useArchive(read, setRead);
  return (
    <div className="page-shell page-pad mx-auto max-w-5xl">
      <BackLink to="" label="Characters" />
      <PageHeader
        kicker={KIND_LABEL[read.kind]}
        title={read.name}
        actions={
          <Button variant="quiet" onClick={() => void archive()}>
            {read.archived ? "Unarchive" : "Archive"}
          </Button>
        }
      />
      <ArchivedNote read={read} onRestore={() => void archive()} />
      <div className="mt-8">
        <ProfileForm draft={draft} onReload={reload} />
      </div>
    </div>
  );
}

function useOutfitsOf(characterId: number, revision: number) {
  const [outfits, setOutfits] = useState<{ summary: ReferenceSetSummary; read: ReferenceSetRead }[] | null>(
    null,
  );
  useEffect(() => {
    let alive = true;
    api
      .referenceSets(false, "outfit")
      .then((list) =>
        Promise.all(list.map((summary) => api.referenceSet(summary.id).then((read) => ({ summary, read })))),
      )
      .then((all) => alive && setOutfits(all.filter((o) => ownerOf(o.read) === characterId)))
      .catch(() => alive && setOutfits([]));
    return () => {
      alive = false;
    };
  }, [characterId, revision]);
  return outfits;
}

function CharacterDetail({ read, setRead, reload }: DetailProps) {
  const navigate = useNavigate();
  const toast = useStore((s) => s.toast);
  const [attempt, setAttempt] = useState(0);
  const [creatingOutfit, setCreatingOutfit] = useState(false);
  const draft = useProfileDraft(read, (next) => {
    setRead(next);
    toast(`Saved revision ${next.revision}`, "success");
  });
  const health = useIdentityReport(read.id, read.revision, attempt);
  const outfits = useOutfitsOf(read.id, read.head_revision);
  const archive = useArchive(read, setRead);
  const saved = roleEntries(read.definition, "identity");

  const marks = useMemo(() => {
    const map = new Map<number, TileMark>();
    if (health?.state === "ready")
      for (const issue of health.summary.issues)
        map.set(issue.asset_id, {
          label: issueTitle(issue.kind),
          tone: issue.kind === "no_face" ? "none" : "attention",
        });
    return map;
  }, [health]);

  const useInCreate = () =>
    navigate(CREATE_PATH, {
      state: characterHandoffState({ id: read.id, revision: read.revision, name: read.name }),
    });

  return (
    <div className="page-shell page-pad mx-auto max-w-6xl">
      <BackLink to="" label="Characters" />
      <PageHeader
        kicker="Character"
        title={read.name}
        actions={
          <>
            <Button variant="quiet" onClick={() => void archive()}>
              {read.archived ? "Unarchive" : "Archive"}
            </Button>
            <Button variant="primary" icon="arrow-right" onClick={useInCreate}>
              Use in Create
            </Button>
          </>
        }
      />
      <ArchivedNote read={read} onRestore={() => void archive()} />
      <div className="mt-8 grid items-start gap-10 lg:grid-cols-[minmax(0,1fr)_320px]">
        <ProfileForm draft={draft} marks={marks} onReload={reload} />
        <aside className="space-y-8 lg:sticky lg:top-6">
          <ReferenceHealth
            state={health}
            count={saved.length}
            stale={draft.dirty}
            onRetry={() => setAttempt((n) => n + 1)}
            onRemove={(assetId) => draft.setEntries(draft.entries.filter((e) => e.asset_id !== assetId))}
          />
          <div className="border-t border-edge/60 pt-6">
            <CheckImage
              setId={read.id}
              revision={read.revision}
              usable={health?.state === "ready" ? health.report.usable : null}
              referenceIds={saved.map((e) => e.asset_id)}
            />
          </div>
        </aside>
      </div>

      <section aria-labelledby="char-outfits-title" className="mt-14 space-y-3 border-t border-edge/60 pt-8">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 id="char-outfits-title" className="text-lg font-semibold">
            Outfits
          </h2>
          <Button size="sm" icon="plus" onClick={() => setCreatingOutfit(true)} disabled={read.archived}>
            New outfit
          </Button>
        </div>
        {outfits === null ? (
          <div className="flex items-center gap-2 text-sm text-muted" role="status">
            <Spinner /> Loading outfits
          </div>
        ) : outfits.length === 0 ? (
          <p className="max-w-xl text-sm text-muted">
            No outfits yet. An outfit is its own set of pictures of what {read.name} wears, so the same
            character can change clothes.
          </p>
        ) : (
          <ul
            className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6"
            data-testid="character-outfits"
          >
            {outfits.map((o) => (
              <SetCard
                key={o.read.id}
                set={o.summary}
                detail={o.read}
                to={`?id=${read.id}&outfit=${o.read.id}`}
              />
            ))}
          </ul>
        )}
      </section>

      {creatingOutfit && (
        <NewSetDialog
          kind="outfit"
          character={{ id: read.id, name: read.name }}
          onClose={() => setCreatingOutfit(false)}
          onCreated={(created) => {
            setCreatingOutfit(false);
            navigate({ search: `?id=${read.id}&outfit=${created.id}` });
          }}
        />
      )}
    </div>
  );
}

function OutfitDetail({ characterId, outfitId }: { characterId: number; outfitId: number }) {
  const navigate = useNavigate();
  const toast = useStore((s) => s.toast);
  const { read, setRead, error, reload } = useSet(outfitId);
  const owner = useSet(characterId);
  if (!read) return <Loading error={error} />;
  return (
    <OutfitBody
      read={read}
      setRead={setRead}
      reload={reload}
      character={owner.read}
      onUse={(character) =>
        navigate(CREATE_PATH, {
          state: characterHandoffState(
            { id: character.id, revision: character.revision, name: character.name },
            { id: read.id, revision: read.revision, name: read.name },
          ),
        })
      }
      onSavedToast={(n) => toast(`Saved revision ${n}`, "success")}
    />
  );
}

function OutfitBody({
  read,
  setRead,
  reload,
  character,
  onUse,
  onSavedToast,
}: DetailProps & {
  character: ReferenceSetRead | null;
  onUse: (character: ReferenceSetRead) => void;
  onSavedToast: (revision: number) => void;
}) {
  const draft = useProfileDraft(read, (next) => {
    setRead(next);
    onSavedToast(next.revision);
  });
  const archive = useArchive(read, setRead);
  const owned = character && ownerOf(read) === character.id;
  return (
    <div className="page-shell page-pad mx-auto max-w-5xl">
      <BackLink to={character ? `?id=${character.id}` : ""} label={character?.name ?? "Characters"} />
      <PageHeader
        kicker={character ? `Outfit for ${character.name}` : "Outfit"}
        title={read.name}
        actions={
          <>
            <Button variant="quiet" onClick={() => void archive()}>
              {read.archived ? "Unarchive" : "Archive"}
            </Button>
            {owned && (
              <Button variant="primary" icon="arrow-right" onClick={() => onUse(character)}>
                Use in Create
              </Button>
            )}
          </>
        }
      />
      <ArchivedNote read={read} onRestore={() => void archive()} />
      {character?.archived && (
        <p className="mt-4 text-sm text-warn">
          {character.name} is archived. Unarchive the character before saving changes to this outfit.
        </p>
      )}
      <div className="mt-8">
        <ProfileForm draft={draft} onReload={reload} />
      </div>
    </div>
  );
}
