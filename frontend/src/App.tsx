import { useEffect } from "react";
import { Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import { Layout } from "./components/Layout";
import { COLLECTION_TABS, CREATE_TABS, LIBRARY_TABS, SYSTEM_TABS } from "./components/shell/navigation";
import { SectionLayout } from "./components/shell/SectionLayout";
import { readCharacterHandoff } from "./lib/characterHandoff";
import { lazyPage } from "./routes/lazyPage";
import { LEGACY_REDIRECTS, isStudioPrefill, paths } from "./routes/paths";
import { useStore } from "./store/useStore";

const LocalStudio = lazyPage(() => import("./pages/LocalStudio"), "LocalStudio");
const Workspaces = lazyPage(() => import("./pages/Workspaces"), "Workspaces");
const Create = lazyPage(() => import("./pages/Create"), "Create");
const Studio = lazyPage(() => import("./pages/Studio"), "Studio");
const Dashboard = lazyPage(() => import("./pages/Dashboard"), "Dashboard");
const GeneratorView = lazyPage(() => import("./pages/GeneratorView"), "GeneratorView");
const Tools = lazyPage(() => import("./pages/Tools"), "Tools");
const GridView = lazyPage(() => import("./pages/GridView"), "GridView");
const Canvas = lazyPage(() => import("./pages/Canvas"), "Canvas");
const Gallery = lazyPage(() => import("./pages/Gallery"), "Gallery");
const Trash = lazyPage(() => import("./pages/Trash"), "Trash");
const Characters = lazyPage(() => import("./pages/Characters"), "Characters");
const ReferenceSets = lazyPage(() => import("./pages/ReferenceSets"), "ReferenceSets");
const VariantSets = lazyPage(() => import("./pages/VariantSets"), "VariantSets");
const VariantDraftRecovery = lazyPage(() => import("./pages/VariantDraftRecovery"), "VariantDraftRecovery");
const VariantSetDetail = lazyPage(() => import("./pages/VariantSetDetail"), "VariantSetDetail");
const Recipes = lazyPage(() => import("./pages/Recipes"), "Recipes");
const PresetLibrary = lazyPage(() => import("./pages/PresetLibrary"), "PresetLibrary");
const SystemOverview = lazyPage(() => import("./pages/SystemOverview"), "SystemOverview");
const Queue = lazyPage(() => import("./pages/Queue"), "Queue");
const Resources = lazyPage(() => import("./pages/Resources"), "Resources");
const SystemConnection = lazyPage(() => import("./pages/SystemConnection"), "SystemConnection");
const Diagnosis = lazyPage(() => import("./pages/Diagnosis"), "Diagnosis");
const Settings = lazyPage(() => import("./pages/Settings"), "Settings");
const NotFound = lazyPage(() => import("./pages/NotFound"), "NotFound");

/** An old URL, sent on to its new place with its query, hash and state intact. */
function LegacyRedirect({ to }: { to: (params: Record<string, string>) => string }) {
  const params = useParams() as Record<string, string>;
  const { search, hash, state } = useLocation();
  return <Navigate replace to={{ pathname: to(params), search, hash }} state={state} />;
}

function Home() {
  const { search, hash, state } = useLocation();
  const query = new URLSearchParams(search);
  const previous = isStudioPrefill(state)
    ? paths.studio
    : readCharacterHandoff(state) || query.has("session") || query.has("turn")
      ? paths.create
      : null;
  return previous ? (
    <Navigate replace to={{ pathname: previous, search, hash }} state={state} />
  ) : (
    <LocalStudio />
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="/workspaces" element={<Workspaces />} />
        <Route element={<SectionLayout label="Previous workspaces" tabs={CREATE_TABS} />}>
          <Route path="/create/conversations" element={<Create />} />
          <Route path="/create/studio" element={<Studio />} />
          <Route path="/create/processes" element={<Dashboard />} />
          <Route path="/create/process/:id" element={<GeneratorView />} />
          <Route path="/create/tools" element={<Tools />} />
          <Route path="/create/grid/:groupId" element={<GridView />} />
          <Route path="/create/canvas" element={<Canvas />} />
          <Route path="/create/canvas/:id" element={<Canvas />} />
        </Route>

        <Route element={<SectionLayout label="Library" tabs={LIBRARY_TABS} />}>
          <Route path="/library" element={<Gallery />} />
          <Route path="/library/trash" element={<Trash />} />
        </Route>

        <Route path="/characters" element={<Characters />} />
        <Route path="/characters/sets" element={<ReferenceSets />} />
        <Route path="/characters/sets/:id" element={<ReferenceSets />} />

        <Route element={<SectionLayout label="Collections" tabs={COLLECTION_TABS} />}>
          <Route path="/collections" element={<VariantSets />} />
          <Route path="/collections/new" element={<VariantDraftRecovery />} />
          <Route path="/collections/:id" element={<VariantSetDetail />} />
          <Route path="/collections/recipes" element={<Recipes />} />
          <Route path="/collections/recipes/:key" element={<Recipes />} />
          {/* Preset ids carry a "/" ("custom/my-look"), so the rest of the path is the id. */}
          <Route path="/collections/presets/*" element={<PresetLibrary />} />
        </Route>

        <Route element={<SectionLayout label="Models and hardware" tabs={SYSTEM_TABS} />}>
          <Route path="/system" element={<SystemOverview />} />
          <Route path="/system/queue" element={<Queue />} />
          <Route path="/system/models" element={<Resources />} />
          <Route path="/system/connection" element={<SystemConnection />} />
          <Route path="/system/diagnosis" element={<Diagnosis />} />
        </Route>

        <Route path="/settings" element={<Settings />} />

        {LEGACY_REDIRECTS.map(({ from, to }) => (
          <Route key={from} path={from} element={<LegacyRedirect to={to} />} />
        ))}

        {/* Without this an unknown path rendered the chrome around a blank
            area, which reads as a broken page rather than a wrong URL. */}
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  const boot = useStore((s) => s.boot);
  useEffect(() => {
    boot();
  }, [boot]);
  return <AppRoutes />;
}
