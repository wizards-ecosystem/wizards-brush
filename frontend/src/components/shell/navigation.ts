import { paths } from "../../routes/paths";
import type { IconName } from "../icons";

export type DestinationKey = "create" | "library" | "characters" | "collections" | "system" | "settings";

export interface Destination {
  key: DestinationKey;
  to: string;
  label: string;
  icon: IconName;
  /** `main` heads the rail and the mobile bar; `status` sits at the rail's foot
   *  and carries live status; `gear` is reached from a gear button. */
  placement: "main" | "status" | "gear";
  /** URL prefixes this destination owns besides `to`. */
  owns: string[];
}

/** The one navigation definition. The desktop rail and the mobile navigation
 *  both render this list, so they cannot disagree about where things are. */
export const NAVIGATION: readonly Destination[] = [
  { key: "create", to: paths.create, label: "Create", icon: "make", placement: "main", owns: ["/create"] },
  { key: "library", to: paths.library, label: "Library", icon: "gallery", placement: "main", owns: [] },
  {
    key: "characters",
    to: paths.characters,
    label: "Characters",
    icon: "character",
    placement: "main",
    owns: [],
  },
  {
    key: "collections",
    to: paths.collections,
    label: "Collections",
    icon: "layers",
    placement: "main",
    owns: [],
  },
  {
    key: "system",
    to: paths.system,
    label: "Models and hardware",
    icon: "gpu",
    placement: "status",
    owns: [],
  },
  { key: "settings", to: paths.settings, label: "Settings", icon: "settings", placement: "gear", owns: [] },
];

const within = (pathname: string, prefix: string) =>
  prefix === "/" ? pathname === "/" : pathname === prefix || pathname.startsWith(`${prefix}/`);

export function isCurrent(destination: Destination, pathname: string): boolean {
  return [destination.to, ...destination.owns].some((prefix) => within(pathname, prefix));
}

export interface SectionTab {
  to: string;
  label: string;
  /** Match only `to` itself, not the paths below it. */
  end?: boolean;
  /** Extra prefixes that mark this tab current. */
  owns?: string[];
  /** Prefixes that belong to a sibling tab even though they sit under `to`. */
  excludes?: string[];
}

export function isTabCurrent(tab: SectionTab, pathname: string): boolean {
  if (tab.excludes?.some((prefix) => within(pathname, prefix))) return false;
  if (tab.owns?.some((prefix) => within(pathname, prefix))) return true;
  return tab.end ? pathname === tab.to : within(pathname, tab.to);
}

export const CREATE_TABS: readonly SectionTab[] = [
  { to: paths.create, label: "Create", end: true },
  { to: paths.studio, label: "Studio" },
  { to: paths.processes, label: "All processes", owns: ["/create/process", "/create/grid"] },
  { to: paths.tools, label: "Tools" },
  { to: paths.canvas, label: "Canvas" },
];

export const LIBRARY_TABS: readonly SectionTab[] = [
  { to: paths.library, label: "All media", end: true },
  { to: paths.trash, label: "Trash" },
];

export const COLLECTION_TABS: readonly SectionTab[] = [
  { to: paths.collections, label: "Variant sets", excludes: [paths.recipes, paths.presets] },
  { to: paths.recipes, label: "Recipes" },
  { to: paths.presets, label: "Studio presets" },
];

export const SYSTEM_TABS: readonly SectionTab[] = [
  { to: paths.system, label: "Overview", end: true },
  { to: paths.queue, label: "Queue" },
  { to: paths.models, label: "Models" },
  { to: paths.connection, label: "Connection" },
  { to: paths.diagnosis, label: "Diagnosis" },
];
