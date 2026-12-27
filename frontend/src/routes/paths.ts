/** Every in-app URL, built in one place so a moved page is one edit. */
export const paths = {
  home: "/",
  create: "/create/conversations",
  studio: "/create/studio",
  workspaces: "/workspaces",
  processes: "/create/processes",
  process: (id: string) => `/create/process/${id}`,
  tools: "/create/tools",
  grid: (groupId: string) => `/create/grid/${groupId}`,
  canvas: "/create/canvas",
  canvasProject: (id: number | string) => `/create/canvas/${id}`,

  library: "/library",
  libraryCollection: (collectionId: number) => `/library?collection=${collectionId}`,
  trash: "/library/trash",

  characters: "/characters",
  referenceSets: "/characters/sets",
  referenceSet: (id: number | string) => `/characters/sets/${id}`,

  collections: "/collections",
  newVariantSet: "/collections/new",
  variantSet: (id: number | string) => `/collections/${id}`,
  recipes: "/collections/recipes",
  recipe: (key: string) => `/collections/recipes/${key}`,
  presets: "/collections/presets",
  preset: (id: string) => `/collections/presets/${id}`,

  system: "/system",
  queue: "/system/queue",
  models: "/system/models",
  connection: "/system/connection",
  diagnosis: "/system/diagnosis",

  settings: "/settings",
} as const;

/**
 * Where each URL of the old navigation lives now. Bookmarks, browser history,
 * links in notes and the docs all still name these, so none may dangle.
 * `to` receives the matched params; the redirect keeps the query, the hash and
 * any navigation state (a classic form's prefill rides in state).
 */
export const LEGACY_REDIRECTS: Array<{ from: string; to: (params: Record<string, string>) => string }> = [
  { from: "/processes", to: () => paths.processes },
  { from: "/g/:id", to: (p) => paths.process(p.id) },
  { from: "/tools", to: () => paths.tools },
  { from: "/grid/:groupId", to: (p) => paths.grid(p.groupId) },
  { from: "/canvas", to: () => paths.canvas },
  { from: "/canvas/:id", to: (p) => paths.canvasProject(p.id) },
  { from: "/gallery", to: () => paths.library },
  { from: "/trash", to: () => paths.trash },
  { from: "/queue", to: () => paths.queue },
  { from: "/recipes", to: () => paths.recipes },
  { from: "/recipes/:key", to: (p) => paths.recipe(p.key) },
  { from: "/presets/*", to: (p) => (p["*"] ? paths.preset(p["*"]) : paths.presets) },
  { from: "/variants", to: () => paths.collections },
  { from: "/variants/new", to: () => paths.newVariantSet },
  { from: "/variants/:id", to: (p) => paths.variantSet(p.id) },
  { from: "/references", to: () => paths.referenceSets },
  { from: "/references/:id", to: (p) => paths.referenceSet(p.id) },
  { from: "/resources", to: () => paths.models },
  { from: "/diagnosis", to: () => paths.diagnosis },
];

/** Navigation state that prefills the Studio. It used to be handed to "/", where
 *  the Studio lived; the conversation workspace there passes it on. */
export function isStudioPrefill(state: unknown): boolean {
  return typeof (state as { presetId?: unknown } | null)?.presetId === "string";
}

/** Settings sections that moved to Models and hardware, by their old anchor. */
export const MOVED_SETTINGS_ANCHORS = new Set(["connections", "routing", "models"]);
