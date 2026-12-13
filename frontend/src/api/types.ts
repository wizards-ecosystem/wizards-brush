export interface ShowIf {
  field: string;
  equals: any | any[]; // array = "any of these values"
}

export interface Control {
  name: string;
  label: string;
  type:
    "textarea" | "slider" | "number" | "select" | "toggle" | "segmented" | "aspect" | "lora" | "finishing";
  default: any;
  /** type "finishing": the processors this install offers, with their options. */
  processors?: VariantProcessor[];
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
  /** value -> display text. The value is what gets submitted and stored; the
   *  label is only what the picker shows, so it can follow configuration. */
  option_labels?: Record<string, string>;
  /** Per-option explanation shown for the current choice. Unlike the compact
   * label this may describe cost, CFG behavior, access, or quality tradeoffs. */
  option_hints?: Record<string, string>;
  preset_group?: string;
  hint_key?: string;
  /** Select help text from the current value of another control, with
   *  hint_key as the fallback. Guidance uses this when the model changes. */
  hint_keys_by?: HintKeysBy;
  styles?: boolean; // attach the style-chip picker (prompt field)
  section?: string; // "Advanced" → collapsible group
  /** "basic" → part of the Simple form. Anything else is only rendered once the
   *  user switches the panel to Full; its default still ships with the request. */
  tier?: string;
  show_if?: ShowIf; // conditional visibility
  defaults_by?: DefaultsBy; // default depends on another control's value
  /** Relative cost of changing this value. 10 = a model reload, 0 = normal,
   *  negative = cheaper than normal. Used to order grid axes so the expensive
   *  one is the outer loop. */
  change_weight?: number;
  /** Only offered when a backend advertises this capability. */
  feature_flag?: string;
  /** This control may be used as a scalar X/Y study axis. Declared by the
   * backend so the editor can never offer a value the route will reject. */
  sweepable?: boolean;
  /** Another control temporarily fixes this control to a truthful effective
   * value. The underlying choice is retained and returns when the constraint
   * turns off. */
  constrained_by?: {
    field: string;
    equals: any | any[];
    value: any;
    reason: string;
  };
  /** Presentation and legal range selected by another control. This is the
   * narrowing state between hiding a meaningless control and disabling a
   * temporarily seized one. The server remains the authority on replay. */
  overrides_by?: {
    field: string;
    map: Record<
      string,
      {
        label?: string;
        min?: number;
        max?: number;
        step?: number;
        options?: string[];
        option_labels?: Record<string, string>;
        option_hints?: Record<string, string>;
      }
    >;
  };
}

/** A control whose sensible default changes with another field — e.g. guidance,
 *  which wants ~1.0 on the distilled Turbo model and ~4.0 on the CFG one. */
export interface DefaultsBy {
  field: string;
  map: Record<string, any>;
}

export interface HintKeysBy {
  field: string;
  map: Record<string, string>;
}

/** Named image-input slot for multi-image generators (slot 1 is always "image"). */
export interface ImageSlot {
  name: string;
  label: string;
  required?: boolean;
  show_if?: ShowIf;
}

export interface GeneratorSpec {
  id: string;
  kind: string;
  title: string;
  subtitle: string;
  endpoint: string;
  output: "image" | "video";
  group?: string;
  device?: string;
  needs_image: boolean;
  needs_mask?: boolean;
  needs_remote: boolean;
  /** A live, actionable reason this process cannot currently start. Omitted
   * while capability is usable or still being detected. */
  unavailable_reason?: string;
  image_inputs?: ImageSlot[];
  controls: Control[];
  /** Other names this generator can be found by: what it used to be called, and
   *  what other tools call it. Search matches these as well as the title. */
  aliases?: string[];
}

export interface Job {
  id: number;
  kind: string;
  status: "queued" | "running" | "done" | "error" | "canceled";
  progress: number;
  message: string;
  params: Record<string, any>;
  result: { asset_ids?: number[] };
  error: string;
  /** One actionable sentence about a failure. The traceback stays in `error`
   *  behind a disclosure — lead with what to do, not with a Python stack. */
  tip?: string;
  priority?: number;
  /** Which local model this job needs. null = it never touches the pipeline. */
  model_key?: string | null;
  group_id?: string | null;
  /** Who submitted the job: "ui", "mcp", or the API token's name. */
  client?: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

/** What a load stage looks like on the wire. Not job progress: a model load has
 *  no meaningful fraction, and must not move the progress bar. */
export interface ModelLoadEvent {
  type: "model_load";
  id: number;
  kind: string;
  stage: "swapping" | "resolving" | "downloading" | "quantizing" | "loading" | "placing" | "ready";
  detail: string;
  /** true = a heartbeat repeating the current stage, proving the load is alive
   *  rather than wedged. The message does not change; the arrival does. */
  beat: boolean;
  hint?: string;
}

export interface Estimate {
  seconds: number | null;
  human: string;
  confidence: "measured" | "estimated" | "estimating" | "unknown";
  includes_swap?: boolean;
}

export interface LaneEta {
  seconds: number | null;
  human: string;
  confidence: Estimate["confidence"];
  jobs: Record<string, Estimate>;
}

/** Which job a lane will actually run next, and why it is not the head. */
export interface NextPick {
  job_id: number;
  reason: string | null;
}

export interface LoraItem {
  name: string;
  label: string;
  filename: string;
  path: string;
  size_bytes: number;
  /** Architecture read from the file's own header. "unknown" is a real answer
   *  and must not be treated as a mismatch. */
  family: string;
  arch: string;
  rank: number | null;
  compatible: boolean;
  is_adapter?: boolean;
  adapter_type?: string;
  selectable?: boolean;
  unavailable_reason?: string;
  /** .pt and .bin execute code from whoever built them. Accepted deliberately;
   *  surfaced so the choice is visible. */
  pickled: boolean;
}

export interface BackendHealth {
  connected: boolean;
  reason: string;
  device: string;
  /** The card's total. */
  vram_gb: number | null;
  /** What it holds right now; only a worker that accounts for its memory reports it. */
  vram_used_gb: number | null;
  build: string;
  build_stale: boolean;
  queue_depth: number;
  disk_free_gb: number | null;
  features: string[];
  models_loaded: string[];
}

export interface BackendModel {
  id: string;
  label: string;
  kind: string;
  ready: boolean;
  /** `unknown` is deliberately distinct from absent: a Remote GPU worker can
   *  report what it is configured to run without exposing its download cache. */
  status?: "ready" | "partial" | "absent" | "unknown";
  size_gb: number | null;
  family: string;
}

export interface BackendInfo {
  id: string;
  label: string;
  kind: "local" | "remote";
  health: BackendHealth;
  models: BackendModel[];
}

export interface HardwareProfile {
  device: string;
  vram_gb: number | null;
  profile: string;
  label: string;
  source: "detected" | "override";
  quant: string;
  offload: boolean;
  max_side: number;
  tier_mp: Record<string, number>;
  max_batch: number;
  available: { name: string; label: string }[];
}

export interface BackendReport {
  backends: BackendInfo[];
  hardware: HardwareProfile;
  credentials: { hf_token_set: boolean };
}

export interface Asset {
  id: number;
  kind: "image" | "video";
  filename: string;
  url: string;
  thumb_url: string | null;
  width: number | null;
  height: number | null;
  job_id: number | null;
  generator: string;
  meta: Record<string, any>;
  created_at: string;
  favorite: boolean;
  rating: number;
  /** A completed rubric review; absent when served by an older backend. */
  grade?: HumanGrade;
  tags: string[];
  caption?: string;
  /** Behaviour, as distinct from the `favorite` intent: incremented when an
   *  asset is exported, downloaded, remixed or used as an input. */
  used_count?: number;
  last_used_at?: string | null;
  /** How many live assets share these exact bytes, including this one.
   *  1 = unique. Supplied per page, not computed per tile. */
  copies?: number;
  /** The file is gone from disk. A state to show, not an error to throw. */
  is_missing?: boolean;
  /** Who submitted the job that produced this file. Empty for imports. */
  client?: string;
  /** Over the latest result of each check; null before any check ran. */
  evaluation?: EvaluationSummary | null;
}

export type EvaluationStatus = "pass" | "warn" | "fail" | "unavailable";
/** `objective` is a measurement; `estimate` is a learned similarity. */
export type EvaluationTier = "objective" | "estimate";
export type Region = [number, number, number, number];

/** One flagged issue of one check, as the list response names it. */
export interface EvaluationFlag {
  check: string;
  issue: string;
  tier: EvaluationTier;
  status: "warn" | "fail";
  count: number;
}

export interface EvaluationSummary {
  counts: Partial<Record<EvaluationStatus, number>>;
  worst: EvaluationStatus;
  /** Absent when served by a backend older than the findings list. */
  findings?: EvaluationFlag[];
}

export interface EvaluationResult {
  id: number;
  check: string;
  tier: EvaluationTier;
  status: EvaluationStatus;
  message: string;
  score: number | null;
  threshold: number | null;
  /** [x, y, width, height] in image pixels when the finding is local. */
  region: Region | null;
  measured_by: string;
  job_id: number | null;
  source: string | null;
  details: Record<string, any>;
  created_at: string;
}

export interface EvaluationCheck {
  check: string;
  tier: EvaluationTier;
  measures: string;
  status: EvaluationStatus;
  /** The latest result per method, newest method first. */
  results: EvaluationResult[];
}

export interface NotAssessed {
  aspect: string;
  reason: string;
}

export interface AssetEvaluations {
  asset_id: number;
  evaluated: boolean;
  checks: EvaluationCheck[];
  summary: EvaluationSummary | null;
  not_assessed: NotAssessed[];
}

export interface CorrectionFinding {
  finding: string;
  check: string;
  issue: string;
  tier: EvaluationTier;
  region: Region | null;
  message: string;
}

export interface CorrectionProposal extends CorrectionFinding {
  tool: string;
  params: Record<string, unknown>;
  why: string;
  scope: string;
  attempts_used: number;
  attempts_left: number;
}

export interface CorrectionRefusal extends CorrectionFinding {
  reason: string;
}

export type CorrectionOutcome = "pending" | "confirmed" | "not_confirmed" | "failed";

export interface CorrectionAttempt {
  id: number;
  finding: string;
  check: string;
  issue: string;
  region: Region | null;
  tool: string;
  job_id: number | null;
  asset_id: number;
  root_asset_id: number;
  output_asset_id: number | null;
  outcome: CorrectionOutcome;
  /** Which attempt at its finding this was, counting from 1. */
  attempt: number | null;
  created_at: string;
}

export interface AssetCorrections {
  asset_id: number;
  root_asset_id: number;
  max_attempts: number;
  evaluated: boolean;
  proposals: CorrectionProposal[];
  not_proposed: CorrectionRefusal[];
  attempts: CorrectionAttempt[];
  not_assessed: NotAssessed[];
}

export interface CorrectionStarted {
  job_id: number;
  correction: CorrectionAttempt;
  attempts_left: number;
}

export interface HumanGrade {
  version?: number;
  prompt_fidelity?: number | null;
  visual_quality?: number | null;
  /** Present on v1 reviews saved before the two-question rubric. */
  anatomy_detail?: number | null;
  lora_effect?: number | null;
  overall?: number;
  notes?: string;
  reviewed_at?: string;
}

export interface HumanGradeInput {
  prompt_fidelity: number;
  visual_quality: number;
  notes?: string;
}

export interface AssetPage {
  items: Asset[];
  /** Counted only for a page requested without a cursor. */
  total: number | null;
  limit: number;
  offset: number;
  /** Pass back as `cursor` for the next page; null on the last one. */
  next_cursor?: string | null;
  /** Present when the page was ranked by meaning rather than keyword. */
  ranked_by?: "meaning";
}

export interface SystemStatus {
  version?: string;
  /** Changes whenever what this install can run changes (a worker connected or
   *  was upgraded, a model finished downloading, a setting moved). The client
   *  refetches its generator controls when it moves. */
  capability_revision?: string;
  local_gpu: {
    available: boolean;
    name?: string;
    memory_total_mb?: number;
    memory_used_mb?: number;
    utilization_pct?: number;
    temperature_c?: number;
  };
  remote_gpu: {
    connected: boolean;
    url: string;
    reason?: string;
    gpu?: string;
    features?: string[];
    // `ok` now reflects the thing that actually runs jobs, not merely that HTTP
    // answered — a dead worker used to report ok:true while every submitted job
    // sat forever.
    worker_alive?: boolean;
    queue_depth?: number;
    disk_free_gb?: number;
    vram_total_gb?: number;
    vram_used_gb?: number;
    // True when the remote worker image is an older build than this checkout's
    // worker. Undefined for workers predating the build marker — unknown, not stale.
    build_stale?: boolean;
    speed_loaded?: { image?: boolean; edit?: boolean; video?: boolean };
    image_model?: string;
    video_model?: string;
  };
  models: { local_image: string; a100_image: string; video: string };
}

export interface StyleItem {
  id: string;
  label?: string;
  text: string;
}
export interface StyleProfile {
  category: string;
  items: StyleItem[];
}

export interface UserPreset {
  id: number;
  type: string;
  name: string;
  payload: Record<string, any>;
  scope: string;
}

export interface Presets {
  negative: { id: string; label: string; text: string }[];
  prompt: { id: string; category?: string; label: string; text: string }[];
  settings?: {
    id: string;
    label: string;
    description: string;
    requires?: string[];
    values: Record<string, any>;
  }[];
  style_profiles: StyleProfile[];
  aspects: string[];
  quality_tiers: string[];
  hints: Record<string, string>;
  user: UserPreset[];
}

export interface PromptHistoryItem {
  id: number;
  kind: string;
  prompt: string;
  negative: string;
  params: Record<string, any>;
  favorite: boolean;
  created_at: string;
}

export interface Stats {
  images: number;
  videos: number;
  favorites: number;
  today: number;
  disk_bytes: number;
}

export interface AssetQuery {
  limit?: number;
  offset?: number;
  kind?: string;
  generator?: string;
  favorite?: boolean;
  min_rating?: number;
  q?: string;
  since_days?: number;
  sort?: string;
  collection_id?: number;
  cursor?: string;
  exclude_generator?: string;
  /** Only assets whose latest result of some check is a warning or failure. */
  has_findings?: boolean;
}

export interface OkResponse {
  ok: boolean;
  [k: string]: any;
}

export interface AppSettings {
  remote_gpu_base_url: string;
  remote_gpu_shared_secret_set?: boolean; // matches the /api/settings response key
  hf_token_hint?: string;
  embed_metadata?: boolean;
  embed_provenance?: boolean;
  configuration_warning?: string;
  models?: {
    label: string;
    id: string;
    lane: "local" | "remote_gpu";
    kind: "image" | "image-edit" | "video";
  }[];
  local?: { quant: string; offload: boolean };
  remote_gpu?: { connected: boolean; reason?: string; url?: string };
  storage?: {
    output: string;
    huggingface: string;
    weights: string;
    loras: string;
    runtime: string;
  };
  [k: string]: any;
}

export interface ImportedMetadata {
  scheme: "wizards-brush" | "a1111" | "none";
  params: Record<string, any>;
  unresolved: string[];
  app_version?: string;
}

// ---- wildcards -------------------------------------------------------------
export interface WildcardInfo {
  name: string;
  count: number;
}

// ---- X/Y grids --------------------------------------------------------------
export interface GridAxis {
  param: string;
  values: (string | number | boolean)[];
  sr_search?: string; // for param === "prompt_sr": the substring to replace
}
export interface GridConfig {
  x: GridAxis;
  y?: GridAxis;
}
export interface GridCell {
  x: string;
  y: string;
  job_id: number;
  status: Job["status"];
  asset?: Asset | null;
}
export interface GridResult {
  group_id: string;
  kind: string;
  x_param: string;
  x_values: string[];
  y_param?: string;
  y_values?: string[];
  cells: GridCell[];
}

/** One adapter in LORA_DIR, as listed by GET /api/loras. */
export interface LoraInfo {
  name: string;
  label: string;
  filename: string;
  path: string;
  size_bytes: number;
  /** Architecture read from the file's own header. "unknown" means we could not
   *  identify it — which is NOT a mismatch and must not be warned about. */
  family: string;
  arch: string;
  rank: number | null;
  /** Whether this suits the model currently selected. True when either side is
   *  unknown: absence of evidence is not evidence of a mismatch. */
  compatible: boolean;
  /** False for a readable full checkpoint/VAE/text encoder placed in LORA_DIR. */
  selectable?: boolean;
  unavailable_reason?: string;
  is_adapter?: boolean;
  adapter_type?: string;
  /** .pt and .bin are pickle formats that execute code from whoever built them.
   *  Accepted deliberately; surfaced so the choice is visible. */
  pickled: boolean;
  /** Author- or test-derived starting strength. Undefined means use 1.0. */
  recommended_weight?: number | null;
  /** Short provenance note from the optional sidecar. */
  why?: string;
  /** The adapter's content identity once the library scan has hashed it;
   *  null means "not verified yet", never "unknown file". */
  resource_id?: string | null;
}

/** The catalogue plus the limits the backend enforces, so the UI does not
 *  duplicate the caps. */
export interface LoraCatalog {
  items: LoraInfo[];
  max_active: number;
  weight_min: number;
  weight_max: number;
  /** The model compatibility was judged against, if any. */
  model?: string | null;
}

/** A named grouping of assets. A view over them, never a container that owns
 *  them — deleting a collection never deletes an asset. */
export interface CollectionInfo {
  id: number;
  name: string;
  count: number;
  created_at: string;
}

/** Response of GET /api/jobs/next — see `api.nextPicks`. */
export interface NextPicks {
  lanes: Record<string, { job_id: number; reason: string | null }>;
}

// ---- Variant Sets -------------------------------------------------------------
// A recipe is a reusable definition; a set is one execution of it. These mirror
// backend/app/variant_sets/recipe.py — the backend validates everything, so the
// shapes here are for building requests and reading results, not for policy.

export interface VariantAxisSpec {
  name: string;
  values: string[];
}

export interface VariantNamingSpec {
  template: string;
  prefix: string;
}

// ---- the unified job API (POST /api/jobs; docs/api.md) -------------------------
export interface JobCreate {
  kind: string;
  params?: Record<string, unknown>;
  inputs?: { images?: number[]; mask?: number | null; last_frame?: number | null };
  request_id?: string;
  /** Validate and return the params that would be queued, without creating a job. */
  dry_run?: boolean;
}

export interface JobSubmission {
  job_id: number;
  job_ids: number[];
  group_id: string | null;
  duplicate: boolean;
}

export interface JobWait {
  job: Job;
  settled: boolean;
  assets: Asset[];
}

/** One field a saved recipe lets a run change. The same object builds the form and `input_schema`. */
export interface RecipeField {
  name: string;
  type: string;
  label: string;
  description: string;
  default: unknown;
  constraints: {
    min?: number;
    max?: number;
    step?: number;
    options?: unknown[];
    min_items?: number;
    max_items?: number;
    asset_kind?: string;
    required?: boolean;
  };
}

export interface RecipeInputs {
  images: number[];
  mask: number | null;
  last_frame: number | null;
}

/** A style chip's text as it was when a recipe was saved. */
export interface StyleFragment {
  id: string;
  text: string;
}

export interface SavedRecipeSummary {
  id: number;
  name: string;
  slug: string;
  description: string;
  kind: string;
  fields: RecipeField[];
  input_schema: Record<string, unknown>;
  /** Composed onto the subject prompt in order, exactly as the form does. */
  styles?: StyleFragment[];
  client: string;
  created_at: string;
  updated_at: string;
}

export interface SavedRecipe extends SavedRecipeSummary {
  params: Record<string, unknown>;
  inputs: RecipeInputs;
}

export interface RecipeWrite {
  name: string;
  description?: string;
  kind: string;
  params?: Record<string, unknown>;
  inputs?: Partial<RecipeInputs>;
  expose?: string[];
  slug?: string;
  field_descriptions?: Record<string, string>;
  styles?: StyleFragment[];
}

export interface RecipeRun {
  recipe_id: number;
  slug: string;
  name: string;
  kind: string;
  dry_run: boolean;
  params?: Record<string, unknown> | null;
  would_queue?: number | null;
  duplicate: boolean;
  job_id: number | null;
  job_ids: number[];
  group_id?: string | null;
}

export interface JobKindInfo {
  kind: string;
  title: string;
  description: string;
  category: "generator" | "tool";
  output: string;
  lane: "local" | "remote";
  available: boolean;
  unavailable_reason: string | null;
  inputs: {
    images: { min: number; max: number; asset_kind: string };
    mask: "none" | "required";
    last_frame: boolean;
  };
  params: Record<string, any>;
}

export interface VariantFinishingStep {
  processor: string;
  [option: string]: unknown;
}

export interface VariantValidationSpec {
  format?: "PNG" | "JPEG" | "WEBP" | null;
  width?: number | null;
  height?: number | null;
  alpha?: "any" | "required" | "forbidden";
  corners_transparent?: boolean;
  min_transparent_fraction?: number | null;
  max_transparent_fraction?: number | null;
  safe_margin?: number | null;
  transparent_threshold?: number;
  /** Checks whose condition must hold: one that cannot run fails. */
  required?: string[];
  /** Checks whose failure only warns. */
  optional?: string[];
}

export interface VariantStagePreset {
  id: string;
  /** Omit for the latest; a set pins the revision it resolved. */
  revision?: number | null;
  target?: Target;
  allow_remote?: boolean;
  definition_hash?: string;
}

export interface VariantStageSpec {
  name?: string;
  /** Empty when `preset` supplies it. */
  operation: string;
  preset?: VariantStagePreset | null;
  axes: VariantAxisSpec[];
  prompt: string;
  negative_prompt?: string;
  params: Record<string, any>;
  value_params?: Record<string, Record<string, Record<string, any>>>;
  mask?: string | null;
  references?: number[];
  finishing?: VariantFinishingStep[];
  validation?: VariantValidationSpec;
  naming?: VariantNamingSpec;
}

export interface VariantRecipeSpec {
  version?: 1;
  sources: number[];
  masks?: Record<string, { asset_id: number }>;
  content?: Record<string, Record<string, string>>;
  seed?: { mode: "fixed" | "per_variant"; value: number };
  stages: VariantStageSpec[];
}

export interface VariantRecipe {
  id: number;
  name: string;
  description: string;
  recipe: VariantRecipeSpec;
  created_at: string;
  updated_at: string;
}

export interface VariantOperation {
  kind: string;
  title: string;
  min_sources: number;
  max_sources: number;
  mask: "none" | "required";
  takes_source: boolean;
  note: string;
  lane: "local" | "remote";
}

export interface VariantProcessor {
  name: string;
  label: string;
  description: string;
  available: boolean;
  unavailable_reason: string | null;
  options: Control[];
}

export interface VariantCapabilities {
  operations: VariantOperation[];
  set_controlled: string[];
  finishing: VariantProcessor[];
  validators: string[];
  cap: number;
  limits: { stages: number; axes_per_stage: number; values_per_axis: number; value_chars: number };
}

export interface VariantPreviewItem {
  stage: number;
  key: string;
  values: Record<string, string>;
  prompt: string;
  negative_prompt: string;
  seed: number | null;
  output_name: string;
}

export interface VariantPreview {
  total: number;
  cap: number;
  stages: { index: number; name: string; operation: string; count: number; total: number; naming: string }[];
  items: VariantPreviewItem[];
  collisions: { stage: number; name: string; keys: string[] }[];
  warnings: string[];
  presets?: VariantPresetReport[];
  eta?: { seconds: number | null; confidence: string; label: string };
}

/** A preset stage as the set would run it: the pinned revision and readiness. */
export interface VariantPresetReport {
  stage: number;
  preset: { id: string; revision: number; definition_hash: string; origin: string };
  kind: string;
  target: { requested: string; resolved: string | null; reason: string };
  model: string;
  adapters: string[];
  readiness: { state: string; ready: boolean; submittable: boolean; actions: string[] };
  warnings: string[];
}

export type VariantItemState =
  "pending" | "queued" | "succeeded" | "invalid" | "failed" | "canceled" | "blocked";

export interface VariantCounts {
  total: number;
  pending: number;
  queued: number;
  running: number;
  succeeded: number;
  invalid: number;
  failed: number;
  canceled: number;
  blocked: number;
  stages?: ({ stage: number; total: number } & Partial<Record<VariantItemState | "running", number>>)[];
}

export interface VariantValidationResult {
  validator: string;
  status: "pass" | "warn" | "fail";
  message: string;
  details: Record<string, any>;
}

export interface VariantItem {
  id: number;
  stage: number;
  ordinal: number;
  key: string;
  values: Record<string, string>;
  state: VariantItemState;
  state_reason: string;
  job_id: number | null;
  job_status: Job["status"] | null;
  progress: number | null;
  attempts: number;
  parent_item_id: number | null;
  source_asset_ids: number[];
  asset_ids: number[];
  asset: Asset | null;
  validation_state: "pending" | "passed" | "warned" | "failed" | "skipped";
  validation: VariantValidationResult[];
  output_name: string;
  prompt: string;
  seed: number | null;
  history: Record<string, any>[];
}

export interface VariantSetSummary {
  id: number;
  name: string;
  status: "active" | "complete" | "incomplete" | "canceled";
  operation: string;
  recipe_id: number | null;
  group_id: string;
  expected: number;
  counts: Partial<VariantCounts>;
  collection_id: number | null;
  source_asset_ids: number[];
  stages: { index: number; name: string; operation: string; axes: VariantAxisSpec[] }[];
  replay: Record<string, any>;
  canceled_at: string | null;
  created_at: string;
  updated_at: string;
  created?: boolean;
}

export interface VariantSetDetail extends VariantSetSummary {
  /** The frozen recipe snapshot the set executes. */
  recipe?: VariantRecipeSpec;
  items: VariantItem[];
}

/** A rented Remote GPU session, as the lifecycle routes report it. */
export interface RemoteSession {
  provisioner: string;
  label: string;
  /** This install may rent hardware at all. False for the self-hosted default. */
  can_provision: boolean;
  running: boolean;
  state: "off" | "starting" | "ready" | "stopping" | "stop_unconfirmed" | "stop_failed" | "error";
  detail: string;
  pod_id: string;
  base_url: string;
  gpu: string;
  elapsed_s: number;
  hourly_usd: number | null;
  /** Compute only, and an estimate — the provider bills from its own clock. */
  cost_estimate_usd: number | null;
  worker_connected: boolean;
  /** Recorded hardware may still be billing: running, or a stop not confirmed. */
  possibly_billing?: boolean;
  stop_error?: string;
  stop_attempts?: number;
  /** Unix seconds of the provider's last answer; 0 = never observed by this process. */
  observed_at?: number;
  observe_error?: string;
}

// ---- studio presets, plans, resources and targets ------------------------------------------
export type Operation =
  | "text_to_image"
  | "image_to_image"
  | "inpaint"
  | "outpaint"
  | "edit"
  | "control"
  | "text_to_video"
  | "image_to_video"
  | "long_video";
export type Target = "local" | "remote" | "auto";

export interface PresetStyle {
  id: string;
  label?: string;
  text: string;
}

export interface PresetDefinition {
  schema?: string;
  schema_version?: number;
  id?: string;
  revision?: number;
  name: string;
  description?: string;
  origin?: "curated" | "custom";
  tags?: string[];
  operation: Operation;
  model: { resource: string };
  adapters?: {
    resource: string;
    strength: number;
    text_encoder_strength?: number | null;
    trigger?: string;
  }[];
  prompt?: {
    template?: string;
    negative?: string;
    styles?: PresetStyle[];
    default_styles?: string[];
    enhancement?: string[];
    enhance_by_default?: boolean;
  };
  settings?: Record<string, unknown>;
  finish?: Record<string, unknown>[];
  references?: {
    role: string;
    label?: string;
    accepts?: string[];
    min?: number;
    max?: number;
    /** A reference set this role uses unless the request fills it. */
    reference_set?: number | null;
    notes_in_prompt?: boolean;
  }[];
  validation?: { validator: string; required?: boolean; options?: Record<string, unknown> }[];
  fields?: { name: string; label?: string; description?: string }[];
  curation?: {
    status?: "unreviewed" | "reviewed" | "tested";
    evidence?: { kind: string; ref?: string; note?: string }[];
    tested_targets?: { target: string; hardware: string; runtime?: string; tested_on?: string }[];
    limitations?: string[];
    examples?: number[];
  };
}

export interface PresetSummary {
  id: string;
  revision: number;
  head_revision: number;
  name: string;
  description: string;
  origin: "curated" | "custom";
  tags: string[];
  operation: Operation | null;
  archived: boolean;
  client: string;
  definition_hash: string;
  created_at: string;
  updated_at: string;
}

export interface PresetRead extends PresetSummary {
  definition: PresetDefinition;
  cloned_from?: { id: string; revision: number } | null;
}

export interface PlanIssue {
  code: string;
  message: string;
  blocking: boolean;
  field?: string;
  action?: string;
}

export interface PlanReadiness {
  state: "ready" | "needs_resources" | "needs_check" | "blocked";
  ready: boolean;
  submittable: boolean;
  blockers: PlanIssue[];
  actions: string[];
}

export interface PlanAdapter {
  resource: string;
  strength: number;
  text_encoder_strength: number | null;
  trigger: string;
  origin: string;
  status: "ok" | "blocked";
  family: string;
  verification: string;
  library_path: string | null;
}

export interface ExecutionPlan {
  schema: string;
  resolver_version: string;
  preset: { id: string; revision: number; definition_hash: string; origin: string } | null;
  operation: Operation;
  target: {
    requested: Target;
    resolved: "local" | "remote" | null;
    reason: string;
    allow_remote: boolean;
    candidates: { target: string; kind: string; available: boolean; issues: PlanIssue[] }[];
  };
  kind: string | null;
  model: {
    resource: string;
    repo: string;
    revision: string;
    family: string;
    verification: string;
    known: boolean;
    variant: string | null;
    origin: string;
  };
  adapters: PlanAdapter[];
  prompt: {
    raw: string;
    template: string;
    styles: PresetStyle[];
    style_ids: string[];
    triggers: string;
    notes: string;
    enhancement: { enabled: boolean; modifications: string[] };
    positive: string;
    negative: string;
  };
  settings: Record<string, unknown>;
  provenance: Record<string, string>;
  changed_dependencies: { field: string; preset: unknown; now: unknown; because: string }[];
  effective_params: Record<string, unknown>;
  normalized: { field: string; requested: unknown; effective: unknown; origin: string; reason: string }[];
  inputs: Record<string, unknown>;
  seed: { base: number; origin: string; mode: string; items: number[] };
  finish: Record<string, unknown>[];
  validation: Record<string, unknown>[];
  validation_spec?: VariantValidationSpec | null;
  warnings: PlanIssue[];
  readiness: PlanReadiness;
  capability_revision: string;
  hashes: { creative_request_hash: string; execution_plan_hash: string; material_hash: string };
}

/** The preset request form of POST /api/jobs (no `kind`). */
export interface PlanRequest {
  preset_id?: string;
  revision?: number;
  operation?: Operation;
  model?: string;
  adapters?: { resource: string; strength: number }[];
  prompt?: string;
  negative_prompt?: string;
  styles?: string[];
  enhance?: boolean;
  notes?: string;
  settings?: Record<string, unknown>;
  finish?: Record<string, unknown>[];
  inputs?: {
    images?: number[];
    mask?: number | null;
    last_frame?: number | null;
    references?: Record<string, number[]>;
    reference_sets?: Record<string, { id: number; revision?: number }>;
  };
  target?: Target;
  allow_remote?: boolean;
  seed?: number;
  capability_revision?: string;
}

export interface PreparedPlan {
  dry_run: true;
  ready: boolean;
  submittable: boolean;
  seed: number;
  plan: ExecutionPlan;
}

export interface ResourceView {
  id: string;
  kind: "model" | "adapter" | "component";
  family: string;
  provider: string;
  provider_ref: string;
  revision: string;
  content_hash: string;
  format: string;
  size_bytes: number;
  label: string;
  license: ResourceLicense;
  access: string;
  state: string;
  verification: string;
  compat: Record<string, unknown>;
  constraints: Record<string, unknown>;
  error: string;
  installs: {
    target: string;
    root: string;
    path: string;
    state: string;
    size_bytes: number;
    error: string;
  }[];
  updated_at: string;
}

// ---- sprite sheets, atlases and artifacts ----------------------------------------------------
export interface SpriteProfile {
  mode: "grid" | "atlas";
  name?: string;
  order?: "set" | "key";
  columns?: number | null;
  cell_width?: number | null;
  cell_height?: number | null;
  fit?: "require_match" | "pad" | "contain";
  max_width?: number;
  max_height?: number;
  trim?: boolean;
  allow_multiple_pages?: boolean;
  padding?: number;
  extrude?: number;
  background?: string;
  pixel_art?: boolean;
  partial?: boolean;
}

export interface SpritePreview {
  pages: { width: number; height: number }[];
  frames: { index: number; key: string; page: number; x: number; y: number; w: number; h: number }[];
  missing: { index: number; key: string; reason: string }[];
  grid: { columns: number; cell_width: number; cell_height: number } | null;
}

/** A typed export output in managed storage, downloadable until it expires. */
export interface ArtifactView {
  id: number;
  kind: string;
  filename: string;
  mime_type: string;
  size_bytes: number;
  sha256: string;
  source: string;
  meta: Record<string, unknown>;
  created_at: string;
  expires_at: string | null;
  file_url: string;
}

// ---- reference sets ---------------------------------------------------------------------------
export interface ReferenceEntry {
  asset_id: number;
  mask_id?: number | null;
  note?: string;
}

export interface ReferenceRoleEntries {
  role: string;
  label?: string;
  entries: ReferenceEntry[];
}

/** Fixed at creation. A profile kind (every kind but generic) takes only ProfileRole roles. */
export type ReferenceSetKind = "generic" | "character" | "outfit" | "style" | "scene";
export type ProfileRole = "identity" | "outfit" | "pose" | "scene" | "style";

export interface ReferenceAdapterRef {
  /** A resource id (local:sha256:..., hf:...), never a file path. */
  resource: string;
  family: string;
  scale?: number;
  trigger?: string;
}

export interface ReferenceProfile {
  /** Sent to the image model verbatim; at most 600 characters. */
  prompt?: string;
  adapters?: ReferenceAdapterRef[];
  /** Character only: the face similarity a match must reach. Absent means the general bound. */
  identity_min?: number | null;
  /** Outfit only: the live character set this outfit belongs to. */
  character?: number | null;
}

export interface ReferenceSetDefinition {
  description?: string;
  notes?: string;
  roles: ReferenceRoleEntries[];
  representatives?: number[];
  profile?: ReferenceProfile | null;
}

export type IdentityStatus = "ok" | "no_face" | "multiple_faces" | "too_small" | "unreadable";

export interface IdentityEntry {
  asset_id: number;
  status: IdentityStatus;
  face_count: number;
  face_px?: number;
  confidence?: number;
  box?: number[];
  error?: string;
}

export interface IdentityDistribution {
  n: number;
  mean?: number;
  std?: number;
  min?: number;
  p5?: number;
  p25?: number;
  median?: number;
  p75?: number;
  p95?: number;
  max?: number;
}

export interface IdentityThreshold {
  value: number;
  source: "profile" | "general";
}

export interface IdentityReport {
  id: number;
  name: string;
  revision: number;
  digest: string;
  embedding_model: string;
  threshold: IdentityThreshold;
  entries: IdentityEntry[];
  usable: number;
  agreement: {
    leave_one_out: { asset_id: number; similarity: number }[];
    leave_one_out_distribution: IdentityDistribution;
    pairwise_distribution: IdentityDistribution;
    outlier_rule: string;
  } | null;
  outliers: number[];
  note?: string;
}

export interface IdentityScore extends IdentityEntry {
  similarity: number | null;
  passes: boolean | null;
  nearest_reference?: number;
  nearest_similarity?: number;
  near_copy?: boolean | null;
}

export interface IdentityScoreResult {
  id: number;
  revision: number;
  threshold: IdentityThreshold;
  usable: number;
  scores: IdentityScore[];
}

/** A character's references read from cached face scans only; "unknown" until a report has been read. */
export interface ReferenceSetHealth {
  state: "ok" | "review" | "no_face" | "unknown";
  usable: number;
  total: number;
  outliers: number;
}

export interface ReferenceSetSummary {
  id: number;
  name: string;
  kind: ReferenceSetKind;
  head_revision: number;
  archived: boolean;
  description: string;
  roles: { role: string; label: string; count: number }[];
  representatives: number[];
  updated_at: string;
  /** The first reference in the set's own role; null when the set has none or it is in the trash. */
  portrait_asset_id: number | null;
  /** An outfit's character, even when that character is archived. */
  character: { id: number; name: string; archived: boolean } | null;
  /** `outfits` is present for characters only. */
  counts: { references: number; outfits?: number };
  /** Characters only. */
  health?: ReferenceSetHealth;
}

// ---- canvas ----------------------------------------------------------------------------------
export interface CanvasTransform {
  x: number;
  y: number;
  scale_x: number;
  scale_y: number;
  /** Degrees clockwise about the layer's centre, as CSS rotate(). */
  rotation: number;
}

export interface CanvasLayer {
  id: string;
  name: string;
  asset_id: number;
  mask_id?: number | null;
  transform: CanvasTransform;
  opacity: number;
  visible: boolean;
  blend_mode: "normal" | "multiply" | "screen";
  lineage?: { job_id?: number | null; from_layer?: string | null } | null;
}

/** A layered document; layers are bottom first. */
export interface CanvasDocument {
  schema_version: 1;
  width: number;
  height: number;
  color_space: "srgb";
  background: string;
  layers: CanvasLayer[];
}

export interface CanvasRead {
  id: number;
  name: string;
  revision: number;
  head_revision: number;
  digest: string;
  archived: boolean;
  document: CanvasDocument;
  /** Asset ids no longer in the gallery; their layers stay as placeholders. */
  missing: number[];
  client: string;
  created_at: string;
  updated_at: string;
}

export interface CanvasSummary {
  id: number;
  name: string;
  head_revision: number;
  width: number;
  height: number;
  archived: boolean;
  updated_at: string;
}

export interface CanvasFlatten {
  asset_id: number;
  project_id: number;
  revision: number;
  width: number;
  height: number;
  missing: number[];
  asset: Asset | null;
}

export interface ReferenceSetRead {
  id: number;
  name: string;
  kind: ReferenceSetKind;
  adapters?: { resource: string; status: "ok" | "missing" | "not_adapter" }[];
  revision: number;
  head_revision: number;
  digest: string;
  archived: boolean;
  definition: ReferenceSetDefinition;
  roles: { role: string; label: string; count: number }[];
  client: string;
  created_at: string;
  updated_at: string;
}

export interface UploadSession {
  upload_id: string;
  filename: string;
  kind: "adapter" | "model";
  size: number;
  received: number;
  state: string;
  sha256: string | null;
  chunk_bytes: number;
}

export interface ResourceLicense {
  id?: string | null;
  name?: string;
  url?: string;
  source?: string;
  reviewed?: boolean;
  [key: string]: unknown;
}

export interface ImportCandidate {
  id: string;
  type: string;
  name: string;
  kind: string | null;
  size?: number | null;
  sha256?: string | null;
  supported: boolean;
  reason: string;
  [key: string]: unknown;
}

/** What a provider link points at. Reading it downloads nothing. */
export interface ImportInspection {
  provider: string;
  provider_ref: string;
  revision: string;
  url: string;
  name: string;
  license: ResourceLicense;
  access: string;
  family: string;
  candidates: ImportCandidate[];
  selection_required: boolean;
  default_selection: string | null;
  license_needs_acknowledgement: boolean;
  notes: string[];
}

export type ImportState = "queued" | "running" | "canceling" | "canceled" | "failed" | "interrupted" | "done";

export interface ImportTask {
  id: number;
  provider: string;
  provider_ref: string;
  revision: string;
  source_url: string;
  selection: string;
  kind: string;
  filename: string;
  expected_size: number | null;
  expected_sha256: string | null;
  state: ImportState;
  progress: number;
  bytes_done: number;
  bytes_total: number | null;
  error: string;
  error_code: string;
  resource_id: string | null;
  license: ResourceLicense;
  license_acknowledged: boolean;
  client: string;
  retryable: boolean;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
}

/** Copying an adapter to the Remote GPU worker, by content. */
export interface RemotePrepare {
  resource_id: string;
  state: "running" | "verified" | "present" | "failed" | "canceled" | string;
  sent: number;
  size: number;
  error: string;
}

export interface RoutingPolicy {
  remote_enabled: boolean;
  auto_may_use_remote: boolean;
  send_inputs_to_remote: boolean;
}

export interface TargetReport {
  target: "local" | "remote";
  identity: string;
  connected?: boolean;
  confidence: "measured" | "advertised" | "unknown";
  hardware: Record<string, unknown>;
  operations: Operation[];
  /** Remote only: what the configured slots would offer once a worker answers. */
  configured_operations?: Operation[];
  kinds: string[];
  models: {
    resource: string;
    repo: string;
    variant: string;
    role: string;
    installed: boolean | null;
    install_state: string;
  }[];
  unavailable_reason?: string;
  observed_at: number;
}

export interface TargetsView {
  local: TargetReport;
  remote: TargetReport;
  policy: RoutingPolicy;
  capability_revision: string;
}

// ---- sessions --------------------------------------------------------------------------------
/** Every role a session's state may carry. Only `ProfileRole` roles are image references
 *  a person binds; `lighting`, `composition` and `base` are the planner's. */
export type SessionRole = ProfileRole | "lighting" | "composition" | "base";

export type SessionOperation =
  "generate" | "edit" | "variations" | "inpaint" | "outpaint" | "upscale" | "remove_background" | "other";

export interface SetBinding {
  reference_set: number;
  /** Omitted (or null, as a stored intent echoes it) for the set's head; a stored state always carries it. */
  revision?: number | null;
}

/** A role's references: library asset ids, or a reference set. */
export type Binding = number[] | SetBinding;

export interface SessionIntent {
  operation: SessionOperation;
  /** The asset the turn acts on; a stored intent echoes null. */
  target?: number | null;
  /** inpaint only: a mask asset the size of the target; a stored intent echoes null. */
  mask?: number | null;
  count: number;
  keep: ProfileRole[];
  references: Partial<Record<SessionRole, Binding>>;
  /** Text for the image model when it differs from the turn's text. A variations turn
   *  never sends its text to the model: empty reuses the target's prompt. */
  prompt?: string;
  notes?: string;
}

export interface SessionState {
  references: Partial<Record<SessionRole, Binding>>;
  settings: Record<string, unknown>;
}

/** A turn's changes to its parent's state; `null` clears a role or key. */
export interface SessionStateChange {
  references: Partial<Record<SessionRole, Binding | null>>;
  settings: Record<string, unknown>;
}

export interface CompiledJob {
  kind: string;
  params: Record<string, unknown>;
  inputs: Record<string, unknown>;
}

export interface ReferencePlanEntry {
  /** The image number the model sees. */
  index: number;
  role: SessionRole;
  asset_id: number;
  reference_set?: number;
  revision?: number;
}

export interface CompiledUnused {
  /** The intent or state field that was not used, such as `state.settings.steps`. */
  field?: string;
  reason: string;
  role?: string;
  asset_id?: number;
  reference_set?: number;
  [key: string]: unknown;
}

/** What the server chose to run for a turn's intent, and why. */
export interface CompiledTurn {
  jobs: CompiledJob[];
  backend: string;
  backend_reason: string;
  /** The prompt sent and where it came from: `intent.prompt`, the turn's `text`, the
   *  `target`'s own prompt, an `ancestor` turn's, or `none` for a kind that takes none. */
  prompt?: {
    text: string;
    source: "intent.prompt" | "intent" | "text" | "target" | "ancestor" | "none" | string;
  };
  reference_plan?: ReferencePlanEntry[];
  model_prompt?: string;
  decisions: { code: string; message: string }[];
  unused: CompiledUnused[];
  /** Images and jobs that will be made once a combinatorial prompt fans out. Absent on
   *  turns compiled before the server counted them. */
  images?: number;
  job_count?: number;
}

export type TurnStatus = "empty" | "queued" | "running" | "done" | "failed" | "partial" | "canceled";

export interface TurnSummary {
  id: number;
  parent_id: number | null;
  text: string;
  operation: SessionOperation | null;
  status: TurnStatus;
  jobs: number;
  selected: number[];
  children: number[];
  created_at: string;
}

export interface TurnView {
  id: number;
  session_id: number;
  parent_id: number | null;
  text: string;
  intent: SessionIntent;
  state: SessionState;
  group_id: string;
  status: TurnStatus;
  jobs: Job[];
  outputs: Asset[];
  selected: number[];
  missing: number[];
  children: number[];
  client: string;
  created_at: string;
  compiled?: CompiledTurn | null;
  duplicate?: boolean;
}

export interface SessionHead {
  id: number;
  title: string;
  head_turn_id: number | null;
  archived: boolean;
  client: string;
  created_at: string;
  updated_at: string;
}

export interface SessionRead extends SessionHead {
  turns: TurnSummary[];
}

export interface SessionListItem extends SessionHead {
  turn_count: number;
  cover: Asset | null;
}

export interface SessionList {
  sessions: SessionListItem[];
  next_offset: number | null;
}

/** The person's part of a turn, as `lib/intent.ts` assembles it. */
export interface TurnRequest {
  text: string;
  intent: SessionIntent;
  state: SessionStateChange;
}

export interface TurnCreate extends TurnRequest {
  parent_id: number | null;
  request_id: string;
}

export interface TurnDryRun {
  dry_run: true;
  state: SessionState;
  compiled: CompiledTurn;
}
