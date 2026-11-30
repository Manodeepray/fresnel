/**
 * Types mirroring the Python contract.
 *
 * These are hand-written rather than generated, which is a real tradeoff: they
 * can drift from `fresnel/graph/ports.py`. The protection is that the canvas
 * never hardcodes a node — it renders whatever `GET /nodes` describes — so a
 * drift shows up as a visibly wrong inspector field rather than as a node that
 * silently stops working.
 */

export type PortType =
  | 'dataset'
  | 'tokenizer'
  | 'model'
  | 'optimizer'
  | 'step_stream'
  | 'metric_series'
  | 'checkpoint'
  | 'activations'
  | 'artifact'

export type NodeKind = 'transform' | 'process' | 'observer'

export type ParamKind = 'int' | 'float' | 'str' | 'bool' | 'choice' | 'path' | 'device'

export interface PortSpec {
  type: PortType
  required: boolean
  doc: string
}

export interface ParamSpec {
  type: ParamKind
  default: unknown
  required: boolean
  doc: string
  choices?: string[]
  min?: number
  max?: number
}

/** One palette entry. The canvas builds a node's entire UI from this. */
export interface NodeDescriptor {
  type: string
  label: string
  category: string
  kind: NodeKind
  doc: string
  inputs: Record<string, PortSpec>
  outputs: Record<string, PortSpec>
  params: Record<string, ParamSpec>
  requires: string[]
}

export type Palette = Record<string, NodeDescriptor[]>

// -- graph documents --------------------------------------------------------

export interface GraphNode {
  id: string
  type: string
  params: Record<string, unknown>
  pos: [number, number]
  title?: string
}

export interface GraphEdge {
  from: [string, string]
  to: [string, string]
}

export interface GraphDoc {
  fresnel_version?: string
  id: string
  name: string
  nodes: GraphNode[]
  edges: GraphEdge[]
  created_at?: string
}

export interface Problem {
  message: string
  node_id: string | null
  port: string | null
}

export interface GraphSummary {
  id: string
  name: string
  created_at: string | null
  nodes: number
  edges: number
  updated_at: number
}

// -- runs -------------------------------------------------------------------

export type RunStatusName =
  | 'starting'
  | 'running'
  | 'paused'
  | 'stopping'
  | 'stopped'
  | 'finished'
  | 'failed'
  | 'unknown'

export interface RunStatus {
  run_id: string
  status: RunStatusName
  step: number | null
  total_steps: number | null
  loss: number | null
  message: string
  pid: number
  updated_at: number
  checkpoint?: string
  alive?: boolean
  /** Multi-stage runs only (`fresnel.train.Pipeline`): the stage now running. */
  stage?: string
  /** Step within the running stage, and that stage's length. */
  stage_step?: number
  stage_steps?: number
  stages?: StageInfo[]
}

/** One stage of a multi-stage run; `start`/`end` are global steps. */
export interface StageInfo {
  name: string
  /** null until the stage starts. */
  objective: string | null
  start: number
  end: number
  steps?: number
  status: 'pending' | 'running' | 'done' | 'stopped' | 'skipped'
}

export type ControlCommand =
  | 'pause_safe'
  | 'pause_force'
  | 'resume'
  | 'stop'
  | 'checkpoint'

/** A metric series: [step, value] pairs. */
export type Series = [number, number][]

export interface MetricsResponse {
  run_id: string
  keys: string[]
  series: Record<string, Series>
  latest: Record<string, number>
  /** Health alerts (`fresnel/runtime/health.py`), worst first. */
  alerts?: RunAlert[]
}

export interface RunAlert {
  rule: string
  level: 'yellow' | 'orange' | 'red'
  step: number
  message: string
  keys: string[]
}

export interface ArtifactRow {
  step: number
  kind: string
  path: string
  meta: Record<string, unknown>
}

export interface ArtifactData {
  run_id: string
  step: number
  kind: string
  meta: Record<string, unknown>
  /** Logit lens: [layer][top_k] token ids. */
  data: number[][]
}

export interface LaunchedRun {
  run_id: string
  pid: number
  dir: string
  script: string
}

// -- training tab -------------------------------------------------------------

export interface DatasetPreview {
  name: string
  rows: number
  val_rows: number
  template: string
  samples: Record<string, unknown>[]
  length_hist?: { label: string; bins: number[]; counts: number[] }
}

/** One logged generation (GRPO) or preference pair (DPO). Shape varies by trainer. */
export type SampleRow = Record<string, unknown>

export interface SamplesResponse {
  steps: number[]
  step: number | null
  rows: SampleRow[]
}

// -- inspector ----------------------------------------------------------------

export interface CheckpointRef {
  ref: string
  run_id: string
  tag: string
  graph_name: string
  trainer: string
  mtime: number
}

export interface LensResult {
  kind: 'logit' | 'tuned'
  tokens: string[]
  layers: string[]
  /** [layer][pos] -> [[token, prob], ...] */
  top: [string, number][][][]
  target_prob: (number | null)[][]
  entropy: number[][]
  fit_curve?: number[]
}

export type HeadScores = Record<'previous_token' | 'first_token' | 'induction', number[][]>

export interface AttentionResult {
  tokens: string[]
  n_layers: number
  n_heads: number
  /** [layer][head][query][key] */
  patterns: number[][][][]
  scores: HeadScores
  labels: (string | null)[][]
}

export interface PatchingResult {
  clean_tokens: string[]
  corrupt_tokens: string[]
  answer: string
  wrong: string
  metric_clean: number
  metric_corrupt: number
  /** site -> [layer][position], or [layer][head] for "z" */
  results: Record<string, number[][]>
}

export interface DirectionResult {
  layer: number
  position: number
  per_layer: { layer: number; label: string; accuracy: number; separation: number; norm: number }[]
  direction: number[]
  projections: { positive: number[]; negative: number[] }
  locate: {
    layers: Record<string, unknown>[]
    top_columns: { layer: number; matrix: string; column: number; cos: number }[]
  }
  exported?: string
}

export interface WeightMatrix {
  name: string
  layer: number
  shape: number[]
  fro: number
  spectral: number
  stable_rank: number
  alpha: number | null
  svals: number[]
}

export interface WeightDiffRow {
  name: string
  layer: number
  dw_fro: number
  relative: number
  rank1_energy: number | null
  dw_svals: number[]
  frac_changed: number
}

export interface WeightsResult {
  n_layers: number
  matrices: WeightMatrix[]
  diff?: { matrices: WeightDiffRow[] }
  compare?: string
}

// -- runs tab -----------------------------------------------------------------

/** One row of the Runs table (`GET /compare/runs`). */
export interface RunSummary {
  run_id: string
  status: RunStatusName
  step: number | null
  total_steps: number | null
  updated_at: number | null
  started_at: number | null
  graph_id: string | null
  graph_name: string | null
  /** e.g. 'train.sft' */
  trainer: string | null
  model: string | null
  /** Run id whose checkpoint this run started from (lineage). */
  parent: string | null
  metrics: Record<string, number>
  /** User-written (`<run>/meta.json`). */
  tags: string[]
  notes: string
  archived: boolean
}

/** Node params that differ across runs (`GET /compare/diff`). */
export interface ParamDiff {
  run_ids: string[]
  rows: { key: string; values: unknown[] }[]
  /** Number of params identical across all runs. */
  same: number
}

/** `GET /system/devices`: what the *server* machine can compute on. */
export interface DeviceInfo {
  id: string
  label: string
  kind: 'cpu' | 'cuda' | 'mps'
  memory_gb?: number
  free_gb?: number
}
export interface DevicesResponse {
  devices: DeviceInfo[]
  torch: string | null
}

// -- agent (`/agent/*`, docs/agent.md) ---------------------------------------

export type Autonomy = 'suggest' | 'ask' | 'auto'

export interface AgentProviderInfo {
  kind: string
  /** Default model for this provider. */
  model: string
  /** Models known from config (Azure deployments); others come from `/agent/models`. */
  models: string[]
}

export interface AgentConfig {
  configured: boolean
  error?: string
  provider?: string
  model?: string
  providers: AgentProviderInfo[]
  autonomy: Autonomy[]
  profiles: { name: string; description: string; tools: string[] }[]
  skills: { name: string; description: string; source: 'builtin' | 'user' }[]
  tools: { name: string; risk: 'read' | 'edit' | 'act'; description: string }[]
}

export interface AgentModel {
  id: string
  name: string
  context: number | null
  tools: boolean | null
}

export interface AgentEvent {
  seq: number
  kind: 'user' | 'assistant' | 'tool_call' | 'tool_result' | 'approval' | 'error' | 'info'
  at: number
  data: Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
}

export interface AgentSessionSummary {
  id: string
  title: string
  autonomy: Autonomy
  /** Which agent: general | inspect | planner (fixed per session). */
  profile: string
  status: 'idle' | 'running' | 'waiting' | 'error'
  provider: string
  model: string
  created_at: number
  updated_at: number
  events: number
}

export interface AgentSession extends Omit<AgentSessionSummary, 'events'> {
  events: AgentEvent[]
  queue: { id: string; name: string; arguments: Record<string, unknown> }[]
  busy?: boolean
}

// -- plugins (docs/plugins.md) -----------------------------------------------

/** An installed plugin module under `<home>/plugins/fresnel_plugins/`. */
export interface PluginInfo {
  name: string
  module: string
  nodes: string[]
  inspect_functions: string[]
  error: string | null
  /** Who installed it: the agent's `write_node`, or a person in the node editor. */
  author: 'agent' | 'user'
  installed_at: number | null
}

export interface PluginSource {
  name: string
  code: string
  test_code: string
}

export interface PluginInstallResult {
  module: string
  path: string
  replaced: boolean
  nodes: string[]
  inspect_functions: string[]
  test_output: string
}

// -- weight-space (api/wsp.py, docs/weight-space.md) ---------------------------

export interface WspMatrix {
  name: string
  layer: number
  shape: number[]
  dw_fro: number
  relative: number
  frac_changed: number
  rank?: number
  rank1_energy?: number
  svals?: number[]
}

export interface WspHeldoutRow {
  prompt: string
  expected: string
  base: string
  edited: string
}

export interface WspEdit {
  id: string
  base: string
  goal: string
  author: string
  parent: string | null
  budget: number
  created_at: number
  state: 'draft' | 'accepted'
  ok: boolean
  result?: {
    ok: boolean
    kind?: string
    error?: string
    traceback?: string
    passes?: number
    budget?: number
    seconds?: number
    notes?: string[]
    report?: Record<string, unknown>
  }
  weights?: {
    n_params?: number
    n_changed?: number
    frac_changed?: number
    matrices?: WspMatrix[]
    per_layer?: number[]
    heatmap?: { rows: string[]; data: number[][] }
  }
  heldout: {
    available?: boolean
    n?: number
    base_accuracy?: number
    edited_accuracy?: number
    changed?: number
    kl_base_to_edit?: number
    rows?: WspHeldoutRow[]
  }
  program?: string
}

export interface WspCompare {
  tokens: string[]
  layers: string[]
  moved: number[][]
  base_next: string[]
  edited_next: string[]
}
