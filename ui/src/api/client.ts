/**
 * HTTP client.
 *
 * Deliberately a thin wrapper over `fetch` with no caching or request library.
 * There are a dozen endpoints, one user, and a local server; anything more
 * would be machinery to maintain rather than a problem solved.
 */

import type {
  PluginInfo,
  PluginInstallResult,
  PluginSource,
  WspCompare,
  WspEdit,
  AgentConfig,
  AgentModel,
  AgentSession,
  AgentSessionSummary,
  Autonomy,
  DevicesResponse,
  ArtifactData,
  ArtifactRow,
  AttentionResult,
  CheckpointRef,
  ControlCommand,
  DatasetPreview,
  DirectionResult,
  LensResult,
  PatchingResult,
  SamplesResponse,
  WeightsResult,
  GraphDoc,
  GraphSummary,
  LaunchedRun,
  MetricsResponse,
  Palette,
  Problem,
  ParamDiff,
  RunStatus,
  RunSummary,
} from './types'

const BASE = '/api'

class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: init?.body ? { 'Content-Type': 'application/json' } : undefined,
    ...init,
  })

  if (!response.ok) {
    // FastAPI puts the message in `detail`; surface it rather than a bare code,
    // because these are usually validation messages meant for the user.
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body; keep the status text */
    }
    throw new ApiError(detail, response.status)
  }

  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

const post = <T>(path: string, body: unknown): Promise<T> =>
  request<T>(path, { method: 'POST', body: JSON.stringify(body) })

/**
 * Where Inspector requests load their model. Set by the Inspector tab's device
 * picker and merged into every inspector POST, so the views never see it.
 */
export const inspectorDevice = { current: 'cpu' }
const ipost = <T>(path: string, body: object): Promise<T> =>
  post<T>(path, { device: inspectorDevice.current, ...body })

let devicesCache: Promise<DevicesResponse> | null = null

export const api = {
  /** The server's devices, fetched once per page load (they do not change). */
  devices: () => (devicesCache ??= request<DevicesResponse>('/system/devices').catch((e) => {
    devicesCache = null
    throw e
  })),

  health: () => request<{ status: string; version: string }>('/health'),

  /** The palette. Everything the canvas knows about nodes comes from here. */
  nodes: () => request<Palette>('/nodes'),

  /**
   * Plugins: nodes written by the agent or by hand (docs/plugins.md). Install
   * runs the code's checks and test out of process before loading it.
   */
  plugins: {
    list: () => request<PluginInfo[]>('/plugins'),
    get: (name: string) => request<PluginSource>(`/plugins/${encodeURIComponent(name)}`),
    template: (name: string) => request<PluginSource>(`/plugins/template?name=${encodeURIComponent(name)}`),
    install: (body: PluginSource) => post<PluginInstallResult>('/plugins', body),
    remove: (name: string) =>
      request<{ removed: string; nodes: string[] }>(`/plugins/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  },

  /** Weight-space programming (docs/weight-space.md): run, read, keep or discard edit programs. */
  wsp: {
    template: (goal = '', layer = 1) =>
      request<{ code: string }>(`/wsp/template?goal=${encodeURIComponent(goal || 'remove a failure mode')}&layer=${layer}`),
    list: () => request<WspEdit[]>('/wsp/edits'),
    get: (id: string) => request<WspEdit>(`/wsp/edits/${encodeURIComponent(id)}`),
    run: (body: { base: string; code: string; goal?: string; budget?: number; n_eval?: number; parent?: string | null }) =>
      post<WspEdit>('/wsp/edits', { device: inspectorDevice.current, ...body }),
    compare: (id: string, text: string) =>
      ipost<WspCompare>(`/wsp/edits/${encodeURIComponent(id)}/compare`, { text }),
    setState: (id: string, state: 'accepted' | 'draft') =>
      request<WspEdit>(`/wsp/edits/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify({ state }) }),
    discard: (id: string) =>
      request<{ discarded: string }>(`/wsp/edits/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  },

  /** In-app agent (docs/agent.md). The loop runs server-side; follow it with `openAgentStream`. */
  agent: {
    config: () => request<AgentConfig>('/agent/config'),
    models: (provider: string) => request<AgentModel[]>(`/agent/models?provider=${encodeURIComponent(provider)}`),
    sessions: () => request<AgentSessionSummary[]>('/agent/sessions'),
    create: (body: { autonomy?: Autonomy; provider?: string; model?: string; profile?: string }) =>
      post<AgentSession>('/agent/sessions', body),
    get: (id: string) => request<AgentSession>(`/agent/sessions/${id}`),
    remove: (id: string) => request<void>(`/agent/sessions/${id}`, { method: 'DELETE' }),
    configure: (id: string, body: { autonomy?: Autonomy; provider?: string; model?: string }) =>
      request<AgentSessionSummary>(`/agent/sessions/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
    send: (id: string, text: string, context: Record<string, unknown>) =>
      post<{ status: string }>(`/agent/sessions/${id}/messages`, { text, context }),
    approve: (id: string, approve: boolean, note = '') =>
      post<{ status: string }>(`/agent/sessions/${id}/approval`, { approve, note }),
  },

  graphs: {
    list: () => request<GraphSummary[]>('/graphs'),
    get: (id: string) => request<GraphDoc>(`/graphs/${id}`),
    save: (graph: GraphDoc) =>
      request<{ graph: GraphDoc; problems: Problem[] }>(`/graphs/${graph.id}`, {
        method: 'PUT',
        body: JSON.stringify(graph),
      }),
    remove: (id: string) => request<void>(`/graphs/${id}`, { method: 'DELETE' }),
    validate: (graph: GraphDoc) =>
      post<{ valid: boolean; problems: Problem[] }>('/graphs/validate', graph),
    compile: (graph: GraphDoc) => post<{ source: string }>('/graphs/compile', graph),
  },

  runs: {
    list: () => request<RunStatus[]>('/runs'),
    get: (id: string) => request<RunStatus>(`/runs/${id}`),
    launch: (graph: GraphDoc) => post<LaunchedRun>('/runs', { graph }),
    preview: (graph: GraphDoc) =>
      post<{ run_id: string; dir: string; script: string }>('/runs/preview', { graph }),
    control: (id: string, command: ControlCommand) =>
      post<{ status: string; note: string }>(`/runs/${id}/control`, { command }),
    /** Eject: the script that actually ran, read from disk. */
    script: (id: string) => request<{ source: string }>(`/runs/${id}/script`),
    logs: (id: string, lines = 200) =>
      request<{ lines: string[] }>(`/runs/${id}/logs?lines=${lines}`),
    metrics: (id: string) => request<MetricsResponse>(`/runs/${id}/metrics`),
    artifacts: (id: string, kind = 'logit_lens') =>
      request<ArtifactRow[]>(`/runs/${id}/artifacts?kind=${kind}`),
    artifact: (id: string, step: number, kind = 'logit_lens') =>
      request<ArtifactData>(`/runs/${id}/artifacts/${step}?kind=${kind}`),
    /** Training tab: the dataset preview the trainer wrote at start. */
    dataset: (id: string) => request<DatasetPreview>(`/runs/${id}/dataset`),
    /** Training tab: logged generations / pairs; latest step unless given. */
    samples: (id: string, step?: number) =>
      request<SamplesResponse>(`/runs/${id}/samples${step != null ? `?step=${step}` : ''}`),
  },

  /** Runs tab: every run side by side. */
  compare: {
    runs: () => request<RunSummary[]>('/compare/runs'),
    /** Tags / notes / archived; only the fields sent change. */
    meta: (id: string, patch: { tags?: string[]; notes?: string; archived?: boolean }) =>
      request<{ tags: string[]; notes: string; archived: boolean }>(`/compare/runs/${encodeURIComponent(id)}/meta`, {
        method: 'PATCH',
        body: JSON.stringify(patch),
      }),
    /** Irreversible: run directory + metrics. Refused (409) while the run is live. */
    remove: (id: string) => request<{ deleted: string }>(`/compare/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    diff: (ids: string[]) => request<ParamDiff>(`/compare/diff?ids=${ids.map(encodeURIComponent).join(',')}`),
  },

  /** Inspector tab: one checkpoint, examined. Every call is a pure read. */
  inspector: {
    checkpoints: () => request<CheckpointRef[]>('/inspector/checkpoints'),
    lens: (body: { checkpoint: string; text: string; kind: 'logit' | 'tuned'; top_k?: number; fit_texts?: string[] }) =>
      ipost<LensResult>('/inspector/lens', body),
    attention: (body: { checkpoint: string; text: string; threshold?: number }) =>
      ipost<AttentionResult>('/inspector/attention', body),
    patching: (body: { checkpoint: string; clean: string; corrupt: string; answer?: string; wrong?: string }) =>
      ipost<PatchingResult>('/inspector/patching', body),
    direction: (body: {
      checkpoint: string
      positive: string[]
      negative: string[]
      layer?: number | null
      position?: number
      export_name?: string
    }) => ipost<DirectionResult>('/inspector/direction', body),
    weights: (body: { checkpoint: string; compare?: string | null }) =>
      ipost<WeightsResult>('/inspector/weights', body),
  },
}

/**
 * Open the live stream for a run.
 *
 * Server-side this is a poll loop, so ticks arrive about twice a second with
 * only the points past the last high-water mark. Returns a closer.
 */
export function openRunStream(
  runId: string,
  onTick: (msg: {
    type: 'tick' | 'end'
    status: RunStatus
    series?: Record<string, [number, number][]>
  }) => void,
  onError?: () => void,
): () => void {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws'
  const socket = new WebSocket(`${protocol}://${location.host}/api/ws/runs/${runId}`)

  socket.onmessage = (event) => {
    try {
      onTick(JSON.parse(event.data))
    } catch {
      /* ignore a malformed frame rather than tearing down the stream */
    }
  }
  socket.onerror = () => onError?.()

  return () => {
    if (socket.readyState <= WebSocket.OPEN) socket.close()
  }
}

/** Follow an agent session: new timeline events + status, polled server-side. */
export function openAgentStream(
  sessionId: string,
  after: number,
  onTick: (msg: {
    type: 'tick' | 'error'
    status?: AgentSessionSummary['status']
    busy?: boolean
    autonomy?: Autonomy
    events?: AgentSession['events']
    text?: string
  }) => void,
): () => void {
  const protocol = location.protocol === 'https:' ? 'wss' : 'ws'
  const socket = new WebSocket(`${protocol}://${location.host}/api/ws/agent/${sessionId}?after=${after}`)
  socket.onmessage = (event) => {
    try {
      onTick(JSON.parse(event.data))
    } catch {
      /* ignore a malformed frame */
    }
  }
  return () => {
    if (socket.readyState <= WebSocket.OPEN) socket.close()
  }
}

export { ApiError }
