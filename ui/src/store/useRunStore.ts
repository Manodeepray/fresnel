/**
 * Live run state.
 *
 * Series are accumulated in place from WebSocket deltas rather than refetched,
 * because the server sends only points past the last high-water mark. A
 * thousand-step run therefore transfers a thousand points once, not a thousand
 * times.
 */

import { create } from 'zustand'

import { api, openRunStream } from '@/api/client'
import type { ArtifactRow, ControlCommand, GraphDoc, RunStatus, Series } from '@/api/types'

interface RunState {
  runId: string | null
  status: RunStatus | null
  series: Record<string, Series>
  artifacts: ArtifactRow[]
  logs: string[]
  launching: boolean
  error: string | null

  launch: (graph: GraphDoc) => Promise<string | null>
  attach: (runId: string) => void
  detach: () => void
  send: (command: ControlCommand) => Promise<void>
  refreshArtifacts: () => Promise<void>
  refreshLogs: () => Promise<void>
}

let closeStream: (() => void) | null = null
let logTimer: ReturnType<typeof setInterval> | null = null

export const useRunStore = create<RunState>((set, get) => ({
  runId: null,
  status: null,
  series: {},
  artifacts: [],
  logs: [],
  launching: false,
  error: null,

  launch: async (graph) => {
    set({ launching: true, error: null })
    try {
      const run = await api.runs.launch(graph)
      get().attach(run.run_id)
      return run.run_id
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) })
      return null
    } finally {
      set({ launching: false })
    }
  },

  attach: (runId) => {
    get().detach()
    set({ runId, series: {}, status: null, artifacts: [], logs: [] })

    closeStream = openRunStream(
      runId,
      (msg) => {
        set((state) => {
          if (!msg.series) return { status: msg.status }
          const series = { ...state.series }
          for (const [key, points] of Object.entries(msg.series)) {
            series[key] = [...(series[key] ?? []), ...points]
          }
          return { status: msg.status, series }
        })

        if (msg.type === 'end') {
          void get().refreshArtifacts()
          void get().refreshLogs()
        }
      },
      () => set({ error: 'lost connection to the run stream' }),
    )

    // Logs come over HTTP rather than the socket: they are bulky, rarely
    // watched, and only interesting when something has gone wrong.
    void get().refreshLogs()
    void get().refreshArtifacts()
    logTimer = setInterval(() => {
      void get().refreshLogs()
      void get().refreshArtifacts()
    }, 3000)
  },

  detach: () => {
    closeStream?.()
    closeStream = null
    if (logTimer) clearInterval(logTimer)
    logTimer = null
  },

  send: async (command) => {
    const runId = get().runId
    if (!runId) return
    try {
      await api.runs.control(runId, command)
    } catch (err) {
      set({ error: err instanceof Error ? err.message : String(err) })
    }
  },

  refreshArtifacts: async () => {
    const runId = get().runId
    if (!runId) return
    try {
      set({ artifacts: await api.runs.artifacts(runId) })
    } catch {
      /* no artifacts yet */
    }
  },

  refreshLogs: async () => {
    const runId = get().runId
    if (!runId) return
    try {
      const { lines } = await api.runs.logs(runId, 120)
      set({ logs: lines })
    } catch {
      /* log file not written yet */
    }
  },
}))

/** Whether a status means the run can still accept control commands. */
export function isLive(status: Pick<RunStatus, 'status'> | null): boolean {
  return !!status && ['starting', 'running', 'paused', 'stopping'].includes(status.status)
}

/**
 * Health colour for a metric, on the white -> green -> yellow -> orange -> red
 * scale every FRESNEL metric carries.
 *
 * Thresholds are per-metric because there is no universal "bad": a grad norm of
 * 8 is alarming, a loss of 8 early in training is ordinary.
 */
export function healthOf(key: string, value: number | undefined): string {
  if (value === undefined || Number.isNaN(value)) return 'var(--h-idle)'

  if (key === 'grad_norm') {
    if (value > 10) return 'var(--h-bad)'
    if (value > 5) return 'var(--h-high)'
    if (value > 2) return 'var(--h-warn)'
    return 'var(--h-good)'
  }
  if (key === 'loss' || key === 'val_loss') {
    if (value > 6) return 'var(--h-bad)'
    if (value > 4) return 'var(--h-high)'
    if (value > 2.5) return 'var(--h-warn)'
    return 'var(--h-good)'
  }
  if (key.startsWith('lens/agreement')) {
    if (value > 0.8) return 'var(--h-good)'
    if (value > 0.4) return 'var(--h-warn)'
    return 'var(--h-high)'
  }
  return 'var(--accent)'
}
