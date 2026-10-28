import { create } from 'zustand'
import type { RunMeta, LossPoint, MetricPoint, AlertRow } from '@/types/metrics'

interface MetricsState {
  runs: RunMeta[]
  selectedRunId: string | null
  loss: LossPoint[]
  entropy: MetricPoint[]        // key = "entropy/<layer>", all steps
  gradNorm: MetricPoint[]       // key = "grad_norm/global", all steps
  alerts: AlertRow[]
  loading: boolean
  error: string | null

  setRuns: (runs: RunMeta[]) => void
  selectRun: (id: string) => void
  setLoss: (pts: LossPoint[]) => void
  setEntropy: (pts: MetricPoint[]) => void
  setGradNorm: (pts: MetricPoint[]) => void
  setAlerts: (rows: AlertRow[]) => void
  setLoading: (v: boolean) => void
  setError: (e: string | null) => void
}

export const useMetricsStore = create<MetricsState>((set) => ({
  runs: [],
  selectedRunId: null,
  loss: [],
  entropy: [],
  gradNorm: [],
  alerts: [],
  loading: false,
  error: null,

  setRuns:    (runs) => set({ runs }),
  selectRun:  (id)   => set({ selectedRunId: id, loss: [], entropy: [], gradNorm: [], alerts: [] }),
  setLoss:    (pts)  => set({ loss: pts }),
  setEntropy: (pts)  => set({ entropy: pts }),
  setGradNorm:(pts)  => set({ gradNorm: pts }),
  setAlerts:  (rows) => set({ alerts: rows }),
  setLoading: (v)    => set({ loading: v }),
  setError:   (e)    => set({ error: e }),
}))
