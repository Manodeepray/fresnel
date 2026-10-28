import { useEffect } from 'react'
import { useMetricsStore } from '@/store/useMetricsStore'

const BASE = '/api'

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`)
  if (!r.ok) throw new Error(`${r.status} ${path}`)
  return r.json()
}

export function useRunList() {
  const { setRuns, setError } = useMetricsStore()
  useEffect(() => {
    get<{ runs: any[] }>('/runs')
      .then((d) => setRuns(d.runs))
      .catch((e) => setError(String(e)))
  }, [])
}

export function useRunData(runId: string | null) {
  const { setLoss, setEntropy, setGradNorm, setAlerts, setLoading, setError } = useMetricsStore()

  useEffect(() => {
    if (!runId) return
    setLoading(true)

    Promise.all([
      get<{ curve: any[] }>(`/runs/${runId}/loss`),
      get<{ points: any[] }>(`/runs/${runId}/metrics?prefix=entropy%2F&limit=10000`),
      get<{ points: any[] }>(`/runs/${runId}/metrics?key=grad_norm%2Fglobal`),
      get<{ alerts: any[] }>(`/runs/${runId}/alerts`),
    ])
      .then(([loss, entropy, grad, alerts]) => {
        setLoss(loss.curve)
        setEntropy(entropy.points)
        setGradNorm(grad.points)
        setAlerts(alerts.alerts)
      })
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false))
  }, [runId])
}
