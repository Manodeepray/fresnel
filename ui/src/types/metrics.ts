export interface RunMeta {
  run_id: string
  max_step: number
  last_loss: number | null
  best_loss: number | null
  started_at: number
  last_seen: number
}

export interface MetricPoint {
  step: number
  key: string
  value: number
}

export interface LossPoint {
  step: number
  loss: number
}

export interface AlertRow {
  step: number
  severity: 'info' | 'warning' | 'critical'
  module: string
  layer: string | null
  message: string
  ts: number
}
