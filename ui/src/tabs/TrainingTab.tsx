/**
 * Training tab: one run, watched closely.
 *
 * The Canvas tab says *what* to train; this tab shows *how it is going* for the
 * trainers of Phase 4. Four panes:
 *
 *   metrics      every logged series, grouped (loss / eval / reward / policy)
 *   rewards      per-reward-function curves (GRPO) or preference rewards (DPO);
 *                one curve per reward is how reward hacking becomes visible
 *   generations  the sample table the trainer logs every `sample_every` steps
 *   dataset      what the model is being trained on
 *
 * Above them: health alerts (`fresnel/runtime/health.py`, served with the
 * metrics) and the run's checkpoints, each one click from the Inspector.
 *
 * Everything polls (2 s) while the run is live, then stops. Data comes from
 * `GET /runs/{id}/metrics`, `/samples` and `/dataset`.
 */

import { useEffect, useMemo, useState } from 'react'

import { api } from '@/api/client'
import type { CheckpointRef, DatasetPreview, MetricsResponse, RunAlert, RunStatus, SamplesResponse, StageInfo } from '@/api/types'
import { MetricChart } from '@/components/MetricChart'
import { RunControls } from '@/components/RunControls'
import { Bars, ErrorLine, Pill, Section, inputStyle } from '@/components/ui'
import { useNavStore } from '@/store/useNavStore'
import { isLive, useRunStore } from '@/store/useRunStore'

const POLL_MS = 2000

/** Which chart group a metric key belongs to. */
function groupOf(key: string): 'loss' | 'eval' | 'reward' | 'policy' | 'other' {
  if (key === 'loss' || key === 'train_loss') return 'loss'
  if (key.startsWith('val_')) return 'eval'
  if (key.startsWith('reward') || key.startsWith('rewards/')) return 'reward'
  if (['kl', 'entropy', 'completion_len', 'frac_zero_std_groups', 'grad_norm'].includes(key) || key.startsWith('logps/'))
    return 'policy'
  return 'other'
}

const GROUP_TITLE: Record<string, string> = {
  loss: 'loss',
  eval: 'evaluation',
  reward: 'rewards',
  policy: 'policy health',
  other: 'other',
}

export function TrainingTab() {
  const currentRun = useRunStore((s) => s.runId)
  const [runs, setRuns] = useState<RunStatus[]>([])
  const [runId, setRunId] = useState<string | null>(() => useNavStore.getState().take('runId') ?? currentRun)
  const [checkpoints, setCheckpoints] = useState<CheckpointRef[]>([])
  const go = useNavStore((s) => s.go)
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null)
  const [samples, setSamples] = useState<SamplesResponse | null>(null)
  const [sampleStep, setSampleStep] = useState<number | null>(null)
  const [dataset, setDataset] = useState<DatasetPreview | null>(null)
  const [error, setError] = useState<string | null>(null)
  /** Bumped after a control command so polling restarts even if the run was paused. */
  const [poke, setPoke] = useState(0)

  useEffect(() => {
    api.runs
      .list()
      .then((r) => {
        setRuns(r)
        if (!runId && r.length) setRunId(r[0].run_id)
      })
      .catch((e: Error) => setError(e.message))
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only on mount / after a command
  }, [poke])

  const status = runs.find((r) => r.run_id === runId) ?? null

  useEffect(() => {
    if (!runId) return
    let stop = false
    setDataset(null)
    api.runs.dataset(runId).then(setDataset).catch(() => setDataset(null))
    const tick = async () => {
      try {
        const [m, s, st, ck] = await Promise.all([
          api.runs.metrics(runId).catch(() => null),
          api.runs.samples(runId, sampleStep ?? undefined).catch(() => null),
          api.runs.get(runId).catch(() => null),
          api.inspector.checkpoints().catch(() => [] as CheckpointRef[]),
        ])
        if (stop) return
        setMetrics(m)
        setSamples(s)
        setCheckpoints(ck.filter((c) => c.run_id === runId))
        if (st) setRuns((prev) => prev.map((r) => (r.run_id === runId ? st : r)))
        if (st && isLive(st)) setTimeout(() => void tick(), POLL_MS)
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      }
    }
    void tick()
    return () => {
      stop = true
    }
  }, [runId, sampleStep, poke])

  const groups = useMemo(() => {
    const out: Record<string, string[]> = {}
    for (const k of metrics?.keys ?? []) {
      if (k === 'lr') continue
      ;(out[groupOf(k)] ??= []).push(k)
    }
    return out
  }, [metrics])

  return (
    <div style={{ display: 'flex', height: '100%', minHeight: 0 }}>
      {/* run list */}
      <aside style={{ width: 220, borderRight: 'var(--border-h)', overflowY: 'auto', background: 'var(--bg)' }}>
        <div className="label" style={{ padding: '10px 10px 4px' }}>
          runs
        </div>
        {runs.length === 0 && (
          <div className="dim" style={{ padding: 10, fontSize: 10 }}>
            No runs yet. Build a graph on the Canvas tab and press run, or{' '}
            <code>fresnel run examples/graphs/arith_sft.json</code>.
          </div>
        )}
        {runs.map((r) => (
          <button
            key={r.run_id}
            onClick={() => {
              setSampleStep(null)
              setRunId(r.run_id)
            }}
            style={{
              display: 'block',
              width: '100%',
              textAlign: 'left',
              border: 'none',
              borderBottom: 'var(--border-l)',
              background: r.run_id === runId ? 'var(--accent-wash)' : 'none',
              padding: '6px 10px',
              fontSize: 10,
            }}
          >
            <div style={{ fontWeight: 600 }}>{r.run_id}</div>
            <div className="dim">
              {r.status} · step {r.step ?? '–'}/{r.total_steps ?? '–'}
            </div>
          </button>
        ))}
      </aside>

      {/* main */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <ErrorLine error={error} />
        {!runId ? (
          <div className="dim">Pick a run.</div>
        ) : (
          <>
            <header style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <h2 className="serif" style={{ fontSize: 20 }}>
                {runId}
              </h2>
              {status && <Pill on={isLive(status)}>{status.status}</Pill>}
              {status?.loss != null && <span className="dim">loss {status.loss.toFixed(4)}</span>}
              {status && (
                <span className="dim">
                  {status.stages ? 'overall ' : ''}step {status.step ?? '–'}/{status.total_steps ?? '–'}
                </span>
              )}
              {status?.stage && status.stage_steps != null && (
                <span className="dim">
                  · {status.stage} {status.stage_step ?? 0}/{status.stage_steps}
                </span>
              )}
              <div style={{ marginLeft: 'auto' }}>
                <RunControls runId={runId} status={status} onSent={() => setTimeout(() => setPoke((p) => p + 1), 800)} />
              </div>
            </header>
            {status?.stages && status.stages.length > 0 && (
              <StageStrip stages={status.stages} current={status.stage} step={status.step ?? 0} />
            )}
            {status?.status === 'paused' && status.checkpoint && (
              <div style={{ fontSize: 10 }}>
                paused at step {status.step} · checkpoint <code>{status.checkpoint.split('/').slice(-3).join('/')}</code> — open it in the
                Inspector tab while the run waits.
              </div>
            )}

            <Alerts alerts={metrics?.alerts ?? []} />

            {checkpoints.length > 0 && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', fontSize: 10 }}>
                <span className="label">checkpoints</span>
                {[...checkpoints]
                  .sort((a, b) => a.mtime - b.mtime)
                  .map((c) => (
                    <button
                      key={c.ref}
                      className="btn"
                      title={`open ${c.ref} in the Inspector`}
                      onClick={() => go('inspector', { checkpoint: c.ref })}
                    >
                      {c.tag} ↗
                    </button>
                  ))}
              </div>
            )}

            {(metrics?.keys.length ?? 0) === 0 && (
              <div className="dim" style={{ fontSize: 10 }}>
                No metrics. Metrics need a <b>DuckDB Logger</b> node wired to the trainer's steps output.
              </div>
            )}

            {(['loss', 'eval', 'reward', 'policy', 'other'] as const).map((g) =>
              groups[g]?.length ? (
                <Section key={g} title={GROUP_TITLE[g]}>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 10 }}>
                    {groups[g].map((k) => (
                      <MetricChart
                        key={k}
                        title={k}
                        series={metrics?.series[k] ?? []}
                        height={120}
                        log={g === 'loss'}
                        color={g === 'reward' ? '#6a8fd4' : undefined}
                      />
                    ))}
                  </div>
                </Section>
              ) : null,
            )}

            <Generations samples={samples} onStep={setSampleStep} />
            <DatasetPane dataset={dataset} />
          </>
        )}
      </div>
    </div>
  )
}

function Generations({ samples, onStep }: { samples: SamplesResponse | null; onStep: (s: number) => void }) {
  const rows = samples?.rows ?? []
  // Flatten nested reward dicts into their own columns.
  const cols = useMemo(() => {
    const set = new Set<string>()
    for (const r of rows)
      for (const [k, v] of Object.entries(r)) {
        if (v && typeof v === 'object') Object.keys(v).forEach((kk) => set.add(`${k}.${kk}`))
        else set.add(k)
      }
    return [...set]
  }, [rows])
  const cell = (r: Record<string, unknown>, c: string): string => {
    const [a, b] = c.split('.')
    const v = b ? (r[a] as Record<string, unknown> | undefined)?.[b] : r[a]
    return typeof v === 'number' ? String(Math.round(v * 1000) / 1000) : String(v ?? '')
  }
  return (
    <Section
      title={`generations${samples?.step != null ? ` · step ${samples.step}` : ''}`}
      right={
        samples && samples.steps.length > 1 ? (
          <select
            style={inputStyle}
            value={samples.step ?? ''}
            onChange={(e) => onStep(Number(e.target.value))}
          >
            {samples.steps.map((s) => (
              <option key={s} value={s}>
                step {s}
              </option>
            ))}
          </select>
        ) : undefined
      }
    >
      {rows.length === 0 ? (
        <div className="dim" style={{ fontSize: 10 }}>
          This trainer logs no samples (SFT), or none yet. GRPO logs one prompt's whole group; DPO logs pairs.
        </div>
      ) : (
        <div style={{ overflowX: 'auto' }}>
          <table style={{ borderCollapse: 'collapse', fontSize: 10, width: '100%' }}>
            <thead>
              <tr>
                {cols.map((c) => (
                  <th key={c} style={{ textAlign: 'left', borderBottom: 'var(--border)', padding: '3px 8px' }}>
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} style={{ background: i % 2 ? 'var(--wash)' : 'none' }}>
                  {cols.map((c) => (
                    <td key={c} style={{ padding: '3px 8px', whiteSpace: 'pre' }}>
                      {cell(r, c)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  )
}

function DatasetPane({ dataset }: { dataset: DatasetPreview | null }) {
  if (!dataset) return null
  return (
    <Section title={`dataset · ${dataset.name}`}>
      <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap' }}>
        <div style={{ fontSize: 10, lineHeight: 1.8 }}>
          <div>
            train rows <b>{dataset.rows}</b> · val rows <b>{dataset.val_rows}</b>
          </div>
          <div>
            template <code>{dataset.template}</code>
          </div>
          <div style={{ marginTop: 6 }}>
            {dataset.samples.map((s, i) => (
              <div key={i}>
                <code>{Object.values(s).map(String).join('  →  ')}</code>
              </div>
            ))}
          </div>
        </div>
        {dataset.length_hist && (
          <div>
            <div className="label" style={{ marginBottom: 4 }}>
              {dataset.length_hist.label}
            </div>
            <Bars values={dataset.length_hist.counts} labels={dataset.length_hist.bins.map(String)} width={180} />
          </div>
        )}
      </div>
    </Section>
  )
}

const LEVEL_COLOR: Record<RunAlert['level'], string> = {
  yellow: 'var(--h-warn)',
  orange: 'var(--h-high)',
  red: 'var(--h-bad)',
}

/** Health alerts, worst first. Empty = nothing worth interrupting you for. */
function Alerts({ alerts }: { alerts: RunAlert[] }) {
  if (alerts.length === 0) return null
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      {alerts.map((a) => (
        <div
          key={a.rule}
          style={{
            border: 'var(--border-l)',
            borderLeftWidth: 4,
            borderLeftColor: LEVEL_COLOR[a.level],
            padding: '5px 8px',
            fontSize: 10,
            display: 'flex',
            gap: 8,
          }}
        >
          <b style={{ minWidth: 110 }}>{a.rule.replace('_', ' ')}</b>
          <span style={{ flex: 1 }}>{a.message}</span>
          <span className="dim">step {a.step}</span>
        </div>
      ))}
    </div>
  )
}

/**
 * The stages of a multi-stage run, in order: one card each with its own
 * counter (`50/150`), global step range and a progress bar. Progress is derived
 * from the global step, so finished, running and pending stages all read right.
 */
function StageStrip({ stages, current, step }: { stages: StageInfo[]; current?: string; step: number }) {
  return (
    <div style={{ display: 'flex', alignItems: 'stretch', gap: 6, flexWrap: 'wrap', fontSize: 10 }}>
      <span className="label" style={{ alignSelf: 'center' }}>
        stages
      </span>
      {stages.map((s, i) => {
        const total = s.steps ?? s.end - s.start + 1
        const done = s.status === 'done' ? total : Math.max(0, Math.min(total, step - s.start + 1))
        const active = s.name === current && s.status === 'running'
        return (
          <span key={s.name} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            {i > 0 && <span className="dim">→</span>}
            <span
              title={`${s.objective ?? s.name}: global steps ${s.start}–${s.end}`}
              style={{
                border: active ? 'var(--border)' : 'var(--border-l)',
                padding: '3px 6px',
                minWidth: 110,
                display: 'flex',
                flexDirection: 'column',
                gap: 3,
                opacity: s.status === 'pending' || s.status === 'skipped' ? 0.55 : 1,
              }}
            >
              <span style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                <b>{s.name}</b>
                <span className="mono">
                  {done}/{total}
                </span>
              </span>
              <span style={{ height: 4, border: 'var(--border-l)', position: 'relative' }}>
                <span
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: `${total ? (100 * done) / total : 0}%`,
                    background: 'var(--accent)',
                  }}
                />
              </span>
              <span className="dim">
                {s.status} · {s.start}–{s.end}
              </span>
            </span>
          </span>
        )
      })}
    </div>
  )
}
