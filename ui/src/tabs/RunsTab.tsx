/**
 * Runs tab: every run side by side (the experiment orchestrator).
 *
 * The Training tab watches one run closely; this tab compares many. Three parts:
 *
 *   table     every run: status, trainer, graph, progress, latest metrics, and
 *             the run it started from (lineage: SFT -> DPO / GRPO). Live runs
 *             get pause / resume / stop inline.
 *   overlay   tick runs, pick a metric, see their curves on one chart.
 *   diff      with two or more ticked, the node params that differ -- so you
 *             know *which knob* explains the gap between two curves.
 *
 * Above the table: a filter (text over id / graph / trainer / tags / notes,
 * status, show archived) and CSV export of what is shown. Click a run id to
 * open its row: tags, notes, archive, delete, open in Training.
 *
 * Data: `GET /compare/runs` (table), `GET /runs/{id}/metrics` per ticked run
 * (overlay), `GET /compare/diff?ids=` (diff). Polls every 3 s while any run is
 * live.
 */

import { Fragment, useEffect, useMemo, useState, type CSSProperties } from 'react'

import { api } from '@/api/client'
import type { ParamDiff, RunSummary, Series } from '@/api/types'
import { RunControls } from '@/components/RunControls'
import { ErrorLine, Pill, Section, inputStyle } from '@/components/ui'
import { useNavStore } from '@/store/useNavStore'
import { isLive } from '@/store/useRunStore'

const POLL_MS = 3000

/** Distinct, print-safe line colours; first is the FRESNEL accent. */
const COLORS = ['#6a8fd4', '#141413', '#d98a2b', '#3f9a5b', '#d64545', '#8a5cc2', '#2aa3a3', '#9a7b4f']

const fmt = (v: number | undefined) =>
  v == null ? '–' : Math.abs(v) >= 100 || Math.abs(v) < 1e-3 ? v.toExponential(2) : v.toFixed(4)

const ago = (t: number | null) => {
  if (!t) return '–'
  const s = Date.now() / 1000 - t
  if (s < 60) return `${Math.round(s)}s ago`
  if (s < 3600) return `${Math.round(s / 60)}m ago`
  if (s < 86400) return `${Math.round(s / 3600)}h ago`
  return new Date(t * 1000).toLocaleDateString()
}

export function RunsTab() {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [picked, setPicked] = useState<string[]>([])
  const [series, setSeries] = useState<Record<string, Record<string, Series>>>({})
  const [metricKey, setMetricKey] = useState('loss')
  /** x axis: raw step, or % of each run's total (compares a 600-step SFT with a 150-step GRPO). */
  const [xMode, setXMode] = useState<'step' | 'pct'>('step')
  const [diff, setDiff] = useState<ParamDiff | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [poke, setPoke] = useState(0)
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [showArchived, setShowArchived] = useState(false)
  const [open, setOpen] = useState<string | null>(null)
  const go = useNavStore((s) => s.go)

  // Table, polled while anything is live.
  useEffect(() => {
    let stop = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const tick = async () => {
      try {
        const r = await api.compare.runs()
        if (stop) return
        setRuns(r)
        setError(null)
        if (r.some((x) => isLive(x))) timer = setTimeout(() => void tick(), POLL_MS)
      } catch (e) {
        if (!stop) setError(e instanceof Error ? e.message : String(e))
      }
    }
    void tick()
    return () => {
      stop = true
      clearTimeout(timer)
    }
  }, [poke])

  // Metrics for ticked runs (refetched when the table refreshes).
  useEffect(() => {
    let stop = false
    Promise.all(picked.map((id) => api.runs.metrics(id).then((m) => [id, m.series] as const).catch(() => [id, {}] as const)))
      .then((pairs) => {
        if (!stop) setSeries(Object.fromEntries(pairs))
      })
      .catch(() => undefined)
    return () => {
      stop = true
    }
  }, [picked, runs])

  useEffect(() => {
    if (picked.length < 2) {
      setDiff(null)
      return
    }
    api.compare
      .diff(picked)
      .then(setDiff)
      .catch((e: Error) => setError(e.message))
  }, [picked])

  const keys = useMemo(() => {
    const set = new Set<string>()
    for (const s of Object.values(series)) Object.keys(s).forEach((k) => set.add(k))
    return [...set].filter((k) => k !== 'lr').sort()
  }, [series])

  useEffect(() => {
    if (keys.length && !keys.includes(metricKey)) setMetricKey(keys.includes('loss') ? 'loss' : keys[0])
  }, [keys, metricKey])

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase()
    return runs.filter(
      (r) =>
        (showArchived || !r.archived || picked.includes(r.run_id)) &&
        (!statusFilter || r.status === statusFilter) &&
        (!q || [r.run_id, r.graph_name, r.trainer, r.notes, ...(r.tags ?? [])].join(' ').toLowerCase().includes(q)),
    )
  }, [runs, query, statusFilter, showArchived, picked])
  const archivedCount = runs.filter((r) => r.archived).length

  const byId = useMemo(() => Object.fromEntries(runs.map((r) => [r.run_id, r])), [runs])
  const toggle = (id: string) =>
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]))

  /** Ancestors of a run, oldest first: [sft, grpo]. Guards against cycles. */
  const chain = (id: string): string[] => {
    const out: string[] = []
    let cur: string | null = id
    while (cur && !out.includes(cur)) {
      out.unshift(cur)
      cur = byId[cur]?.parent ?? null
    }
    return out
  }

  const th: CSSProperties = { textAlign: 'left', borderBottom: 'var(--border)', padding: '4px 8px', whiteSpace: 'nowrap' }
  const td: CSSProperties = { padding: '4px 8px', whiteSpace: 'nowrap' }

  return (
    <div style={{ height: '100%', overflowY: 'auto', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
      <header style={{ display: 'flex', alignItems: 'baseline', gap: 12 }}>
        <h2 className="serif" style={{ fontSize: 20 }}>
          Runs
        </h2>
        <span className="dim" style={{ fontSize: 10 }}>
          {runs.length} runs · tick runs to overlay their curves; tick two or more to diff their configs
        </span>
        <button style={{ marginLeft: 'auto' }} onClick={() => exportCsv(visible)} disabled={!visible.length}>
          export csv
        </button>
        <button onClick={() => setPoke((p) => p + 1)}>refresh</button>
      </header>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 10 }}>
        <input
          style={{ ...inputStyle, width: 260 }}
          placeholder="filter: id, graph, trainer, tag, note…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select style={inputStyle} value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="">any status</option>
          {[...new Set(runs.map((r) => r.status))].sort().map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <label style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
          <input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} />
          show archived ({archivedCount})
        </label>
        {visible.length !== runs.length && <span className="dim">showing {visible.length} of {runs.length}</span>}
      </div>
      <ErrorLine error={error} />

      <Section title="all runs">
        {runs.length === 0 ? (
          <div className="dim" style={{ fontSize: 10 }}>
            No runs yet. Press run on the Canvas tab, or <code>fresnel run examples/graphs/arith_sft.json</code>.
          </div>
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ borderCollapse: 'collapse', fontSize: 10, width: '100%' }}>
              <thead>
                <tr>
                  <th style={th} />
                  <th style={th}>run</th>
                  <th style={th}>status</th>
                  <th style={th}>trainer</th>
                  <th style={th}>graph</th>
                  <th style={th}>step</th>
                  <th style={th}>loss</th>
                  <th style={th}>val acc</th>
                  <th style={th}>reward</th>
                  <th style={th}>from</th>
                  <th style={th}>updated</th>
                  <th style={th}>controls</th>
                </tr>
              </thead>
              <tbody>
                {visible.map((r, i) => {
                  const on = picked.includes(r.run_id)
                  const color = on ? COLORS[picked.indexOf(r.run_id) % COLORS.length] : undefined
                  return (
                    <Fragment key={r.run_id}>
                    <tr style={{ background: on ? 'var(--accent-wash)' : i % 2 ? 'var(--wash)' : 'none', opacity: r.archived ? 0.55 : 1 }}>
                      <td style={td}>
                        <input type="checkbox" checked={on} onChange={() => toggle(r.run_id)} aria-label={`select ${r.run_id}`} />
                      </td>
                      <td style={{ ...td, fontWeight: 600 }}>
                        {color && <span style={{ display: 'inline-block', width: 8, height: 8, background: color, marginRight: 5 }} />}
                        <button
                          style={{ border: 'none', background: 'none', padding: 0, fontWeight: 600, fontSize: 10, cursor: 'pointer' }}
                          title="tags, notes, archive, delete"
                          onClick={() => setOpen(open === r.run_id ? null : r.run_id)}
                        >
                          {open === r.run_id ? '▾' : '▸'} {r.run_id}
                        </button>
                        {(r.tags ?? []).map((t) => (
                          <span key={t} style={{ marginLeft: 4, padding: '0 4px', border: 'var(--border-l)', fontWeight: 400, fontSize: 9 }}>
                            {t}
                          </span>
                        ))}
                        {r.notes && (
                          <span title={r.notes} className="dim" style={{ marginLeft: 4 }}>
                            ✎
                          </span>
                        )}
                      </td>
                      <td style={td}>
                        <Pill on={isLive(r)}>{r.status}</Pill>
                      </td>
                      <td style={td}>{r.trainer?.replace('train.', '') ?? '–'}</td>
                      <td style={{ ...td, maxWidth: 220, overflow: 'hidden', textOverflow: 'ellipsis' }} title={r.graph_name ?? ''}>
                        {r.graph_name ?? '–'}
                      </td>
                      <td style={td}>
                        {r.step ?? '–'}/{r.total_steps ?? '–'}
                      </td>
                      <td style={td}>{fmt(r.metrics.loss)}</td>
                      <td style={td}>{fmt(r.metrics.val_accuracy)}</td>
                      <td style={td} title="GRPO: reward/mean · DPO: rewards/margin">{fmt(r.metrics['reward/mean'] ?? r.metrics['rewards/margin'])}</td>
                      <td style={td}>
                        {r.parent ? (
                          <button
                            style={{ border: 'none', background: 'none', padding: 0, textDecoration: 'underline', fontSize: 10 }}
                            title="tick the parent run"
                            onClick={() => r.parent && !picked.includes(r.parent) && toggle(r.parent)}
                          >
                            {r.parent}
                          </button>
                        ) : (
                          '–'
                        )}
                      </td>
                      <td style={td} className="dim">
                        {ago(r.updated_at)}
                      </td>
                      <td style={td}>
                        {isLive(r) ? (
                          <RunControls runId={r.run_id} status={r} compact onSent={() => setTimeout(() => setPoke((p) => p + 1), 800)} />
                        ) : (
                          <span className="dim">–</span>
                        )}
                      </td>
                    </tr>
                    {open === r.run_id && (
                      <tr>
                        <td colSpan={12} style={{ padding: '6px 8px 10px 28px', borderBottom: 'var(--border-l)' }}>
                          <RunMeta
                            run={r}
                            onChanged={() => setPoke((p) => p + 1)}
                            onDeleted={() => {
                              setOpen(null)
                              setPicked((p) => p.filter((x) => x !== r.run_id))
                              setPoke((p) => p + 1)
                            }}
                            onTraining={() => go('training', { runId: r.run_id })}
                            onError={setError}
                          />
                        </td>
                      </tr>
                    )}
                    </Fragment>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      {picked.length > 0 && (
        <Section
          title={`overlay · ${metricKey}`}
          right={
            <span style={{ display: 'flex', gap: 6 }}>
              <select style={inputStyle} value={xMode} onChange={(e) => setXMode(e.target.value as 'step' | 'pct')}>
                <option value="step">x: step</option>
                <option value="pct">x: % of run</option>
              </select>
              <select style={inputStyle} value={metricKey} onChange={(e) => setMetricKey(e.target.value)}>
                {keys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </span>
          }
        >
          <Overlay
            xLabel={xMode === 'pct' ? '% of run' : 'step'}
            lines={picked.map((id, i) => {
              const raw = series[id]?.[metricKey] ?? []
              const total = byId[id]?.total_steps || Math.max(1, ...raw.map((p) => p[0]))
              return {
                id,
                color: COLORS[i % COLORS.length],
                series: xMode === 'pct' ? raw.map(([x, y]): [number, number] => [(100 * x) / total, y]) : raw,
              }
            })}
          />
        </Section>
      )}

      {picked.length > 0 && (
        <Section title="lineage">
          <div style={{ fontSize: 10, lineHeight: 1.9 }}>
            {picked.map((id) => (
              <div key={id}>
                {chain(id).map((a, j, all) => (
                  <span key={a}>
                    <code>{a}</code> <span className="dim">({byId[a]?.trainer?.replace('train.', '') ?? '?'})</span>
                    {j < all.length - 1 && ' → '}
                  </span>
                ))}
              </div>
            ))}
          </div>
        </Section>
      )}

      {diff && (
        <Section title={`config diff · ${diff.rows.length} differ, ${diff.same} identical`}>
          {diff.rows.length === 0 ? (
            <div className="dim" style={{ fontSize: 10 }}>
              Same graph and params. Differences in the curves are seed noise or the starting checkpoint.
            </div>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table style={{ borderCollapse: 'collapse', fontSize: 10 }}>
                <thead>
                  <tr>
                    <th style={th}>node.param</th>
                    {diff.run_ids.map((id, i) => (
                      <th key={id} style={{ ...th, color: COLORS[i % COLORS.length] }}>
                        {id}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {diff.rows.map((row, i) => (
                    <tr key={row.key} style={{ background: i % 2 ? 'var(--wash)' : 'none' }}>
                      <td style={td}>
                        <code>{row.key}</code>
                      </td>
                      {row.values.map((v, j) => (
                        <td key={j} style={td}>
                          {v === null || v === undefined ? <span className="dim">—</span> : JSON.stringify(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Section>
      )}
    </div>
  )
}

/** Several runs' curves on shared axes. SVG: static per refresh, hover titles for free. */
function Overlay({
  lines,
  xLabel,
  height = 240,
}: {
  lines: { id: string; color: string; series: Series }[]
  xLabel: string
  height?: number
}) {
  const width = 1100
  const pad = { l: 46, r: 10, t: 8, b: 20 }
  const pts = lines.flatMap((l) => l.series)
  if (!pts.length) return <div className="dim" style={{ fontSize: 10 }}>No data for this metric in the ticked runs.</div>
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)]
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)]
  if (y1 - y0 < 1e-12) [y0, y1] = [y0 - 0.5, y1 + 0.5]
  const sx = (x: number) => pad.l + ((x - x0) / (x1 - x0 || 1)) * (width - pad.l - pad.r)
  const sy = (y: number) => pad.t + (1 - (y - y0) / (y1 - y0)) * (height - pad.t - pad.b)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => y0 + f * (y1 - y0))
  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${width} ${height}`} style={{ display: 'block', fontFamily: 'var(--mono)' }}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={width - pad.r} y1={sy(t)} y2={sy(t)} stroke="rgba(20,20,19,0.08)" />
            <text x={pad.l - 4} y={sy(t) + 3} fontSize={9} textAnchor="end" fill="var(--char)">
              {Math.abs(t) >= 100 || (Math.abs(t) < 1e-3 && t !== 0) ? t.toExponential(1) : t.toFixed(3)}
            </text>
          </g>
        ))}
        <text x={pad.l} y={height - 4} fontSize={9} fill="var(--char)">
          {Math.round(x0)}
        </text>
        <text x={width - pad.r} y={height - 4} fontSize={9} textAnchor="end" fill="var(--char)">
          {xLabel} {Math.round(x1)}
        </text>
        {lines.map((l) =>
          l.series.length === 1 ? (
            <circle key={l.id} cx={sx(l.series[0][0])} cy={sy(l.series[0][1])} r={3} fill={l.color} />
          ) : (
            <polyline
              key={l.id}
              fill="none"
              stroke={l.color}
              strokeWidth={1.5}
              points={l.series.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ')}
            >
              <title>{l.id}</title>
            </polyline>
          ),
        )}
      </svg>
      <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', fontSize: 10, marginTop: 4 }}>
        {lines.map((l) => (
          <span key={l.id}>
            <span style={{ display: 'inline-block', width: 10, height: 2, background: l.color, verticalAlign: 'middle', marginRight: 4 }} />
            {l.id}
            {!l.series.length && <span className="dim"> (no data)</span>}
          </span>
        ))}
      </div>
    </div>
  )
}

/** The opened row: what a person adds to a run, and the destructive actions. */
function RunMeta({
  run,
  onChanged,
  onDeleted,
  onTraining,
  onError,
}: {
  run: RunSummary
  onChanged: () => void
  onDeleted: () => void
  onTraining: () => void
  onError: (e: string) => void
}) {
  const [tags, setTags] = useState((run.tags ?? []).join(', '))
  const [notes, setNotes] = useState(run.notes ?? '')
  const dirty = tags !== (run.tags ?? []).join(', ') || notes !== (run.notes ?? '')
  const fail = (e: unknown) => onError(e instanceof Error ? e.message : String(e))
  const live = isLive(run)

  return (
    <div style={{ display: 'flex', gap: 12, alignItems: 'flex-start', fontSize: 10, flexWrap: 'wrap' }}>
      <label style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
        <span className="label">tags (comma-separated)</span>
        <input style={{ ...inputStyle, width: 220 }} value={tags} onChange={(e) => setTags(e.target.value)} placeholder="baseline, lr-sweep" />
      </label>
      <label style={{ display: 'flex', flexDirection: 'column', gap: 3, flex: 1, minWidth: 260 }}>
        <span className="label">notes</span>
        <textarea
          style={{ ...inputStyle, minHeight: 46, resize: 'vertical', fontFamily: 'inherit' }}
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="what you learned from this run"
        />
      </label>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, paddingTop: 14 }}>
        <button
          className="btn primary"
          disabled={!dirty}
          onClick={() =>
            api.compare
              .meta(run.run_id, { tags: tags.split(','), notes })
              .then(onChanged)
              .catch(fail)
          }
        >
          save
        </button>
        <button className="btn" onClick={onTraining}>
          open in Training ↗
        </button>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, paddingTop: 14 }}>
        <button className="btn" onClick={() => api.compare.meta(run.run_id, { archived: !run.archived }).then(onChanged).catch(fail)}>
          {run.archived ? 'unarchive' : 'archive'}
        </button>
        <button
          className="btn"
          disabled={live}
          title={live ? 'stop the run first' : 'delete the run directory and its metrics'}
          style={{ color: live ? undefined : 'var(--h-bad)' }}
          onClick={() => {
            if (!window.confirm(`Delete ${run.run_id}? Its checkpoints, logs and metrics are removed for good. Archive hides it instead.`))
              return
            api.compare.remove(run.run_id).then(onDeleted).catch(fail)
          }}
        >
          delete…
        </button>
      </div>
    </div>
  )
}

/** The rows shown, as CSV: one line per run, summary metrics as columns. */
function exportCsv(rows: RunSummary[]) {
  const metricKeys = [...new Set(rows.flatMap((r) => Object.keys(r.metrics)))].sort()
  const head = ['run_id', 'status', 'trainer', 'graph', 'step', 'total_steps', 'parent', 'tags', 'notes', ...metricKeys]
  const esc = (v: unknown) => {
    const s = v == null ? '' : String(v)
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
  }
  const lines = [
    head.join(','),
    ...rows.map((r) =>
      [r.run_id, r.status, r.trainer, r.graph_name, r.step, r.total_steps, r.parent, (r.tags ?? []).join(' '), r.notes, ...metricKeys.map((k) => r.metrics[k])]
        .map(esc)
        .join(','),
    ),
  ]
  const url = URL.createObjectURL(new Blob([lines.join('\n') + '\n'], { type: 'text/csv' }))
  const a = document.createElement('a')
  a.href = url
  a.download = `fresnel-runs-${new Date().toISOString().slice(0, 10)}.csv`
  a.click()
  URL.revokeObjectURL(url)
}
