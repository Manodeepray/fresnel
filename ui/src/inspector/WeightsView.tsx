/**
 * View 5 — weights: spectra, norms, heavy-tail α, and ΔW between checkpoints.
 *
 * No forward passes. The table lists every 2-D weight matrix; click one for
 * its singular-value spectrum. Pick a second checkpoint to compare and the ΔW
 * columns appear: a ΔW whose energy sits in one singular direction (rank-1
 * energy near 1) is a single direction being written in.
 */

import { useEffect, useState } from 'react'

import { api } from '@/api/client'
import type { CheckpointRef, WeightsResult } from '@/api/types'
import { Bars, ErrorLine, Section, inputStyle, useAsync } from '@/components/ui'

import type { ViewProps } from './views'

/** Martin & Mahoney heuristic band — a hint, not a verdict. */
function alphaColor(a: number | null): string {
  if (a == null) return 'inherit'
  if (a < 2) return 'var(--h-high)'
  if (a > 6) return 'var(--h-warn)'
  return 'var(--h-good)'
}

export function WeightsView({ checkpoint, checkpoints }: ViewProps & { checkpoints?: CheckpointRef[] }) {
  const [compare, setCompare] = useState<string>('')
  const [sel, setSel] = useState<string | null>(null)
  const { data, error, loading, run } = useAsync<WeightsResult>()

  useEffect(() => {
    void run(() => api.inspector.weights({ checkpoint, compare: compare || null }))
  }, [checkpoint, compare, run])

  const diff = new Map((data?.diff?.matrices ?? []).map((d) => [d.name, d]))
  const selected = data?.matrices.find((m) => m.name === sel) ?? data?.matrices[0]

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <Section
        title="matrices"
        right={
          <span style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 9 }}>
            compare with (ΔW = this − that)
            <select style={inputStyle} value={compare} onChange={(e) => setCompare(e.target.value)}>
              <option value="">—</option>
              {(checkpoints ?? [])
                .filter((c) => c.ref !== checkpoint)
                .map((c) => (
                  <option key={c.ref} value={c.ref}>
                    {c.ref}
                  </option>
                ))}
            </select>
          </span>
        }
      >
        <ErrorLine error={error} />
        {loading && <div className="dim">loading…</div>}
        {data && (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ fontSize: 10, borderCollapse: 'collapse', width: '100%' }}>
              <thead>
                <tr>
                  {['matrix', 'shape', '‖W‖F', 'σ₁', 'stable rank', 'α', ...(data.diff ? ['‖ΔW‖', 'rel', 'rank-1 energy'] : [])].map(
                    (h) => (
                      <th key={h} style={{ textAlign: 'left', padding: '3px 8px', borderBottom: 'var(--border)' }}>
                        {h}
                      </th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {data.matrices.map((m) => {
                  const d = diff.get(m.name)
                  return (
                    <tr
                      key={m.name}
                      onClick={() => setSel(m.name)}
                      style={{ cursor: 'pointer', background: selected?.name === m.name ? 'var(--accent-wash)' : 'none' }}
                    >
                      <td style={{ padding: '2px 8px' }}>{m.name}</td>
                      <td style={{ padding: '2px 8px' }}>{m.shape.join('×')}</td>
                      <td style={{ padding: '2px 8px' }}>{m.fro.toFixed(2)}</td>
                      <td style={{ padding: '2px 8px' }}>{m.spectral.toFixed(2)}</td>
                      <td style={{ padding: '2px 8px' }}>{m.stable_rank.toFixed(1)}</td>
                      <td style={{ padding: '2px 8px', color: alphaColor(m.alpha) }}>{m.alpha?.toFixed(2) ?? '–'}</td>
                      {data.diff && (
                        <>
                          <td style={{ padding: '2px 8px' }}>{d ? d.dw_fro.toExponential(2) : '–'}</td>
                          <td style={{ padding: '2px 8px' }}>{d ? `${(d.relative * 100).toFixed(2)}%` : '–'}</td>
                          <td style={{ padding: '2px 8px' }}>{d?.rank1_energy?.toFixed(2) ?? '–'}</td>
                        </>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      {selected && (
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          <Section title={`spectrum · ${selected.name} (log σ)`}>
            <Bars values={selected.svals} width={320} height={100} log />
          </Section>
          {diff.get(selected.name) && (
            <Section title={`ΔW spectrum · ${selected.name}`}>
              <Bars values={diff.get(selected.name)!.dw_svals} width={240} height={100} color="var(--char)" />
            </Section>
          )}
        </div>
      )}
    </div>
  )
}
