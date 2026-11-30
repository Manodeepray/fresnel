/**
 * View 4 — direction finder (+ where it is written in the weights).
 *
 * Two prompt sets that differ in one concept → a difference-of-means direction
 * per layer, with how well it separates the sets. Then: which columns of the
 * attention / MLP output matrices write that direction — the bridge into the
 * Weight-space tab. "export" saves it to .fresnel/inspector/directions/.
 */

import { useState } from 'react'

import { api } from '@/api/client'
import type { DirectionResult } from '@/api/types'
import { Bars, ErrorLine, Field, Section, inputStyle, useAsync } from '@/components/ui'

import type { ViewProps } from './views'

const lines = (s: string) => s.split('\n').map((l) => l.trim()).filter(Boolean)

export function DirectionView({ checkpoint }: ViewProps) {
  // Default concept: "the answer will need a carry" (sum >= 100 → 3 digits).
  const [pos, setPos] = useState('55+66=\n70+45=\n88+19=\n91+23=\n64+77=')
  const [neg, setNeg] = useState('12+34=\n20+31=\n41+15=\n33+22=\n10+27=')
  const [position, setPosition] = useState(-1)
  const [exportName, setExportName] = useState('')
  const { data, error, loading, run } = useAsync<DirectionResult>()

  const go = (exp?: string) =>
    run(() =>
      api.inspector.direction({
        checkpoint,
        positive: lines(pos),
        negative: lines(neg),
        position,
        export_name: exp || undefined,
      }),
    )

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <Section title="two prompt sets that differ in one concept">
        <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' }}>
          <Field label="positive (one per line)">
            <textarea style={{ ...inputStyle, width: 160, height: 100 }} value={pos} onChange={(e) => setPos(e.target.value)} />
          </Field>
          <Field label="negative">
            <textarea style={{ ...inputStyle, width: 160, height: 100 }} value={neg} onChange={(e) => setNeg(e.target.value)} />
          </Field>
          <Field label="position">
            <input
              type="number"
              style={{ ...inputStyle, width: 60 }}
              value={position}
              onChange={(e) => setPosition(Number(e.target.value))}
            />
          </Field>
          <button className="btn primary" disabled={loading} onClick={() => void go()}>
            {loading ? 'finding…' : 'find'}
          </button>
        </div>
        <ErrorLine error={error} />
      </Section>

      {data && (
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'flex-start' }}>
          <Section title="where is it linearly readable?">
            <table style={{ fontSize: 10, borderCollapse: 'collapse' }}>
              <thead>
                <tr>
                  {['point', 'accuracy', 'separation', '‖Δμ‖'].map((h) => (
                    <th key={h} style={{ textAlign: 'left', padding: '2px 8px', borderBottom: 'var(--border-l)' }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.per_layer.map((r) => (
                  <tr key={r.layer} style={{ background: r.layer === data.layer ? 'var(--accent-wash)' : 'none' }}>
                    <td style={{ padding: '2px 8px' }}>{r.label}</td>
                    <td style={{ padding: '2px 8px' }}>{(r.accuracy * 100).toFixed(0)}%</td>
                    <td style={{ padding: '2px 8px' }}>{r.separation.toFixed(2)}</td>
                    <td style={{ padding: '2px 8px' }}>{r.norm.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="label" style={{ marginTop: 10 }}>
              projections at chosen point (positive | negative)
            </div>
            <Bars
              values={[...data.projections.positive, ...data.projections.negative]}
              width={220}
              height={60}
              color="var(--accent-dk)"
            />
          </Section>

          <Section title="written by (cosine with output-matrix columns)">
            <table style={{ fontSize: 10, borderCollapse: 'collapse' }}>
              <thead>
                <tr>
                  {['layer', 'matrix', 'column', 'cos'].map((h) => (
                    <th key={h} style={{ textAlign: 'left', padding: '2px 8px', borderBottom: 'var(--border-l)' }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.locate.top_columns.map((c, i) => (
                  <tr key={i}>
                    <td style={{ padding: '2px 8px' }}>L{c.layer}</td>
                    <td style={{ padding: '2px 8px' }}>{c.matrix}</td>
                    <td style={{ padding: '2px 8px' }}>{c.column}</td>
                    <td style={{ padding: '2px 8px', color: c.cos < 0 ? 'var(--h-bad)' : 'inherit' }}>{c.cos.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div style={{ display: 'flex', gap: 6, marginTop: 10, alignItems: 'center' }}>
              <input
                placeholder="name"
                style={{ ...inputStyle, width: 120 }}
                value={exportName}
                onChange={(e) => setExportName(e.target.value)}
              />
              <button className="btn" disabled={!exportName || loading} onClick={() => void go(exportName)}>
                export for weight-space
              </button>
            </div>
            {data.exported && (
              <div className="dim" style={{ fontSize: 9, marginTop: 4 }}>
                saved {data.exported}
              </div>
            )}
          </Section>
        </div>
      )}
    </div>
  )
}
