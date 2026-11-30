/**
 * View 1 — logit lens / tuned lens.
 *
 * Grid: rows = layers (embed at top, final at bottom), columns = positions.
 * Each cell shows the lens's top-1 token, shaded by the probability it gives
 * the *actual next token*. Read down a column to see where in depth the
 * prediction forms. Click a cell for its top-k list.
 */

import { useState } from 'react'

import { api } from '@/api/client'
import type { LensResult } from '@/api/types'
import { ErrorLine, Field, Heatmap, Section, TokenRow, inputStyle, useAsync } from '@/components/ui'

import type { ViewProps } from './views'

export function LensView({ checkpoint }: ViewProps) {
  const [text, setText] = useState('12+34=46\n'.replace('\n', '\\n'))
  const [kind, setKind] = useState<'logit' | 'tuned'>('logit')
  const [sel, setSel] = useState<[number, number] | null>(null)
  const { data, error, loading, run } = useAsync<LensResult>()

  const go = () =>
    run(() =>
      api.inspector.lens({
        checkpoint,
        text: text.replace(/\\n/g, '\n'),
        kind,
        top_k: 5,
        fit_texts: ['12+34=46\n', '55+21=76\n', '09+11=20\n', '70+18=88\n', '33+33=66\n'],
      }),
    )

  const grid = data ? data.target_prob.map((row) => row.map((v) => v ?? 0)) : []
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <Section title="input">
        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
          <Field label="text (\n for newline)">
            <input style={{ ...inputStyle, width: 260 }} value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
          <Field label="lens">
            <select style={inputStyle} value={kind} onChange={(e) => setKind(e.target.value as 'logit' | 'tuned')}>
              <option value="logit">logit lens</option>
              <option value="tuned">tuned lens (fits once per checkpoint)</option>
            </select>
          </Field>
          <button className="btn primary" disabled={loading} onClick={() => void go()}>
            {loading ? 'running…' : 'run'}
          </button>
        </div>
        <ErrorLine error={error} />
      </Section>

      {data && (
        <Section title={`${data.kind} lens · cell = top-1 token, shade = p(actual next token)`}>
          <TokenRow tokens={data.tokens} highlight={sel?.[1]} />
          <div style={{ display: 'flex', gap: 18, marginTop: 10, flexWrap: 'wrap' }}>
            <Heatmap
              data={grid}
              rowLabels={data.layers}
              colLabels={data.tokens}
              max={1}
              cell={34}
              text={(_, r, c) => data.top[r][c][0]?.[0] ?? ''}
              onCell={(r, c) => setSel([r, c])}
              selected={sel}
            />
            {sel && (
              <div style={{ fontSize: 10, minWidth: 170 }}>
                <div className="label">
                  {data.layers[sel[0]]} · pos {sel[1]} ({data.tokens[sel[1]]})
                </div>
                {data.top[sel[0]][sel[1]].map(([tok, p]) => (
                  <div key={tok} style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <code style={{ width: 24 }}>{tok}</code>
                    <div style={{ width: 100 * p, height: 8, background: 'var(--accent-dk)' }} />
                    <span>{p.toFixed(3)}</span>
                  </div>
                ))}
                <div className="dim" style={{ marginTop: 6 }}>
                  entropy {data.entropy[sel[0]][sel[1]].toFixed(3)} nats
                </div>
              </div>
            )}
          </div>
          {data.fit_curve && data.fit_curve.length > 0 && (
            <div className="dim" style={{ fontSize: 9, marginTop: 6 }}>
              tuned lens fitted: KL {data.fit_curve[0].toFixed(3)} → {data.fit_curve[data.fit_curve.length - 1].toFixed(3)}
            </div>
          )}
        </Section>
      )}
    </div>
  )
}
