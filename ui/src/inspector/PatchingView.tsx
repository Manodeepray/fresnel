/**
 * View 3 — activation patching.
 *
 * Run a clean and a corrupt prompt; restore one activation at a time from the
 * clean run into the corrupt one and see how much of the clean answer comes
 * back (1 = all of it, 0 = none). Blue cells are the activations that *cause*
 * the answer; those are the edit targets for weight-space programming.
 */

import { useState } from 'react'

import { api } from '@/api/client'
import type { PatchingResult } from '@/api/types'
import { ErrorLine, Field, Heatmap, Section, TokenRow, inputStyle, useAsync } from '@/components/ui'

import type { ViewProps } from './views'

const SITES: [string, string][] = [
  ['resid_pre', 'residual stream (before each layer)'],
  ['attn_out', 'attention output'],
  ['mlp_out', 'MLP output'],
  ['z', 'per head (all positions)'],
]

export function PatchingView({ checkpoint }: ViewProps) {
  const [clean, setClean] = useState('12+34=')
  const [corrupt, setCorrupt] = useState('12+35=')
  const { data, error, loading, run } = useAsync<PatchingResult>()

  const go = () => run(() => api.inspector.patching({ checkpoint, clean, corrupt }))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <Section title="clean vs corrupt (same length)">
        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
          <Field label="clean">
            <input style={{ ...inputStyle, width: 160 }} value={clean} onChange={(e) => setClean(e.target.value)} />
          </Field>
          <Field label="corrupt">
            <input style={{ ...inputStyle, width: 160 }} value={corrupt} onChange={(e) => setCorrupt(e.target.value)} />
          </Field>
          <button className="btn primary" disabled={loading} onClick={() => void go()}>
            {loading ? 'patching…' : 'run'}
          </button>
        </div>
        <ErrorLine error={error} />
      </Section>

      {data && (
        <>
          <Section title="setup">
            <div style={{ fontSize: 10, lineHeight: 1.8 }}>
              <TokenRow tokens={data.clean_tokens} />
              <div style={{ height: 4 }} />
              <TokenRow tokens={data.corrupt_tokens} />
              <div style={{ marginTop: 6 }}>
                metric = logit(<b>{data.answer}</b>) − logit(<b>{data.wrong}</b>) at the last position · clean{' '}
                {data.metric_clean.toFixed(3)} · corrupt {data.metric_corrupt.toFixed(3)}
              </div>
            </div>
          </Section>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            {SITES.filter(([s]) => data.results[s]).map(([site, label]) => {
              const grid = data.results[site]
              return (
                <Section key={site} title={label}>
                  <Heatmap
                    data={grid}
                    rowLabels={grid.map((_, l) => `L${l}`)}
                    colLabels={site === 'z' ? grid[0].map((_, h) => `H${h}`) : data.clean_tokens}
                    diverging
                    max={1}
                    cell={30}
                    text={(v) => (Math.abs(v) >= 0.05 ? v.toFixed(1) : '')}
                  />
                </Section>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
