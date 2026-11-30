/**
 * View 2 — attention patterns with automatic head labels.
 *
 * Left: a [layer × head] grid coloured by the chosen head-type score
 * (previous-token / first-token / induction) with the auto label. Click a
 * head to see its full query × key pattern on the right.
 */

import { useState } from 'react'

import { api } from '@/api/client'
import type { AttentionResult, HeadScores } from '@/api/types'
import { ErrorLine, Field, Heatmap, Pill, Section, inputStyle, useAsync } from '@/components/ui'

import type { ViewProps } from './views'

const SHORT: Record<string, string> = { previous_token: 'prev', first_token: 'sink', induction: 'ind' }

export function AttentionView({ checkpoint }: ViewProps) {
  const [text, setText] = useState('12+34=46')
  const [score, setScore] = useState<keyof HeadScores>('previous_token')
  const [head, setHead] = useState<[number, number]>([0, 0])
  const { data, error, loading, run } = useAsync<AttentionResult>()

  const go = () => run(() => api.inspector.attention({ checkpoint, text: text.replace(/\\n/g, '\n') }))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <Section title="input">
        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
          <Field label="text">
            <input style={{ ...inputStyle, width: 260 }} value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
          <button className="btn primary" disabled={loading} onClick={() => void go()}>
            {loading ? 'running…' : 'run'}
          </button>
        </div>
        <ErrorLine error={error} />
      </Section>

      {data && (
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'flex-start' }}>
          <Section
            title="heads"
            right={
              <select style={inputStyle} value={score} onChange={(e) => setScore(e.target.value as keyof HeadScores)}>
                {Object.keys(data.scores).map((k) => (
                  <option key={k} value={k}>
                    {k.replace('_', ' ')} score
                  </option>
                ))}
              </select>
            }
          >
            <Heatmap
              data={data.scores[score]}
              rowLabels={data.scores[score].map((_, l) => `L${l}`)}
              colLabels={data.scores[score][0].map((_, h) => `H${h}`)}
              max={1}
              cell={40}
              text={(v, l, h) => (data.labels[l][h] ? SHORT[data.labels[l][h] as string] : v.toFixed(2))}
              onCell={(l, h) => setHead([l, h])}
              selected={head}
            />
            <div className="dim" style={{ fontSize: 9, marginTop: 6, maxWidth: 260 }}>
              label shown when a score ≥ 0.4. Induction is measured on a random sequence repeated twice, not your text.
            </div>
          </Section>

          <Section title={`pattern · L${head[0]} H${head[1]}`} right={data.labels[head[0]][head[1]] ? <Pill on>{data.labels[head[0]][head[1]]}</Pill> : undefined}>
            <Heatmap
              data={data.patterns[head[0]][head[1]]}
              rowLabels={data.tokens.map((t, i) => `${i}:${t}`)}
              colLabels={data.tokens}
              max={1}
              cell={24}
            />
            <div className="dim" style={{ fontSize: 9, marginTop: 6 }}>rows = query (attending from), columns = key (attending to)</div>
          </Section>
        </div>
      )}
    </div>
  )
}
