/**
 * Small shared widgets for the Training and Inspector tabs.
 *
 * SVG, not canvas: these are static once loaded (an inspector result does not
 * stream), and SVG gives hover titles and crisp export for free. The live
 * training curves stay on canvas in `MetricChart`.
 */

import { useCallback, useState, type CSSProperties, type ReactNode } from 'react'

// -- async ------------------------------------------------------------------

/** Run an async call, tracking loading + error. `run` returns the result or null. */
export function useAsync<T>() {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const run = useCallback(async (fn: () => Promise<T>) => {
    setLoading(true)
    setError(null)
    try {
      const out = await fn()
      setData(out)
      return out
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      return null
    } finally {
      setLoading(false)
    }
  }, [])
  return { data, error, loading, run, setData }
}

// -- layout -----------------------------------------------------------------

export function Section({
  title,
  right,
  children,
  style,
}: {
  title: string
  right?: ReactNode
  children: ReactNode
  style?: CSSProperties
}) {
  return (
    <section className="panel" style={{ padding: 10, ...style }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
        <span className="label">{title}</span>
        {right}
      </div>
      {children}
    </section>
  )
}

export function ErrorLine({ error }: { error: string | null }) {
  if (!error) return null
  return (
    <div style={{ color: 'var(--h-bad)', fontSize: 10, margin: '6px 0', whiteSpace: 'pre-wrap' }}>{error}</div>
  )
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label style={{ display: 'flex', flexDirection: 'column', gap: 2, fontSize: 9 }}>
      <span className="label">{label}</span>
      {children}
    </label>
  )
}

export const inputStyle: CSSProperties = {
  border: 'var(--border-l)',
  background: 'var(--bg)',
  padding: '4px 6px',
  fontSize: 11,
  outline: 'none',
}

export function Placeholder({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div style={{ padding: 40, maxWidth: 680 }}>
      <h2 className="serif" style={{ fontSize: 24, marginBottom: 10 }}>
        {title}
      </h2>
      <div style={{ fontSize: 11, lineHeight: 1.7, opacity: 0.75 }}>{children}</div>
      <div className="label" style={{ marginTop: 18 }}>
        placeholder — not built yet
      </div>
    </div>
  )
}

// -- colour scales ----------------------------------------------------------

const BG = [250, 249, 245]
const BLUE = [106, 143, 212] // --accent-dk
const CHAR = [20, 20, 19]
const RED = [214, 69, 69] // --h-bad

const mix = (a: number[], b: number[], t: number) =>
  `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`

/** 0 -> background, 0.6 -> blue, 1 -> charcoal. For probabilities, scores. */
export function seqColor(t: number): string {
  const x = Math.max(0, Math.min(1, t))
  return x < 0.6 ? mix(BG, BLUE, x / 0.6) : mix(BLUE, CHAR, (x - 0.6) / 0.4)
}

/** -1 -> red, 0 -> background, +1 -> blue. For signed effects (patching). */
export function divColor(t: number): string {
  const x = Math.max(-1, Math.min(1, t))
  return x < 0 ? mix(BG, RED, -x) : mix(BG, BLUE, x)
}

// -- heatmap ----------------------------------------------------------------

export function Heatmap({
  data,
  rowLabels,
  colLabels,
  diverging = false,
  max,
  cell = 26,
  text,
  onCell,
  selected,
}: {
  data: number[][]
  rowLabels: string[]
  colLabels: string[]
  diverging?: boolean
  /** Value mapped to full colour (default: max |value|, at least 1e-9). */
  max?: number
  cell?: number
  /** Optional text inside each cell. */
  text?: (v: number, r: number, c: number) => string
  onCell?: (r: number, c: number) => void
  selected?: [number, number] | null
}) {
  const scale = max ?? Math.max(1e-9, ...data.flat().map((v) => Math.abs(v)))
  const left = Math.max(30, ...rowLabels.map((l) => l.length * 6 + 6))
  const top = 18
  const w = left + colLabels.length * cell
  const h = top + rowLabels.length * cell
  return (
    <svg width={w} height={h} style={{ fontFamily: 'var(--mono)', display: 'block' }}>
      {colLabels.map((l, c) => (
        <text key={c} x={left + c * cell + cell / 2} y={12} fontSize={9} textAnchor="middle" fill="var(--char)">
          {l}
        </text>
      ))}
      {rowLabels.map((l, r) => (
        <text key={r} x={left - 4} y={top + r * cell + cell / 2 + 3} fontSize={9} textAnchor="end" fill="var(--char)">
          {l}
        </text>
      ))}
      {data.map((row, r) =>
        row.map((v, c) => {
          const t = v / scale
          const fill = diverging ? divColor(t) : seqColor(t)
          const dark = diverging ? Math.abs(t) > 0.7 : t > 0.55
          const isSel = selected && selected[0] === r && selected[1] === c
          return (
            <g key={`${r}-${c}`} onClick={onCell ? () => onCell(r, c) : undefined} style={{ cursor: onCell ? 'pointer' : 'default' }}>
              <rect
                x={left + c * cell}
                y={top + r * cell}
                width={cell - 1}
                height={cell - 1}
                fill={fill}
                stroke={isSel ? 'var(--char)' : 'none'}
                strokeWidth={isSel ? 2 : 0}
              >
                <title>{`${rowLabels[r]} · ${colLabels[c]}: ${v.toFixed(4)}`}</title>
              </rect>
              {text && (
                <text
                  x={left + c * cell + cell / 2}
                  y={top + r * cell + cell / 2 + 3}
                  fontSize={8}
                  textAnchor="middle"
                  fill={dark ? 'var(--bg)' : 'var(--char)'}
                  pointerEvents="none"
                >
                  {text(v, r, c)}
                </text>
              )}
            </g>
          )
        }),
      )}
    </svg>
  )
}

// -- bar / line --------------------------------------------------------------

export function Bars({
  values,
  labels,
  height = 90,
  width = 260,
  color = 'var(--accent-dk)',
  log = false,
}: {
  values: number[]
  labels?: string[]
  height?: number
  width?: number
  color?: string
  log?: boolean
}) {
  if (!values.length) return <div className="dim">no data</div>
  const vals = log ? values.map((v) => Math.log10(Math.max(v, 1e-9))) : values
  const lo = log ? Math.min(...vals) : Math.min(0, ...vals)
  const hi = Math.max(...vals)
  const span = hi - lo || 1
  const bw = width / values.length
  return (
    <svg width={width} height={height + 12} style={{ display: 'block', fontFamily: 'var(--mono)' }}>
      {vals.map((v, i) => {
        const bh = ((v - lo) / span) * height
        return (
          <rect key={i} x={i * bw + 0.5} y={height - bh} width={Math.max(1, bw - 1)} height={bh} fill={color}>
            <title>{`${labels?.[i] ?? i}: ${values[i]}`}</title>
          </rect>
        )
      })}
      <line x1={0} x2={width} y1={height} y2={height} stroke="var(--char)" strokeWidth={1} />
      {labels && labels.length <= 16 &&
        labels.map((l, i) => (
          <text key={i} x={i * bw + bw / 2} y={height + 10} fontSize={8} textAnchor="middle" fill="var(--char)">
            {l}
          </text>
        ))}
    </svg>
  )
}

export function Pill({ children, on }: { children: ReactNode; on?: boolean }) {
  return (
    <span
      style={{
        fontSize: 9,
        border: 'var(--border-l)',
        padding: '0 5px',
        background: on ? 'var(--accent)' : 'none',
        whiteSpace: 'nowrap',
      }}
    >
      {children}
    </span>
  )
}

/** Tokens shown as boxes; newline etc. already escaped by the API. */
export function TokenRow({
  tokens,
  highlight,
  onPick,
}: {
  tokens: string[]
  highlight?: number | null
  onPick?: (i: number) => void
}) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 2 }}>
      {tokens.map((t, i) => (
        <span
          key={i}
          onClick={onPick ? () => onPick(i) : undefined}
          style={{
            border: 'var(--border-l)',
            padding: '1px 5px',
            fontSize: 11,
            cursor: onPick ? 'pointer' : 'default',
            background: highlight === i ? 'var(--accent)' : 'var(--bg)',
          }}
          title={`position ${i}`}
        >
          {t}
        </span>
      ))}
    </div>
  )
}
