/**
 * Live metric chart, drawn on a 2D canvas.
 *
 * Canvas rather than SVG because these update while training runs: a few
 * thousand points re-rendered as DOM nodes at a few hertz stalls the main
 * thread, while the same thing as canvas strokes is unnoticeable. SVG would be
 * the better choice for a static chart someone needs to inspect or export.
 */

import { useEffect, useRef } from 'react'

import type { Series } from '@/api/types'

interface Props {
  title: string
  series: Series
  color?: string
  height?: number
  /** Log scale suits loss curves, where the interesting part is the last 10%. */
  log?: boolean
}

export function MetricChart({ title, series, color = '#a2bffe', height = 150, log }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    // Size the backing store to the device pixel ratio, or every line is blurry
    // on a HiDPI screen.
    const dpr = window.devicePixelRatio || 1
    const width = canvas.clientWidth
    canvas.width = width * dpr
    canvas.height = height * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)

    if (series.length === 0) {
      ctx.fillStyle = 'rgba(20,20,19,0.25)'
      ctx.font = "9px 'JetBrains Mono', monospace"
      ctx.fillText('no data yet', 8, height / 2)
      return
    }

    const pad = { top: 8, right: 8, bottom: 16, left: 34 }
    const plotW = width - pad.left - pad.right
    const plotH = height - pad.top - pad.bottom

    const steps = series.map(([s]) => s)
    const rawValues = series.map(([, v]) => v)
    const values = log ? rawValues.map((v) => Math.log10(Math.max(v, 1e-9))) : rawValues

    const xMin = Math.min(...steps)
    const xMax = Math.max(...steps)
    let yMin = Math.min(...values)
    let yMax = Math.max(...values)
    if (yMax - yMin < 1e-9) {
      // A flat series would divide by zero; give it a visible band instead.
      yMin -= 0.5
      yMax += 0.5
    }
    const yPad = (yMax - yMin) * 0.08
    yMin -= yPad
    yMax += yPad

    const px = (s: number) =>
      pad.left + (xMax === xMin ? plotW / 2 : ((s - xMin) / (xMax - xMin)) * plotW)
    const py = (v: number) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH

    // gridlines + y labels
    ctx.strokeStyle = 'rgba(20,20,19,0.08)'
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.font = "8px 'JetBrains Mono', monospace"
    ctx.lineWidth = 1
    for (let i = 0; i <= 3; i += 1) {
      const y = pad.top + (plotH / 3) * i
      ctx.beginPath()
      ctx.moveTo(pad.left, y)
      ctx.lineTo(width - pad.right, y)
      ctx.stroke()

      const value = yMax - ((yMax - yMin) / 3) * i
      const shown = log ? 10 ** value : value
      ctx.fillText(formatTick(shown), 2, y + 3)
    }

    // axis frame
    ctx.strokeStyle = 'rgba(20,20,19,0.55)'
    ctx.beginPath()
    ctx.moveTo(pad.left, pad.top)
    ctx.lineTo(pad.left, pad.top + plotH)
    ctx.lineTo(width - pad.right, pad.top + plotH)
    ctx.stroke()

    // the series
    ctx.strokeStyle = color
    ctx.lineWidth = 1.6
    ctx.lineJoin = 'round'
    ctx.beginPath()
    series.forEach(([step], i) => {
      const x = px(step)
      const y = py(values[i])
      if (i === 0) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    })
    ctx.stroke()

    // last point, marked — the thing you actually look at on a live run
    const lastX = px(steps[steps.length - 1])
    const lastY = py(values[values.length - 1])
    ctx.fillStyle = color
    ctx.fillRect(lastX - 2.5, lastY - 2.5, 5, 5)

    // x labels
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.fillText(String(xMin), pad.left, height - 4)
    const lastLabel = String(xMax)
    ctx.fillText(lastLabel, width - pad.right - lastLabel.length * 4.8, height - 4)
  }, [series, color, height, log])

  const latest = series.length ? series[series.length - 1][1] : undefined

  return (
    <div className="panel" style={{ padding: 8 }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'baseline',
          marginBottom: 4,
        }}
      >
        <span className="label">{title}</span>
        <span style={{ fontSize: 11, color }}>
          {latest === undefined ? '—' : formatTick(latest)}
        </span>
      </div>
      <canvas ref={canvasRef} style={{ width: '100%', height, display: 'block' }} />
    </div>
  )
}

function formatTick(value: number): string {
  const abs = Math.abs(value)
  if (abs === 0) return '0'
  if (abs < 0.001 || abs >= 100000) return value.toExponential(1)
  if (abs < 1) return value.toFixed(4)
  if (abs < 100) return value.toFixed(3)
  return value.toFixed(1)
}
