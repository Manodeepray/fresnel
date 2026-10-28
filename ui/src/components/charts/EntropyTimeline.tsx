import { useEffect, useRef, useMemo } from 'react'
import type { MetricPoint } from '@/types/metrics'
import s from './Chart.module.css'

interface Props { data: MetricPoint[]; title?: string }

// Colour scale: low entropy = dark, high = accent blue
function entropyColor(norm: number): string {
  // norm in [0,1]
  const r = Math.round(162 * norm)
  const g = Math.round(191 * norm + 20 * (1 - norm))
  const b = Math.round(254 * norm + 200 * (1 - norm))
  return `rgb(${r},${g},${b})`
}

export function EntropyTimeline({ data, title = 'ENTROPY / LAYER' }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  // Group by layer, preserving layer order (deepest first = bottom row)
  const { layers, byLayer, steps } = useMemo(() => {
    const map = new Map<string, Map<number, number>>()
    for (const pt of data) {
      if (!map.has(pt.key)) map.set(pt.key, new Map())
      map.get(pt.key)!.set(pt.step, pt.value)
    }
    // Keep only leaf-level keys (deepest name component) to avoid redundant rows
    const allKeys = Array.from(map.keys())
    const leafKeys = allKeys.filter((k) =>
      !allKeys.some((other) => other !== k && other.startsWith(k + '/'))
    )
    leafKeys.sort()
    const stepSet = new Set<number>()
    data.forEach((pt) => stepSet.add(pt.step))
    const steps = Array.from(stepSet).sort((a, b) => a - b)
    return { layers: leafKeys, byLayer: map, steps }
  }, [data])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || layers.length === 0 || steps.length === 0) return
    const ctx = canvas.getContext('2d')!
    const dpr = window.devicePixelRatio || 1
    const W = canvas.offsetWidth
    const H = canvas.offsetHeight
    canvas.width = W * dpr
    canvas.height = H * dpr
    ctx.scale(dpr, dpr)

    const PAD = { t: 4, r: 8, b: 20, l: 140 }
    const cw = W - PAD.l - PAD.r
    const ch = H - PAD.t - PAD.b

    const rowH = Math.max(2, ch / layers.length)
    const colW = cw / steps.length

    // Global min/max for normalisation
    let minV = Infinity, maxV = -Infinity
    for (const [, stepMap] of byLayer) {
      for (const v of stepMap.values()) {
        if (v < minV) minV = v
        if (v > maxV) maxV = v
      }
    }
    const range = maxV - minV || 1

    layers.forEach((layer, row) => {
      const stepMap = byLayer.get(layer)!
      const y = PAD.t + row * rowH

      // layer label
      ctx.fillStyle = 'rgba(20,20,19,0.5)'
      ctx.font = '8px JetBrains Mono, monospace'
      ctx.textAlign = 'right'
      const shortLabel = layer.replace('entropy/', '').slice(-18)
      ctx.fillText(shortLabel, PAD.l - 4, y + rowH / 2 + 3)

      steps.forEach((step, col) => {
        const v = stepMap.get(step)
        if (v === undefined) return
        const norm = (v - minV) / range
        ctx.fillStyle = entropyColor(norm)
        ctx.fillRect(
          PAD.l + col * colW,
          y,
          Math.ceil(colW) + 1,
          Math.ceil(rowH),
        )
      })
    })

    // x-axis step labels
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.font = '9px JetBrains Mono, monospace'
    ctx.textAlign = 'center'
    const xTicks = Math.min(5, steps.length)
    for (let i = 0; i <= xTicks; i++) {
      const idx = Math.round((steps.length - 1) * i / xTicks)
      const step = steps[idx]
      const x = PAD.l + (idx / (steps.length - 1)) * cw
      ctx.fillText(step.toString(), x, H - 4)
    }

    // colour legend
    const lgW = 60, lgH = 5
    const lgX = W - PAD.r - lgW
    const lgY = 2
    const lgGrad = ctx.createLinearGradient(lgX, 0, lgX + lgW, 0)
    lgGrad.addColorStop(0, entropyColor(0))
    lgGrad.addColorStop(1, entropyColor(1))
    ctx.fillStyle = lgGrad
    ctx.fillRect(lgX, lgY, lgW, lgH)
    ctx.strokeStyle = 'rgba(20,20,19,0.3)'
    ctx.lineWidth = 0.5
    ctx.strokeRect(lgX, lgY, lgW, lgH)
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.font = '8px JetBrains Mono'
    ctx.textAlign = 'left'
    ctx.fillText(`${minV.toFixed(1)}`, lgX, lgY + lgH + 9)
    ctx.textAlign = 'right'
    ctx.fillText(`${maxV.toFixed(1)}`, lgX + lgW, lgY + lgH + 9)

  }, [layers, byLayer, steps])

  return (
    <div className={s.card}>
      <div className={s.header}>
        <span className="section-title">{title}</span>
        <span className="dim" style={{ fontSize: 9 }}>{layers.length} layers · {steps.length} steps</span>
      </div>
      {layers.length === 0
        ? <div className={s.emptyMsg}>loading…</div>
        : <canvas ref={canvasRef} className={s.canvas} />
      }
    </div>
  )
}
