import { useEffect, useRef } from 'react'
import type { MetricPoint } from '@/types/metrics'
import s from './Chart.module.css'

interface Props { data: MetricPoint[]; title?: string }

export function GradientHeatmap({ data, title = 'GRAD NORM (GLOBAL)' }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || data.length === 0) return
    const ctx = canvas.getContext('2d')!
    const dpr = window.devicePixelRatio || 1
    const W = canvas.offsetWidth
    const H = canvas.offsetHeight
    canvas.width = W * dpr
    canvas.height = H * dpr
    ctx.scale(dpr, dpr)

    const PAD = { t: 14, r: 12, b: 24, l: 52 }
    const cw = W - PAD.l - PAD.r
    const ch = H - PAD.t - PAD.b

    const vals = data.map((d) => d.value)
    const maxV = Math.max(...vals)
    const minV = 0
    const range = maxV || 1
    const minStep = data[0].step
    const maxStep = data[data.length - 1].step
    const stepRange = maxStep - minStep || 1

    const toX = (step: number) => PAD.l + ((step - minStep) / stepRange) * cw
    const toY = (v: number)    => PAD.t + ch - ((v - minV) / range) * ch

    // grid
    ctx.strokeStyle = 'rgba(20,20,19,0.08)'
    ctx.lineWidth = 1
    for (let i = 0; i <= 4; i++) {
      const y = PAD.t + (ch / 4) * i
      ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(PAD.l + cw, y); ctx.stroke()
    }

    // y labels
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.font = '9px JetBrains Mono, monospace'
    ctx.textAlign = 'right'
    for (let i = 0; i <= 4; i++) {
      const v = maxV - (maxV / 4) * i
      const y = PAD.t + (ch / 4) * i
      ctx.fillText(v.toFixed(3), PAD.l - 4, y + 3)
    }

    // x labels
    ctx.textAlign = 'center'
    for (let i = 0; i <= 5; i++) {
      const step = minStep + (stepRange / 5) * i
      ctx.fillText(Math.round(step).toString(), toX(step), H - 6)
    }

    // explode threshold line
    const threshold = 10.0
    if (threshold < maxV) {
      ctx.strokeStyle = 'rgba(248,113,113,0.4)'
      ctx.setLineDash([4, 3])
      ctx.lineWidth = 1
      const ty = toY(threshold)
      ctx.beginPath(); ctx.moveTo(PAD.l, ty); ctx.lineTo(PAD.l + cw, ty); ctx.stroke()
      ctx.setLineDash([])
    }

    // grad norm line
    ctx.beginPath()
    data.forEach((pt, i) => {
      const x = toX(pt.step); const y = toY(pt.value)
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)
    })
    ctx.strokeStyle = '#141413'
    ctx.lineWidth = 1.5
    ctx.stroke()

  }, [data])

  const last = data.at(-1)

  return (
    <div className={s.card}>
      <div className={s.header}>
        <span className="section-title">{title}</span>
        {last && <span className={s.val}>{last.value.toFixed(4)}</span>}
      </div>
      {data.length === 0
        ? <div className={s.emptyMsg}>loading…</div>
        : <canvas ref={canvasRef} className={s.canvas} />
      }
    </div>
  )
}
