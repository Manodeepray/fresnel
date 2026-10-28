import { useEffect, useRef } from 'react'
import type { LossPoint } from '@/types/metrics'
import s from './Chart.module.css'

interface Props { data: LossPoint[]; title?: string }

export function LossChart({ data, title = 'LOSS' }: Props) {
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

    const PAD = { t: 14, r: 12, b: 24, l: 44 }
    const cw = W - PAD.l - PAD.r
    const ch = H - PAD.t - PAD.b

    const losses = data.map((d) => d.loss)
    const minL = Math.min(...losses)
    const maxL = Math.max(...losses)
    const range = maxL - minL || 1
    const minStep = data[0].step
    const maxStep = data[data.length - 1].step
    const stepRange = maxStep - minStep || 1

    const toX = (step: number) => PAD.l + ((step - minStep) / stepRange) * cw
    const toY = (v: number)    => PAD.t + ch - ((v - minL) / range) * ch

    // grid lines
    ctx.strokeStyle = 'rgba(20,20,19,0.08)'
    ctx.lineWidth = 1
    for (let i = 0; i <= 4; i++) {
      const y = PAD.t + (ch / 4) * i
      ctx.beginPath(); ctx.moveTo(PAD.l, y); ctx.lineTo(PAD.l + cw, y); ctx.stroke()
    }

    // y-axis labels
    ctx.fillStyle = 'rgba(20,20,19,0.4)'
    ctx.font = '9px JetBrains Mono, monospace'
    ctx.textAlign = 'right'
    for (let i = 0; i <= 4; i++) {
      const v = maxL - (range / 4) * i
      const y = PAD.t + (ch / 4) * i
      ctx.fillText(v.toFixed(2), PAD.l - 4, y + 3)
    }

    // x-axis labels
    ctx.textAlign = 'center'
    const xTicks = 5
    for (let i = 0; i <= xTicks; i++) {
      const step = minStep + (stepRange / xTicks) * i
      const x = toX(step)
      ctx.fillText(Math.round(step).toString(), x, H - 6)
    }

    // loss curve with gradient fill
    const grad = ctx.createLinearGradient(0, PAD.t, 0, PAD.t + ch)
    grad.addColorStop(0, 'rgba(162,191,254,0.35)')
    grad.addColorStop(1, 'rgba(162,191,254,0.0)')

    ctx.beginPath()
    data.forEach((pt, i) => {
      const x = toX(pt.step); const y = toY(pt.loss)
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)
    })
    ctx.strokeStyle = '#a2bffe'
    ctx.lineWidth = 2
    ctx.stroke()

    // fill area under curve
    ctx.lineTo(toX(data[data.length - 1].step), PAD.t + ch)
    ctx.lineTo(toX(data[0].step), PAD.t + ch)
    ctx.closePath()
    ctx.fillStyle = grad
    ctx.fill()

    // latest value dot
    const last = data[data.length - 1]
    ctx.beginPath()
    ctx.arc(toX(last.step), toY(last.loss), 3, 0, Math.PI * 2)
    ctx.fillStyle = '#a2bffe'
    ctx.fill()
    ctx.strokeStyle = '#141413'
    ctx.lineWidth = 1.5
    ctx.stroke()

  }, [data])

  const last = data.at(-1)

  return (
    <div className={s.card}>
      <div className={s.header}>
        <span className="section-title">{title}</span>
        {last && <span className={s.val}>{last.loss.toFixed(4)}</span>}
      </div>
      <canvas ref={canvasRef} className={s.canvas} />
    </div>
  )
}
