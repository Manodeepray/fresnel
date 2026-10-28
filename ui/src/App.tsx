import { useState } from 'react'
import { useMetricsStore } from '@/store/useMetricsStore'
import { useRunList, useRunData } from '@/hooks/useMetrics'
import { TopBar } from '@/components/layout/TopBar'
import { LeftPanel } from '@/components/layout/LeftPanel'
import { LossChart } from '@/components/charts/LossChart'
import { GradientHeatmap } from '@/components/charts/GradientHeatmap'
import { EntropyTimeline } from '@/components/charts/EntropyTimeline'
import s from './App.module.css'

function DynamicsView() {
  const { loss, gradNorm, loading } = useMetricsStore()
  if (loading) return <div className={s.loading}>Loading…</div>
  return (
    <div className={s.dynamicsGrid}>
      <LossChart data={loss} />
      <GradientHeatmap data={gradNorm} />
    </div>
  )
}

function EntropyView() {
  const { entropy, loading } = useMetricsStore()
  if (loading) return <div className={s.loading}>Loading…</div>
  return (
    <div className={s.entropyGrid}>
      <EntropyTimeline data={entropy} />
    </div>
  )
}

function GradientsView() {
  const { gradNorm, entropy, loading } = useMetricsStore()
  // Show both per-layer grad norms and global
  if (loading) return <div className={s.loading}>Loading…</div>
  return (
    <div className={s.dynamicsGrid}>
      <GradientHeatmap data={gradNorm} title="GRAD NORM (GLOBAL)" />
      <LossChart data={[]} title="PER-LAYER — coming next" />
    </div>
  )
}

function Placeholder({ name }: { name: string }) {
  return (
    <div className={s.placeholder}>
      <span className="dim">{name} — coming soon</span>
    </div>
  )
}

const VIEW_COMPONENTS: Record<string, () => JSX.Element> = {
  Dynamics:  DynamicsView,
  Entropy:   EntropyView,
  Gradients: GradientsView,
  Judge:     () => <Placeholder name="LLM Judge" />,
  Features:  () => <Placeholder name="Feature Discovery" />,
  Intervene: () => <Placeholder name="Intervention System" />,
}

export default function App() {
  const [activeView, setActiveView] = useState('Dynamics')
  const { selectedRunId } = useMetricsStore()

  useRunList()
  useRunData(selectedRunId)

  const View = VIEW_COMPONENTS[activeView] ?? (() => <Placeholder name={activeView} />)

  return (
    <div className={s.root}>
      <TopBar activeView={activeView} onView={setActiveView} />
      <div className={s.workspace}>
        <LeftPanel />
        <main className={s.main}>
          {selectedRunId
            ? <View />
            : <div className={s.empty}>
                <span className="serif" style={{ fontSize: 18, marginBottom: 8 }}>ProceduralInterp</span>
                <span className="dim">Select a run from the sidebar to begin.</span>
              </div>
          }
        </main>
      </div>
    </div>
  )
}
