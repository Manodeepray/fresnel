import { useMetricsStore } from '@/store/useMetricsStore'
import s from './TopBar.module.css'

const VIEWS = ['Dynamics', 'Entropy', 'Gradients', 'Judge', 'Features', 'Intervene']

interface Props {
  activeView: string
  onView: (v: string) => void
}

export function TopBar({ activeView, onView }: Props) {
  const { selectedRunId, runs } = useMetricsStore()
  const run = runs.find((r) => r.run_id === selectedRunId)

  return (
    <header className={s.bar}>
      <div className={s.left}>
        <span className={s.logo}>ProceduralInterp</span>
        <span className={s.badge}>v0.1.0</span>
        <span className={s.sep}>·</span>
        <span className={`${s.runLabel} dim`}>
          {run ? `${run.run_id} · step ${run.max_step.toLocaleString()} · loss ${run.last_loss?.toFixed(4) ?? '—'}` : 'no run selected'}
        </span>
      </div>

      <nav className={s.nav}>
        {VIEWS.map((v) => (
          <button
            key={v}
            className={`${s.navBtn} ${activeView === v ? s.active : ''}`}
            onClick={() => onView(v)}
          >
            {v}
          </button>
        ))}
      </nav>

      <div className={s.right}>
        <span className={`${s.statusDot} ${run ? s.ended : s.idle}`} />
        <span className="dim">{run ? 'ENDED' : 'NO RUN'}</span>
      </div>
    </header>
  )
}
