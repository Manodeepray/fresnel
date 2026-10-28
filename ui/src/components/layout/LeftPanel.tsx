import { useMetricsStore } from '@/store/useMetricsStore'
import s from './LeftPanel.module.css'

function fmtTime(ts: number) {
  return new Date(ts * 1000).toLocaleTimeString()
}

export function LeftPanel() {
  const { runs, selectedRunId, selectRun, alerts } = useMetricsStore()

  const critCount = alerts.filter((a) => a.severity === 'critical').length
  const warnCount = alerts.filter((a) => a.severity === 'warning').length

  return (
    <aside className={s.panel}>
      <div className={s.section}>
        <div className="section-title">Runs</div>
        {runs.length === 0 && <div className="dim" style={{ fontSize: 10 }}>No runs found</div>}
        {runs.map((r) => (
          <button
            key={r.run_id}
            className={`${s.runRow} ${selectedRunId === r.run_id ? s.selected : ''}`}
            onClick={() => selectRun(r.run_id)}
          >
            <span className="dot" />
            <div className={s.runInfo}>
              <span className={s.runId}>{r.run_id}</span>
              <span className="dim">{r.max_step.toLocaleString()} steps</span>
            </div>
            <span className={s.loss}>{r.last_loss?.toFixed(3) ?? '—'}</span>
          </button>
        ))}
      </div>

      {selectedRunId && (
        <>
          <div className={s.section}>
            <div className="section-title">Alerts</div>
            <div className={s.alertCounts}>
              <span><span className="dot crit" /> {critCount} crit</span>
              <span><span className="dot warn" /> {warnCount} warn</span>
            </div>
          </div>

          <div className={s.section} style={{ flex: 1, overflow: 'hidden' }}>
            <div className="section-title">Recent</div>
            <div className={s.alertList}>
              {alerts.slice(0, 20).map((a, i) => (
                <div key={i} className={`${s.alertRow} ${a.severity === 'critical' ? s.crit : a.severity === 'warning' ? s.warn : ''}`}>
                  <span className={s.alertStep}>s{a.step}</span>
                  <span className={s.alertMsg}>{a.message}</span>
                </div>
              ))}
              {alerts.length === 0 && <div className="dim" style={{ fontSize: 10 }}>No alerts</div>}
            </div>
          </div>
        </>
      )}
    </aside>
  )
}
