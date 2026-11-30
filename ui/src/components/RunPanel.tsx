/**
 * Live run panel: status, controls, metrics, logs.
 *
 * The control buttons are the product's distinctive mechanic — watch, pause
 * mid-training, inspect the checkpoint, resume. The UI says "at the next step
 * boundary" because that is literally true: a command is picked up between
 * steps, never mid-backward, which is what makes a pause safe and its
 * checkpoint consistent.
 */

import { useEffect, useRef } from 'react'

import type { RunStatusName } from '@/api/types'
import { healthOf, isLive, useRunStore } from '@/store/useRunStore'
import { LogitLensPanel } from './LogitLensPanel'
import { MetricChart } from './MetricChart'
import { RunControls } from './RunControls'

const STATUS_COLOR: Record<RunStatusName, string> = {
  starting: 'var(--h-warn)',
  running: 'var(--h-good)',
  paused: 'var(--h-high)',
  stopping: 'var(--h-high)',
  stopped: 'var(--dim)',
  finished: 'var(--accent)',
  failed: 'var(--h-bad)',
  unknown: 'var(--dim)',
}

/** Metrics worth a tile. Everything else is still in `series` for the charts. */
const TILE_KEYS = ['loss', 'val_loss', 'grad_norm', 'lr', 'lens/agreement_mean']

export function RunPanel() {
  const { runId, status, series, logs, error } = useRunStore()

  if (!runId) {
    return (
      <div style={{ padding: 12 }}>
        <div className="label">run</div>
        <p style={{ fontSize: 10, opacity: 0.4, marginTop: 8, lineHeight: 1.7 }}>
          press RUN to compile this graph and launch it. the run detaches from
          this window — closing the UI will not stop it.
        </p>
      </div>
    )
  }

  const live = isLive(status)
  const paused = status?.status === 'paused'
  const step = status?.step ?? 0
  const total = status?.total_steps ?? 0
  const progress = total ? Math.min(100, (step / total) * 100) : 0

  return (
    <div style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
      {/* status header */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background: STATUS_COLOR[status?.status ?? 'unknown'],
              animation: live && !paused ? 'pulse 2s ease-in-out infinite' : undefined,
              flexShrink: 0,
            }}
          />
          <span style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.08em' }}>
            {status?.status ?? 'unknown'}
          </span>
          <span style={{ fontSize: 9, opacity: 0.35, marginLeft: 'auto' }}>{runId}</span>
        </div>

        <div style={{ marginTop: 6 }}>
          <div
            style={{
              height: 8,
              border: 'var(--border-l)',
              background: 'var(--wash)',
              overflow: 'hidden',
            }}
          >
            <div
              style={{
                height: '100%',
                width: `${progress}%`,
                background: 'var(--accent)',
                transition: 'width 0.4s ease',
              }}
            />
          </div>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              fontSize: 9,
              opacity: 0.5,
              marginTop: 2,
            }}
          >
            <span>
              step {step}
              {total ? ` / ${total}` : ''}
            </span>
            <span>{progress.toFixed(0)}%</span>
          </div>
        </div>
      </div>

      {/* controls */}
      <RunControls runId={runId} status={status} compact />

      {status?.checkpoint && paused && (
        <div
          style={{
            fontSize: 8.5,
            border: '1px solid var(--faint)',
            padding: '4px 6px',
            wordBreak: 'break-all',
            opacity: 0.55,
          }}
        >
          <div className="label" style={{ marginBottom: 2 }}>
            paused checkpoint
          </div>
          {status.checkpoint}
        </div>
      )}

      {error && (
        <div style={{ fontSize: 9, color: 'var(--h-bad)' }}>{error}</div>
      )}

      {/* metric tiles */}
      <div>
        <div className="label" style={{ marginBottom: 5 }}>
          metrics
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
          {TILE_KEYS.filter((key) => series[key]?.length).map((key) => {
            const points = series[key]
            const value = points[points.length - 1][1]
            return (
              <div
                key={key}
                style={{
                  border: 'var(--border-l)',
                  padding: '3px 5px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                }}
              >
                <span
                  style={{
                    width: 6,
                    height: 6,
                    borderRadius: '50%',
                    background: healthOf(key, value),
                    flexShrink: 0,
                  }}
                />
                <div style={{ overflow: 'hidden' }}>
                  <div style={{ fontSize: 7.5, opacity: 0.4, letterSpacing: '0.06em' }}>
                    {key.replace('lens/', '')}
                  </div>
                  <div style={{ fontSize: 11 }}>
                    {value < 0.01 ? value.toExponential(1) : value.toFixed(4)}
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {series.loss?.length ? (
        <MetricChart title="loss" series={series.loss} height={120} />
      ) : null}
      {series.grad_norm?.length ? (
        <MetricChart
          title="grad norm"
          series={series.grad_norm}
          color="#f5a623"
          height={90}
        />
      ) : null}
      {series['lens/agreement_mean']?.length ? (
        <MetricChart
          title="lens agreement"
          series={series['lens/agreement_mean']}
          color="#6a8fd4"
          height={90}
        />
      ) : null}

      <LogitLensPanel />

      <LogTail lines={logs} />
    </div>
  )
}

function LogTail({ lines }: { lines: string[] }) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    // Follow the tail. Someone reading older output scrolls up; they will be
    // yanked back on the next tick, which is a known rough edge.
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight
  }, [lines])

  if (!lines.length) return null

  return (
    <div>
      <div className="label" style={{ marginBottom: 4 }}>
        output
      </div>
      <div
        ref={ref}
        style={{
          border: 'var(--border-l)',
          background: 'var(--char)',
          color: 'var(--bg)',
          padding: 6,
          fontSize: 8.5,
          lineHeight: 1.55,
          maxHeight: 160,
          overflowY: 'auto',
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
        }}
      >
        {lines.join('\n')}
      </div>
    </div>
  )
}
