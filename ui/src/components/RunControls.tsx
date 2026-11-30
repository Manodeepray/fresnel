/**
 * Pause / resume · checkpoint · stop — for any run, by id.
 *
 * Used by the Canvas run panel (the run you just launched) and the Training
 * tab (whichever run you picked). Commands go through `POST /runs/{id}/control`,
 * which writes the run's control file; the trainer picks them up at the next
 * step boundary and checkpoints before acting. So the button press is instant
 * but the status flips a step later — the hint line says so.
 */

import { useState } from 'react'

import { api } from '@/api/client'
import type { ControlCommand, RunStatus } from '@/api/types'
import { isLive } from '@/store/useRunStore'

export function RunControls({
  runId,
  status,
  onSent,
  compact = false,
}: {
  runId: string
  status: Pick<RunStatus, 'status'> | null
  /** Called after a command is accepted (e.g. to poll status sooner). */
  onSent?: (cmd: ControlCommand) => void
  compact?: boolean
}) {
  const [pending, setPending] = useState<ControlCommand | null>(null)
  const [error, setError] = useState<string | null>(null)
  const live = isLive(status)
  const paused = status?.status === 'paused'

  const send = async (cmd: ControlCommand) => {
    setPending(cmd)
    setError(null)
    try {
      await api.runs.control(runId, cmd)
      onSent?.(cmd)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setPending(null)
    }
  }

  const btn = { flex: compact ? 1 : undefined, minWidth: compact ? undefined : 84 }
  return (
    <div>
      <div style={{ display: 'flex', gap: 4 }}>
        <button
          className="btn"
          style={btn}
          disabled={!live || pending !== null}
          onClick={() => void send(paused ? 'resume' : 'pause_safe')}
          title={paused ? 'resume from the paused checkpoint' : 'checkpoint and hold at the next step boundary'}
        >
          {paused ? '▶ resume' : '❚❚ pause'}
        </button>
        <button
          className="btn"
          style={btn}
          disabled={!live || pending !== null}
          onClick={() => void send('checkpoint')}
          title="checkpoint without interrupting training"
        >
          ckpt
        </button>
        <button
          className="btn"
          style={{ ...btn, borderColor: 'var(--h-bad)', color: 'var(--h-bad)' }}
          disabled={!live || pending !== null}
          onClick={() => void send('stop')}
          title="checkpoint and exit cleanly"
        >
          ■ stop
        </button>
      </div>
      <div style={{ fontSize: 8.5, opacity: 0.45, lineHeight: 1.5, marginTop: 4 }}>
        {live
          ? 'commands apply at the next step boundary. every one checkpoints first.'
          : `run is ${status?.status ?? 'unknown'}: controls need a live run.`}
      </div>
      {error && <div style={{ fontSize: 9, color: 'var(--h-bad)' }}>{error}</div>}
    </div>
  )
}
