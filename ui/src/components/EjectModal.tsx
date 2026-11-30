/**
 * Eject: show the generated Python.
 *
 * The most load-bearing screen in FRESNEL, despite being the simplest. Because
 * codegen is the only execution path, this is not a preview or an export — it
 * is the actual script, and for a run in progress it is read from disk rather
 * than regenerated. A researcher who can see and leave with the code can trust
 * the canvas; one who cannot, cannot.
 */

import { useEffect, useState } from 'react'

import { api } from '@/api/client'
import { useGraphStore } from '@/store/useGraphStore'

interface Props {
  /** When set, show the script this run actually executed instead of compiling. */
  runId?: string | null
  onClose: () => void
}

export function EjectModal({ runId, onClose }: Props) {
  const toDoc = useGraphStore((s) => s.toDoc)
  const [source, setSource] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    const load = runId
      ? api.runs.script(runId).then((r) => r.source)
      : api.graphs.compile(toDoc()).then((r) => r.source)

    load.then(setSource).catch((err) => {
      setError(err instanceof Error ? err.message : String(err))
    })
  }, [runId, toDoc])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(20,20,19,0.35)',
        backdropFilter: 'blur(3px)',
        zIndex: 900,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 36,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          border: 'var(--border-h)',
          background: 'var(--bg)',
          boxShadow: '8px 8px 0 var(--char)',
          width: 'min(860px, 100%)',
          maxHeight: '100%',
          display: 'flex',
          flexDirection: 'column',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            borderBottom: 'var(--border)',
            padding: '8px 12px',
          }}
        >
          <div>
            <div className="serif" style={{ fontSize: 15, fontWeight: 700 }}>
              {runId ? 'run.py' : 'generated script'}
            </div>
            <div style={{ fontSize: 9, opacity: 0.4 }}>
              {runId
                ? `exactly what run ${runId} executed`
                : 'what RUN will compile and execute'}
            </div>
          </div>
          <div style={{ display: 'flex', gap: 5 }}>
            <button
              className="btn"
              disabled={!source}
              onClick={() => {
                if (!source) return
                void navigator.clipboard.writeText(source)
                setCopied(true)
                setTimeout(() => setCopied(false), 1400)
              }}
            >
              {copied ? 'copied' : 'copy'}
            </button>
            <button
              className="btn"
              disabled={!source}
              onClick={() => {
                if (!source) return
                const blob = new Blob([source], { type: 'text/x-python' })
                const url = URL.createObjectURL(blob)
                const link = document.createElement('a')
                link.href = url
                link.download = runId ? `${runId}.py` : 'run_experiment.py'
                link.click()
                URL.revokeObjectURL(url)
              }}
            >
              download
            </button>
            <button className="btn primary" onClick={onClose}>
              close
            </button>
          </div>
        </div>

        <div style={{ overflow: 'auto', padding: 12 }}>
          {error && <div style={{ color: 'var(--h-bad)', fontSize: 10 }}>{error}</div>}
          {!source && !error && (
            <div style={{ fontSize: 10, opacity: 0.4 }}>compiling…</div>
          )}
          {source && (
            <pre
              style={{
                fontSize: 10.5,
                lineHeight: 1.7,
                whiteSpace: 'pre',
                fontFamily: 'var(--mono)',
              }}
            >
              {source}
            </pre>
          )}
        </div>

        <div
          style={{
            borderTop: 'var(--border-l)',
            padding: '6px 12px',
            fontSize: 8.5,
            opacity: 0.4,
            lineHeight: 1.6,
          }}
        >
          this is an ordinary python script. run it with `python run.py`, edit it,
          commit it. the canvas is one way to produce it, not a requirement for
          running it.
        </div>
      </div>
    </div>
  )
}
