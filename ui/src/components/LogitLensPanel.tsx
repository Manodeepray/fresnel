/**
 * The logit lens view.
 *
 * Shows, per layer, the top-k tokens the model would predict if it stopped
 * there — deepest layer at the top, so reading downward follows the residual
 * stream backwards toward the input.
 *
 * Token ids are shown rather than decoded text because the vocabulary lives in
 * the dataset inside the training process, not in the browser. Decoding belongs
 * on the server once the run exposes its tokenizer; showing ids is the honest
 * intermediate rather than a fake decode.
 */

import { useEffect, useState } from 'react'

import { api } from '@/api/client'
import type { ArtifactData } from '@/api/types'
import { useRunStore } from '@/store/useRunStore'

export function LogitLensPanel() {
  const runId = useRunStore((s) => s.runId)
  const artifacts = useRunStore((s) => s.artifacts)
  const [step, setStep] = useState<number | null>(null)
  const [data, setData] = useState<ArtifactData | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Follow the newest artifact until the user picks a step, then stay put —
  // yanking the view out from under someone mid-inspection is worse than being
  // slightly stale.
  const steps = artifacts.map((a) => a.step)
  const newest = steps.length ? steps[steps.length - 1] : null
  const [pinned, setPinned] = useState(false)
  const shown = pinned && step !== null ? step : newest

  useEffect(() => {
    if (!runId || shown === null) return
    let cancelled = false
    api.runs
      .artifact(runId, shown)
      .then((result) => {
        if (!cancelled) {
          setData(result)
          setError(null)
        }
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      cancelled = true
    }
  }, [runId, shown])

  if (!runId) return null

  return (
    <div className="panel" style={{ padding: 8 }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: 6,
        }}
      >
        <span className="label">logit lens</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {steps.length > 1 && (
            <input
              type="range"
              min={0}
              max={steps.length - 1}
              value={Math.max(0, steps.indexOf(shown ?? -1))}
              onChange={(e) => {
                setPinned(true)
                setStep(steps[Number(e.target.value)])
              }}
              style={{ width: 90, accentColor: 'var(--accent)' }}
            />
          )}
          <span style={{ fontSize: 9, opacity: 0.5 }}>
            step {shown ?? '—'}
          </span>
          {pinned && (
            <button
              className="btn"
              style={{ padding: '1px 5px', fontSize: 8 }}
              onClick={() => setPinned(false)}
            >
              live
            </button>
          )}
        </div>
      </div>

      {error && (
        <div style={{ fontSize: 9, color: 'var(--h-bad)' }}>{error}</div>
      )}

      {!data && !error && (
        <div style={{ fontSize: 10, opacity: 0.35, padding: '12px 2px' }}>
          no lens artifacts yet — they appear every N steps while training
        </div>
      )}

      {data && (
        <>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
            {/* Deepest layer first: the last row is closest to the input. */}
            {[...data.data].reverse().map((row, i) => {
              const layer = data.data.length - 1 - i
              const entropies = (data.meta.entropies as number[] | undefined) ?? []
              const entropy = entropies[layer]
              return (
                <div
                  key={layer}
                  style={{ display: 'flex', alignItems: 'center', gap: 6 }}
                >
                  <span
                    style={{
                      fontSize: 8.5,
                      opacity: 0.4,
                      width: 20,
                      textAlign: 'right',
                      flexShrink: 0,
                    }}
                  >
                    L{layer}
                  </span>
                  <div style={{ display: 'flex', gap: 2, flex: 1, overflow: 'hidden' }}>
                    {row.map((token, k) => (
                      <span
                        key={k}
                        title={`rank ${k + 1}, token id ${token}`}
                        style={{
                          fontSize: 9,
                          border: '1px solid var(--char)',
                          padding: '0 4px',
                          // The top-1 prediction is the one that matters; the
                          // rest are context for how confident it is.
                          background: k === 0 ? 'var(--accent)' : 'transparent',
                          opacity: k === 0 ? 1 : 0.45,
                          whiteSpace: 'nowrap',
                        }}
                      >
                        {token}
                      </span>
                    ))}
                  </div>
                  {entropy !== undefined && (
                    <span style={{ fontSize: 8, opacity: 0.35, flexShrink: 0 }}>
                      H={entropy.toFixed(2)}
                    </span>
                  )}
                </div>
              )
            })}
          </div>

          <div
            style={{
              marginTop: 7,
              paddingTop: 6,
              borderTop: '1px solid var(--faint)',
              fontSize: 8.5,
              opacity: 0.4,
              lineHeight: 1.6,
            }}
          >
            token ids, top-{(data.data[0]?.length ?? 0)} per layer. naive logit lens
            is unreliable on some architectures — compare against a tuned lens
            before drawing conclusions.
          </div>
        </>
      )}
    </div>
  )
}
