/**
 * Inspector tab: one model at one moment, examined in depth. No training.
 *
 * Pick a checkpoint (any run's saved weights), then a view. Views come from
 * `inspector/views.ts`; this file only does the chrome around them.
 *
 * "vs" picks a second checkpoint and renders the same view twice, side by side
 * (e.g. the logit lens before and after DPO). Each side keeps its own inputs.
 * The device picker sets where every inspector request loads its model.
 */

import { useEffect, useState } from 'react'

import { api, inspectorDevice } from '@/api/client'
import type { CheckpointRef } from '@/api/types'
import { DeviceSelect } from '@/components/DeviceSelect'
import { ErrorLine, inputStyle } from '@/components/ui'
import { VIEWS } from '@/inspector/views'
import { useNavStore } from '@/store/useNavStore'

export function InspectorTab() {
  const [checkpoints, setCheckpoints] = useState<CheckpointRef[]>([])
  // Another tab may have sent us here with a checkpoint ("open in Inspector").
  const [checkpoint, setCheckpoint] = useState<string>(() => useNavStore.getState().take('checkpoint') ?? '')
  const [other, setOther] = useState<string>('')
  const [viewId, setViewId] = useState(VIEWS[0].id)
  const [error, setError] = useState<string | null>(null)
  const [device, setDevice] = useState(inspectorDevice.current)

  const refresh = () =>
    api.inspector
      .checkpoints()
      .then((c) => {
        setCheckpoints(c)
        setCheckpoint((cur) => cur || c.find((x) => x.tag === 'final')?.ref || c[0]?.ref || '')
      })
      .catch((e: Error) => setError(e.message))

  useEffect(() => {
    void refresh()
  }, [])

  const view = VIEWS.find((v) => v.id === viewId) ?? VIEWS[0]
  const View = view.component

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          padding: '8px 14px',
          borderBottom: 'var(--border)',
          background: 'var(--bg)',
          flexWrap: 'wrap',
        }}
      >
        <span className="label">checkpoint</span>
        <select style={{ ...inputStyle, minWidth: 260 }} value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)}>
          {checkpoints.length === 0 && <option value="">no checkpoints yet</option>}
          {checkpoints.map((c) => (
            <option key={c.ref} value={c.ref}>
              {c.ref}
              {c.trainer ? ` · ${c.trainer}` : ''}
              {c.graph_name ? ` · ${c.graph_name}` : ''}
            </option>
          ))}
        </select>
        <span className="label">vs</span>
        <select style={{ ...inputStyle, minWidth: 160 }} value={other} onChange={(e) => setOther(e.target.value)}>
          <option value="">—</option>
          {checkpoints
            .filter((c) => c.ref !== checkpoint)
            .map((c) => (
              <option key={c.ref} value={c.ref}>
                {c.ref}
              </option>
            ))}
        </select>
        <button className="btn" onClick={() => void refresh()}>
          refresh
        </button>
        <span className="label">on</span>
        <DeviceSelect
          value={device}
          onChange={(d) => {
            inspectorDevice.current = d
            setDevice(d)
          }}
          style={inputStyle}
        />
        <span style={{ width: 1, height: 18, background: 'var(--faint)' }} />
        {VIEWS.map((v) => (
          <button key={v.id} className={`btn${v.id === view.id ? ' on' : ''}`} onClick={() => setViewId(v.id)} title={v.question}>
            {v.label}
          </button>
        ))}
      </div>
      <div style={{ flex: 1, overflowY: 'auto', padding: 14 }}>
        <ErrorLine error={error} />
        <h2 className="serif" style={{ fontSize: 18, marginBottom: 10 }}>
          {view.question}
        </h2>
        {checkpoint && other ? (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, alignItems: 'start' }}>
            {[checkpoint, other].map((ck) => (
              <div key={ck} style={{ minWidth: 0, overflowX: 'auto' }}>
                <div className="label" style={{ marginBottom: 6 }}>
                  {ck}
                </div>
                <View key={`${view.id}:${ck}:${device}`} checkpoint={ck} checkpoints={checkpoints} />
              </div>
            ))}
          </div>
        ) : checkpoint ? (
          <View key={`${view.id}:${checkpoint}:${device}`} checkpoint={checkpoint} checkpoints={checkpoints} />
        ) : (
          <div className="dim" style={{ fontSize: 10 }}>
            No checkpoints found. Train something first, e.g.{' '}
            <code>fresnel run examples/graphs/arith_sft.json</code>.
          </div>
        )}
      </div>
    </div>
  )
}
