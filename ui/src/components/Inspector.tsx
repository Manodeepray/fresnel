/**
 * Parameter inspector for the selected node.
 *
 * Every field is generated from the node's `ParamSpec`: the widget from `type`,
 * the bounds from `min`/`max`, the dropdown from `choices`, the help text from
 * `doc`. This is the payoff of `ParamSpec` being a uniformly shaped record
 * rather than a class hierarchy — the inspector is one `switch`, not a registry
 * of per-type renderers.
 */

import type { ParamSpec } from '@/api/types'
import { DeviceSelect } from '@/components/DeviceSelect'
import { useGraphStore } from '@/store/useGraphStore'

export function Inspector() {
  const nodes = useGraphStore((s) => s.nodes)
  const selectedId = useGraphStore((s) => s.selectedNodeId)
  const setParam = useGraphStore((s) => s.setParam)
  const removeNode = useGraphStore((s) => s.removeNode)
  const problems = useGraphStore((s) => s.problems)

  const node = nodes.find((n) => n.id === selectedId)

  return (
    <div
      style={{
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      {!node ? (
        <div style={{ padding: 10 }}>
          <div className="label">inspector</div>
          <p style={{ fontSize: 10, opacity: 0.4, marginTop: 8, lineHeight: 1.7 }}>
            select a node to edit its parameters
          </p>
          {problems.length > 0 && <ProblemList />}
        </div>
      ) : (
        <>
          <div style={{ padding: '10px 10px 8px', borderBottom: 'var(--border)' }}>
            <div className="label">inspector</div>
            <div
              className="serif"
              style={{ fontSize: 15, fontWeight: 700, marginTop: 3 }}
            >
              {node.data.descriptor?.label ?? node.data.nodeType}
            </div>
            <div style={{ fontSize: 9, opacity: 0.4 }}>
              {node.id} · {node.data.nodeType}
            </div>
            {node.data.descriptor?.doc && (
              <p style={{ fontSize: 9.5, opacity: 0.55, marginTop: 6, lineHeight: 1.6 }}>
                {node.data.descriptor.doc}
              </p>
            )}
          </div>

          <div style={{ padding: 10, flex: 1 }}>
            {Object.entries(node.data.descriptor?.params ?? {}).map(([name, spec]) => (
              <ParamField
                key={name}
                name={name}
                spec={spec}
                value={node.data.params[name]}
                problem={
                  node.data.problems.find((p) => p.port === name)?.message ?? null
                }
                onChange={(value) => setParam(node.id, name, value)}
              />
            ))}

            {Object.keys(node.data.descriptor?.params ?? {}).length === 0 && (
              <div style={{ fontSize: 10, opacity: 0.4 }}>no parameters</div>
            )}
          </div>

          <div style={{ padding: 10, borderTop: 'var(--border-l)' }}>
            <button
              className="btn"
              style={{ width: '100%', borderColor: 'var(--h-bad)', color: 'var(--h-bad)' }}
              onClick={() => removeNode(node.id)}
            >
              delete node
            </button>
          </div>
        </>
      )}
    </div>
  )
}

function ProblemList() {
  const problems = useGraphStore((s) => s.problems)
  const select = useGraphStore((s) => s.select)

  return (
    <div style={{ marginTop: 14 }}>
      <div className="label" style={{ color: 'var(--h-bad)', opacity: 0.8 }}>
        {problems.length} problem{problems.length === 1 ? '' : 's'}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 6 }}>
        {problems.map((problem, i) => (
          <button
            key={i}
            onClick={() => problem.node_id && select(problem.node_id)}
            style={{
              border: '1px solid rgba(214,69,69,0.4)',
              background: 'rgba(214,69,69,0.06)',
              textAlign: 'left',
              padding: '4px 6px',
              fontSize: 9,
              lineHeight: 1.5,
            }}
          >
            {problem.node_id && (
              <span style={{ opacity: 0.5 }}>
                {problem.node_id}
                {problem.port ? `.${problem.port}` : ''}{' '}
              </span>
            )}
            {problem.message}
          </button>
        ))}
      </div>
    </div>
  )
}

interface FieldProps {
  name: string
  spec: ParamSpec
  value: unknown
  problem: string | null
  onChange: (value: unknown) => void
}

function ParamField({ name, spec, value, problem, onChange }: FieldProps) {
  // An unset param shows its default as a placeholder rather than as a value.
  // That distinction is load-bearing: the compiler omits unset params, so the
  // generated script shows only what the user actually changed.
  const unset = value === undefined || value === ''
  const shown = unset ? '' : String(value)
  const placeholder = spec.default === null ? '' : String(spec.default)

  const inputStyle: React.CSSProperties = {
    width: '100%',
    border: problem ? '2px solid var(--h-bad)' : 'var(--border-l)',
    background: 'var(--bg)',
    padding: '3px 5px',
    fontSize: 10,
  }

  return (
    <div style={{ marginBottom: 11 }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'baseline',
          marginBottom: 3,
        }}
      >
        <label style={{ fontSize: 9.5 }}>
          {name}
          {spec.required && <span style={{ color: 'var(--h-bad)' }}> *</span>}
        </label>
        <span style={{ fontSize: 8, opacity: 0.3 }}>
          {spec.type}
          {spec.min !== undefined && ` ${spec.min}…${spec.max ?? '∞'}`}
        </span>
      </div>

      {spec.type === 'bool' ? (
        <button
          className={`btn ${value ? 'on' : ''}`}
          style={{ width: '100%' }}
          onClick={() => onChange(!value)}
        >
          {value ? 'true' : 'false'}
        </button>
      ) : spec.type === 'device' ? (
        <DeviceSelect
          value={shown || placeholder}
          inherit={spec.default === 'inherit'}
          // Picking the default again clears the param, so the script stays minimal.
          onChange={(v) => onChange(v === spec.default ? undefined : v)}
          style={inputStyle}
        />
      ) : spec.type === 'choice' ? (
        <select
          value={shown || placeholder}
          onChange={(e) => onChange(e.target.value)}
          style={inputStyle}
        >
          {(spec.choices ?? []).map((choice) => (
            <option key={choice} value={choice}>
              {choice}
            </option>
          ))}
        </select>
      ) : (
        <input
          type={spec.type === 'int' || spec.type === 'float' ? 'number' : 'text'}
          value={shown}
          placeholder={placeholder}
          step={spec.type === 'float' ? 'any' : 1}
          min={spec.min}
          max={spec.max}
          onChange={(e) => {
            const raw = e.target.value
            if (raw === '') {
              onChange(undefined)
              return
            }
            if (spec.type === 'int') {
              const n = parseInt(raw, 10)
              onChange(Number.isNaN(n) ? undefined : n)
            } else if (spec.type === 'float') {
              const n = parseFloat(raw)
              onChange(Number.isNaN(n) ? undefined : n)
            } else {
              onChange(raw)
            }
          }}
          style={inputStyle}
        />
      )}

      {problem ? (
        <div style={{ fontSize: 8.5, color: 'var(--h-bad)', marginTop: 2 }}>{problem}</div>
      ) : (
        spec.doc && (
          <div style={{ fontSize: 8.5, opacity: 0.35, marginTop: 2, lineHeight: 1.5 }}>
            {spec.doc}
          </div>
        )
      )}
    </div>
  )
}
