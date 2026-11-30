/**
 * The custom canvas node.
 *
 * Rendered entirely from the server's `NodeDescriptor` — sockets, labels,
 * capture badges and the params preview are all derived, nothing is hardcoded
 * per node type. That is what makes registering a node in Python enough to make
 * it appear here correctly, which is the expandability claim in practice.
 */

import { Handle, Position, type NodeProps } from '@xyflow/react'

import type { NodeKind, PortType } from '@/api/types'
import type { FlowNode } from '@/store/useGraphStore'

/** Socket colours by what flows through them, so wiring is readable at a glance. */
const PORT_COLOR: Record<PortType, string> = {
  dataset: '#7fb069',
  tokenizer: '#9aa88a',
  model: '#a2bffe',
  optimizer: '#c3a2fe',
  step_stream: '#f5a623',
  metric_series: '#6a8fd4',
  checkpoint: '#b07f69',
  activations: '#d98fb0',
  artifact: '#8a8a88',
}

const KIND_MARK: Record<NodeKind, string> = {
  transform: '▪',
  process: '▶',
  observer: '◉',
}

export function FresnelNode({ data, selected }: NodeProps<FlowNode>) {
  const { descriptor, params, problems, nodeType } = data

  // A descriptor can be missing if a saved graph references a node type this
  // install does not have — an older or newer FRESNEL, or an uninstalled
  // plugin. Say so plainly instead of rendering a broken card.
  if (!descriptor) {
    return (
      <div
        style={{
          border: '2px dashed var(--h-bad)',
          background: 'var(--bg)',
          padding: '8px 10px',
          minWidth: 180,
        }}
      >
        <div className="label" style={{ color: 'var(--h-bad)', opacity: 1 }}>
          unknown node
        </div>
        <div style={{ fontSize: 11, marginTop: 4 }}>{nodeType}</div>
      </div>
    )
  }

  const inputs = Object.entries(descriptor.inputs)
  const outputs = Object.entries(descriptor.outputs)
  const broken = problems.length > 0
  const setParams = Object.entries(params).filter(([, v]) => v !== undefined && v !== '')

  const borderColor = broken
    ? 'var(--h-bad)'
    : selected
      ? 'var(--accent)'
      : 'var(--char)'

  return (
    <div
      style={{
        width: 216,
        // Fixed width, not min-width. A long param value (a dataset path, say)
        // would otherwise stretch the card until it collided with its
        // neighbours, and saved node positions assume a predictable size.
        border: `${selected || broken ? 3 : 2}px solid ${borderColor}`,
        background: 'var(--glass)',
        backdropFilter: 'blur(8px)',
        boxShadow: selected ? '5px 5px 0 var(--accent)' : undefined,
      }}
    >
      {/* header */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          borderBottom: '2px solid var(--char)',
          background: 'rgba(20,20,19,0.04)',
          padding: '5px 9px',
        }}
      >
        <span
          className="serif"
          style={{ fontSize: 13, fontWeight: 700, letterSpacing: '-0.01em' }}
        >
          {descriptor.label}
        </span>
        <span
          title={descriptor.kind}
          style={{ fontSize: 9, opacity: 0.5 }}
        >
          {KIND_MARK[descriptor.kind]}
        </span>
      </div>

      {/* capture badges — what this node asks the training loop to collect.
          Surfaced on the card because it is the cost of adding the node. */}
      {descriptor.requires.length > 0 && (
        <div
          style={{
            display: 'flex',
            gap: 4,
            flexWrap: 'wrap',
            padding: '5px 9px 0',
          }}
        >
          {descriptor.requires.map((capture) => (
            <span
              key={capture}
              style={{
                fontSize: 7.5,
                letterSpacing: '0.08em',
                textTransform: 'uppercase',
                border: '1px solid var(--faint)',
                padding: '0 4px',
                opacity: 0.6,
              }}
            >
              {capture}
            </span>
          ))}
        </div>
      )}

      {/* ports */}
      <div style={{ display: 'flex', padding: '7px 0', gap: 4 }}>
        <div style={{ flex: 1 }}>
          {inputs.map(([name, spec]) => (
            <div
              key={name}
              style={{
                position: 'relative',
                height: 18,
                display: 'flex',
                alignItems: 'center',
                paddingLeft: 11,
              }}
            >
              <Handle
                id={name}
                type="target"
                position={Position.Left}
                style={{
                  background: PORT_COLOR[spec.type],
                  borderColor: 'var(--char)',
                }}
                title={`${name}: ${spec.type}`}
              />
              <span style={{ fontSize: 9.5 }}>
                {name}
                {!spec.required && <span style={{ opacity: 0.35 }}>?</span>}
              </span>
            </div>
          ))}
        </div>

        <div style={{ flex: 1, textAlign: 'right' }}>
          {outputs.map(([name, spec]) => (
            <div
              key={name}
              style={{
                position: 'relative',
                height: 18,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'flex-end',
                paddingRight: 11,
              }}
            >
              <span style={{ fontSize: 9.5 }}>{name}</span>
              <Handle
                id={name}
                type="source"
                position={Position.Right}
                style={{
                  background: PORT_COLOR[spec.type],
                  borderColor: 'var(--char)',
                }}
                title={`${name}: ${spec.type}`}
              />
            </div>
          ))}
        </div>
      </div>

      {/* params that were actually set — empty params mean defaults, and
          showing `None` for every untouched knob would bury the real signal */}
      {setParams.length > 0 && (
        <div
          style={{
            borderTop: '1px solid var(--faint)',
            padding: '5px 9px',
            fontSize: 9,
            opacity: 0.6,
            display: 'flex',
            flexWrap: 'wrap',
            gap: '0 8px',
          }}
        >
          {setParams.slice(0, 4).map(([name, value]) => (
            <span
              key={name}
              title={`${name}=${String(value)}`}
              style={{ maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
            >
              {name}={truncate(String(value))}
            </span>
          ))}
          {setParams.length > 4 && <span>+{setParams.length - 4}</span>}
        </div>
      )}

      {broken && (
        <div
          style={{
            borderTop: '2px solid var(--h-bad)',
            background: 'rgba(214,69,69,0.08)',
            padding: '4px 9px',
            fontSize: 9,
            color: 'var(--h-bad)',
          }}
        >
          {problems[0].message}
        </div>
      )}
    </div>
  )
}

/** Keep a param preview short; the full value is in the title attribute. */
function truncate(value: string, max = 16): string {
  if (value.length <= max) return value
  // Paths are more recognisable by their tail than their head.
  return value.includes('/') ? `…${value.slice(-max + 1)}` : `${value.slice(0, max - 1)}…`
}

export { PORT_COLOR }
