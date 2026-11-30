/**
 * The node palette.
 *
 * Built entirely from `GET /nodes`. There is no list of node types in this
 * file, which is the point: registering a node in Python makes it appear here,
 * with its ports, params and capture requirements, without a line of frontend
 * change.
 */

import { useMemo, useState } from 'react'

import { useGraphStore } from '@/store/useGraphStore'

export function Palette() {
  const palette = useGraphStore((s) => s.palette)
  const addNode = useGraphStore((s) => s.addNode)
  const loaded = useGraphStore((s) => s.paletteLoaded)
  const [query, setQuery] = useState('')

  // Matches label, type and doc, so "reward" finds every reward node and
  // "kl" finds the trainers whose docs mention it.
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return Object.entries(palette)
    return Object.entries(palette)
      .map(([cat, nodes]) => [cat, nodes.filter((n) => `${cat} ${n.label} ${n.type} ${n.doc ?? ''}`.toLowerCase().includes(q))] as const)
      .filter(([, nodes]) => nodes.length > 0)
  }, [palette, query])

  return (
    <aside
      style={{
        width: 'var(--palette-w)',
        minWidth: 'var(--palette-w)',
        borderRight: 'var(--border-h)',
        background: 'var(--bg)',
        overflowY: 'auto',
        flexShrink: 0,
      }}
    >
      <div style={{ padding: '10px 10px 6px' }}>
        <div className="label">nodes</div>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            // Enter places the first match: search-and-add without the mouse.
            if (e.key !== 'Enter') return
            const first = shown[0]?.[1][0]
            if (first) {
              addNode(first.type, { x: 160 + Math.random() * 120, y: 120 + Math.random() * 160 })
              setQuery('')
            }
          }}
          placeholder="search…  (enter adds)"
          style={{ width: '100%', marginTop: 6, border: 'var(--border-l)', background: 'var(--bg)', padding: '3px 5px', fontSize: 10 }}
        />
      </div>

      {!loaded && (
        <div style={{ padding: '0 10px', fontSize: 10, opacity: 0.4 }}>loading…</div>
      )}

      {loaded && shown.length === 0 && (
        <div style={{ padding: '0 10px', fontSize: 10, opacity: 0.4 }}>no node matches “{query}”</div>
      )}

      {shown.map(([category, nodes]) => (
        <div
          key={category}
          style={{ borderTop: 'var(--border-l)', padding: '8px 10px 10px' }}
        >
          <div className="label" style={{ marginBottom: 6 }}>
            {category}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {nodes.map((node) => (
              <button
                key={node.type}
                title={node.doc}
                onClick={() =>
                  // Dropped at a readable spot rather than at the origin; the
                  // user then drags it where they want.
                  addNode(node.type, {
                    x: 120 + Math.random() * 180,
                    y: 100 + Math.random() * 220,
                  })
                }
                draggable
                onDragStart={(event) => {
                  event.dataTransfer.setData('application/fresnel-node', node.type)
                  event.dataTransfer.effectAllowed = 'move'
                }}
                style={{
                  border: 'var(--border-l)',
                  background: 'none',
                  textAlign: 'left',
                  padding: '4px 6px',
                  fontSize: 10,
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 1,
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = 'var(--accent-wash)'
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = 'none'
                }}
              >
                <span>{node.label}</span>
                <span style={{ fontSize: 8, opacity: 0.4 }}>{node.type}</span>
              </button>
            ))}
          </div>
        </div>
      ))}

      <div
        style={{
          borderTop: 'var(--border-l)',
          padding: '8px 10px',
          fontSize: 9,
          opacity: 0.35,
          lineHeight: 1.6,
        }}
      >
        drag onto the canvas, or click to place
      </div>
    </aside>
  )
}
