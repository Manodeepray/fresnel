/**
 * The node palette.
 *
 * Built entirely from `GET /nodes`. There is no list of node types in this
 * file, which is the point: registering a node in Python makes it appear here,
 * with its ports, params and capture requirements, without a line of frontend
 * change.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'

import { api } from '@/api/client'
import type { PluginInfo } from '@/api/types'
import { NodeEditor } from '@/components/NodeEditor'
import { useGraphStore } from '@/store/useGraphStore'

const OPEN_KEY = 'fresnel.palette.open'

/**
 * Categories are drop-downs (closed by default, remembered in localStorage);
 * a search opens every category that has a match. Plugin nodes, written by the
 * agent or in the node editor, are tagged and listed again under "my nodes".
 */
export function Palette({ active = true }: { active?: boolean }) {
  const palette = useGraphStore((s) => s.palette)
  const addNode = useGraphStore((s) => s.addNode)
  const loaded = useGraphStore((s) => s.paletteLoaded)
  const loadPalette = useGraphStore((s) => s.loadPalette)
  const [query, setQuery] = useState('')
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [editing, setEditing] = useState<string | null | undefined>(undefined)
  const [open, setOpen] = useState<Set<string>>(() => {
    try {
      return new Set(JSON.parse(localStorage.getItem(OPEN_KEY) ?? '[]') as string[])
    } catch {
      return new Set()
    }
  })

  const toggle = (cat: string) => {
    setOpen((prev) => {
      const next = new Set(prev)
      if (next.has(cat)) next.delete(cat)
      else next.add(cat)
      localStorage.setItem(OPEN_KEY, JSON.stringify([...next]))
      return next
    })
  }

  // Reload whenever the canvas comes back into view: the agent may have
  // installed a node from the Agent tab meanwhile.
  const refresh = useCallback(() => {
    void loadPalette()
    api.plugins.list().then(setPlugins).catch(() => setPlugins([]))
  }, [loadPalette])
  useEffect(() => {
    if (active) refresh()
  }, [active, refresh])

  const author = useMemo(() => {
    const out: Record<string, { by: string; plugin: string }> = {}
    for (const p of plugins) for (const t of p.nodes) out[t] = { by: p.author === 'user' ? 'you' : 'agent', plugin: p.name }
    return out
  }, [plugins])

  // Matches label, type and doc, so "reward" finds every reward node and
  // "kl" finds the trainers whose docs mention it.
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    const all = Object.values(palette).flat()
    const mine = all.filter((n) => author[n.type])
    const groups = [...(mine.length ? [['my nodes', mine] as const] : []), ...Object.entries(palette)]
    if (!q) return groups
    return groups
      .map(([cat, nodes]) => [cat, nodes.filter((n) => `${cat} ${n.label} ${n.type} ${n.doc ?? ''}`.toLowerCase().includes(q))] as const)
      .filter(([, nodes]) => nodes.length > 0)
  }, [palette, query, author])
  const searching = query.trim() !== '' 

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
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span className="label">nodes</span>
          <span style={{ display: 'flex', gap: 3 }}>
            <button className="btn" title="reload the palette" style={{ padding: '0 5px', fontSize: 9 }} onClick={refresh}>
              ↻
            </button>
            <button
              className="btn"
              title="write a node (or open one the agent wrote)"
              style={{ padding: '0 5px', fontSize: 9 }}
              onClick={() => setEditing(null)}
            >
              + new
            </button>
          </span>
        </div>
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
          <button
            onClick={() => toggle(category)}
            style={{
              border: 'none',
              background: 'none',
              padding: 0,
              width: '100%',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              cursor: 'pointer',
            }}
          >
            <span className="label">
              {searching || open.has(category) ? '▾' : '▸'} {category}
            </span>
            <span style={{ fontSize: 8, opacity: 0.4 }}>{nodes.length}</span>
          </button>

          {(searching || open.has(category)) && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 6 }}>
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
                <span style={{ display: 'flex', justifyContent: 'space-between', width: '100%' }}>
                  <span>{node.label}</span>
                  {author[node.type] && (
                    <span
                      title="open in the node editor"
                      onClick={(e) => {
                        e.stopPropagation()
                        setEditing(author[node.type].plugin)
                      }}
                      style={{ fontSize: 8, opacity: 0.6, textDecoration: 'underline' }}
                    >
                      {author[node.type].by} · edit
                    </span>
                  )}
                </span>
                <span style={{ fontSize: 8, opacity: 0.4 }}>{node.type}</span>
              </button>
            ))}
          </div>
          )}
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
        drag onto the canvas, or click to place. "+ new" writes your own node.
      </div>

      {editing !== undefined && (
        <NodeEditor initial={editing} onClose={() => setEditing(undefined)} onChanged={refresh} />
      )}
    </aside>
  )
}
