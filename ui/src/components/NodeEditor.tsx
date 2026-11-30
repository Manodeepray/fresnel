/**
 * The node editor: write, test and install a plugin node by hand.
 *
 * The human side of the agent's `write_node` tool. Both go through the same
 * `POST /plugins` → `fresnel.runtime.plugins.install`: the module is imported
 * and checked in a subprocess, its test runs, and only then is it installed
 * under `<home>/plugins/` and added to the palette. Nodes the agent wrote are
 * listed here too, so they can be read, edited, kept or deleted.
 */

import { useCallback, useEffect, useState } from 'react'

import { api } from '@/api/client'
import type { PluginInfo } from '@/api/types'

interface Props {
  /** Open this plugin first; omitted = a new node from the template. */
  initial?: string | null
  onClose: () => void
  /** Called after an install or delete, so the palette reloads. */
  onChanged: () => void
}

const NAME = /^[a-z][a-z0-9_]{1,40}$/

const area = {
  width: '100%',
  fontFamily: 'var(--mono)',
  fontSize: 10.5,
  lineHeight: 1.6,
  border: 'var(--border-l)',
  background: 'var(--bg)',
  padding: 8,
  resize: 'vertical' as const,
  tabSize: 4,
}

export function NodeEditor({ initial, onClose, onChanged }: Props) {
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [selected, setSelected] = useState<string | null>(initial ?? null)
  const [name, setName] = useState(initial ?? 'my_node')
  const [code, setCode] = useState('')
  const [test, setTest] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null)

  const refresh = useCallback(() => {
    api.plugins.list().then(setPlugins).catch(() => setPlugins([]))
  }, [])

  const fail = (e: unknown) => setStatus({ ok: false, text: e instanceof Error ? e.message : String(e) })

  const open = useCallback((plugin: string | null) => {
    setStatus(null)
    setSelected(plugin)
    const load = plugin ? api.plugins.get(plugin) : api.plugins.template('my_node')
    load
      .then((src) => {
        setName(src.name)
        setCode(src.code)
        setTest(src.test_code)
      })
      .catch(fail)
  }, [])

  useEffect(() => {
    refresh()
    open(initial ?? null)
  }, [refresh, open, initial])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const install = async () => {
    setBusy('testing & installing…')
    setStatus(null)
    try {
      const out = await api.plugins.install({ name, code, test_code: test })
      const what = [...out.nodes, ...out.inspect_functions].join(', ') || 'nothing'
      setStatus({
        ok: true,
        text: `${out.replaced ? 'replaced' : 'installed'} ${name}: ${what}${out.test_output ? `\n\n${out.test_output}` : ''}`,
      })
      setSelected(name)
      refresh()
      onChanged()
    } catch (e) {
      fail(e)
    } finally {
      setBusy(null)
    }
  }

  const remove = async () => {
    if (!selected || !confirm(`Delete plugin ${selected}? Graphs using its nodes stop validating.`)) return
    setBusy('deleting…')
    try {
      await api.plugins.remove(selected)
      refresh()
      onChanged()
      open(null)
    } catch (e) {
      fail(e)
    } finally {
      setBusy(null)
    }
  }

  const exists = plugins.some((p) => p.name === name)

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
        padding: 28,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          border: 'var(--border-h)',
          background: 'var(--bg)',
          boxShadow: '8px 8px 0 var(--char)',
          width: 'min(1100px, 100%)',
          height: '100%',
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
              node editor
            </div>
            <div style={{ fontSize: 9, opacity: 0.4 }}>
              a python module with a library function + a node class; tested out of process before it joins the palette
            </div>
          </div>
          <button className="btn primary" onClick={onClose}>
            close
          </button>
        </div>

        <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
          {/* saved plugins */}
          <div style={{ width: 210, borderRight: 'var(--border-l)', overflowY: 'auto', padding: 10, flexShrink: 0 }}>
            <button className={`btn${selected === null ? ' on' : ''}`} style={{ width: '100%' }} onClick={() => open(null)}>
              + new from template
            </button>
            <div className="label" style={{ margin: '12px 0 6px' }}>
              saved nodes ({plugins.length})
            </div>
            {plugins.length === 0 && <div style={{ fontSize: 10, opacity: 0.4 }}>none yet: write one, or ask the agent</div>}
            {plugins.map((p) => (
              <button
                key={p.name}
                onClick={() => open(p.name)}
                className={selected === p.name ? 'btn on' : 'btn'}
                style={{ width: '100%', textAlign: 'left', marginBottom: 4, display: 'block', padding: '4px 6px' }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10 }}>
                  <span>{p.name}</span>
                  <span style={{ fontSize: 8, opacity: 0.55 }}>{p.author === 'user' ? 'you' : 'agent'}</span>
                </div>
                <div style={{ fontSize: 8, opacity: 0.5 }}>
                  {p.error ? <span style={{ color: 'var(--h-bad)' }}>load error</span> : `${p.nodes.length} node · ${p.inspect_functions.length} inspect`}
                </div>
              </button>
            ))}
          </div>

          {/* editor */}
          <div style={{ flex: 1, minWidth: 0, overflowY: 'auto', padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 10 }}>
              <span className="label">module</span>
              <span className="dim">fresnel_plugins.</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                style={{ border: 'var(--border-l)', background: 'var(--bg)', padding: '3px 5px', fontSize: 10, width: 200 }}
              />
              {!NAME.test(name) && <span style={{ color: 'var(--h-bad)' }}>lower_snake_case, 2–41 chars</span>}
              {NAME.test(name) && exists && selected !== name && (
                <span style={{ color: 'var(--h-high)' }}>installing will replace the saved {name}</span>
              )}
              <span style={{ flex: 1 }} />
              {selected && (
                <button className="btn" disabled={!!busy} onClick={remove}>
                  delete
                </button>
              )}
              <button className="btn primary" disabled={!!busy || !NAME.test(name) || !code.trim()} onClick={install}>
                {busy ?? 'test & install'}
              </button>
            </div>

            {plugins.find((p) => p.name === selected)?.error && (
              <pre style={{ color: 'var(--h-bad)', fontSize: 10, whiteSpace: 'pre-wrap' }}>
                {plugins.find((p) => p.name === selected)?.error}
              </pre>
            )}

            <div className="label">code · {name}.py</div>
            <textarea value={code} onChange={(e) => setCode(e.target.value)} spellCheck={false} rows={22} style={area} />
            <div className="label">test · test_{name}.py (pytest; import from fresnel_plugins.{name})</div>
            <textarea value={test} onChange={(e) => setTest(e.target.value)} spellCheck={false} rows={8} style={area} />

            {status && (
              <pre
                style={{
                  whiteSpace: 'pre-wrap',
                  fontSize: 10,
                  border: 'var(--border-l)',
                  padding: 8,
                  color: status.ok ? 'inherit' : 'var(--h-bad)',
                  background: status.ok ? 'var(--accent-wash)' : 'none',
                }}
              >
                {status.text}
              </pre>
            )}
          </div>
        </div>

        <div style={{ borderTop: 'var(--border-l)', padding: '6px 12px', fontSize: 8.5, opacity: 0.4, lineHeight: 1.6 }}>
          saved under .fresnel/plugins/ (agent-written nodes too). nodes are thin: the function does the work, the class
          only declares ports and params. add inspect_* functions to analyse any checkpoint. docs/plugins.md
        </div>
      </div>
    </div>
  )
}
