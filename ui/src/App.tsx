/**
 * Application shell.
 *
 * A 44px top bar with the tab strip (from `tabs/registry.ts`), then the active
 * tab. The Canvas tab is the three-column layout matching `mockui/`: palette,
 * canvas, and a right column that switches between editing the selected node
 * and watching a live run. The canvas stays mounted (hidden) on other tabs so
 * its viewport survives a tab switch.
 */

import { useCallback, useEffect, useState } from 'react'

import { api } from '@/api/client'
import { Canvas } from '@/components/Canvas'
import { EjectModal } from '@/components/EjectModal'
import { Inspector } from '@/components/Inspector'
import { Palette } from '@/components/Palette'
import { RunPanel } from '@/components/RunPanel'
import { useNavStore } from '@/store/useNavStore'
import { useGraphStore } from '@/store/useGraphStore'
import { TABS } from '@/tabs/registry'
import { ErrorBoundary } from '@/components/ErrorBoundary'
import { isLive, useRunStore } from '@/store/useRunStore'

type RightTab = 'inspector' | 'run'

export function App() {
  const loadPalette = useGraphStore((s) => s.loadPalette)
  const loadGraph = useGraphStore((s) => s.loadGraph)
  const newGraph = useGraphStore((s) => s.newGraph)
  const canUndo = useGraphStore((s) => s.past.length > 0)
  const canRedo = useGraphStore((s) => s.future.length > 0)
  const save = useGraphStore((s) => s.save)
  const rename = useGraphStore((s) => s.rename)
  const toDoc = useGraphStore((s) => s.toDoc)
  const graphName = useGraphStore((s) => s.graphName)
  const problems = useGraphStore((s) => s.problems)
  const dirty = useGraphStore((s) => s.dirty)
  const nodeCount = useGraphStore((s) => s.nodes.length)

  const launch = useRunStore((s) => s.launch)
  const attach = useRunStore((s) => s.attach)
  const detach = useRunStore((s) => s.detach)
  const runId = useRunStore((s) => s.runId)
  const status = useRunStore((s) => s.status)
  const launching = useRunStore((s) => s.launching)

  const [tab, setTab] = useState<RightTab>('inspector')
  const page = useNavStore((s) => s.page)
  const setPage = useNavStore((s) => s.go)
  const [ejecting, setEjecting] = useState(false)
  const [ejectRunId, setEjectRunId] = useState<string | null>(null)
  const [graphs, setGraphs] = useState<{ id: string; name: string }[]>([])
  const [apiUp, setApiUp] = useState<boolean | null>(null)

  useEffect(() => {
    api
      .health()
      .then(() => setApiUp(true))
      .catch(() => setApiUp(false))

    loadPalette()
      .then(async () => {
        const list = await api.graphs.list()
        setGraphs(list.map((g) => ({ id: g.id, name: g.name })))

        // Deep links: ?graph=<id> opens a graph, ?run=<id> attaches to a run.
        // Makes an experiment shareable as a URL, and the palette has to be
        // loaded first so nodes can resolve their descriptors.
        const params = new URLSearchParams(location.search)
        const graphParam = params.get('graph')
        const runParam = params.get('run')
        if (graphParam) await loadGraph(graphParam)
        if (runParam) {
          attach(runParam)
          setTab('run')
        }
      })
      .catch(() => setApiUp(false))

    return () => detach()
  }, [loadPalette, loadGraph, attach, detach])

  const onRun = useCallback(async () => {
    const id = await launch(toDoc())
    if (id) setTab('run')
  }, [launch, toDoc])

  const runnable = nodeCount > 0 && problems.length === 0 && !launching

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      {/* top bar */}
      <header
        style={{
          height: 'var(--topbar-h)',
          borderBottom: 'var(--border-h)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 14px',
          background: 'var(--bg)',
          flexShrink: 0,
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 9, minWidth: 0 }}>
          <span className="serif" style={{ fontSize: 17, fontWeight: 700 }}>
            FRESNEL
          </span>
          <span
            style={{
              fontSize: 8,
              border: 'var(--border-l)',
              padding: '1px 4px',
              opacity: 0.45,
            }}
          >
            v0.1
          </span>
          <span style={{ opacity: 0.2 }}>/</span>
          <input
            value={graphName}
            onChange={(e) => rename(e.target.value)}
            style={{
              border: 'none',
              background: 'none',
              fontSize: 11,
              width: 160,
              outline: 'none',
              borderBottom: '1px solid transparent',
            }}
            onFocus={(e) => {
              e.currentTarget.style.borderBottomColor = 'var(--accent)'
            }}
            onBlur={(e) => {
              e.currentTarget.style.borderBottomColor = 'transparent'
            }}
          />
          {dirty && (
            <span style={{ fontSize: 8, opacity: 0.4 }} title="unsaved changes">
              ●
            </span>
          )}
        </div>

        <nav style={{ display: 'flex', alignSelf: 'stretch', marginRight: 'auto', marginLeft: 12 }}>
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setPage(t.id)}
              style={{
                border: 'none',
                borderLeft: 'var(--border-l)',
                borderRight: t === TABS[TABS.length - 1] ? 'var(--border-l)' : 'none',
                background: page === t.id ? 'var(--char)' : 'none',
                color: page === t.id ? 'var(--bg)' : 'inherit',
                padding: '0 12px',
                fontSize: 9,
                letterSpacing: '0.1em',
                textTransform: 'uppercase',
                opacity: t.placeholder && page !== t.id ? 0.45 : 1,
              }}
              title={t.placeholder ? 'placeholder: not built yet' : undefined}
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div style={{ display: page === 'canvas' ? 'flex' : 'none', alignItems: 'center', gap: 6 }}>
          {problems.length > 0 && (
            <span
              style={{
                fontSize: 9,
                color: 'var(--h-bad)',
                border: '1px solid var(--h-bad)',
                padding: '1px 5px',
              }}
            >
              {problems.length} problem{problems.length === 1 ? '' : 's'}
            </span>
          )}

          <select
            value=""
            onChange={(e) => {
              if (e.target.value) void loadGraph(e.target.value)
            }}
            style={{
              border: 'var(--border-l)',
              background: 'var(--bg)',
              padding: '3px 5px',
              fontSize: 9,
            }}
          >
            <option value="">open…</option>
            {graphs.map((g) => (
              <option key={g.id} value={g.id}>
                {g.name || g.id}
              </option>
            ))}
          </select>

          <button className="btn" disabled={!canUndo} onClick={() => useGraphStore.getState().undo()} title="undo (ctrl+z)">
            ↶
          </button>
          <button className="btn" disabled={!canRedo} onClick={() => useGraphStore.getState().redo()} title="redo (ctrl+shift+z)">
            ↷
          </button>
          <button className="btn" onClick={() => newGraph()}>
            new
          </button>
          <button
            className="btn"
            onClick={() => {
              void save().then(() =>
                api.graphs
                  .list()
                  .then((l) => setGraphs(l.map((g) => ({ id: g.id, name: g.name })))),
              )
            }}
          >
            save
          </button>
          <button
            className="btn"
            onClick={() => {
              setEjectRunId(null)
              setEjecting(true)
            }}
            title="see the Python this graph compiles to"
          >
            eject
          </button>
          <button
            className="btn primary"
            disabled={!runnable}
            onClick={() => void onRun()}
            title={
              problems.length
                ? 'fix the validation problems first'
                : 'compile and launch, detached from this window'
            }
          >
            {launching ? 'launching…' : 'run'}
          </button>

          <span
            title={apiUp === false ? 'api unreachable' : 'api connected'}
            style={{
              width: 8,
              height: 8,
              borderRadius: '50%',
              background:
                apiUp === false
                  ? 'var(--h-bad)'
                  : apiUp
                    ? 'var(--h-good)'
                    : 'var(--dim)',
              flexShrink: 0,
            }}
          />
        </div>
      </header>

      {apiUp === false && (
        <div
          style={{
            background: 'var(--h-bad)',
            color: 'var(--bg)',
            fontSize: 9.5,
            padding: '4px 14px',
            flexShrink: 0,
          }}
        >
          cannot reach the api — start it with:{' '}
          <code>uvicorn api.main:app --port 8000</code>
        </div>
      )}

      {TABS.filter((t) => t.component && t.id === page).map((t) => {
        const Page = t.component!
        return (
          <main key={t.id} style={{ flex: 1, minHeight: 0 }}>
            <ErrorBoundary key={t.id} name={t.label}>
              <Page />
            </ErrorBoundary>
          </main>
        )
      })}

      {/* canvas workspace */}
      <div style={{ display: page === 'canvas' ? 'flex' : 'none', flex: 1, minHeight: 0 }}>
        <Palette active={page === 'canvas'} />
        <Canvas />

        <div
          style={{
            width: 'var(--inspector-w)',
            minWidth: 'var(--inspector-w)',
            borderLeft: 'var(--border-h)',
            display: 'flex',
            flexDirection: 'column',
            background: 'var(--bg)',
            flexShrink: 0,
          }}
        >
          <div style={{ display: 'flex', borderBottom: 'var(--border)', flexShrink: 0 }}>
            {(['inspector', 'run'] as RightTab[]).map((name) => (
              <button
                key={name}
                onClick={() => setTab(name)}
                style={{
                  flex: 1,
                  border: 'none',
                  borderRight: name === 'inspector' ? 'var(--border-l)' : 'none',
                  background: tab === name ? 'var(--char)' : 'none',
                  color: tab === name ? 'var(--bg)' : 'inherit',
                  padding: '6px 0',
                  fontSize: 9,
                  letterSpacing: '0.1em',
                  textTransform: 'uppercase',
                }}
              >
                {name === 'inspector' ? 'node' : name}
                {name === 'run' && isLive(status) && (
                  <span style={{ color: 'var(--h-good)' }}> ●</span>
                )}
              </button>
            ))}
          </div>

          <div style={{ flex: 1, overflowY: 'auto', minHeight: 0 }}>
            {tab === 'inspector' ? <Inspector /> : <RunPanel />}
          </div>

          {runId && (
            <div
              style={{
                borderTop: 'var(--border-l)',
                padding: '5px 10px',
                display: 'flex',
                gap: 5,
                flexShrink: 0,
              }}
            >
              <button
                className="btn"
                style={{ flex: 1 }}
                onClick={() => {
                  setEjectRunId(runId)
                  setEjecting(true)
                }}
                title="the script this run actually executed"
              >
                run.py
              </button>
              <button
                className="btn"
                style={{ flex: 1 }}
                onClick={() => void attach(runId)}
              >
                reattach
              </button>
            </div>
          )}
        </div>
      </div>

      {ejecting && (
        <EjectModal runId={ejectRunId} onClose={() => setEjecting(false)} />
      )}
    </div>
  )
}

