/**
 * Agent tab: chat with an agent that drives FRESNEL through the same surface
 * you do (graph JSON, compile, launch, the control file). docs/agent.md.
 *
 * The loop runs server-side; this tab only sends messages and approvals and
 * renders the session timeline it streams back. Provider and model are chosen
 * per session from whatever `.env` configures (OpenRouter, OpenAI, Azure, ...).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { api, openAgentStream } from '@/api/client'
import type { AgentConfig, AgentEvent, AgentModel, AgentSession, AgentSessionSummary, Autonomy } from '@/api/types'
import { ErrorLine, inputStyle, Pill } from '@/components/ui'
import { useGraphStore } from '@/store/useGraphStore'
import { useNavStore } from '@/store/useNavStore'

const AUTONOMY_DOC: Record<Autonomy, string> = {
  suggest: 'read-only: the agent can look and explain, never change anything',
  ask: 'edits and runs wait for your approval',
  auto: 'edits apply at once; launch / pause / stop still ask',
}

export function AgentTab() {
  const [config, setConfig] = useState<AgentConfig | null>(null)
  const [sessions, setSessions] = useState<AgentSessionSummary[]>([])
  const [session, setSession] = useState<AgentSession | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Another tab can hand over a drafted request (e.g. Weight-space → "ask the agent").
  const [handoff] = useState(() => useNavStore.getState().take('agent'))
  const [draft, setDraft] = useState(handoff?.prompt ?? '')
  const [note, setNote] = useState('')
  // Defaults for the *next* new session, before one exists.
  const [nextProvider, setNextProvider] = useState('')
  const [nextModel, setNextModel] = useState('')
  const [nextAutonomy, setNextAutonomy] = useState<Autonomy>('ask')
  const [nextProfile, setNextProfile] = useState(handoff?.profile ?? 'general')

  const refreshSessions = useCallback(() => api.agent.sessions().then(setSessions).catch(() => {}), [])

  useEffect(() => {
    api.agent
      .config()
      .then((c) => {
        setConfig(c)
        setNextProvider(c.provider ?? '')
        setNextModel(c.model ?? '')
      })
      .catch((e) => setError(String(e.message ?? e)))
    void refreshSessions()
  }, [refreshSessions])

  const open = useCallback(async (id: string) => {
    setError(null)
    try {
      setSession(await api.agent.get(id))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [])

  // Follow the open session. Events past the ones already loaded arrive as
  // deltas; graph edits are mirrored onto the canvas if it shows that graph.
  const sessionId = session?.id
  const loadedSeq = useRef(0)
  useEffect(() => {
    if (!sessionId) return
    loadedSeq.current = lastSeq(session?.events)
    const close = openAgentStream(sessionId, loadedSeq.current, (msg) => {
      if (msg.type === 'error') return setError(msg.text ?? 'stream error')
      const fresh = msg.events ?? []
      for (const e of fresh) mirrorToCanvas(e)
      setSession((s) =>
        s && s.id === sessionId
          ? {
              ...s,
              status: msg.status ?? s.status,
              busy: msg.busy,
              autonomy: msg.autonomy ?? s.autonomy,
              events: [...s.events, ...fresh.filter((e) => e.seq > lastSeq(s.events))],
            }
          : s,
      )
      if (fresh.length) void refreshSessions()
    })
    return close
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId])

  // The queue (pending call) is not in stream ticks; refetch when we start waiting.
  const status = session?.status
  useEffect(() => {
    if (status !== 'waiting' || !sessionId) return
    void api.agent.get(sessionId).then((s) => setSession((cur) => (cur?.id === s.id ? { ...cur, queue: s.queue } : cur)))
  }, [status, sessionId])

  const send = async () => {
    const text = draft.trim()
    if (!text) return
    setError(null)
    try {
      let s = session
      if (!s) {
        s = await api.agent.create({ autonomy: nextAutonomy, provider: nextProvider, model: nextModel, profile: nextProfile })
        setSession(s)
      }
      await api.agent.send(s.id, text, { graph_id: useGraphStore.getState().graphId })
      setDraft('')
      setSession((cur) => (cur && cur.id === s.id ? { ...cur, status: 'running', busy: true } : cur))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const answer = async (approve: boolean) => {
    if (!session) return
    try {
      await api.agent.approve(session.id, approve, note)
      setNote('')
      setSession({ ...session, status: 'running', busy: true, queue: session.queue.slice(1) })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const configure = async (body: { autonomy?: Autonomy; provider?: string; model?: string }) => {
    if (!session) {
      if (body.autonomy) setNextAutonomy(body.autonomy)
      if (body.provider !== undefined) {
        setNextProvider(body.provider)
        setNextModel(config?.providers.find((p) => p.kind === body.provider)?.model ?? '')
      }
      if (body.model !== undefined) setNextModel(body.model)
      return
    }
    try {
      const s = await api.agent.configure(session.id, body)
      setSession((cur) => (cur ? { ...cur, autonomy: s.autonomy, provider: s.provider, model: s.model } : cur))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const provider = session ? session.provider || config?.provider || '' : nextProvider
  const model = session ? session.model || (config?.providers.find((p) => p.kind === provider)?.model ?? '') : nextModel
  const autonomy = session?.autonomy ?? nextAutonomy
  const working = session?.status === 'running' || !!session?.busy
  const pending = session?.status === 'waiting' ? session.queue[0] : undefined

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '220px 1fr', height: '100%', minHeight: 0 }}>
      {/* sessions */}
      <aside style={{ borderRight: 'var(--border)', padding: 10, overflow: 'auto' }}>
        <button className="btn" style={{ width: '100%', marginBottom: 8 }} onClick={() => setSession(null)}>
          + new session
        </button>
        {sessions.map((s) => (
          <div
            key={s.id}
            onClick={() => void open(s.id)}
            style={{
              padding: '6px 4px',
              borderBottom: '1px solid var(--faint)',
              cursor: 'pointer',
              background: s.id === session?.id ? 'var(--accent-wash)' : undefined,
            }}
          >
            <div style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.title}</div>
            <div className="dim" style={{ fontSize: 9, display: 'flex', gap: 6 }}>
              <span>{s.status}</span>
              {s.profile && s.profile !== 'general' && <span>{s.profile}</span>}
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.model}</span>
              <span
                style={{ marginLeft: 'auto' }}
                title="delete session"
                onClick={(e) => {
                  e.stopPropagation()
                  if (!confirm(`Delete session "${s.title}"?`)) return
                  void api.agent.remove(s.id).then(() => {
                    if (session?.id === s.id) setSession(null)
                    void refreshSessions()
                  })
                }}
              >
                ×
              </span>
            </div>
          </div>
        ))}
        {!sessions.length && <div className="dim" style={{ fontSize: 10 }}>no sessions yet</div>}
      </aside>

      {/* main */}
      <div style={{ display: 'flex', flexDirection: 'column', minHeight: 0 }}>
        <header style={{ display: 'flex', gap: 10, alignItems: 'center', padding: '8px 12px', borderBottom: 'var(--border)', flexWrap: 'wrap' }}>
          <h2 className="serif" style={{ fontSize: 18, marginRight: 8 }}>
            {session?.title ?? 'Agent'}
          </h2>
          {config?.profiles && (
            <select
              className="input"
              value={session?.profile ?? nextProfile}
              disabled={!!session}
              title={
                session
                  ? 'the agent kind is fixed per session; start a new session to change it'
                  : config.profiles.find((p) => p.name === nextProfile)?.description
              }
              onChange={(e) => setNextProfile(e.target.value)}
            >
              {config.profiles.map((p) => (
                <option key={p.name} value={p.name} title={p.description}>
                  {p.name} agent
                </option>
              ))}
            </select>
          )}
          {config && config.configured && (
            <ModelPicker config={config} provider={provider} model={model} onChange={configure} />
          )}
          <span style={{ display: 'flex', gap: 2, marginLeft: 'auto' }}>
            {(config?.autonomy ?? ['suggest', 'ask', 'auto']).map((a) => (
              <button
                key={a}
                className={`btn${a === autonomy ? ' on' : ''}`}
                title={AUTONOMY_DOC[a]}
                onClick={() => void configure({ autonomy: a })}
              >
                {a}
              </button>
            ))}
          </span>
        </header>

        {config && !config.configured && (
          <div className="panel" style={{ margin: 12, padding: 12, fontSize: 11, lineHeight: 1.6 }}>
            <b>No model provider configured.</b> Copy <code>.env.example</code> to <code>.env</code> at the
            repo root, fill in <code>OPENROUTER_API_KEY</code>, <code>OPENAI_API_KEY</code> or the{' '}
            <code>AZURE_OPENAI_*</code> settings, and restart the server.
          </div>
        )}

        <Timeline events={session?.events ?? []} />

        {pending && (
          <div className="panel" style={{ margin: '0 12px 8px', padding: 10, borderColor: 'var(--accent-dk)' }}>
            <div className="label" style={{ marginBottom: 4 }}>
              approval needed · {pending.name}
            </div>
            <CallArgs name={String(pending.name)} args={pending.arguments ?? {}} />
            <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
              <button className="btn primary" onClick={() => void answer(true)}>
                approve
              </button>
              <button className="btn" onClick={() => void answer(false)}>
                reject
              </button>
              <input
                style={{ ...inputStyle, flex: 1 }}
                placeholder="optional note to the agent (why you rejected, what to change)"
                value={note}
                onChange={(e) => setNote(e.target.value)}
              />
            </div>
          </div>
        )}

        <ErrorLine error={error} />
        <div style={{ display: 'flex', gap: 6, padding: '8px 12px', borderTop: 'var(--border)' }}>
          <textarea
            style={{ ...inputStyle, flex: 1, resize: 'vertical', minHeight: 42, fontFamily: 'var(--mono)' }}
            placeholder={
              pending
                ? 'answer the approval above first'
                : 'Ask the agent — e.g. "add a logit lens to this graph and run 200 SFT steps"  (Enter sends, Shift+Enter = newline)'
            }
            value={draft}
            disabled={!!pending || !config?.configured}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                if (!working) void send()
              }
            }}
          />
          <button className="btn primary" disabled={working || !!pending || !draft.trim() || !config?.configured} onClick={() => void send()}>
            {working ? 'working…' : 'send'}
          </button>
        </div>
      </div>
    </div>
  )
}

/** A successful graph edit reloads the canvas if it shows that graph and has no unsaved changes. */
function mirrorToCanvas(e: AgentEvent) {
  if (e.kind !== 'tool_result' || e.data.name !== 'edit_graph' || !e.data.ok) return
  const graphId = (e.data.result as { graph_id?: string } | undefined)?.graph_id
  const g = useGraphStore.getState()
  if (graphId && g.graphId === graphId && !g.dirty) void g.loadGraph(graphId)
}

// -- provider + model -------------------------------------------------------

function ModelPicker({
  config,
  provider,
  model,
  onChange,
}: {
  config: AgentConfig
  provider: string
  model: string
  onChange: (body: { provider?: string; model?: string }) => void
}) {
  const [models, setModels] = useState<AgentModel[]>([])
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [text, setText] = useState(model)
  useEffect(() => {
    setText(model)
  }, [model])

  const load = useCallback(() => {
    if (!provider) return
    setLoading(true)
    setErr(null)
    api.agent
      .models(provider)
      .then(setModels)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false))
  }, [provider])
  useEffect(load, [load])

  const commit = () => {
    if (text.trim() && text.trim() !== model) onChange({ model: text.trim() })
  }
  const listId = `agent-models-${provider}`
  const known = useMemo(() => new Set(models.map((m) => m.id)), [models])

  return (
    <span style={{ display: 'flex', gap: 4, alignItems: 'center', fontSize: 10 }}>
      <select
        style={inputStyle}
        value={provider}
        title="provider (configured in .env)"
        onChange={(e) => onChange({ provider: e.target.value })}
      >
        {config.providers.map((p) => (
          <option key={p.kind} value={p.kind}>
            {p.kind}
          </option>
        ))}
      </select>
      <input
        style={{ ...inputStyle, width: 260 }}
        list={listId}
        value={text}
        placeholder={loading ? 'loading models…' : 'model id'}
        title={err ?? `${models.length} models from ${provider}; type to filter, Enter to use`}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === 'Enter' && commit()}
      />
      <datalist id={listId}>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name !== m.id ? m.name : ''}
            {m.context ? ` · ${Math.round(m.context / 1000)}k` : ''}
          </option>
        ))}
      </datalist>
      <button className="btn" title="reload the model list" onClick={load} disabled={loading}>
        ↻
      </button>
      {models.length > 0 && text && !known.has(text) && <Pill>not in list</Pill>}
      {err && <span style={{ color: 'var(--h-bad)' }} title={err}>list failed</span>}
    </span>
  )
}

// -- timeline ---------------------------------------------------------------

function Timeline({ events }: { events: AgentEvent[] }) {
  const end = useRef<HTMLDivElement>(null)
  // Braces matter: newer browsers return a Promise from scrollIntoView, and an
  // effect's return value is called as its cleanup ("W is not a function").
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [events.length])
  return (
    <div style={{ flex: 1, overflow: 'auto', padding: '12px 16px', display: 'flex', flexDirection: 'column', gap: 6 }}>
      {!events.length && (
        <div className="dim" style={{ fontSize: 11, lineHeight: 1.7, maxWidth: 560 }}>
          The agent can read the node palette, graphs, runs and metrics; edit graphs; and launch, pause or stop runs.
          It uses exactly the surface you do, so everything it does shows up on the Canvas, Training and Runs tabs.
          Messages carry the graph open on the canvas as context.
        </div>
      )}
      {events.map((e) => (
        <EventRow key={e.seq} e={e} />
      ))}
      <div ref={end} />
    </div>
  )
}

function EventRow({ e }: { e: AgentEvent }) {
  const go = useNavStore((s) => s.go)
  switch (e.kind) {
    case 'user':
      return (
        <div style={{ alignSelf: 'flex-end', maxWidth: '75%', border: 'var(--border-l)', background: 'var(--accent-wash)', padding: '6px 10px', fontSize: 12, whiteSpace: 'pre-wrap' }}>
          {asText(e.data.text)}
        </div>
      )
    case 'assistant':
      return <div style={{ maxWidth: '85%', fontSize: 12, lineHeight: 1.6, whiteSpace: 'pre-wrap' }}>{asText(e.data.text)}</div>
    case 'tool_call':
      return (
        <details style={{ fontSize: 10 }}>
          <summary style={{ cursor: 'pointer' }}>
            <span className="dim">→</span> <b>{asText(e.data.name)}</b> <Pill on={e.data.risk !== 'read'}>{e.data.risk}</Pill>
            {e.data.needs_approval && <span className="dim"> · waits for approval</span>}
          </summary>
          <CallArgs name={String(e.data.name)} args={(e.data.arguments ?? {}) as Record<string, unknown>} />
        </details>
      )
    case 'tool_result': {
      const r = e.data.result as Record<string, unknown> | string
      return (
        <details style={{ fontSize: 10 }}>
          <summary style={{ cursor: 'pointer', color: e.data.ok ? undefined : 'var(--h-bad)' }}>
            <span className="dim">←</span> {asText(e.data.name)} {e.data.ok ? 'ok' : 'failed'}
            {e.data.ok && e.data.name === 'edit_graph' && r !== null && typeof r === 'object' && (
              <>
                {' '}
                · {String(r.nodes)} nodes · {Array.isArray(r.problems) ? r.problems.length : 0} problems{' '}
                <a
                  href="#"
                  onClick={(ev) => {
                    ev.preventDefault()
                    void useGraphStore.getState().loadGraph(String(r.graph_id))
                    go('canvas')
                  }}
                >
                  open on canvas
                </a>
              </>
            )}
            {e.data.ok && e.data.name === 'launch_run' && r !== null && typeof r === 'object' && (
              <>
                {' '}
                · run {String(r.run_id)}{' '}
                <a
                  href="#"
                  onClick={(ev) => {
                    ev.preventDefault()
                    go('training', { runId: String(r.run_id) })
                  }}
                >
                  watch in Training
                </a>
              </>
            )}
          </summary>
          <pre style={{ fontSize: 10, maxHeight: 260, overflow: 'auto', background: 'var(--wash)', padding: 6, whiteSpace: 'pre-wrap' }}>
            {typeof r === 'string' ? r : JSON.stringify(r, null, 2)}
          </pre>
        </details>
      )
    }
    case 'approval':
      return (
        <div className="dim" style={{ fontSize: 10 }}>
          you {e.data.approved ? 'approved' : 'rejected'} {asText(e.data.name)}
          {e.data.note ? ` — "${asText(e.data.note)}"` : ''}
        </div>
      )
    case 'error':
      return <div style={{ color: 'var(--h-bad)', fontSize: 11, whiteSpace: 'pre-wrap' }}>{asText(e.data.text)}</div>
    default:
      return <div className="dim" style={{ fontSize: 10 }}>{asText(e.data.text)}</div>
  }
}

/** Tool arguments, with graph edit ops shown one per line instead of raw JSON. */
function CallArgs({ name, args }: { name: string; args: Record<string, unknown> }) {
  if (name === 'edit_graph' && Array.isArray(args.ops)) {
    return (
      <div style={{ fontSize: 10, fontFamily: 'var(--mono)', margin: '4px 0' }}>
        <div className="dim">graph {String(args.graph_id)}</div>
        {(args.ops as Record<string, unknown>[]).map((op, i) => (
          <div key={i}>{describeOp(op)}</div>
        ))}
      </div>
    )
  }
  return (
    <pre style={{ fontSize: 10, background: 'var(--wash)', padding: 6, margin: '4px 0', whiteSpace: 'pre-wrap' }}>
      {JSON.stringify(args, null, 2)}
    </pre>
  )
}

function describeOp(op: Record<string, unknown>): string {
  const pair = (p: unknown) => (Array.isArray(p) ? p.join('.') : String(p))
  switch (op.op) {
    case 'add_node':
      return `+ ${op.id} (${op.type})${op.params && Object.keys(op.params).length ? ' ' + JSON.stringify(op.params) : ''}`
    case 'remove_node':
      return `− ${op.id}`
    case 'set_param':
      return `  ${op.node}.${op.name} = ${op.value === null ? '(default)' : JSON.stringify(op.value)}`
    case 'connect':
      return `  ${pair(op.from)} → ${pair(op.to)}`
    case 'disconnect':
      return `  ${pair(op.from)} ✕ ${pair(op.to)}`
    case 'rename':
      return `  name = ${JSON.stringify(op.name)}`
    default:
      return JSON.stringify(op)
  }
}

/** Anything as display text: a provider may send content as a list of parts. */
function asText(v: unknown): string {
  if (v == null) return ''
  if (typeof v === 'string') return v
  if (Array.isArray(v)) return v.map((p) => (p && typeof p === 'object' && 'text' in p ? asText((p as { text: unknown }).text) : asText(p))).join('')
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

function lastSeq(events: AgentEvent[] | undefined): number {
  return events && events.length ? events[events.length - 1].seq : 0
}
