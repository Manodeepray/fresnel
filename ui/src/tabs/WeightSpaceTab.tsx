/**
 * Weight-space tab: change a model by editing its weights with a program.
 *
 * The program is Python with `def edit(ctx)`, written here or by the agent
 * (profile `weight-space`). Nothing about the method is fixed: the runtime
 * runs the program out of process on a copy under a forward-pass budget,
 * recovers ΔW by diffing, and scores base vs edited on held-out problems
 * (fresnel/runtime/wsp.py). Every attempt is kept as a run until discarded.
 *
 * Layout follows mockui/wsp.html: setup + attempts | program + ΔW + compare |
 * scoreboard + replay + actions.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'

import { api } from '@/api/client'
import type { CheckpointRef, WspCompare, WspEdit } from '@/api/types'
import { Bars, ErrorLine, Field, Heatmap, Pill, Section, inputStyle, useAsync } from '@/components/ui'
import { useNavStore } from '@/store/useNavStore'

const area = {
  width: '100%',
  fontFamily: 'var(--mono)',
  fontSize: 10.5,
  lineHeight: 1.55,
  border: 'var(--border-l)',
  background: 'var(--bg)',
  padding: 8,
  resize: 'vertical' as const,
  tabSize: 4,
}

const pct = (v: number | undefined) => (v === undefined ? '–' : `${(v * 100).toFixed(1)}%`)

function delta(e: WspEdit): number | undefined {
  const { base_accuracy: b, edited_accuracy: a } = e.heldout
  return a !== undefined && b !== undefined ? a - b : undefined
}

export function WeightSpaceTab() {
  const go = useNavStore((s) => s.go)
  const [checkpoints, setCheckpoints] = useState<CheckpointRef[]>([])
  const [base, setBase] = useState('')
  const [goal, setGoal] = useState('')
  const [budget, setBudget] = useState(4096)
  const [nEval, setNEval] = useState(200)
  const [code, setCode] = useState('')
  const [parent, setParent] = useState<string | null>(null)
  const [edits, setEdits] = useState<WspEdit[]>([])
  const [selected, setSelected] = useState<WspEdit | null>(null)
  const run = useAsync<WspEdit>()
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(() => api.wsp.list().then(setEdits).catch((e) => setError(String(e.message ?? e))), [])

  useEffect(() => {
    api.inspector
      .checkpoints()
      .then((cs) => {
        setCheckpoints(cs)
        const first = cs.find((c) => !c.run_id.startsWith('wsp-')) ?? cs[0]
        setBase((b) => b || first?.ref || '')
      })
      .catch((e) => setError(String(e.message ?? e)))
    api.wsp
      .template()
      .then((t) => setCode((c) => c || t.code))
      .catch(() => {})
    void refresh()
  }, [refresh])

  const open = useCallback((id: string) => {
    setError(null)
    api.wsp
      .get(id)
      .then(setSelected)
      .catch((e) => setError(String(e.message ?? e)))
  }, [])

  const execute = async () => {
    const out = await run.run(() => api.wsp.run({ base, code, goal, budget, n_eval: nEval, parent }))
    if (out) {
      setSelected(out)
      setParent(out.id)
      void refresh()
    }
  }

  const revise = (e: WspEdit) => {
    if (e.program) setCode(e.program)
    setBase(e.base)
    setGoal(e.goal)
    setParent(e.id)
  }

  const askAgent = () => {
    const prompt =
      `Goal: ${goal || '(describe the behaviour to change)'}\n` +
      `Base checkpoint: ${base}\n` +
      `Edit its weights directly (no training) to reach the goal. Inspect first, then write and ` +
      `iterate edit programs with run_weight_edit; judge only on the held-out score. ` +
      `Forward-pass budget per attempt: ${budget}. Report the attempts and the one you recommend.`
    go('agent', { agent: { profile: 'weight-space', prompt } })
  }

  const setState = async (state: 'accepted' | 'draft') => {
    if (!selected) return
    try {
      await api.wsp.setState(selected.id, state)
      setSelected({ ...selected, state })
      void refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const discard = async () => {
    if (!selected || !confirm(`Discard ${selected.id}? Its edited checkpoint is deleted; the base is untouched.`)) return
    try {
      await api.wsp.discard(selected.id)
      if (parent === selected.id) setParent(null)
      setSelected(null)
      void refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const bases = checkpoints.filter((c) => !c.run_id.startsWith('wsp-') || c.ref === base)
  const accepted = checkpoints.filter((c) => c.run_id.startsWith('wsp-'))

  return (
    <div style={{ display: 'flex', height: '100%', minHeight: 0 }}>
      {/* left: setup + attempts */}
      <div style={{ width: 270, borderRight: 'var(--border)', overflowY: 'auto', padding: 10, flexShrink: 0, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div>
          <div className="serif" style={{ fontSize: 16, fontWeight: 700 }}>
            weight-space
          </div>
          <div style={{ fontSize: 9, opacity: 0.5, lineHeight: 1.5 }}>
            change behaviour by editing weights with a program. you (or the agent) choose the method; FRESNEL meters it
            and scores it on held-out data.
          </div>
        </div>
        <Field label="goal">
          <textarea
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            rows={3}
            placeholder="e.g. fix carry errors without hurting the rest"
            style={{ ...inputStyle, width: '100%', resize: 'vertical' }}
          />
        </Field>
        <Field label="base checkpoint">
          <select value={base} onChange={(e) => setBase(e.target.value)} style={{ ...inputStyle, width: '100%' }}>
            {bases.length === 0 && <option value="">no checkpoints yet: train one first</option>}
            {bases.map((c) => (
              <option key={c.ref} value={c.ref}>
                {c.ref} {c.trainer ? `· ${c.trainer}` : ''}
              </option>
            ))}
            {accepted.length > 0 && (
              <optgroup label="previous edits (stack another edit on top)">
                {accepted.map((c) => (
                  <option key={c.ref} value={c.ref}>
                    {c.ref}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
        </Field>
        <div style={{ display: 'flex', gap: 8 }}>
          <Field label="budget (passes)">
            <input type="number" min={1} value={budget} onChange={(e) => setBudget(Number(e.target.value))} style={{ ...inputStyle, width: 90 }} />
          </Field>
          <Field label="held-out n">
            <input type="number" min={1} value={nEval} onChange={(e) => setNEval(Number(e.target.value))} style={{ ...inputStyle, width: 70 }} />
          </Field>
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button className="btn primary" style={{ flex: 1 }} onClick={askAgent} disabled={!base}>
            ask the agent
          </button>
          <button
            className="btn"
            onClick={() => {
              setParent(null)
              api.wsp.template(goal).then((t) => setCode(t.code)).catch(() => {})
            }}
          >
            template
          </button>
        </div>

        <div className="label" style={{ marginTop: 6 }}>
          attempts ({edits.length})
        </div>
        {edits.length === 0 && <div style={{ fontSize: 10, opacity: 0.45 }}>none yet: run the template, or ask the agent</div>}
        {edits.map((e) => {
          const d = delta(e)
          return (
            <button
              key={e.id}
              onClick={() => open(e.id)}
              className={selected?.id === e.id ? 'btn on' : 'btn'}
              style={{ textAlign: 'left', padding: '4px 6px', display: 'block', width: '100%' }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10 }}>
                <span>{e.id}</span>
                <span style={{ fontSize: 8, opacity: 0.6 }}>
                  {e.author === 'user' ? 'you' : 'agent'}
                  {e.state === 'accepted' ? ' · kept' : ''}
                </span>
              </div>
              <div style={{ fontSize: 8.5, opacity: 0.6, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {e.goal || e.base}
              </div>
              <div style={{ fontSize: 9 }}>
                {!e.ok ? (
                  <span style={{ color: 'var(--h-bad)' }}>{e.result?.kind ?? 'failed'}</span>
                ) : e.heldout.available ? (
                  <span>
                    {pct(e.heldout.base_accuracy)} → {pct(e.heldout.edited_accuracy)}{' '}
                    {d !== undefined && (
                      <b style={{ color: d > 0 ? 'var(--h-good)' : d < 0 ? 'var(--h-bad)' : 'inherit' }}>
                        ({d >= 0 ? '+' : ''}
                        {(d * 100).toFixed(1)})
                      </b>
                    )}
                  </span>
                ) : (
                  <span style={{ opacity: 0.5 }}>no held-out split</span>
                )}
              </div>
            </button>
          )
        })}
      </div>

      {/* center: program + ΔW + compare */}
      <div style={{ flex: 1, minWidth: 0, overflowY: 'auto', padding: 10, display: 'flex', flexDirection: 'column', gap: 10 }}>
        <ErrorLine error={error} />
        <Section
          title={`edit program${parent ? ` · revising ${parent}` : ''}`}
          right={
            <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
              {parent && (
                <button className="btn" onClick={() => setParent(null)}>
                  new chain
                </button>
              )}
              <button className="btn primary" disabled={run.loading || !base || !code.includes('def edit')} onClick={() => void execute()}>
                {run.loading ? 'running…' : 'run edit'}
              </button>
            </div>
          }
        >
          <textarea value={code} onChange={(e) => setCode(e.target.value)} spellCheck={false} rows={20} style={area} />
          <ErrorLine error={run.error} />
        </Section>

        {selected && <AttemptDetail edit={selected} />}
      </div>

      {/* right: scoreboard + replay + actions */}
      <div style={{ width: 320, borderLeft: 'var(--border)', overflowY: 'auto', padding: 10, flexShrink: 0, display: 'flex', flexDirection: 'column', gap: 10 }}>
        {!selected ? (
          <div style={{ fontSize: 10, opacity: 0.5, lineHeight: 1.6 }}>
            run an edit or pick an attempt to see its held-out score, the answers it changed, and keep or discard it.
          </div>
        ) : (
          <>
            <Scoreboard edit={selected} />
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {selected.ok && (
                <button className="btn primary" onClick={() => void setState(selected.state === 'accepted' ? 'draft' : 'accepted')}>
                  {selected.state === 'accepted' ? 'un-keep' : 'keep (accept)'}
                </button>
              )}
              <button className="btn" onClick={() => revise(selected)}>
                revise
              </button>
              {selected.ok && (
                <button className="btn" onClick={() => go('inspector', { checkpoint: `run:${selected.id}/edited` })}>
                  inspector
                </button>
              )}
              <button className="btn" onClick={() => void discard()}>
                discard
              </button>
            </div>
            <Replay edit={selected} />
          </>
        )}
      </div>
    </div>
  )
}

function Scoreboard({ edit }: { edit: WspEdit }) {
  const h = edit.heldout
  const r = edit.result
  const d = delta(edit)
  const row = (k: string, v: React.ReactNode, hint?: string) => (
    <tr>
      <td style={{ opacity: 0.6, paddingRight: 8 }} title={hint}>
        {k}
      </td>
      <td style={{ textAlign: 'right' }}>{v}</td>
    </tr>
  )
  return (
    <Section title="scoreboard" right={<Pill on={edit.state === 'accepted'}>{edit.state === 'accepted' ? 'kept' : 'draft'}</Pill>}>
      <div style={{ fontSize: 9, opacity: 0.55, marginBottom: 6 }}>
        {edit.id} · on {edit.base}
        {edit.parent ? ` · revises ${edit.parent}` : ''}
      </div>
      {!edit.ok && (
        <pre style={{ color: 'var(--h-bad)', fontSize: 9.5, whiteSpace: 'pre-wrap', margin: '0 0 6px' }}>
          {r?.error}
          {r?.traceback ? `\n\n${r.traceback}` : ''}
        </pre>
      )}
      <table style={{ width: '100%', fontSize: 10.5, borderCollapse: 'collapse' }}>
        <tbody>
          {h.available && (
            <>
              {row('held-out accuracy', `${pct(h.base_accuracy)} → ${pct(h.edited_accuracy)}`, 'validation split: the program never sees it')}
              {row(
                'change',
                d === undefined ? '–' : <b style={{ color: d > 0 ? 'var(--h-good)' : d < 0 ? 'var(--h-bad)' : 'inherit' }}>{`${d >= 0 ? '+' : ''}${(d * 100).toFixed(1)} pts`}</b>,
              )}
              {row('answers changed', `${h.changed} / ${h.n}`)}
              {row('KL base → edit', h.kl_base_to_edit?.toFixed(5) ?? '–', 'next-token KL at the answer, mean over held-out prompts')}
            </>
          )}
          {edit.ok && !h.available && row('held-out', 'dataset has no prompts')}
          {row('forward passes', `${r?.passes ?? '–'} / ${r?.budget ?? edit.budget}`)}
          {row('wall time', r?.seconds !== undefined ? `${r.seconds}s` : '–')}
        </tbody>
      </table>
      <div style={{ fontSize: 8.5, opacity: 0.45, marginTop: 6, lineHeight: 1.5 }}>
        tuned on: training-split examples only. scored on: {h.n ?? 0} held-out problems. a change under ~{h.n ? (100 / h.n).toFixed(1) : '–'} pts is noise.
      </div>
    </Section>
  )
}

function Replay({ edit }: { edit: WspEdit }) {
  const rows = edit.heldout.rows ?? []
  const changed = rows.filter((r) => r.base !== r.edited)
  const [all, setAll] = useState(false)
  const shown = (all ? rows : changed).slice(0, 80)
  if (!edit.heldout.available) return null
  return (
    <Section
      title={`replay · ${changed.length} changed`}
      right={
        <button className="btn" onClick={() => setAll(!all)}>
          {all ? 'changed only' : 'all'}
        </button>
      }
    >
      {shown.length === 0 && <div style={{ fontSize: 10, opacity: 0.5 }}>no held-out answer changed</div>}
      <table style={{ width: '100%', fontSize: 10, borderCollapse: 'collapse', fontFamily: 'var(--mono)' }}>
        {shown.length > 0 && (
          <thead>
            <tr style={{ opacity: 0.5, fontSize: 8.5 }}>
              <td>prompt</td>
              <td>want</td>
              <td>base</td>
              <td>edit</td>
            </tr>
          </thead>
        )}
        <tbody>
          {shown.map((r, i) => (
            <tr key={i} style={{ borderTop: 'var(--border-l)' }}>
              <td>{r.prompt}</td>
              <td>{r.expected}</td>
              <td style={{ color: r.base === r.expected ? 'var(--h-good)' : 'var(--h-bad)' }}>{r.base || '∅'}</td>
              <td style={{ color: r.edited === r.expected ? 'var(--h-good)' : 'var(--h-bad)' }}>{r.edited || '∅'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function AttemptDetail({ edit }: { edit: WspEdit }) {
  const w = edit.weights ?? {}
  const notes = edit.result?.notes ?? []
  const report = edit.result?.report
  const heat = w.heatmap
  const cols = useMemo(() => (heat?.data[0] ?? []).map((_, i) => `b${i}`), [heat])
  return (
    <>
      {(notes.length > 0 || (report && Object.keys(report).length > 0)) && (
        <Section title="program notes">
          {notes.map((n, i) => (
            <div key={i} style={{ fontSize: 10.5, lineHeight: 1.6 }}>
              · {n}
            </div>
          ))}
          {report && Object.keys(report).length > 0 && (
            <pre style={{ fontSize: 9.5, opacity: 0.75, whiteSpace: 'pre-wrap', margin: '6px 0 0' }}>{JSON.stringify(report, null, 1).slice(0, 2000)}</pre>
          )}
        </Section>
      )}

      {edit.ok && (
        <Section title="ΔW · what the program changed">
          {(w.matrices ?? []).length === 0 ? (
            <div style={{ fontSize: 10, opacity: 0.5 }}>no weight changed</div>
          ) : (
            <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', alignItems: 'flex-start' }}>
              {heat && heat.rows.length > 0 && (
                <div>
                  <div className="label" style={{ marginBottom: 4 }}>
                    ‖ΔW‖ per column block
                  </div>
                  <Heatmap data={heat.data} rowLabels={heat.rows} colLabels={cols} cell={18} />
                </div>
              )}
              {w.per_layer && (
                <div>
                  <div className="label" style={{ marginBottom: 4 }}>
                    ‖ΔW‖ per layer
                  </div>
                  <Bars values={w.per_layer} labels={w.per_layer.map((_, i) => `L${i}`)} width={200} height={80} />
                </div>
              )}
              <table style={{ fontSize: 10, borderCollapse: 'collapse' }}>
                <thead>
                  <tr style={{ opacity: 0.5, fontSize: 8.5 }}>
                    <td style={{ paddingRight: 10 }}>matrix</td>
                    <td style={{ paddingRight: 10 }}>‖ΔW‖/‖W‖</td>
                    <td style={{ paddingRight: 10 }}>changed</td>
                    <td>rank</td>
                  </tr>
                </thead>
                <tbody>
                  {(w.matrices ?? []).map((m) => (
                    <tr key={m.name}>
                      <td style={{ paddingRight: 10 }}>{m.name}</td>
                      <td style={{ paddingRight: 10 }}>{m.relative.toFixed(4)}</td>
                      <td style={{ paddingRight: 10 }}>{pct(m.frac_changed)}</td>
                      <td>{m.rank ?? '–'}</td>
                    </tr>
                  ))}
                  <tr style={{ borderTop: 'var(--border-l)' }}>
                    <td colSpan={4} style={{ opacity: 0.6, paddingTop: 3 }}>
                      {w.n_changed?.toLocaleString()} of {w.n_params?.toLocaleString()} weights ({((w.frac_changed ?? 0) * 100).toFixed(3)}%)
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
        </Section>
      )}

      {edit.ok && <Compare id={edit.id} />}
    </>
  )
}

function Compare({ id }: { id: string }) {
  const [text, setText] = useState('')
  const cmp = useAsync<WspCompare>()
  useEffect(() => {
    cmp.setData(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])
  const c = cmp.data
  return (
    <Section
      title="compare on a prompt · where the residual stream moved"
      right={
        <div style={{ display: 'flex', gap: 6 }}>
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="12+34=" style={{ ...inputStyle, width: 160 }} />
          <button className="btn" disabled={!text || cmp.loading} onClick={() => void cmp.run(() => api.wsp.compare(id, text))}>
            {cmp.loading ? '…' : 'compare'}
          </button>
        </div>
      }
    >
      <ErrorLine error={cmp.error} />
      {c && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <Heatmap data={c.moved} rowLabels={c.layers} colLabels={c.tokens.map((t) => (t === '\n' ? '⏎' : t))} cell={22} />
          <table style={{ fontSize: 10, fontFamily: 'var(--mono)', borderCollapse: 'collapse' }}>
            <tbody>
              {(
                [
                  ['token', c.tokens],
                  ['base next', c.base_next],
                  ['edited next', c.edited_next],
                ] as const
              ).map(([label, row]) => (
                <tr key={label}>
                  <td style={{ opacity: 0.55, paddingRight: 8 }}>{label}</td>
                  {row.map((t, i) => (
                    <td
                      key={i}
                      style={{
                        width: 22,
                        textAlign: 'center',
                        background: label === 'edited next' && t !== c.base_next[i] ? 'var(--accent-wash)' : 'none',
                      }}
                    >
                      {t === '\n' ? '⏎' : t}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Section>
  )
}
