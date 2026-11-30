/**
 * Graph editing state.
 *
 * The canvas holds React Flow's own node/edge shapes, and converts to and from
 * the `GraphDoc` wire format at the boundary. Keeping React Flow's types out of
 * the saved document matters: the file on disk is the experiment definition and
 * must not carry a UI library's internals, or upgrading React Flow becomes a
 * data migration.
 */

import { create } from 'zustand'
import type { Edge, Node } from '@xyflow/react'
import { addEdge, applyEdgeChanges, applyNodeChanges } from '@xyflow/react'
import type { EdgeChange, NodeChange, Connection } from '@xyflow/react'

import { api } from '@/api/client'
import type { GraphDoc, NodeDescriptor, Palette, Problem } from '@/api/types'
import { layeredLayout, needsLayout } from './layout'

/** What each React Flow node carries. */
export interface FresnelNodeData extends Record<string, unknown> {
  nodeType: string
  descriptor: NodeDescriptor
  params: Record<string, unknown>
  problems: Problem[]
}

export type FlowNode = Node<FresnelNodeData>

interface GraphState {
  palette: Palette
  descriptors: Record<string, NodeDescriptor>
  paletteLoaded: boolean

  graphId: string
  graphName: string
  nodes: FlowNode[]
  edges: Edge[]
  problems: Problem[]
  selectedNodeId: string | null
  dirty: boolean

  loadPalette: () => Promise<void>
  loadGraph: (id: string) => Promise<void>
  newGraph: () => void

  addNode: (type: string, position: { x: number; y: number }) => void
  removeNode: (id: string) => void
  setParam: (nodeId: string, name: string, value: unknown) => void
  select: (id: string | null) => void
  rename: (name: string) => void

  onNodesChange: (changes: NodeChange<FlowNode>[]) => void
  onEdgesChange: (changes: EdgeChange[]) => void
  onConnect: (connection: Connection) => void

  toDoc: () => GraphDoc
  fromDoc: (doc: GraphDoc) => void
  save: () => Promise<void>
  revalidate: () => Promise<void>

  /** Store the problem list and fan it out onto the nodes it refers to. */
  setProblems: (problems: Problem[]) => void

  /** Undo / redo over graph structure and params (not selection or viewport). */
  past: Snapshot[]
  future: Snapshot[]
  undo: () => void
  redo: () => void
}

interface Snapshot {
  nodes: FlowNode[]
  edges: Edge[]
}

const HISTORY = 100
/**
 * Coalescing: typing "0.0003" into one field is one undo step, not six. A
 * snapshot with the same key within this window replaces nothing -- the first
 * one (state before the burst) is kept.
 */
const COALESCE_MS = 1000
let lastKey = ''
let lastAt = 0

/** The state before an edit, pushed onto `past`. Call *before* mutating. */
function remember(get: () => GraphState, key: string): Partial<GraphState> {
  const now = Date.now()
  const burst = key === lastKey && now - lastAt < COALESCE_MS
  lastKey = key
  lastAt = now
  if (burst) return { future: [] }
  const { nodes, edges, past } = get()
  return { past: [...past.slice(-(HISTORY - 1)), { nodes, edges }], future: [] }
}

let nodeCounter = 0

/** Readable, stable node ids. `train_2` beats a uuid in a diffed graph file. */
function makeNodeId(type: string, existing: FlowNode[]): string {
  const base = type.split('.').pop() ?? 'node'
  const taken = new Set(existing.map((n) => n.id))
  if (!taken.has(base)) return base
  let n = 2
  while (taken.has(`${base}_${n}`)) n += 1
  nodeCounter += 1
  return `${base}_${n}`
}

function newGraphId(): string {
  return `g-${Date.now().toString(36)}`
}

export const useGraphStore = create<GraphState>((set, get) => ({
  palette: {},
  descriptors: {},
  paletteLoaded: false,

  graphId: newGraphId(),
  graphName: 'untitled',
  nodes: [],
  edges: [],
  problems: [],
  selectedNodeId: null,
  dirty: false,
  past: [],
  future: [],

  undo: () => {
    const { past, future, nodes, edges } = get()
    const prev = past[past.length - 1]
    if (!prev) return
    lastKey = ''
    set({ ...prev, past: past.slice(0, -1), future: [{ nodes, edges }, ...future], dirty: true })
    void get().revalidate()
  },

  redo: () => {
    const { past, future, nodes, edges } = get()
    const next = future[0]
    if (!next) return
    lastKey = ''
    set({ ...next, past: [...past, { nodes, edges }], future: future.slice(1), dirty: true })
    void get().revalidate()
  },

  loadPalette: async () => {
    const palette = await api.nodes()
    const descriptors: Record<string, NodeDescriptor> = {}
    for (const group of Object.values(palette)) {
      for (const descriptor of group) descriptors[descriptor.type] = descriptor
    }
    set({ palette, descriptors, paletteLoaded: true })
  },

  loadGraph: async (id) => {
    const doc = await api.graphs.get(id)
    get().fromDoc(doc)
    await get().revalidate()
  },

  newGraph: () =>
    set({
      graphId: newGraphId(),
      graphName: 'untitled',
      nodes: [],
      edges: [],
      problems: [],
      selectedNodeId: null,
      dirty: false,
      past: [],
      future: [],
    }),

  addNode: (type, position) => {
    const descriptor = get().descriptors[type]
    if (!descriptor) return

    const id = makeNodeId(type, get().nodes)
    // Params start empty rather than pre-filled with defaults. The compiler
    // resolves defaults server-side, so an empty object means "unmodified" and
    // the generated script shows only the knobs actually turned.
    const node: FlowNode = {
      id,
      type: 'fresnel',
      position,
      data: { nodeType: type, descriptor, params: {}, problems: [] },
    }
    set({ ...remember(get, 'add'), nodes: [...get().nodes, node], selectedNodeId: id, dirty: true })
    void get().revalidate()
  },

  removeNode: (id) => {
    set({
      ...remember(get, 'remove'),
      nodes: get().nodes.filter((n) => n.id !== id),
      edges: get().edges.filter((e) => e.source !== id && e.target !== id),
      selectedNodeId: get().selectedNodeId === id ? null : get().selectedNodeId,
      dirty: true,
    })
    void get().revalidate()
  },

  setParam: (nodeId, name, value) => {
    set({
      ...remember(get, `param:${nodeId}.${name}`),
      nodes: get().nodes.map((node) =>
        node.id === nodeId
          ? { ...node, data: { ...node.data, params: { ...node.data.params, [name]: value } } }
          : node,
      ),
      dirty: true,
    })
    void get().revalidate()
  },

  select: (id) => set({ selectedNodeId: id }),
  rename: (name) => set({ graphName: name, dirty: true }),

  onNodesChange: (changes) => {
    // Only structural changes are undoable: a drag start (one snapshot per drag)
    // and removals. Selection and measurement changes are not edits.
    const dragStart = changes.some((c) => c.type === 'position' && c.dragging && !get().nodes.find((n) => n.id === c.id)?.dragging)
    const removal = changes.some((c) => c.type === 'remove')
    const edit = dragStart || removal || changes.some((c) => c.type === 'position')
    set({
      ...(dragStart || removal ? remember(get, removal ? 'remove' : 'drag') : {}),
      nodes: applyNodeChanges(changes, get().nodes),
      ...(edit ? { dirty: true } : {}),
    })
  },

  onEdgesChange: (changes) => {
    const removal = changes.some((c) => c.type === 'remove')
    set({
      ...(removal ? remember(get, 'remove-edge') : {}),
      edges: applyEdgeChanges(changes, get().edges),
      ...(removal ? { dirty: true } : {}),
    })
    void get().revalidate()
  },

  onConnect: (connection) => {
    set({ ...remember(get, 'connect'), edges: addEdge({ ...connection, type: 'default' }, get().edges), dirty: true })
    void get().revalidate()
  },

  toDoc: () => {
    const { graphId, graphName, nodes, edges } = get()
    return {
      fresnel_version: '0.1',
      id: graphId,
      name: graphName,
      nodes: nodes.map((node) => ({
        id: node.id,
        type: node.data.nodeType,
        params: node.data.params,
        pos: [Math.round(node.position.x), Math.round(node.position.y)] as [number, number],
      })),
      edges: edges.map((edge) => ({
        from: [edge.source, edge.sourceHandle ?? ''] as [string, string],
        to: [edge.target, edge.targetHandle ?? ''] as [string, string],
      })),
    }
  },

  fromDoc: (loaded) => {
    const { descriptors } = get()
    // Graphs without positions (hand- or agent-written) would pile up at (0, 0).
    const doc = needsLayout(loaded) ? layeredLayout(loaded) : loaded
    set({
      past: [],
      future: [],
      graphId: doc.id,
      graphName: doc.name || 'untitled',
      nodes: doc.nodes.map((node) => ({
        id: node.id,
        type: 'fresnel',
        position: { x: node.pos[0], y: node.pos[1] },
        data: {
          nodeType: node.type,
          descriptor: descriptors[node.type],
          params: node.params ?? {},
          problems: [],
        },
      })),
      edges: doc.edges.map((edge, i) => ({
        id: `e${i}-${edge.from[0]}.${edge.from[1]}-${edge.to[0]}.${edge.to[1]}`,
        source: edge.from[0],
        sourceHandle: edge.from[1],
        target: edge.to[0],
        targetHandle: edge.to[1],
      })),
      problems: [],
      dirty: false,
    })
  },

  save: async () => {
    const { problems } = await api.graphs.save(get().toDoc())
    set({ dirty: false })
    get().setProblems(problems)
  },

  revalidate: async () => {
    // Fired on every edit. Validation lives server-side so there is exactly one
    // implementation of the rules — a second copy in TypeScript would drift and
    // then disagree with the compiler about whether a graph is runnable.
    try {
      const { problems } = await api.graphs.validate(get().toDoc())
      get().setProblems(problems)
    } catch {
      /* a transient API failure should not wipe the canvas */
    }
  },

  setProblems: (problems) => {
    // Fanned out onto nodes here, in one place, so a node component can render
    // its own error state without every component filtering the global list.
    set({
      problems,
      nodes: get().nodes.map((node) => ({
        ...node,
        data: {
          ...node.data,
          problems: problems.filter((p) => p.node_id === node.id),
        },
      })),
    })
  },
}))
