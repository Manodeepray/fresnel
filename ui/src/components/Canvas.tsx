/**
 * The node canvas.
 *
 * React Flow handles pan, zoom, selection and edge dragging; FRESNEL supplies
 * the node renderer, the drop handler, and connection validation.
 *
 * Connection validation is intentionally duplicated here in a weak form: the
 * authoritative rules live in `fresnel/graph/validate.py`, and this only
 * prevents obviously wrong drags so the cursor can refuse a bad drop. Anything
 * it misses is caught server-side a moment later and shown on the node.
 */

import { useCallback, useEffect, useRef } from 'react'
import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Connection,
  type Edge,
  type NodeTypes,
} from '@xyflow/react'

import { useGraphStore } from '@/store/useGraphStore'
import { FresnelNode } from './FresnelNode'

const nodeTypes: NodeTypes = { fresnel: FresnelNode }

function CanvasInner() {
  const wrapper = useRef<HTMLDivElement>(null)
  const { screenToFlowPosition } = useReactFlow()

  const nodes = useGraphStore((s) => s.nodes)
  const edges = useGraphStore((s) => s.edges)
  const descriptors = useGraphStore((s) => s.descriptors)
  const onNodesChange = useGraphStore((s) => s.onNodesChange)
  const onEdgesChange = useGraphStore((s) => s.onEdgesChange)
  const onConnect = useGraphStore((s) => s.onConnect)
  const addNode = useGraphStore((s) => s.addNode)
  const select = useGraphStore((s) => s.select)

  // Ctrl/Cmd+Z undo, Ctrl/Cmd+Shift+Z or Ctrl+Y redo. Ignored while typing in a
  // field, so the browser's own text undo still works there.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return
      const k = e.key.toLowerCase()
      const { undo, redo } = useGraphStore.getState()
      if (k === 'z' && !e.shiftKey) undo()
      else if ((k === 'z' && e.shiftKey) || k === 'y') redo()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // React Flow calls this with either a Connection being dragged or an existing
  // Edge being reconnected, so the parameter has to accept both.
  const isValidConnection = useCallback(
    (connection: Connection | Edge) => {
      if (!connection.source || !connection.target) return false
      if (connection.source === connection.target) return false

      const source = nodes.find((n) => n.id === connection.source)
      const target = nodes.find((n) => n.id === connection.target)
      if (!source || !target) return false

      const outSpec = descriptors[source.data.nodeType]?.outputs[connection.sourceHandle ?? '']
      const inSpec = descriptors[target.data.nodeType]?.inputs[connection.targetHandle ?? '']
      if (!outSpec || !inSpec) return false

      // Exact type match, mirroring the server. No coercion in v1.
      return outSpec.type === inSpec.type
    },
    [nodes, descriptors],
  )

  const onDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault()
      const type = event.dataTransfer.getData('application/fresnel-node')
      if (!type) return
      addNode(
        type,
        screenToFlowPosition({ x: event.clientX, y: event.clientY }),
      )
    },
    [addNode, screenToFlowPosition],
  )

  return (
    <div ref={wrapper} style={{ flex: 1, position: 'relative', minWidth: 0 }}>
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        // Removing a wire: select it (click) and press Delete or Backspace, or
        // double-click it. Both go through onEdgesChange, so undo restores it.
        deleteKeyCode={['Delete', 'Backspace']}
        onEdgeDoubleClick={(_, edge) => onEdgesChange([{ type: 'remove', id: edge.id }])}
        onNodeClick={(_, node) => select(node.id)}
        onPaneClick={() => select(null)}
        onDrop={onDrop}
        onDragOver={(event) => {
          event.preventDefault()
          event.dataTransfer.dropEffect = 'move'
        }}
        fitView
        minZoom={0.2}
        maxZoom={2}
        proOptions={{ hideAttribution: true }}
        defaultEdgeOptions={{ type: 'default', interactionWidth: 24 }}
        style={{ background: 'transparent' }}
      >
        {/* Dots on the 28px module, matching the page grid behind everything
            else so the canvas reads as part of the same surface. */}
        <Background
          variant={BackgroundVariant.Dots}
          gap={28}
          size={1}
          color="rgba(20,20,19,0.16)"
        />
        <Controls
          position="bottom-right"
          showInteractive={false}
          style={{ border: '2px solid var(--char)', background: 'var(--bg)' }}
        />
      </ReactFlow>
      <div
        className="dim"
        style={{ position: 'absolute', left: 10, bottom: 8, fontSize: 9, pointerEvents: 'none' }}
      >
        wire: click + Delete, or double-click, to remove · Ctrl+Z to undo
      </div>

      {nodes.length === 0 && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            pointerEvents: 'none',
            gap: 6,
          }}
        >
          <div className="serif" style={{ fontSize: 19, opacity: 0.22 }}>
            empty canvas
          </div>
          <div style={{ fontSize: 10, opacity: 0.3 }}>
            drag a node from the left, or load the example graph
          </div>
        </div>
      )}
    </div>
  )
}

export function Canvas() {
  return (
    <ReactFlowProvider>
      <CanvasInner />
    </ReactFlowProvider>
  )
}
