/**
 * Automatic layout for graphs that arrive without usable node positions.
 *
 * `pos` is UI-only (ARCHITECTURE: it never affects compilation), so a graph
 * written by hand, by a script or by an agent often leaves it out, and every
 * node then lands on (0, 0) in one pile. `needsLayout` detects that and
 * `layeredLayout` places nodes left to right by dependency depth: data and
 * models first, trainers after them in chain order, observers last.
 */
import type { GraphDoc } from '@/api/types'

const COL = 320
const ROW = 170
const ORIGIN = { x: 60, y: 40 }

/** True when positions are missing or two nodes share one spot. */
export function needsLayout(doc: GraphDoc): boolean {
  const seen = new Set<string>()
  for (const node of doc.nodes) {
    if (!Array.isArray(node.pos) || node.pos.length !== 2) return true
    const key = `${node.pos[0]},${node.pos[1]}`
    if (seen.has(key)) return true
    seen.add(key)
  }
  return false
}

/** `doc` with every node placed in a column by its longest path from a source. */
export function layeredLayout(doc: GraphDoc): GraphDoc {
  const parents = new Map<string, string[]>(doc.nodes.map((n) => [n.id, []]))
  for (const edge of doc.edges) parents.get(edge.to[0])?.push(edge.from[0])

  const depth = new Map<string, number>()
  const visiting = new Set<string>()
  const depthOf = (id: string): number => {
    const known = depth.get(id)
    if (known !== undefined) return known
    if (visiting.has(id)) return 0 // a cycle; validation reports it
    visiting.add(id)
    const d = Math.max(-1, ...(parents.get(id) ?? []).map(depthOf)) + 1
    visiting.delete(id)
    depth.set(id, d)
    return d
  }

  const rows = new Map<number, number>()
  const nodes = doc.nodes.map((node) => {
    const col = depthOf(node.id)
    const row = rows.get(col) ?? 0
    rows.set(col, row + 1)
    return { ...node, pos: [ORIGIN.x + col * COL, ORIGIN.y + row * ROW] as [number, number] }
  })
  return { ...doc, nodes }
}
