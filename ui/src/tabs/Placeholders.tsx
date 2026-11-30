/**
 * Tabs that exist in the plan but are not built yet. Each says what it will be
 * and which ROADMAP phase builds it, so the shell shows the whole product.
 */

import { Placeholder } from '@/components/ui'

export function WeightSpaceTab() {
  return (
    <Placeholder title="Weight-space">
      Edit weights directly, without training (ROADMAP Phase 9). The edit program is itself a node graph:
      load a direction exported from <b>Inspector → 4 · directions</b>, project it out of or into the matrices
      that write it, then verify with the lens and patching views. Visual target: <code>mockui/wsp.html</code>.
    </Placeholder>
  )
}
