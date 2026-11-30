/**
 * The top-level tab list. Adding a tab = one entry here; `App.tsx` renders
 * whatever this list says. The Canvas tab is special-cased in App only because
 * it owns the graph toolbar (save / eject / run).
 */

import type { ComponentType } from 'react'

import { AgentTab } from './AgentTab'
import { InspectorTab } from './InspectorTab'
import { WeightSpaceTab } from './Placeholders'
import { RunsTab } from './RunsTab'
import { TrainingTab } from './TrainingTab'

export interface TabDef {
  id: string
  label: string
  /** null = rendered by App itself (the canvas). */
  component: ComponentType | null
  placeholder?: boolean
}

export const TABS: TabDef[] = [
  { id: 'canvas', label: 'Canvas', component: null },
  { id: 'training', label: 'Training', component: TrainingTab },
  { id: 'inspector', label: 'Inspector', component: InspectorTab },
  { id: 'weights', label: 'Weight-space', component: WeightSpaceTab, placeholder: true },
  { id: 'runs', label: 'Runs', component: RunsTab },
  { id: 'agent', label: 'Agent', component: AgentTab },
]
