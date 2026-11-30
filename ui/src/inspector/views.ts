/**
 * The Inspector's view registry.
 *
 * Adding a view = write a component taking `ViewProps`, add one entry here.
 * Nothing else in the tab changes. (Same idea as `@register_node` on the
 * backend: the list is the extension point.)
 */

import type { ComponentType } from 'react'

import type { CheckpointRef } from '@/api/types'

import { AttentionView } from './AttentionView'
import { DirectionView } from './DirectionView'
import { LensView } from './LensView'
import { PatchingView } from './PatchingView'
import { WeightsView } from './WeightsView'

export interface ViewProps {
  /** `run:<run_id>/<tag>` — the model every view examines. */
  checkpoint: string
  checkpoints?: CheckpointRef[]
}

export interface InspectorView {
  id: string
  label: string
  /** One line: the question this view answers. */
  question: string
  component: ComponentType<ViewProps>
}

export const VIEWS: InspectorView[] = [
  {
    id: 'lens',
    label: '1 · lens',
    question: 'What does each layer predict?',
    component: LensView,
  },
  {
    id: 'attention',
    label: '2 · attention',
    question: 'Where does each head look, and what kind of head is it?',
    component: AttentionView,
  },
  {
    id: 'patching',
    label: '3 · patching',
    question: 'Which activations cause the answer?',
    component: PatchingView,
  },
  {
    id: 'direction',
    label: '4 · directions',
    question: 'Is a concept a direction, and which weights write it?',
    component: DirectionView,
  },
  {
    id: 'weights',
    label: '5 · weights',
    question: 'What do the matrices look like, and what changed?',
    component: WeightsView,
  },
]
