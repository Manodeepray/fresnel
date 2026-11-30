/**
 * Which top-level tab is showing, plus hand-offs between tabs.
 *
 * Tabs stay independent modules; when one wants to send the user somewhere
 * ("open this checkpoint in the Inspector", "watch this run in Training") it
 * calls `go(tab, intent)` and the target tab reads its intent once. No tab
 * imports another.
 */

import { create } from 'zustand'

export interface NavIntent {
  /** Inspector: preselect this checkpoint ref (`run:<id>/<tag>`). */
  checkpoint?: string
  /** Training: show this run. */
  runId?: string
  /** Agent: start a new session with this profile and a drafted message. */
  agent?: { profile: string; prompt: string }
}

interface NavState {
  page: string
  intent: NavIntent
  go: (page: string, intent?: NavIntent) => void
  /** Read and clear one field of the intent. */
  take: <K extends keyof NavIntent>(key: K) => NavIntent[K]
}

const initial = new URLSearchParams(location.search).get('tab') ?? 'canvas'

export const useNavStore = create<NavState>((set, get) => ({
  page: initial,
  intent: {},
  go: (page, intent = {}) => set({ page, intent: { ...get().intent, ...intent } }),
  take: (key) => {
    const value = get().intent[key]
    if (value !== undefined) set({ intent: { ...get().intent, [key]: undefined } })
    return value
  },
}))
