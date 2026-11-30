# UI shell and the Canvas tab (`ui/`)

## What it is

React 19 + TypeScript + Vite. The shell (`ui/src/App.tsx`) is a header with
the tab strip, plus the active tab. The **Canvas** tab is the node editor:
palette on the left, React Flow canvas in the middle, node/run panels on the
right, and New / Save / Eject / Run in the header.

Run it: `cd ui && npm run dev` (port 5173, API on 8000). `?tab=runs` opens a tab directly.

## Why

The canvas is how you *author* an experiment without writing the script, while
the script stays one click away (Eject). Everything you see comes from the
API's descriptors, so adding a node needs no UI code.

## How it works

### Shell and tabs

- `ui/src/tabs/registry.ts`: `TABS`, a list of `{id, label, component, placeholder?}`.
  `App.tsx:145` renders the strip from it. The Canvas stays mounted (hidden)
  when you switch tabs, so the graph and the run stream survive.
- `ui/src/api/client.ts` / `types.ts`: every API call and its types, mirroring
  the Python schemas.
- State: Zustand stores. `useGraphStore` (`ui/src/store/useGraphStore.ts:82`)
  holds nodes/edges/palette/selection and converts to and from graph JSON.
  `useRunStore` (`ui/src/store/useRunStore.ts:35`) holds the attached run, its
  status, and its streamed series.

### Canvas

- `Palette.tsx`: categories from `GET /nodes`; drag or click to place.
- `Canvas.tsx`: React Flow with one node type, `FresnelNode`.
  `isValidConnection` rejects edges between different port types.
- `FresnelNode.tsx`: header, typed handles coloured by `PORT_COLOR`, and a
  param summary.
- `Inspector.tsx` (right panel's **node** tab): param widgets generated from `ParamSpec`.
- Header **open…** lists your graphs plus the bundled examples (SFT, GRPO, DPO, nanoGPT logit lens).

### Running and controlling

- **Run** → `useRunStore.launch(graph)` → `POST /runs` → `attach(runId)`, which
  opens the WebSocket (`useRunStore.ts:58`) and appends each delta to `series`.
- `RunPanel.tsx` (right panel's **run** tab): status, progress, controls,
  paused checkpoint, metric tiles, live charts (`MetricChart.tsx`, canvas 2D),
  the logit-lens panel, logs, and buttons for **run.py** (eject) and **reattach**.
- `RunControls.tsx`: the shared control strip, also used by the Training and
  Runs tabs. Buttons: pause / resume, ckpt, stop →
  `POST /runs/{id}/control`. Enabled only while `isLive(status)` (starting,
  running, paused, stopping). The hint line says commands apply at the next
  step boundary and that pause checkpoints first.
- `EjectModal.tsx`: the run's actual `run.py` (or a preview before running),
  with copy / download.

**Tested in a real browser (2026-11-30):** pause froze the run at step 34 and
wrote `paused.pt`. Resume continued, stop ended at step 145 with `final.pt`,
and eject showed the script that ran.

**Auto-layout (added 2026-11-30).** `pos` is UI-only, so hand-written and
agent-written graphs often omit it, and every node then piles up at (0, 0).
`fromDoc` (`ui/src/store/useGraphStore.ts:268`) calls `needsLayout`, which is
true when any node lacks a position or two nodes share one. In that case
`layeredLayout` (`ui/src/store/layout.ts`) places each node in a column by its
longest dependency path: data and models, then trainers in chain order, then
observers. The layout counts as an unsaved move, so Save writes the positions.

## How to rebuild it

1. A React Flow canvas with one custom node; load the palette from `/nodes`.
2. Graph ⇄ JSON conversion in a store; Save → `PUT /graphs/{id}`.
3. Run → `POST /runs`; a WebSocket client appending series; a canvas-2D chart.
4. Control buttons posting commands; disable when not live.

## How to extend it

- **New port type colour**: `PORT_COLOR` in `FresnelNode.tsx`.
- **New param widget**: the switch on `ParamSpec.kind` in `Inspector.tsx`.
- **New tab**: see placeholder-tabs.md.

## Added 2026-11-30 (evening): search, undo, navigation

- **Removing a wire** (added 2026-11-30, late). Click it so it turns blue, then press
  Delete or Backspace, or double-click it (`deleteKeyCode` and
  `onEdgeDoubleClick` in `ui/src/components/Canvas.tsx:108`). Both go through
  `onEdgesChange`, so Ctrl+Z restores the wire. A hint sits at the canvas's
  bottom-left. Nodes are removed the same way: select, then Delete.

- **Palette search** (`Palette.tsx`): matches category, label, type and doc.
  Enter places the first match, so you can add nodes without the mouse.
- **Undo / redo** (`useGraphStore.ts`): `past` / `future` snapshot stacks of
  `{nodes, edges}`, capped at 100. `remember(get, key)` (`:87`) is called
  *before* each edit: add, remove, connect, edge removal, drag start, and param
  change. Edits with the same key within 1 s coalesce, so typing `0.0003` is one
  step. Selection and viewport aren't undoable. Loading a graph clears history.
  Keys: Ctrl/Cmd+Z, Ctrl/Cmd+Shift+Z or Ctrl+Y. They are ignored while a text
  field has focus, so the field's own undo still works. ↶ / ↷ buttons are in
  the toolbar.
- **`device` params** render as `DeviceSelect` (the server's real devices).
  Choosing the default clears the param. See [device.md](device.md).
- **Tab navigation** moved from App state to `ui/src/store/useNavStore.ts`.
  `go(tab, intent)` switches tabs and leaves a one-shot intent (`checkpoint`,
  `runId`) that the target tab `take`s on mount, so tabs never import each other.

## Added 2026-12-01: drop-down palette, my nodes, node editor

- Palette categories are drop-downs (`ui/src/components/Palette.tsx`), closed
  by default; which ones are open is kept in `localStorage`
  (`fresnel.palette.open`). Typing a search opens every matching category.
- Plugin nodes (agent-written or yours) are tagged and grouped under **my
  nodes**. The palette reloads when the Canvas tab comes back into view, so a
  node the agent just installed shows up; `↻` reloads by hand.
- `+ new` opens the node editor (`NodeEditor.tsx`, see `plugins.md`).

## Your notes

