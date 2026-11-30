# Placeholder tabs and adding a tab (`ui/src/tabs/`)

## What it is

No tab is a placeholder any more. **Weight-space** was the last one; it was
built on 2026-12-01 (`ui/src/tabs/WeightSpaceTab.tsx`, see `weight-space.md`)
and `ui/src/tabs/Placeholders.tsx` was deleted. `Placeholder` in
`ui/src/components/ui.tsx` and `TabDef.placeholder` remain for the next tab that
should appear before it is built.

## Why placeholders

They fix the shape of the app (tabs and URLs) without building features ahead
of the plan, which is how this project stalled before.

## How to add a tab

1. `ui/src/tabs/MyTab.tsx` exporting a component (no props).
2. One entry in `TABS` in `ui/src/tabs/registry.ts`: `{ id: 'mine', label: 'Mine', component: MyTab }`.
   `App.tsx` renders the strip from this list, and `?tab=mine` opens it.
   Each tab is wrapped in `ErrorBoundary` (`ui/src/components/ErrorBoundary.tsx`):
   a render error in one tab shows the message, the innermost components and
   top stack frames, and a "try again" button, instead of blanking the whole
   app. Builds ship source maps (`build.sourcemap` in `ui/vite.config.ts`), so
   those frames name real files and lines, even on a remote server.
3. Its endpoints go in a new `api/mine.py` router (see api.md). Its logic goes in `fresnel/`.
4. A `docs/mine.md` (docs rule) and an entry in `docs/README.md`.

To promote a placeholder, swap the component and drop `placeholder: true`.

## Your notes

