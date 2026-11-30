# TODO — FRESNEL

> `(u)` = you · `(c)` = Claude. Claude writes the implementation (`CLAUDE.md` §1).
> Phases: `ROADMAP.md` · Contract: `ARCHITECTURE.md` (§14 = 2026-11-30 amendments) · Docs: `docs/` · History: `updates.md`

## High

- [ ] Review the overnight build: try the 3 example graphs, read `docs/`, iterate (u)
- [ ] Decide branch strategy, then commit the uncommitted work (`reference/phase0` → `main`?) (u)
- [ ] Try `examples/graphs/arith_pipeline.json` on the canvas; confirm stage UX (u)
- [ ] HF GPT-2 Inspector adapter (transformers 5.24 now installed) (c)
- [x] Agent v0: tools, loop, sessions, Agent tab; OpenRouter/OpenAI/Azure + model picker (c)
- [x] Agent harness: profiles, skills, eval, datasets, plugins (§14.13, docs/plugins.md) (c)
- [ ] Try the inspect + planner agents (downloads verified: tinyshakespeare, tinystories_1mb) (u)
- [ ] Try the Agent tab in the browser (backend verified live on gpt-4o-mini via OpenRouter; OpenAI key has no credits) (u)

## Medium

- [ ] Phase 4b: `Distill` objective + teacher node (recipe in `docs/objectives.md`) (c)
- [ ] Phase 4: TRL adapter: run real `trl` trainers behind the same node contract (c)
- [ ] `useRunStore.attach`: seed status via `GET /runs/{id}` before the first WS tick (c)
- [ ] Resolve `ParamSpec` `required` inconsistency (`ARCHITECTURE.md` §4 vs §7) (c)
- [ ] Phase 3: `pip install` packaging, "write your own node" guide (c)

## Low / after v1

- [ ] Weight-space tab (Phase 9). Sub-agents / MCP later (u decided)
- [ ] Phase 5 tracking: git commit per run (tags/notes done)
- [ ] GPU path is untested: one smoke run on a CUDA box (u)
- [ ] Phase 10 swarms: parked, not in plan. User researching (u)
