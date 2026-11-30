# TODO — FRESNEL

> `(u)` = you · `(c)` = Claude. Claude writes the implementation (`CLAUDE.md` §1).
> Phases: `ROADMAP.md` · Contract: `ARCHITECTURE.md` (§14 = 2026-11-30 amendments) · Docs: `docs/` · History: `updates.md`

## High

- [ ] Review the overnight build: try the 3 example graphs, read `docs/`, iterate (u)
- [ ] Decide branch strategy, then commit the uncommitted work (`reference/phase0` → `main`?) (u)
- [x] Multi-stage training in one graph: `sft → grpo → dpo` as one run (`arith_pipeline.json`, §14.11) (c)
- [ ] Try `examples/graphs/arith_pipeline.json` on the canvas; confirm stage UX (u)
- [ ] HF GPT-2 Inspector adapter (transformers 5.24 now installed) (c)
- [x] Agent v0: tools, loop, sessions, Agent tab; OpenRouter/OpenAI/Azure + model picker (c)
- [ ] Agent harness part 2: tools, skills, profiles, prompt, tests, docs (see updates.md cont. 10) (c)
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
