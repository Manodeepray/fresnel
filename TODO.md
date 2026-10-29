# TODO — FRESNEL

> `(u)` = you · `(c)` = Claude.
> Phases: `ROADMAP.md` · Contract: `ARCHITECTURE.md` · History: `updates.md`

---

## Current arrangement — reference-implementation pass

Claude builds a complete CPU-only Phase 0 + Phase 1 on branch
`reference/phase0`. You read it, iterate on the design, then rebuild it yourself
from tag `phase0-start` on `main`, diffing against the reference as you go.

- [x] Restructure repo — 140 empty files deleted, `reference/` created (c)
- [x] Scaffolding — `pyproject.toml`, ruff/pytest/mypy, `.venv`, `README.md` (c)
- [x] Tag `phase0-start`, branch `reference/phase0` (c)
- [ ] Phase 0 reference impl — ports, registry, nodes/base, schema, validate, compile (c)
- [ ] Phase 1 reference impl — lib/, six nodes, runtime, CPU nanoGPT end to end (c)
- [ ] Tests — contract, validation, codegen golden, capture, silence (c)
- [ ] Read it, decide what you'd change, tell me (u)
- [ ] Fix `ARCHITECTURE.md` to match whatever the implementation taught us (c)

## Then — your build

- [ ] `git switch main` (at `phase0-start`) and rebuild Phase 0 yourself (u)
- [ ] `git diff main reference/phase0 -- <file>` after each file (u)
- [ ] Skim `timm`'s `@register_model` before `registry.py` (u)
- [ ] Skim ComfyUI's `NODE_CLASS_MAPPINGS` + `INPUT_TYPES` before `nodes/base.py` (u)
- [ ] Read the logit lens blog post before Phase 1 (u)

## Deferred

- [ ] Phase 2 — API + React Flow canvas. Not started; check in before beginning.
- [ ] Resolve `ParamSpec` `required` inconsistency (`ARCHITECTURE.md` §4 vs §7)
- [ ] Open questions — `ARCHITECTURE.md` §12

## Phase 1 is done when

The compiled script trains nanoGPT on CPU, logs to DuckDB, writes logit-lens
artifacts, and pause/resume works from another terminal.
