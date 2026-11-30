# FRESNEL (formerly ProceduralInterp) — Persistent Memory

## Start here
- [Claude's role](feedback_claude_role.md) — since 2026-11-30 **Claude writes the implementation** (user learns coding elsewhere). Read first.
- [Project direction](project_fresnel_direction.md) — node-graph visual IDE; narrow v1; post-v1: TRL training breadth, agent/MCP/git-tracking, weight-space programming (ROADMAP 4–9); swarms parked (10); resist spec bloat.
- [Coding restrictions](feedback_coding_restrictions.md) — never run training/GPU; tests + CPU smokes OK; ask before network/destructive; ~70% context cap.
- [Server move](project_server_move.md) — 2026-11-30 work moved to another machine; handoff in CLAUDE.md §8 + `claude-setup/`.

## Authoritative in-repo docs (prefer these over memory)
- `CLAUDE.md` — role (§1), TODO + session-log rules, stack, invariants, commands, code map
- `ROADMAP.md` — phases 0–3 (v1) and 4–10 (TRL, agent layer, WSP; swarms parked)
- `ARCHITECTURE.md` — **binding** v1 contract: ports, node kinds, graph schema, codegen, runtime, test strategy, build order
- `TODO.md` — active tasks · `updates.md` — session history
- `modification.md` — raw scope notes, original source of truth for intent
- `reference/specs/` — 20 old module specs. Reference library, **not a backlog**.

## Project rules (always do)
- Append a session entry to `updates.md` at the end of **every** session, newest at top. Never skip.
- Keep `TODO.md` short (≤30 lines), checkbox list, active tasks only, tag `(user)` / `(claude)`.

## Stable design decisions
- Palette `#FAF9F5` bg · `#141413` charcoal borders · `#a2bffe` pastel blue accent
- Fonts: Lora (serif headers/reports) + JetBrains Mono (data/code)
- Frontend: React 19 + TS + Vite + **React Flow** (node canvas) + Canvas 2D (live charts) + D3 + Zustand. Three.js deferred.
- Backend: FastAPI + PyTorch native hooks + DuckDB (metrics). Redis/Postgres/Celery optional — **zero-infra default**.
- Invariants: every intervention (incl. pause) checkpoints first · hook failures are silent, never crash training · library fully usable without the UI · FRESNEL orchestrates TransformerLens/SAELens/Captum, doesn't replace them

## Prior art in this repo
- `mockui/` ~4,000 lines — static HTML prototype, the visual target
- `logits analysis tool/` — narrow, **actually worked** (1.2 GB real GPT-2 logprobs + rendered 3D volume). Pattern to emulate.
- `delta weight/` — ambitious, stayed empty. Pattern to avoid.
- Old core (`tracker.py`, `storage/logger.py`, 6 interp modules, `api/standalone.py`, React charts, `nanogpt_tracking.py`) — **raw material for `fresnel/lib/`**, not the new design. Was run end-to-end once (populated `nanogpt_interp.duckdb`).
