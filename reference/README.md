# reference/

**This is a reference library, not a backlog.** Nothing in here is a plan of
record. The plan is [`../ROADMAP.md`](../ROADMAP.md); the contract is
[`../ARCHITECTURE.md`](../ARCHITECTURE.md).

This project previously accumulated ~340 KB of specification against ~7 KB of
working code. These documents are kept because they contain real thinking worth
consulting — but treating them as a task list is what stalled the project twice.
Read them when you need an answer to a specific question. Don't work through
them.

## Superseded specs

| File | What's in it |
|---|---|
| `specs/00-19*.md` | 20 detailed module specs from the v2 design phase. Modules 14–19 (inference interp, eval, prompt engineering, session manager, novel analysis, plugins) are all out of v1 scope. |
| `INTERP_TOOL_SPEC.md` | Backend framework spec, 18 modules |
| `interp-analysis-tool.md` | Survey of existing interp tools + 18 proposed novel modules. The survey section is still genuinely useful. |
| `REQUIREMENTS_SPEC.md` | Full UI/UX + stack requirements |
| `gui.md` | UI/UX architecture — three-tier layout, five views, adaptive complexity |
| `PROJECT_STRUCTURE.md` | The old intended file tree. Superseded by `ARCHITECTURE.md` §2. |
| `novlty-of-tracker.md` | Feasibility and novelty analysis of the spectral / ΔW tracking idea. Still the best write-up of that research direction — now a **use case to build on FRESNEL later**, not v1 scope. |

## Superseded code — `old-core/`

Working code from the first implementation pass. It ran end to end once
(nanoGPT training → DuckDB). It is **raw material for `fresnel/lib/`**, not the
new design: the hook logic is reusable, the "attach a Tracker object to your
script" shape is not.

| Path | Worth mining for |
|---|---|
| `proceduralinterp/tracker.py` | Forward + backward hook attach/detach, silent-failure wrapping |
| `proceduralinterp/modules/logit_lens.py` | Logit lens maths — the v1 interp tool |
| `proceduralinterp/modules/{entropy,gradient_flow,param_drift,checkpoint_diff,unembedded}.py` | Later observers |
| `proceduralinterp/storage/logger.py` | DuckDB schema and write path |
| `proceduralinterp/judge/` | LLM-judge criteria loading (out of v1 scope) |
| `api/standalone.py` | DuckDB-only FastAPI app — closest thing to the Phase 2 API |
| `api/db/migrations/001_init.sql` | Postgres schema, if Postgres ever comes back |

Everything here is also in git history from the initial commit. It's kept in
the tree because digging hook logic out of `git show` while porting it is
needless friction.

## Still authoritative

Not in this directory, and deliberately so: `../design1.md` and `../design2.md`
remain the authority on visual design, and `../modification.md` remains the
original source of truth for project intent.
