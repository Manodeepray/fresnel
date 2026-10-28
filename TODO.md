# TODO — FRESNEL

> Active tasks only. `(u)` = user writes · `(c)` = Claude writes.
> Contract: `ARCHITECTURE.md`. History: `updates.md`.

---

## High — the contract (no ML code; buildable without a GPU)

- [x] Rewrite `CLAUDE.md` — role contract, reframed scope (c)
- [x] Write `ARCHITECTURE.md` — binding v1 design (c)
- [ ] Repo restructure — rename pkg to `fresnel`, delete ~200 empty files, `system-design/` → `reference/specs/` (c, needs go-ahead)
- [ ] `fresnel/graph/ports.py` — `PortType`, `PortSpec`, `ParamSpec` (u)
- [ ] `fresnel/registry.py` — `@register_node`, `get_node`, `palette()` (u)
- [ ] `fresnel/nodes/base.py` — `Node`, `TransformNode`, `ProcessNode`, `ObserverNode`, `Capture`, default `emit` (u)
- [ ] Contract tests — parameterized over the registry (c)
- [ ] `fresnel/graph/schema.py` + `validate.py` — all 8 rejection cases (u)
- [ ] `fresnel/graph/compile.py` — `EmitContext`, `Emission`, `compile_graph` (u)
- [ ] Codegen golden tests (c)

## Medium — make it run

- [ ] `fresnel/lib/` — port `tracker.py` hook logic + `logit_lens.py` into real library fns (u)
- [ ] The six v1 nodes (`ARCHITECTURE.md` §10) (u)
- [ ] `fresnel/runtime/` — `events.py`, `control.py`, `storage.py` (u)
- [ ] Overhead + capture + silence tests (c)
- [ ] `api/` — graph CRUD, run launch, WS event stream (u)

## Low — the canvas

- [ ] Add React Flow; canvas palette driven by `GET /nodes` (u)
- [ ] Live viz panel: loss + logit-lens grid (u)
- [ ] Eject button → show `run.py` (u)

## Open questions (`ARCHITECTURE.md` §12)

- [ ] Decide: comparison/branching representation — leaning outside the graph
- [ ] Decide: multi-GPU placement — leaning launch config
