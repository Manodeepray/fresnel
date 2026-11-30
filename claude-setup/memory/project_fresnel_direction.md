---
name: project-fresnel-direction
description: FRESNEL reframed 2026-10-01 from 22-module interp platform to a node-graph visual IDE for training + interp experiments; narrow v1
metadata:
  node_type: memory
  type: project
  originSessionId: f9a64624-2dcf-46da-b5d9-5a1e46d5ab5d
  modified: 2026-10-01T13:11:42.585Z
---

**FRESNEL** (the project's real name, from `modification.md`; package renamed
`proceduralinterp` → `fresnel`) is a **visual node-graph IDE for training and
interpretability experiments** — ComfyUI/n8n in spirit, for mech interp and live
training runs. Open source, but built first as a personal tool.

**Why the reframe (2026-10-01):** the project had ~340 KB of specification
against ~7 KB of working code — 22 specced modules, ~200 empty placeholder
files, design-complete and code-empty. Two prior attempts showed the same
pattern: the narrowest one (`logits analysis tool`, 4 scripts) was the only one
that produced a working artifact; the ambitious one (`delta weight`) stayed
empty. **Scope was the constraint, not capability.** The user chose
accessibility — "make training and interp research so user-friendly anyone can
use it, and visually see what they're doing" — over the original
spectral/ΔW research framing.

**How to apply:**

- v1 pillars, deliberately narrow: training run controller (pause/resume/
  checkpoint-safe), experiment orchestrator, **one or two** interp tools done
  properly (logit lens first), drag-and-drop canvas for authoring *and*
  visualization. Plus W&B integration and `transformers`-style expandability.
- Explicitly deferred: Kubernetes, prompt optimization, plugin marketplace,
  eval harness, red-teaming, resource manager, 3-tier UI, desktop shell, the
  other 16 modules. The spectral/ΔW/LoRA-intruder research
  (`novlty-of-tracker.md`) is now **one use case to build on the platform**, not
  its purpose.
- **Resist spec bloat.** `reference/specs/` is a reference library, not a
  backlog. Don't write new module specs unless asked. Specs are not progress.
- Push back when scope creeps back toward the platform framing.

Three architecture decisions the user chose and confirmed (details in
`ARCHITECTURE.md`, which is binding):
1. Graph **compiles to readable, ejectable Python** — and codegen is the *only*
   execution path, so UI runs and script runs can't diverge.
2. Training is a **stateful streaming ProcessNode** emitting a step stream and
   accepting control signals; interp tools are ObserverNodes subscribing to it.
3. Nodes are **thin metadata wrappers over real library functions** — the
   load-bearing principle; the library must work with zero UI.

Related: [[feedback_claude_role]].

**Post-v1 vision (added 2026-11-30):** an open-source tool where anyone can train,
run interp, watch interp during training, and add their own interp tools, either
manually, with an in-app agent and sub-agents, or fully automated through an MCP
server ("plugin for Claude"). Agent changes are git-tracked, shown live in a diff
and activity pane, and merged like PRs. Design rule: agents use the same surface
as humans. Written up as `ROADMAP.md` Phases 4–7. The user said a "most important
thing" was still to come; check `updates.md` for whether it was recorded.

**The "main thing" (2026-11-30): weight-space programming (WSP).** Agents analyze
a target model, then write and run scripts that edit its weights directly, with no
training. The edit program is shown as a FRESNEL node graph (probe → capture →
extract direction → locate → edit → evaluate). The UI adds ΔW heatmaps and variance,
a separate metrics area (including agent-written metrics), a scoreboard, and a swarm
view. This is `ROADMAP.md` Phase 9.

**Training breadth (Phase 4):** all of TRL (SFT, DPO, ORPO, KTO, RM, PPO, RLOO,
GRPO, RLVR, RLHF), visualized from dataset to rewards to generations to loss,
with W&B first class.

**Swarms at scale (Phase 10) are NOT in the current plan.** The user is learning
about them. Swarms are distinct from in-agent sub-agents and scale to thousands,
using Hugging Face, "Legion", a GitHub repo, and a "message group repo" (the user's
terms, unclarified). Don't plan or build them until the user brings the design.
