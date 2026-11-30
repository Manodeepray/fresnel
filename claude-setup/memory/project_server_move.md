---
name: project-server-move
description: 2026-11-30 the user moved FRESNEL work to another machine (server); handoff lives in CLAUDE.md §8 and claude-setup/
metadata:
  node_type: memory
  type: project
  originSessionId: 89fe7701-48db-43c9-a681-c90433ad6693
  modified: 2026-11-30T15:11:55.434Z
---

On 2026-11-30 the user stopped mid-task, before the GPT-2 download, to continue
FRESNEL in a Claude session on another machine (a server). They will push this
repo to GitHub and clone it there.

**Why:** they want to work from the server, which presumably has the GPU (see
`docs/remote.md`).

**How to apply:** the handoff state is in `CLAUDE.md` §8 ("Current state &
handoff"), and memory copies are in `claude-setup/memory/` with
`claude-setup/restore.sh`. Once the new session has picked up, trim §8 and keep
the next steps in `TODO.md`. Related: [[feedback-coding-restrictions]],
[[project-fresnel-direction]].
