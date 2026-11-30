---
name: feedback-claude-role
description: As of 2026-11-30 Claude writes FRESNEL's implementation code; the user is learning to code separately and just wants a very good tool
metadata:
  type: feedback
---

**Claude builds FRESNEL, including the implementation code.** This replaces the
earlier rule (2026-10-01) that the user writes all function bodies and Claude
only designs, reviews, and tests.

**Why:** on 2026-11-30 the user said: "I don't really care about learning to code
because I'm doing it separately. What I want is to build a very good tool with
your help." The learning-vehicle purpose and the "rebuild from `phase0-start`"
plan are retired.

**How to apply:** write library, runtime, API, and UI code plus tests. Still push
back on scope and design and name failure modes. The user decides product
direction, and Claude flags changes to the `ARCHITECTURE.md` contract before making
them. Never run training (see [[feedback-coding-restrictions]]). Repo copy:
`CLAUDE.md` §1. Related: [[project-fresnel-direction]].
