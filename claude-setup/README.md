# claude-setup: moving FRESNEL's Claude context to a new machine

Claude Code reads three things when it starts in this repo:

| What | Where | Travels with git? |
|---|---|---|
| Project instructions + **current handoff state** | `CLAUDE.md` (see §8) | yes |
| Task list, session history | `TODO.md`, `updates.md` | yes |
| Auto-memory (role, restrictions, direction) | `~/.claude/projects/<path-slug>/memory/` | **no**, so it is copied into `claude-setup/memory/` |

The memory files repeat what CLAUDE.md already says, so restoring them is
optional, but it is a cheap thing to do.

## On the new machine

```bash
git clone https://github.com/Manodeepray/fresnel.git && cd fresnel
git checkout <branch you pushed>          # the work was on reference/phase0

# Python (3.11+). GPU box: install the CUDA torch wheel FIRST, e.g.
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps

# UI (Node 22)
cd ui && npm ci && npm run build && cd ..

# Check
pytest -q && fresnel nodes
python -c "import torch; print(torch.cuda.is_available())"

# Claude memory (optional)
bash claude-setup/restore.sh
```

Then start `claude` in the repo root. A good first prompt:

> Read CLAUDE.md §8 (handoff) and TODO.md, check the tests pass on this
> machine, then continue with the HF GPT-2 Inspector adapter.

To reach the UI from your laptop while it runs on the server, see `docs/remote.md`
(`fresnel serve` + an SSH tunnel, or `--host 0.0.0.0 --token …`).

## Keeping this folder current

When the memory changes, copy it again from
`~/.claude/projects/<path-slug>/memory/`. Nothing in this folder is secret:
no tokens and no credentials. Keep it that way.
