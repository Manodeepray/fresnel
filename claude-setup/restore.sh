#!/usr/bin/env bash
# Copy FRESNEL's Claude Code memory into this machine's per-project memory dir.
# Run from the repo root after cloning:   bash claude-setup/restore.sh
# Claude Code keys project memory by the repo's absolute path, with every
# non-alphanumeric character replaced by '-' (e.g. /home/me/fresnel -> -home-me-fresnel).
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
slug="$(printf '%s' "$root" | sed 's#[^A-Za-z0-9]#-#g')"
dest="${CLAUDE_CONFIG_DIR:-$HOME/.claude}/projects/$slug/memory"
mkdir -p "$dest"
for f in "$root"/claude-setup/memory/*.md; do
  name="$(basename "$f")"
  if [ -e "$dest/$name" ] && ! cmp -s "$f" "$dest/$name"; then
    echo "keep existing (differs): $dest/$name"; continue
  fi
  cp "$f" "$dest/$name"; echo "restored: $dest/$name"
done
echo "done. Memory dir: $dest"
