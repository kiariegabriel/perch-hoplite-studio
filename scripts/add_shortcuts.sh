#!/usr/bin/env bash
# Adds two shell shortcuts for this Studio install to ~/.bashrc:
#   perch_studio         start Studio
#   perch_studio_update  get the latest version (stop Studio first)
#
# Usage (from anywhere):
#   bash ~/repos/perch-hoplite-studio/scripts/add_shortcuts.sh               # laptop / WSL
#   bash ~/repos/perch-hoplite-studio/scripts/add_shortcuts.sh --no-browser  # server or VM
#
# --no-browser: for a machine you reach through an SSH tunnel; Studio then
# does not try to open a browser on the server itself.
# Safe to run again: older perch_studio lines are replaced, not duplicated.
set -euo pipefail

serve_opts=""
case "${1:-}" in
  "") ;;
  --no-browser) serve_opts=" --no-browser" ;;
  *) echo "Unknown option: $1 (use --no-browser or nothing)" >&2; exit 1 ;;
esac

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
studio="$repo/.venv/bin/hoplite-studio"
if [ ! -x "$studio" ]; then
  echo "Studio is not installed in $repo (no .venv/bin/hoplite-studio)." >&2
  echo "Run 'uv sync --locked --extra gpu --extra test' there first." >&2
  exit 1
fi

rc="$HOME/.bashrc"
touch "$rc"
cp "$rc" "$rc.bak-perch-studio"
# Drop earlier versions of these shortcuts (and their comment line).
sed -i -e '/^# Perch Hoplite Studio shortcuts/d' \
       -e '/^alias perch_studio=/d' -e '/^alias perch_studio_update=/d' "$rc"
{
  echo "# Perch Hoplite Studio shortcuts (scripts/add_shortcuts.sh)"
  echo "alias perch_studio='$studio serve$serve_opts'"
  echo "alias perch_studio_update='$studio update'"
} >> "$rc"

echo "Added to $rc (backup: $rc.bak-perch-studio):"
echo "  perch_studio         -> $studio serve$serve_opts"
echo "  perch_studio_update  -> $studio update"
echo "Open a new terminal, or run:  source ~/.bashrc"
