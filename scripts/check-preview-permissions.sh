#!/bin/bash
# macOS grants rights to the signed app. Running these checks from a terminal would test the terminal.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
app="${CARGO_TARGET_DIR:-$root/ui/src-tauri/target}/debug/bundle/macos/NEO Preview.app"
mode=${1:-status}
case "$mode" in
  status|accessibility|screen) ;;
  *) echo "Usage: scripts/check-preview-permissions.sh [status|accessibility|screen]" >&2; exit 2 ;;
esac
if [[ ! -d "$app" ]]; then
  echo "Run scripts/build-preview.sh first." >&2
  exit 1
fi
if pgrep -x neo-ui >/dev/null || lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null; then
  echo "Quit the running copy of NEO before the check." >&2
  exit 1
fi
codesign --verify --strict "$app"
log="$HOME/.neo/logs/core.log"
start=0
if [[ -f "$log" ]]; then start=$(wc -l < "$log"); fi
open -W --env "NEO_PREVIEW_PERMISSIONS=$mode" --env NEO_VOICE=off --env NEO_WAKE_WORD=false "$app"
if [[ "$mode" != status ]]; then
  # Verify in a fresh process. The one that asked can keep the old result.
  exec "$0" status
fi
result=$(tail -n +$((start + 1)) "$log" | grep '^\[preview\]' | tail -1)
echo "$result"
if [[ "$result" == *"accessibility=False"* ]]; then
  echo "If the switch is already on, remove NEO Preview in Accessibility and add this build again:"
  echo "$app"
fi
[[ "$result" == "[preview] accessibility=True input=True screen=True mic=3" ]]
