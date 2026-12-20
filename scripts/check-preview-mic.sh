#!/bin/bash
# Use NEO Preview's macOS permission identity and a separate diagnostic core.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
app="${CARGO_TARGET_DIR:-$root/ui/src-tauri/target}/debug/bundle/macos/NEO Preview.app"
mode=${1:-listen}
case "$mode" in
  status|authorize|listen) ;;
  *) echo "Usage: scripts/check-preview-mic.sh [status|authorize|listen]" >&2; exit 2 ;;
esac
if [[ ! -d "$app" ]]; then
  echo "Build NEO Preview first with scripts/build-preview.sh." >&2
  exit 1
fi
if pgrep -x neo-ui >/dev/null || lsof -nP -iTCP:8765 -sTCP:LISTEN >/dev/null; then
  echo "Quit the running copy of NEO before the check." >&2
  exit 1
fi
codesign --verify --strict "$app"
if [[ "$mode" == listen ]]; then
  echo "Say “Hey Neo” during the 15-second countdown. Audio stays on this Mac and is discarded."
fi
log="$HOME/.neo/logs/core.log"
seen=0
if [[ -f "$log" ]]; then seen=$(wc -l < "$log"); fi
show_mic_progress() {
  [[ -f "$log" ]] || return 0
  local end
  end=$(wc -l < "$log")
  if (( end < seen )); then seen=0; fi  # Preview rotated the log
  if (( end > seen )); then
    sed -n "$((seen + 1)),$((end))s/^\[mic-check\] //p" "$log"
    seen=$end
  fi
}
open -W --env "NEO_PREVIEW_MIC_CHECK=$mode" --env NEO_VOICE=off \
  --env NEO_WAKE_WORD=false --env HF_HUB_OFFLINE=1 "$app" &
launcher=$!
while kill -0 "$launcher" 2>/dev/null; do
  show_mic_progress
  sleep 0.4
done
wait "$launcher"
show_mic_progress
