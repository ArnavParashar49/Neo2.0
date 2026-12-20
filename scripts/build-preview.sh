#!/bin/bash
# Build a Finder-launchable test app with its own macOS permission identity.
# It runs the Python code in this checkout and leaves /Applications alone.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ ! -x "$root/.venv/bin/python" || ! -x "$root/ui/node_modules/.bin/tauri" ]]; then
  echo "Set up the checkout's Python environment and UI dependencies first (README.md)." >&2
  exit 1
fi
export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
cd "$root/ui"
app="${CARGO_TARGET_DIR:-$root/ui/src-tauri/target}/debug/bundle/macos/NEO Preview.app"
preview_hash() {
  codesign -dv --verbose=4 "$app" 2>&1 | sed -n 's/^CDHash=//p'
}
previous=$(preview_hash || true)
npm run tauri build -- --debug --bundles app \
  --config '{"productName":"NEO Preview","identifier":"com.arnav.neo.preview"}'
codesign --verify --strict "$app"
if ! codesign -d --entitlements - --xml "$app" 2>/dev/null | "$root/.venv/bin/python" -c '
import plistlib, sys
data = sys.stdin.buffer.read()
sys.exit(0 if data and plistlib.loads(data).get("com.apple.security.device.audio-input") is True else 1)
'; then
  echo "The preview lacks its microphone entitlement. macOS would block the permission prompt." >&2
  exit 1
fi
current=$(preview_hash)
if [[ -z "$current" ]]; then
  echo "Could not read NEO Preview's signing hash." >&2
  exit 1
fi
if [[ -n "$previous" && "$previous" != "$current" ]]; then
  echo 'The signed preview changed. macOS may still show permissions for the previous build.'
  echo 'Quit NEO and run scripts/check-preview-permissions.sh from the checkout before testing.'
fi
printf 'Quit any other copy of NEO, then open %s\n' "$app"
