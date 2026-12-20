#!/usr/bin/env bash
# Build and verify the source installation, replace the installed copy, then launch it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE_ID="com.arnav.neo"
DEST="/Applications/NEO.app"
LSREG=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
AGENT="$HOME/Library/LaunchAgents/$BUNDLE_ID.plist"

RUNTIME="$HOME/Library/Application Support/NEO"
mkdir -p "$RUNTIME"
work="$(mktemp -d "$RUNTIME/.install.XXXXXXXX")"
app_work=""
preserve=false
cleanup() {
  if [[ "$preserve" = true ]]; then
    printf 'Installation interrupted. Recovery files remain in %s and %s.\n' "$work" "$app_work" >&2
    return
  fi
  rm -rf "$work"
  if [[ -n "$app_work" ]]; then rm -rf "$app_work"; fi
}
trap cleanup EXIT

echo "→ staging a verified build before replacing NEO"
stage="$work/next"
"$ROOT/scripts/check-release.sh" "$stage"
app_work="$(mktemp -d /Applications/.neo-install.XXXXXXXX)"
ditto "$stage/NEO.app" "$app_work/NEO.app"
"$ROOT/scripts/verify-app.sh" "$app_work/NEO.app"
# Playwright's browser binaries are separate from the Python wheel.
echo "→ checking Chromium for NEO's browser"
"$stage/.venv/bin/python" -I -m playwright install chromium || {
  echo "  ! Browser controls will be unavailable until Chromium is installed." >&2
  printf '  Run %q -m playwright install chromium to retry.\n' "$RUNTIME/.venv/bin/python" >&2
}
mkdir -p "$HOME/.neo" && chmod 700 "$HOME/.neo"
if [ ! -f "$HOME/.neo/.env" ] && [ -f "$ROOT/.env" ]; then
  install -m 600 "$ROOT/.env" "$HOME/.neo/.env"
  echo "  copied your keys to ~/.neo/.env (edit them there)"
fi
[ -f "$HOME/.neo/.env" ] || [ -f "$HOME/.neo/api_keys.json" ] ||
  echo "  ! no API keys yet: once NEO.app starts, open its menu's Brains & Keys… (or put GEMINI_API_KEY=… in ~/.neo/.env; see README)"
# The camera's object boxes: YOLOE-26s (Ultralytics, AGPL-3.0: THIRD_PARTY_NOTICES.md), a Core ML model
# in ~/.neo/models. Made here once from Ultralytics' weights (40 MB, checked by size and SHA-256) by
# scripts/get_yoloe.py, in a throwaway environment of its own (a minute or two, ~1 GB of memory);
# never inside NEO's runtime. A failure never stops the install: the camera then draws no boxes.
YOLOE="$HOME/.neo/models/yoloe-26s-pf.mlpackage"
if [ ! -f "$YOLOE/Manifest.json" ]; then
  echo "→ making the camera's object detector (YOLOE-26s, once)"
  mkdir -p "$HOME/.neo/models"
  uv run --quiet --no-project --python 3.12 \
      --with ultralytics==8.4.165 --with coremltools==9.0 --with numpy==2.3.5 \
      --with torch==2.14.0 --with torchvision==0.29.0 \
      "$ROOT/scripts/get_yoloe.py" --out "$HOME/.neo/models" --yes \
    || echo "  ! couldn't make it now: no object boxes on the camera until it's made (README: The camera)"
fi

echo "→ installing"
# Stop only the installed copy. Give its core time to save its session.
process='^/Applications/NEO[.]app/Contents/MacOS/neo-ui([[:space:]]|$)'
core='/Library/Application Support/NEO/[.]venv/bin/python -u -m neo2?([[:space:]]|$)'
user_id="$(id -u)"
launchctl bootout "gui/$user_id/$BUNDLE_ID" 2>/dev/null || true
pkill -TERM -u "$user_id" -f "$process" 2>/dev/null || true
still_running() { pgrep -u "$user_id" -f "$process|$core" >/dev/null; }
for _ in $(seq 1 40); do still_running || break; sleep 0.5; done
if still_running; then
  echo "Quit NEO and try again. The existing installation is unchanged." >&2
  exit 1
fi

# A clean runtime also removes obsolete packages left behind by older versions.
# Move the app on its own volume, even when the home directory is on another disk.
preserve=true
/usr/bin/python3 -I -B "$ROOT/scripts/install_stage.py" "$stage" "$app_work" "$RUNTIME" "$DEST"
"$LSREG" -f "$DEST"

echo "→ starting"
if [ -f "$AGENT" ]; then
  # The LaunchAgent may have been written by a build copy in target/. Keep login startup pointed
  # at the installed bundle.
  /usr/libexec/PlistBuddy -c "Set :ProgramArguments:0 $DEST/Contents/MacOS/neo-ui" "$AGENT"
  launchctl bootstrap "gui/$(id -u)" "$AGENT"
else
  # Through LaunchServices, not as this shell's child: macOS then asks for Accessibility, Screen
  # Recording and the microphone on NEO.app's behalf, not the Terminal's that ran this script.
  open "$DEST"
fi
preserve=false
echo "macOS may ask for permissions again after a local rebuild."
echo "NEO $(defaults read "$DEST/Contents/Info" CFBundleShortVersionString) installed. Look for the dotted orb in the menu bar."
