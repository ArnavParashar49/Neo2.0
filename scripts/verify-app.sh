#!/usr/bin/env bash
# Inspect an already-built macOS shell without starting it or changing its signature.
set -euo pipefail
distribution=false
if [[ "${1:-}" = --distribution ]]; then distribution=true; shift; fi
if [[ $# -ne 1 || ! -d "$1/Contents/MacOS" ]]; then
  echo "Usage: scripts/verify-app.sh [--distribution] /path/to/NEO.app" >&2
  exit 2
fi
app="$1"
info="$app/Contents/Info.plist"
fail() { echo "NEO verification failed. $1" >&2; exit 1; }
field() { /usr/libexec/PlistBuddy -c "Print :$1" "$info"; }

codesign --verify --strict --deep "$app"
signature="$(codesign -dv --verbose=4 "$app" 2>&1)"
grep -q '^Identifier=com[.]arnav[.]neo$' <<<"$signature" || fail "Unexpected signing identifier."
[[ "$(field CFBundleIdentifier)" = com.arnav.neo ]] || fail "Unexpected application identifier."
[[ "$(field CFBundleExecutable)" = neo-ui && -x "$app/Contents/MacOS/neo-ui" ]] || fail "Missing NEO executable."
lipo "$app/Contents/MacOS/neo-ui" -verify_arch arm64
for key in NSCameraUsageDescription NSMicrophoneUsageDescription NSAppleEventsUsageDescription \
    NSCalendarsUsageDescription NSCalendarsFullAccessUsageDescription NSCalendarsWriteOnlyAccessUsageDescription \
    NSRemindersUsageDescription NSRemindersFullAccessUsageDescription NSContactsUsageDescription; do
  [[ -n "$(field "$key")" ]] || fail "Missing $key."
done
entitlements="$(codesign -d --entitlements - --xml "$app" 2>/dev/null)"
enabled() {
  printf '%s' "$entitlements" | /usr/bin/python3 -I -c '
import plistlib, sys
sys.exit(0 if plistlib.loads(sys.stdin.buffer.read()).get(sys.argv[1]) is True else 1)
' "$1"
}
enabled com.apple.security.device.audio-input || fail "Missing audio-input entitlement."
if [[ "$distribution" = true ]]; then
  grep -q '^Authority=Developer ID Application:' <<<"$signature" || fail "Developer ID Application signature required."
  grep -q '^TeamIdentifier=[A-Z0-9]' <<<"$signature" || fail "No signing team."
  grep -q '^Timestamp=' <<<"$signature" || fail "No secure timestamp."
  grep -q 'flags=.*runtime' <<<"$signature" || fail "Hardened Runtime required."
  if enabled com.apple.security.get-task-allow; then fail "Debug entitlement present."; fi
  enabled com.apple.security.automation.apple-events || fail "Missing Apple Events entitlement."
  enabled com.apple.security.device.camera || fail "Missing camera entitlement."
  xcrun stapler validate "$app"
  spctl --assess --type execute --verbose=4 "$app"
  echo "Distribution checks passed for the macOS shell. Verify the separate Python runtime before shipping."
else
  echo "Local shell checks passed for NEO $(field CFBundleShortVersionString). Distribution checks were not requested."
fi
