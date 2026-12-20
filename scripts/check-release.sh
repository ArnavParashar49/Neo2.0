#!/usr/bin/env bash
# Build the same three artifacts as a source install, without touching an installed app,
# user data, login items, permissions, signing identities or Apple's notarization service.
set -euo pipefail
if [[ $# -ne 1 || -z "$1" || -e "$1" || -L "$1" ]]; then
  echo "Usage: scripts/check-release.sh NEW_DIRECTORY" >&2
  exit 2
fi
root="$(cd "$(dirname "$0")/.." && pwd -P)"
export PATH="$HOME/.cargo/bin:/opt/homebrew/opt/rustup/bin:$PATH"
[[ "$(uname -s)" = Darwin && "$(uname -m)" = arm64 ]] || { echo "Requires Apple silicon macOS." >&2; exit 1; }
for tool in node npm cargo uv codesign rsync; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md." >&2; exit 1; }
done
node -e 'if (Number(process.versions.node.split(".")[0]) < 24) process.exit(1)' || {
  echo "Use Node.js 24 or newer for the UI tests." >&2
  exit 1
}
umask 077
mkdir -- "$1"
stage="$(cd "$1" && pwd -P)"
case "$stage/" in
  "$root/neo2/"*|"$root/ui/"*)
    rmdir "$stage"
    echo "Choose a staging directory outside the source trees." >&2
    exit 2 ;;
esac
work="$(mktemp -d "${TMPDIR:-/tmp}/neo-build.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
# Never include checkout credentials, stale build/lib files or the checkout's editable install.
mkdir "$work/src"
cp "$root"/{pyproject.toml,LICENSE,README.md} "$work/src/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.env*' --exclude '.DS_Store' \
    "$root/neo2" "$work/src/"
cd "$work"
uv build --quiet --wheel --out-dir "$work/wheel" "$work/src"
uv venv --quiet --relocatable --python 3.12 "$stage/.venv"
python="$stage/.venv/bin/python"
uv pip install --quiet --python "$python" -r "$root/requirements.lock" "$work"/wheel/*.whl
uv pip check --python "$python"
# -I keeps the checkout and user site off the path. This import never runs the app.
NEO_NO_EFFECTS=1 NEO_VOICE=off NEO_REFLEX=off "$python" -I -B - <<'PY'
import importlib.metadata
from pathlib import Path
import sys
import neo2
import neo2.core.app

package = Path(neo2.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("NEO was imported from outside the staged environment.")
board = package / "core/agent/whiteboard.html"
if not board.is_file() or not board.stat().st_size:
    raise SystemExit("The installed whiteboard is missing or empty.")
if importlib.metadata.version("neo2") != neo2.__version__:
    raise SystemExit("Installed Python package version mismatch.")
PY

# Build in an isolated tree so a failed install cannot disturb a running Preview.
rsync -a --exclude '/src-tauri/target/' --exclude '/src-tauri/gen/' --exclude '/node_modules/' \
    --exclude '/dist/' --exclude '.env*' --exclude '.DS_Store' "$root/ui/" "$work/src/ui/"
cd "$work/src/ui"
export CARGO_TARGET_DIR="$work/target"
npm ci --include=dev --no-audit --no-fund
npm test
npm run tauri build -- --no-sign --ci --bundles app -- --locked
mv dist "$stage/ui"
[[ -s "$stage/ui/index.html" ]] || { echo "Missing NotchHub UI." >&2; exit 1; }
app="$stage/NEO.app"
mv "$CARGO_TARGET_DIR/release/bundle/macos/NEO.app" "$app"
codesign --force --sign - --identifier com.arnav.neo --entitlements src-tauri/Entitlements.plist "$app"
"$root/scripts/verify-app.sh" "$app"
version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")"
[[ "$version" = "$("$python" -I -c 'import neo2; print(neo2.__version__)')" ]] || {
  echo "App and runtime versions differ." >&2
  exit 1
}
printf 'Staged local build in %s. The app uses the installed runtime when opened.\n' "$stage"
