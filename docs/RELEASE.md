# Release checks on macOS

NEO currently ships as a [source installation](../README.md#install-on-macos) for Apple silicon. The optimized app starts a separate Python runtime under `~/Library/Application Support/NEO/.venv`. NotchHub reads the adjacent `ui` directory. Copying `NEO.app` alone to a clean Mac leaves the core unavailable.

## Build without installing

Use the tools listed in the README. From the repository root, choose a fresh directory outside the source trees.

```bash
stage="$(mktemp -d)/NEO"
scripts/check-release.sh "$stage"
scripts/verify-app.sh "$stage/NEO.app"
```

The first command builds a clean wheel, installs the locked packages into a fresh Python 3.12 environment, checks imports and the bundled whiteboard, runs UI tests and builds an optimized Tauri app with the Cargo lockfile. The output contains `.venv`, `ui` and an ad hoc signed `NEO.app`. The second command repeats the signature, architecture, privacy description and microphone entitlement checks.

The check can download build dependencies. It leaves the installed app and login items in place, requests no permissions, and never launches NEO. Opening the staged app would use the **installed** runtime. [NEO Preview](PREVIEW.md) has its own identity and uses the checkout.

## Install and test an upgrade

Use a dedicated test account. Quit any other copy of NEO and the standalone core first. Run `scripts/install-app.sh` to build, verify, replace and launch the source installation. The installer also prepares Chromium and the optional camera model. Check its output for download failures.

The installer stages each replacement on the same volume as its destination. If a rename fails, it attempts to restore the previous files and reports the recovery directories. Existing keys and settings in `~/.neo` remain in place. Ad hoc builds can require fresh macOS permission grants after a rebuild.

Before tagging a release, check a fresh installation and an upgrade. Confirm the core starts, a typed request works, permission denial is handled, the browser opens, NotchHub displays the current UI and a restart preserves settings. Run the applicable CI suites. Record any untested hardware features separately.

## Public binary distribution

An ad hoc signature is suitable for local development. A downloadable release also needs a way to provision and verify the Python runtime and UI on a clean Mac. Include the dependencies, browser setup and licensing review in the release plan.

For a Developer ID build, sign the final artifacts with the intended team’s Developer ID Application identity, Hardened Runtime and a secure timestamp. Review entitlements for the features being shipped, including camera, microphone and Apple Events. Keep the signing identity and notarization credentials in Keychain. Only an authorized release operator should upload artifacts for notarization. After acceptance, staple the ticket and run the following on the signed shell.

```bash
scripts/verify-app.sh --distribution /path/to/NEO.app
```

This also checks the Developer ID signature, signing team, timestamp, Hardened Runtime, required entitlements, stapled ticket and Gatekeeper assessment. It never submits a build. Verify the signing team against the expected publisher and test the complete installation on a separate Mac before distributing it.
