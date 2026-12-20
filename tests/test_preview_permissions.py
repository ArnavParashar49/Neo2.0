"""macOS grants the signed preview its own permissions. All system APIs here are fakes."""

import plistlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from neo2.core import permissions, preview_check


def test_desktop_entitlements_match_the_features_used_by_the_app():
    bundle = Path(__file__).resolve().parents[1] / "ui" / "src-tauri"
    entitlements = plistlib.loads((bundle / "Entitlements.plist").read_bytes())
    info = plistlib.loads((bundle / "Info.plist").read_bytes())
    for entitlement, reason in (
        ("device.audio-input", "NSMicrophoneUsageDescription"),
        ("device.camera", "NSCameraUsageDescription"),
        ("automation.apple-events", "NSAppleEventsUsageDescription"),
    ):
        assert entitlements["com.apple.security." + entitlement] is True
        assert info[reason].strip()
    assert not entitlements.get("com.apple.security.get-task-allow")


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.setenv("NEO_LAUNCHED_BY_APP", "1")
    monkeypatch.setattr(permissions, "sys", NS(platform="darwin"))
    state = NS(bundle="com.arnav.neo.preview", post=False, ax=False, screen=False, prompts=[])
    apps = NS(runningApplicationWithProcessIdentifier_=lambda pid: NS(bundleIdentifier=lambda: state.bundle))
    monkeypatch.setitem(sys.modules, "AppKit", NS(NSRunningApplication=apps))
    monkeypatch.setitem(sys.modules, "ApplicationServices", NS(
        AXIsProcessTrusted=lambda: state.ax, kAXTrustedCheckOptionPrompt="prompt",
        AXIsProcessTrustedWithOptions=lambda opts: state.prompts.append(("ax", opts)),
    ))
    monkeypatch.setitem(sys.modules, "Quartz", NS(
        CGPreflightPostEventAccess=lambda: state.post,
        CGPreflightScreenCaptureAccess=lambda: state.screen,
        CGRequestScreenCaptureAccess=lambda: state.prompts.append("screen"),
    ))
    return state


def test_preview_name_is_derived_from_the_actual_parent(preview, monkeypatch):
    assert permissions.in_preview()
    preview.bundle = "com.arnav.neo"
    assert not permissions.in_preview()
    monkeypatch.delenv("NEO_LAUNCHED_BY_APP")
    preview.bundle = "com.arnav.neo.preview"
    assert not permissions.in_preview()


def test_realtime_profile_requires_a_desktop_shell_and_release_opt_in(preview, monkeypatch):
    assert permissions.realtime_shell(opt_in=False)
    preview.bundle = "com.arnav.neo"
    assert not permissions.realtime_shell(opt_in=False)
    assert permissions.realtime_shell(opt_in=True)
    assert not permissions.in_preview()
    preview.bundle = "com.example.unrelated"
    assert not permissions.realtime_shell(opt_in=True)
    monkeypatch.delenv("NEO_LAUNCHED_BY_APP")
    preview.bundle = "com.arnav.neo"
    assert not permissions.realtime_shell(opt_in=True)


def test_tell_a_fresh_grant_apart_from_an_obsolete_build(preview):
    assert "remove the old entry" in permissions.preview_ax_help()
    preview.post = True
    assert "reopen NEO Preview" in permissions.preview_ax_help()


def test_the_checker_only_asks_for_an_explicit_missing_permission(preview):
    preview_check._request("status")
    assert preview.prompts == []
    preview_check._request("accessibility")
    assert preview.prompts == [("ax", {"prompt": True})]
    preview.ax = True
    preview_check._request("accessibility")
    preview_check._request("screen")
    preview.screen = True
    preview_check._request("screen")
    assert preview.prompts == [("ax", {"prompt": True}), "screen"]
