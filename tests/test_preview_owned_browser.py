"""Browser identity is proved over the launcher connection and the kernel, without opening a browser."""
from __future__ import annotations

import asyncio
import os

import pytest

from neo2.core import runtime
from neo2.core.config import settings
from neo2.core.decide import media
from neo2.core.tools.computer import ax, focus, owned_browser

CORE = os.getpid()
HOST, DRIVER, BROWSER, RENDERER, OTHER = range(CORE + 10, CORE + 15)


class Processes:
    """A local proc_pidinfo stand-in. All children have the same responsible process."""

    def __init__(self):
        self.parent = {BROWSER: DRIVER, RENDERER: BROWSER, DRIVER: CORE, OTHER: DRIVER}
        self.micros = 321
        self.status = 2
        self.uid = os.getuid()
        self.partial = False

    def proc_pidinfo(self, pid, flavor, arg, buf, size):
        assert flavor == focus._PROC_PIDTBSDINFO
        if pid not in self.parent:
            return -1
        info = buf._obj
        info.pbi_pid, info.pbi_ppid = pid, self.parent[pid]
        info.pbi_uid = self.uid
        info.pbi_status = self.status
        info.pbi_start_tvsec, info.pbi_start_tvusec = 12345, self.micros
        return size - int(self.partial)


class Browser:
    def __init__(self, pid=BROWSER):
        self.contexts = []
        self.connected = True
        self.callback = None
        self.processes = [{"type": "renderer", "id": RENDERER}, {"type": "browser", "id": pid}]
        self.calls = []

    def is_connected(self):
        return self.connected

    def once(self, event, callback):
        assert event == "disconnected"
        self.callback = callback

    def disconnect(self):
        self.connected = False
        self.callback(self)

    async def new_browser_cdp_session(self):
        self.calls.append("session")
        return self

    async def send(self, name):
        self.calls.append(name)
        return {"processInfo": self.processes}

    async def detach(self):
        self.calls.append("detach")


@pytest.fixture(autouse=True)
def processes(monkeypatch):
    table = Processes()
    owned_browser.revoke()
    monkeypatch.setattr(settings(), "_realtime_preview", True)
    monkeypatch.setattr(focus, "_proclib", lambda: table)
    monkeypatch.setattr(media, "_self_family", lambda: {CORE, HOST})
    monkeypatch.setattr(media, "responsible_pid", lambda pid: HOST)
    monkeypatch.setattr(ax, "app_names", lambda pid: {"Public viewer"})
    yield table
    owned_browser.revoke()


@pytest.mark.asyncio
async def test_only_the_browser_itself_is_distinct_from_neo(monkeypatch):
    browser = Browser()
    assert ax.is_neo(BROWSER, "Public viewer")
    assert await owned_browser.register(browser)
    assert browser.calls == ["session", "SystemInfo.getProcessInfo", "detach"]
    assert not await asyncio.to_thread(ax.is_neo, BROWSER, "Public viewer")
    assert all(ax.is_neo(pid, "Public viewer") for pid in (CORE, HOST, DRIVER, RENDERER, OTHER))
    assert ax.is_neo(BROWSER, "Neo") and ax.is_neo(BROWSER, "NEO-UI")
    assert not ax.is_neo(BROWSER, "Different title")
    ax.refuse_off_limits(BROWSER)
    with pytest.raises(ax.OffLimits):
        ax.refuse_off_limits(RENDERER)
    monkeypatch.setattr(media, "_self_family", lambda: {CORE, HOST, BROWSER})
    assert ax.is_neo(BROWSER)


@pytest.mark.asyncio
async def test_existing_protected_target_policy_still_applies(monkeypatch):
    assert await owned_browser.register(Browser())
    monkeypatch.setattr(settings(), "protected_apps", ["Public viewer"])
    assert ax.is_neo(BROWSER)
    with pytest.raises(ax.OffLimits):
        ax.refuse_off_limits(BROWSER)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["disconnect", "shutdown", "reuse", "exited", "reparented", "disabled", "unreadable", "zombie"])
async def test_identity_is_revoked_permanently(processes, monkeypatch, kind):
    browser = Browser()
    assert await owned_browser.register(browser)
    if kind == "disconnect":
        browser.disconnect()
    elif kind == "shutdown":
        owned_browser.revoke(browser)
    elif kind == "reuse":
        processes.micros += 1
    elif kind == "exited":
        del processes.parent[BROWSER]
    elif kind == "zombie":
        processes.status = 5
    elif kind == "reparented":
        processes.parent[BROWSER] = HOST
    elif kind == "disabled":
        monkeypatch.setattr(settings(), "_realtime_preview", False)
    else:
        processes.partial = True
    assert ax.is_neo(BROWSER)
    browser.connected = True
    monkeypatch.setattr(settings(), "_realtime_preview", True)
    monkeypatch.setattr(focus, "_proclib", Processes)
    assert ax.is_neo(BROWSER)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [
    "normal", "embedded", "already open", "disconnected", "no kernel", "short read", "unrelated",
    "other user", "missing", "duplicate", "string pid", "host", "core", "invalid", "no CDP",
])
async def test_an_unverified_browser_never_disables_protection(processes, monkeypatch, kind):
    browser = Browser()
    if kind == "normal":
        monkeypatch.setattr(settings(), "_realtime_preview", False)
    elif kind == "embedded":
        monkeypatch.setattr(runtime, "library_bound", lambda: True)
    elif kind == "already open":
        browser.contexts.append(object())
    elif kind == "disconnected":
        browser.connected = False
    elif kind == "no kernel":
        monkeypatch.setattr(focus, "_proclib", lambda: None)
    elif kind == "short read":
        processes.partial = True
    elif kind == "unrelated":
        processes.parent[DRIVER] = HOST
    elif kind == "other user":
        processes.uid += 1
    elif kind == "missing":
        browser.processes.pop()
    elif kind == "duplicate":
        browser.processes.append({"type": "browser", "id": OTHER})
    elif kind == "no CDP":
        monkeypatch.setattr(browser, "new_browser_cdp_session", None)
    else:
        browser.processes[-1]["id"] = {"string pid": str(BROWSER), "host": HOST, "core": CORE, "invalid": -1}[kind]
    assert not await owned_browser.register(browser)
    assert ax.is_neo(BROWSER)
    if browser.calls:
        assert browser.calls[-1] == "detach"


@pytest.mark.asyncio
async def test_late_disconnect_cannot_revoke_a_new_browser():
    previous, current = Browser(), Browser(OTHER)
    assert await owned_browser.register(previous)
    assert await owned_browser.register(current)
    previous.disconnect()
    owned_browser.revoke(previous)
    assert ax.is_neo(BROWSER) and not ax.is_neo(OTHER)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["shutdown", "disconnected", "pid reuse", "cancel", "new launch"])
async def test_inflight_identity_check_cannot_restore_a_stale_pid(processes, interrupt):
    browser = Browser()
    started, proceed = asyncio.Event(), asyncio.Event()

    async def detach():
        started.set()
        await proceed.wait()

    browser.detach = detach
    task = asyncio.create_task(owned_browser.register(browser))
    await asyncio.wait_for(started.wait(), .2)
    assert ax.is_neo(BROWSER)
    if interrupt == "shutdown":
        owned_browser.revoke(browser)
    elif interrupt == "disconnected":
        browser.disconnect()
    elif interrupt == "pid reuse":
        processes.micros += 1
    elif interrupt == "new launch":
        assert await owned_browser.register(Browser(OTHER))
    else:
        task.cancel()
    proceed.set()
    if interrupt == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert not await task
    assert ax.is_neo(BROWSER)
    assert ax.is_neo(OTHER) == (interrupt != "new launch")
