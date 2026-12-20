"""Run the existing confined tests under the local Preview's macOS permissions.

One explicit interactive launch, one run. No chat command, tool or websocket
can start it. The normal assistant and its microphone never start in this mode.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

_MODES = ("controls", "cursor", "background", "ab", "ab-resume")


def _ticket(token: str) -> Path:
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("invalid preview run")
    return Path.home() / ".neo" / "selftest" / f".preview-{token}"


def launch(mode: str) -> None:
    from neo2.core.selftest.__main__ import SHELL_MARK, neo_app_ancestor

    if mode not in _MODES or not sys.stdin.isatty() or os.getenv(SHELL_MARK) or neo_app_ancestor():
        raise SystemExit("Run from an interactive terminal with controls, cursor, background, ab or ab-resume.")
    root = Path(__file__).resolve().parents[3]
    app = root / "ui/src-tauri/target/debug/bundle/macos/NEO Preview.app"
    subprocess.run(["codesign", "--verify", "--strict", str(app)], check=True)
    if not subprocess.run(["pgrep", "-x", "neo-ui"], stdout=subprocess.DEVNULL).returncode:
        raise SystemExit("Quit the running copy of NEO before the benchmark.")
    token = secrets.token_hex(16)
    path = _ticket(token)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with path.open("x") as f:
        f.write(mode)
    try:
        print("NEO will test pointer input inside its own window. Move the mouse to stop.", flush=True)
        if mode in ("ab", "ab-resume"):
            print("A/B uses the configured model quota and shares test-window content.", flush=True)
        subprocess.run(["open", "-W", "--env", f"NEO_PREVIEW_BENCHMARK={token}", "--env", "NEO_VOICE=off",
                        "--env", "NEO_WAKE_WORD=false", str(app)], check=True)
        if path.exists():
            raise SystemExit("The signed Preview did not start the benchmark.")
    finally:
        path.unlink(missing_ok=True)


def _previous(folder, plan):
    """Count all attempts, including failures. Never replay recorded words or tool calls."""
    reports = sorted(folder.glob("preview-ab-*.json"))
    if not reports or reports[-1].is_symlink():
        raise ValueError("no previous A/B report")
    rows = json.loads(reports[-1].read_text())["runs"]
    if not 0 < len(rows) < len(plan) or any(
        (row["arm"], row["request"]) != (arm.name, request.key)
        for row, (request, arm) in zip(rows, plan, strict=False)
    ):
        raise ValueError("last A/B report is complete or does not match the benchmark")
    return reports[-1].name, rows


async def _observe(r):
    """Check the real foreground projection without clicking or capturing any pixels."""
    from neo2.core.selftest import controls, layout
    from neo2.core.tools.computer import awareness

    check = controls.Check("preview_context", "Identify both test buttons while listening")
    observer = awareness.ActiveWindow()
    observer.cancel.clear()
    for _ in range(4):
        if r.front_pid() != r.pid:
            return check.skip("the test window is no longer in front")
        await asyncio.to_thread(observer.refresh, observer.cancel, only_pid=r.pid)
        view = observer.view
        if view and all((button := view.at(*r.center(key))) and button.label == label
                        for key, label in (("button_a", layout.BUTTON_A), ("button_b", layout.BUTTON_B))):
            return check.ok("both controls matched the window's own layout")
        await asyncio.sleep(0.1)
    return check.fail("no matching controls in the active window")


async def _background(r):
    """Cover the work window with a second process. Record any activation or leaked key."""
    from neo2.core.agent import grounding, screen_task
    from neo2.core.agent.registry import ToolContext, registry
    from neo2.core.selftest import controls, layout
    from neo2.core.tools.computer import ax, background

    check = controls.Check("background", "Work behind another app without taking focus")
    field = r.center("field")
    await r.tool("click", x=field[0], y=field[1])
    name, pid = await asyncio.to_thread(r.mac.front)
    if pid != r.pid:
        return check.fail("initial focus changed")
    task = grounding.request(f"In {name}, type NEO 49")
    if not task or not task.app:
        return check.fail("missed the named request")
    target = await asyncio.to_thread(background.bind, task.app)
    if not target or target.pid != r.pid or target.wid != r.ready["window"]:
        return check.fail("couldn't uniquely bind the initial window by name")
    r.child.send("cursor_page")
    if not await r.wait_state(lambda s: s.get("page") == "Ready", timeout=3):
        return check.fail("WebKit loading")
    path = r.reader.path.with_name("foreground.jsonl")
    path.touch()
    reader = controls.LogReader(path)
    cover = await asyncio.to_thread(r.mac.launch, path, secrets.token_hex(2).upper())
    try:
        ready, why = await controls._wait_ready(reader, cover, 4)
        if not ready:
            return check.fail(why)
        cover.send("foreground_fixture")
        if not await r.wait_front(lambda p: p == cover.pid):
            return check.fail("second test app couldn't take focus")
        await asyncio.sleep(0.15)
        if ax.click_window_at(*field) != ready["window"]:
            return check.fail("test field isn't covered")
        reader.poll()
        start, other = r.mark(), len(reader.events)
        if not await asyncio.to_thread(target.valid):
            return check.fail("lost the window when it went behind the other app")
        issues = []
        ctx = ToolContext(user_text=task.goal, extras={background.SAVED: target})
        result = await screen_task.run(task, ctx, None, "test")
        if not await r.wait_state(lambda s: s.get("field") == "NEO 49"):
            issues.append(f"typing ({result.text[:95]})")
        with background.using(target):
            observed = await asyncio.to_thread(screen_task._front)
            if not observed or observed.wid != target.wid:
                issues.append("planner target")
            m = r.mark()
            out = await registry().invoke("hotkey", {"keys": layout.MENU_KEYS}, ToolContext(origin="user"))
            if not await r.wait(m, lambda ev: ev.get("ev") == "menu", timeout=0.6):
                issues.append(f"shortcut ({out.text[:60]}, keys={len(r.since(m, 'raw_key_down'))})")
            m = r.mark()
            x, y = r.center("tiny")
            out = await r.tool("click", x=x, y=y)
            if not await r.wait(m, lambda ev: ev.get("ev") == "tiny_down"):
                issues.append("covered click: " + out.text[:90])
            press = await controls._ax_press(r)
            if press.status != "pass":
                issues.append("background AX press")
            for delay in (0, 0.10, 0.25, 0.5):
                if delay:
                    await asyncio.sleep(delay)
                items = await asyncio.to_thread(screen_task._read, observed, "click the button")
                buttons = [e for e in items if e.role == "AXButton" and "Test click" in (e.title, e.value)]
                if buttons:
                    break
            if len(buttons) != 1:
                issues.append(f"WebKit button identification ({len(items)} elements, "
                              f"{sum(e.role == 'AXWebArea' for e in items)} web areas)")
            elif not await asyncio.to_thread(screen_task._valid, observed, buttons[0]):
                issues.append("WebKit verification")
            else:
                out = await r.tool("ax_press", id=buttons[0].id)
                if not await r.wait_state(lambda s: s.get("page") == "Clicked"):
                    issues.append("WebKit press: " + out.text[:75])
        await asyncio.sleep(0.12)
        reader.poll()
        if (r.front_pid() != cover.pid or r.since(start, "focus", active=True)
                or any(ev["ev"] in {"raw_key_down", "raw_key_up", "raw_ldown", "raw_lup"}
                       or ev["ev"] == "focus" and not ev["active"] for ev in reader.events[other:])
                or reader.last("state").get("field") != "My work"):
            issues.append("foreground isolation")
        return check.fail(", ".join(issues)) if issues else check.ok(
            "typing, shortcut, click, AX press and WebKit button stayed in the covered window"
        )
    finally:
        await asyncio.to_thread(cover.stop)


async def _checks(mode: str) -> None:
    from neo2.core.config import settings
    from neo2.core.selftest import agent, controls
    from neo2.core.tools import computer  # noqa: F401 — registers only the controls

    s = settings()
    s.activate_preview()
    s.include_username = False
    s.instructions = s.persona = ""

    def note(line):
        print(f"[preview-test] {line}")

    if mode in {"cursor", "background"}:
        from neo2.core.tools.computer import ax, cursor
        from neo2.core.tools.computer import input as inp

        async def focus(r):
            check = controls.Check("focus", "Focus the test window")
            if r.front_pid() != r.pid:
                await asyncio.to_thread(r.mac.activate, r.pid)
            if not await r.wait_front(lambda pid: pid == r.pid):
                return check.fail("not in front")
            return check.ok("focused")

        async def isolated(r):
            check = controls.Check("isolation", "Check click-through and physical pointer")
            panel = cursor._controller.panel
            if not (panel.window.isVisible() and panel.window.ignoresMouseEvents() and not panel.window.isKeyWindow()):
                return check.fail("cursor not visible or intercepted input")
            if r.watch.pointer_moved():
                return check.fail("physical pointer changed")
            return check.ok("physical pointer unchanged")

        async def webpage(r):
            check = controls.Check("cursor_page", "Click a local WebKit button")
            r.child.send("cursor_page")
            if not await r.wait_state(lambda state: state.get("page") == "Ready", timeout=3):
                return check.fail("test page did not load")
            x, y = r.center("board")
            out = await r.tool("click", x=x, y=y)
            if not await r.wait_state(lambda state: state.get("page") == "Clicked"):
                return check.fail(f"no DOM click received ({out.text})")
            return check.ok("page received the click")

        def status(_reader, writer):
            writer.write(b'{"status":"cursor"}\n')
            writer.close()

        ax.prepare_hit_testing()
        cursor.start()
        try:
            if not cursor._controller:
                raise RuntimeError("cursor overlay unavailable")
            start = inp.mouse_position()
            checks = (focus, controls._click_point, isolated, controls._right_click, controls._double_click,
                      controls._ax_tree, controls._click_id, controls._ax_press, controls._ax_set_value,
                      controls._type_field, controls._scroll, controls._drag_board, webpage)
            if mode == "background":
                checks = (focus, controls._ax_tree, _background)
            async with await asyncio.start_server(status, "127.0.0.1", s.ws_port):
                report = await controls.run(notify=note, checks=checks, check_s=15)
            for c in report.checks:
                note(c.line())
            note(report.summary())
            note(f"Physical cursor unchanged: {start == inp.mouse_position()}")
        finally:
            cursor.stop()
    elif mode == "controls":
        checks = list(controls.CHECKS)
        checks.insert(checks.index(controls._click_id), _observe)
        report = await controls.run(notify=note, checks=tuple(checks))
        if report.checks:
            report.checks.append(controls._feedback(report.checks))
        controls.save(report)
        note(report.summary())
    else:
        from neo2.core.selftest.mac import Mac

        # Same providers, requests and quotas. Only effort and batching change.
        arms = [agent.Arm("baseline", "high", False), agent.Arm("preview", "low", True)]
        previous, rows = "", []
        if mode == "ab-resume":
            previous, rows = _previous(s.data_dir / "selftest", agent.plan(arms, agent.RUNS_PER_ARM))
        # The signed shell checks this port throughout long tests. Serve a
        # status-only endpoint on loopback. No websocket, chat or tool calls.
        def status(_reader, writer):
            writer.write(b'{"status":"benchmark"}\n')
            writer.close()

        async with await asyncio.start_server(status, "127.0.0.1", s.ws_port):
            result = await agent.run(arms=arms, runs=agent.RUNS_PER_ARM, notify=note,
                                     progress=note, step_limit=22, mac=Mac(lifetime_s=480), start_at=len(rows))
        if rows:
            result.report.info["earlier attempts"] = f"{len(rows)} in {previous}"
            result.runs[:0] = rows
        agent.save(result, "preview-ab")
        note(result.report.summary())
        note(agent.verdict(agent.summarize(result.runs), "preview", "baseline"))


def run(token: str) -> None:
    from neo2.core.permissions import in_preview
    from neo2.core.server.shell_link import inherited

    sock = inherited()
    if sock is None or not in_preview():
        raise RuntimeError("Requires NEO Preview")
    with sock:
        sock.settimeout(1)
        try:
            path = _ticket(token)
            if not path.is_file() or path.is_symlink() or time.time() - path.stat().st_mtime > 45:
                return
            mode = path.read_text().strip()
            path.unlink()  # no repeat if the app supervisor relaunches a crashed core
            if mode in _MODES and not os.getenv("NEO_SHELL"):
                asyncio.run(_checks(mode))
        finally:
            sock.sendall(b'{"t":"shell","action":"quit"}\n')
            time.sleep(3)


if __name__ == "__main__":
    launch(sys.argv[1] if len(sys.argv) == 2 else "")
