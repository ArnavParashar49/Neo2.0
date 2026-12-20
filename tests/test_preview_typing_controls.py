"""Offline typing practice fixtures. Only the display labels describe the durations."""
import asyncio
import os
from unittest.mock import AsyncMock

import pytest

from neo2.core.agent import typing_controls as controls


@pytest.mark.parametrize(("label", "expected"), [
    ("Run a 30-second typing test", 30),
    ("30sec", 30),
    ("1 minute Test", 60),
    ("Two minutes", 120),
    ("Practice for 1.5 min", 90),
    ("00:45", 45),
    ("3 min (180s)", 180),
    ("30 seconds or one minute", None),
    ("1-2 min", None),
    ("-30 seconds", None),
    ("30s and 10min", None),
    ("50 milliseconds", None),
    ("3:60", None),
    ("0s", None),
    ("181s", None),
    ("Test 2", None),
])
def test_exact_duration(label, expected):
    assert controls.duration(label) == expected


@pytest.mark.parametrize(("visible", "expected"), [
    ("Test complete\n124 WPM\nAccuracy 99.5 %", "124 WPM, 99.5% accuracy."),
    ("Results WPM: 143 98% accuracy", "143 WPM, 98% accuracy."),
    ("Results\nTyping speed 1,111 words per minute\nAccuracy: 100%", "1,111 WPM, 100% accuracy."),
    ("Gross Speed\n87 WPM × Accuracy\n97% = Net Speed\n84 WPM\nAverage 40 WPM",
     "84 net WPM, 87 gross WPM, 97% accuracy."),
    ("Results Raw WPM: 123 Net WPM: 114 Accuracy 93%", "114 net WPM, 123 gross WPM, 93% accuracy."),
    ("371 WPM Typing Speed × 93 % 5 typos Accuracy = 345 WPM Net Speed\nRecommended: 50 WPM",
     "345 net WPM, 93% accuracy."),
    ("Speed result: 125 WPM 99% (1 mistake) Accuracy. Goal: 140 WPM", "125 WPM, 99% accuracy."),
    ("Results: Target speed 80 WPM. Recommended: 45 WPM", None),
    ("Results 88 WPM, 99 WPM", None),
    ("Average speed 45 WPM", None),
    ("Results 50% discount", None),
    ("Results 0 WPM 0% Accuracy", "0 WPM, 0% accuracy."),
    ("WPM 143 ACC 99% raw 149", "143 WPM, 149 raw WPM, 99% accuracy."),
    ("wpm\n240\nacc.\n94.5%\nraw\n246\ncharacters\n531/1/0/0\ntime 24s",
     "240 WPM, 246 raw WPM, 94.5% accuracy."),
    ("Time left 0:45 WPM 95 ACC 83%", None),
    ("Timer: 25 WPM 88 ACC 91%", None),
    ("Time 0 WPM 87 ACC: 99% raw 103", "87 WPM, 103 raw WPM, 99% accuracy."),
    ("00:15 WPM: 72 ACC 91% raw 84", "72 WPM, 84 raw WPM, 91% accuracy."),
    ("55 WPM 96% ACC", "55 WPM, 96% accuracy."),
    ("Time 10 20 40 80 WPM 440 ACC 98% Raw 449", "440 WPM, 449 raw WPM, 98% accuracy."),
    ("time 10 20 40 80 wpm Infinite acc 99% invalid (speed) raw 815",
     "The site marked the test invalid. It displayed 815 raw WPM and 99% accuracy."),
    ("Score 160 WPM. Test disqualified.", "The site marked the test invalid."),
    ("Speed result WPM ∞", "No valid WPM score was displayed."),
])
def test_measured_scores_only(visible, expected):
    assert controls._score(visible) == expected


class Group:
    def __init__(self, items):
        self.items = items

    async def count(self):
        return len(self.items)

    def nth(self, index):
        return self.items[index]

    async def evaluate_all(self, _):
        return self.items

    def or_(self, other):
        return Group(self.items + other.items)

    async def is_visible(self):
        return bool(self.items)

    async def is_enabled(self):
        return True


class Exercise:
    def __init__(self):
        self.duration = [["2 minutes", "a", True, False], ["45 Seconds", "b", False, False]]
        self.difficulty = [["Easy", "45s", True, False], ["Hard", "2m", False, False]]
        self.fields = [self.difficulty, self.duration]
        self.buttons = ["Start Typing Test", "Start Again", "Share Results", "Start a Subscription"]
        self.text = ""
        self.pills = []
        self.timers = []

    async def count(self):
        return 1

    def locator(self, selector):
        if selector == controls._DIAL:
            return Pills(self)
        assert selector == "select:visible"
        return Group(self.fields)

    def get_by_role(self, role, *, name):
        return Group([b for b in self.buttons if role == "button" and name.search(b)])

    async def inner_text(self):
        return self.text

    async def evaluate(self, expr):
        assert expr == controls._CARDS
        return []


class Pills:
    def __init__(self, root):
        self.root = root

    async def evaluate_all(self, _):
        return self.root.pills, self.root.timers

    def nth(self, index):
        return Group([self.root.pills[index][1]])


class Tab:
    def __init__(self):
        self.page = self
        self.mouse = AsyncMock()
        self.main = Exercise()
        self.actions = []
        self.overlay = []

    def get_by_role(self, role, *, name=None):
        if role == "dialog":
            return Group([])
        if name is not None:
            return self.main.get_by_role(role, name=name).or_(Group(
                [b for b in self.overlay if role == "button" and name.search(b)]))
        assert role == "main", "don't use header navigation"
        return self.main

    def check(self):
        pass

    async def select(self, picker, value):
        assert picker is self.main.duration
        self.actions.append(value)
        for option in picker:
            option[2] = option[1] == value

    async def click(self, action):
        assert len(action.items) == 1
        self.actions.extend(action.items)
        if action.items == ["Start Typing Test"]:
            assert self.main.duration[1][2] and self.main.difficulty[0][2]
        elif action.items == ["See my results"]:
            self.main.text = "WPM 83 Accuracy 99%"
        elif self.main.pills:
            for item in self.main.pills:
                item[-1] = item[1] == action.items[0]
        else:
            pytest.fail("unrequested button")


async def test_setup_then_open_score_once():
    tab = Tab()
    await controls.start(tab, 45)
    tab.overlay.extend(["See my results", "Submit results", "Share results"])
    assert await controls.results(tab) == "83 WPM, 99% accuracy."
    assert tab.actions == ["b", "Start Typing Test", "See my results"]


async def test_already_selected_and_direct_result():
    tab = Tab()
    tab.main.duration.reverse()
    await controls.start(tab, 120)
    tab.main.text = "Results 75 WPM"
    assert await controls.results(tab) == "75 WPM."
    assert tab.actions == ["Start Typing Test"]


async def test_invalid_notice_outside_numeric_card():
    tab = Tab()
    tab.main.text = "Test invalid. Time 10 20 40 WPM Infinite. Acc 99% raw 610"
    tab.main.evaluate = AsyncMock(return_value=["Results 40 WPM 99% Accuracy"])
    assert await controls.results(tab) == "The site marked the test invalid. It displayed 610 raw WPM and 99% accuracy."


@pytest.mark.parametrize("extra", [
    ["45 sec", "d", False, False], ["60 sec", "b", False, False],
])
async def test_ambiguous_duration(extra):
    tab = Tab()
    tab.main.duration.append(extra)
    with pytest.raises(ValueError):
        await controls.start(tab, 45)
    assert not tab.actions


async def test_failed_selection_does_not_start_or_retry(monkeypatch):
    tab = Tab()
    tab.select = AsyncMock()
    monkeypatch.setattr(controls, "monotonic", iter([0, 1, 2, 5]).__next__)
    with pytest.raises(ValueError):
        await controls.start(tab, 45)
    tab.select.assert_awaited_once()
    assert not tab.actions


async def test_stop_propagates_and_no_new_test():
    tab = Tab()
    tab.main.buttons = ["Start again", "Submit results", "Share my results"]
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(controls.results(tab), .02)
    assert not tab.actions


@pytest.mark.parametrize(("label", "title", "group", "expected"), [
    ("20 seconds", "", "", 20),
    ("0:45", "", "", 45),
    ("90s", "", "", 90),
    ("55", "55 seconds", "", 55),
    ("30", "", "Time", 30),
    ("30", "", "Duration (seconds)", 30),
    ("2", "", "Minutes", 120),
    ("30", "", "", None),
    ("30", "", "Words", None),
    ("30", "", "Length", None),
    ("30", "30 words", "Time", None),
    ("30", "", "WPM", None),
    ("30", "40 seconds", "", None),
    ("Start 30 second free trial", "", "Time", None),
])
def test_visible_duration_only(label, title, group, expected):
    assert controls._interval(label, title, group) == expected


async def test_first_key_mode_selects_once_and_verifies_before_typing():
    tab = Tab()
    tab.main.buttons = []
    tab.main.fields = []
    tab.main.pills = [[0, "20", "", "Time", True], [1, "45s", "", "", False]]
    assert not await controls.selected(tab, 45)
    await controls.start(tab, 45)
    assert await controls.selected(tab, 45)
    assert not await controls.selected(tab, 20)
    assert tab.actions == ["45s"]
    tab.mouse.move.assert_awaited_once()


@pytest.mark.parametrize(("text", "timer"), [
    ("00:45", False), ("45", True), ("Time left: 45", False), ("45-sec typing practice", False),
])
async def test_time_on_screen_without_setup_button(text, timer):
    tab = Tab()
    tab.main.buttons = []
    tab.main.fields = []
    tab.main.timers = [[text, "", timer]]
    await controls.start(tab, 45)
    assert await controls.selected(tab, 45)
    assert not await controls.selected(tab, 30)
    assert not tab.actions


async def test_conflicting_timer_never_confirms_duration():
    tab = Tab()
    tab.main.fields = []
    tab.main.pills = [[0, "45s", "", "", True]]
    tab.main.timers = [["60", "", True]]
    assert not await controls.selected(tab, 45)
    assert not await controls.selected(tab, 60)


async def test_only_an_unambiguous_active_choice_supplies_a_default():
    tab = Tab()
    assert await controls.current_duration(tab) == 120
    tab.main.duration[0][0] = "Save every two minutes"
    assert await controls.current_duration(tab) is None
    tab.main.duration[0][0] = "Two minutes"
    tab.main.duration.append(["45 seconds", "a", False, False])
    assert await controls.current_duration(tab) is None
    tab.main.fields = []
    tab.main.timers = [["00:35", "", True]]
    assert await controls.current_duration(tab) is None
    tab.main.pills = [[0, "35", "", "Words", True]]
    assert await controls.current_duration(tab) is None
    tab.main.pills = [[0, "25", "", "Time", True]]
    assert await controls.current_duration(tab) is None
    tab.main.timers.clear()
    assert await controls.current_duration(tab) == 25
    tab.main.pills.append([1, "45s", "", "", True])
    assert await controls.current_duration(tab) is None


@pytest.mark.skipif(os.getenv("NEO_TEST_RENDER") != "1", reason="opt-in offline Chromium check")
@pytest.mark.usefixtures("real_browser")
async def test_rendered_controls_and_group_labels():
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page(offline=True, service_workers="block")
            for markup, seconds in [
                ('<button aria-pressed=true><span>40s</span></button>', 40),
                ('<div role=tab aria-selected=true>75 seconds</div>', 75),
                ('<fieldset><legend>Time</legend><label><input type=radio checked>90</label></fieldset>', 90),
                ('<section aria-label="Minutes"><label><input hidden type=radio checked>2</label></section>', 120),
                ('<div role=timer>01:20</div>', 80),
                ('<div style="cursor:pointer" aria-current=true>35 seconds</div>', 35),
            ]:
                await page.set_content(f'<main><button hidden>40s</button>{markup}</main>')
                root = await controls._scope(page)
                assert (await controls._state(root, seconds))[1], markup
            await page.set_content('<main><div aria-label="Words"><button aria-pressed=true>40</button></div></main>')
            assert await controls._state(await controls._scope(page), 40) == (None, False)
            await _visual_controls(page)
            await page.set_content("""<main><p>Your best: 740 WPM</p>
              <div>Time <b>0</b> WPM 120 Accuracy 90%</div>
              <section><b>120</b> WPM
                <div>Raw WPM 133 Accuracy 90% Characters 300 Errors 30</div>
              </section><p>Example: 60 WPM at 95% accuracy.</p></main>""")
            visible = await (await controls._scope(page)).evaluate(controls._CARDS)
            assert [controls._score(card) for card in visible if controls._RATE.search(card)] == [
                "120 WPM, 90% accuracy."]
        finally:
            await browser.close()


async def _visual_controls(page):
    html = """<main><section><div>
        <button>Letters</button><button style="color:teal">Time</button>
        <button>Practice</button><button>Words</button>
    </div><div><section><div>
        <button>20</button><button style="color:teal">45</button>
        <button>75</button><button><svg></svg></button>
    </div></section></div></section>
    <aside><div role=timer>00:22</div></aside><div>Offer ends in <span>00:12</span></div>
    <h2>Learn to read faster in 30 seconds</h2></main>"""
    await page.set_content(html)
    root = await controls._scope(page)
    tab = Tab()
    tab.page = page
    assert await controls.current_duration(tab) == 45
    assert (await controls._state(root, 45))[1]
    choice, selected = await controls._state(root, 20)
    assert not selected and await choice[0].inner_text() == "20"
    await page.set_content(html.replace("Time", "Words").replace("Practice", "Time"))
    assert await controls._state(root, 45) == (None, False)
    await page.set_content(html.replace("teal\">45", "red\">45"))
    assert not (await controls._state(root, 45))[1]
    await page.set_content(html.replace('style="color:teal">45', '>45'))
    await root.get_by_role("button", name="45").hover()
    assert not (await controls._state(root, 45))[1]
    await page.set_content("""<main>
        <header>Personal best: 188 WPM</header>
        <div><div>WPM</div><div>138</div><div>ACC</div><div>93%</div>
             <div>raw</div><div>148</div><div>consistency</div><div>72%</div></div>
        <footer>Recommended: 65 WPM</footer></main>""")
    assert await controls.results(tab) == "138 WPM, 148 raw WPM, 93% accuracy."
