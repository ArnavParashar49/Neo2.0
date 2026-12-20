"""Regression cases for Preview speech routing. No device access or model calls."""
from types import SimpleNamespace

import pytest

from neo2.core.agent import command_text, grounding
from neo2.core.config import settings


@pytest.fixture
def preview(monkeypatch):
    from neo2.core.decide import inventory
    from neo2.core.tools import load_all

    load_all()
    settings().activate_preview()
    monkeypatch.setattr(settings(), "prefetch_look", True)
    apps = [SimpleNamespace(name=name, kind="app") for name in ("PaperEdit", "Ink Press", "Number Pad")]
    monkeypatch.setattr(inventory, "snapshot", lambda: apps)


def test_long_first_utterance_is_bounded_and_excludes_checkins(preview):
    from neo2.core.voice.audio import MIC_RATE
    from neo2.core.voice.live import LiveVoice

    v = LiveVoice.__new__(LiveVoice)
    v._listening, v._woke_at, v._last_voice_at = True, 100, 108
    v._speech_samples = MIC_RATE
    assert v._awaiting_speech(109, 9, 5)
    assert not v._awaiting_speech(112, 12, 5)
    v._checkin_listening = True
    assert not v._awaiting_speech(109, 9, 5)
    v._checkin_listening = False
    v._last_voice_at = 131
    assert not v._awaiting_speech(131, 31, 5)
    v._speech_samples = MIC_RATE // 10
    v._last_voice_at = 108
    assert not v._awaiting_speech(109, 9, 5)


def test_inventory_and_literal_boundaries(preview):
    prepare = command_text.prepare
    assert prepare("In paper edit type Lake Road period.") == "In PaperEdit, type Lake Road."
    assert prepare('In inkpress type "a period"') == 'In Ink Press, type "a period"'
    assert prepare("In ink press write a story") == "In Ink Press, write a story"
    assert prepare("type the word period") == "type the word period"
    assert prepare("type Open north dot test") == "type Open north dot test"
    assert grounding.named(prepare("In ink press type Trees")).app == "Ink Press"
    assert not command_text.installed_name("paper")
    apps = [SimpleNamespace(name=name, kind="app") for name in ("BlankBook", "Blank Book")]
    assert not command_text.installed_name("blank book", apps)


def test_whole_and_fragmented_addresses(preview):
    for text in ["Open https://w ww.garden.", "Visit w w w dot garden", "Go to garden dot"]:
        assert command_text.incomplete_address(text)
    assert not command_text.incomplete_address("Type Open https://w ww.garden.")
    raw = "Open w w w dot garden dot test slash trees dash list and click the Oaks link"
    assert not command_text.incomplete_address(raw)
    task = grounding.request(command_text.prepare(raw))
    assert task.launch == ("open_url", {"url": "www.garden.test/trees-list"})
    assert task.goal == "click the Oaks link"


def test_second_reading_can_veto_but_never_supply_a_new_value(preview):
    spoken = "In PaperEdit, type Yellow pine."
    assert command_text.disagreement(spoken, "In paper edit type yellow vine period")
    assert not command_text.disagreement(spoken, "In paper edit type yellow pine period")
    assert not command_text.disagreement(spoken, "")
    assert command_text.disagreement("In Number Pad, calculate 46 plus 3",
                                     "In number pad calculate forty-seven plus three")
