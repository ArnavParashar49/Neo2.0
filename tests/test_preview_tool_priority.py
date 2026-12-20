"""Preview modules may import tools before the app initializes its catalog."""
import sys

import pytest

from neo2.core.agent.registry import Registry, catalog
from neo2.core.tools import load_all


@pytest.mark.skipif(sys.platform != "darwin", reason="Mac controls")
def test_early_browser_registration_cannot_displace_native_controls(monkeypatch):
    load_all()
    app = catalog()
    tools = app.all()
    before = {t.name: t for t in sorted(tools, key=lambda t: not t.name.startswith("browser_"))}
    monkeypatch.setattr(app, "_tools", before)
    subset = app.subset(["browser_open", "click"])
    load_all()
    names = [t.name for t in app.all()]
    assert names.index("ax_tree") < names.index("click") < names.index("browser_open")
    assert names.index("safari_read") < names.index("mail_send") < names.index("finder_reveal")
    assert len(names) == len(before) and all(before[t.name] is t for t in app.all())
    assert [t.name for t in subset.all()] == ["browser_open", "click"]
    load_all()
    assert [t.name for t in app.all()] == names


def test_prioritizing_an_empty_registry_never_registers_tools():
    tools = Registry(strict=True)
    tools.prioritize(["click", "type_text"])
    assert not tools.all()
