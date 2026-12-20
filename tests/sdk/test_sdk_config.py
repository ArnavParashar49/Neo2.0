"""AgentConfig: only what the host passes (or, opted in, its environment), checked up front, and
turned into LibrarySettings with an embedded agent's pins. Plus the provider factories and the
small public helpers."""

from __future__ import annotations

import sys

import pytest
from pydantic import ValidationError

import neo2
from neo2.core import runtime
from neo2.sdk import agent as agent_mod
from neo2.testing import ScriptedBrain

pytestmark = pytest.mark.portable  # Linux or macOS, any install (what needs an extra skips): CI's sdk-core job


def test_defaults_are_the_quiet_ones():
    c = neo2.AgentConfig()
    assert (c.tools, c.reflex, c.embeddings, c.memory, c.browser_headless, c.include_username) == (
        "web", "off", "off", False, True, False,
    )  # fmt: skip
    assert c.approval_timeout_s == 110.0 and c.max_concurrent_tasks == 2
    with pytest.raises(ValidationError):
        c.tools = "all"  # type: ignore[misc]  # frozen
    with pytest.raises(ValidationError):
        neo2.AgentConfig(confirm_destructive=False)  # type: ignore[call-arg]  # no such switch


def test_keys_never_show():
    c = neo2.AgentConfig(gemini_api_keys=("AIza-K3Y-1",), groq_api_key="gsk-K3Y-2", anthropic_api_key="sk-ant-K3Y-3")
    for text in (repr(c), str(c), c.model_dump_json()):
        assert "K3Y" not in text
    with pytest.raises(ValidationError) as e:
        neo2.AgentConfig(groq_api_key="gsk-K3Y-2", max_steps="many")  # type: ignore[arg-type]
    assert "K3Y" not in str(e.value)


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"learn": True}, "learn isn't available"),
        ({"learn": False}, "learn isn't available"),
        ({"reflex": "laya"}, "reflex=\"laya\""),
        ({"reflex": "lite"}, "needs gemini_api_keys"),
        ({"approval_timeout_s": 0}, "approval_timeout_s"),
        ({"approval_timeout_s": 120}, "approval_timeout_s"),
        ({"memory": True}, "memory=True keeps it in data_dir"),
        ({"max_concurrent_tasks": 0}, "greater than or equal to 1"),
        ({"name": "  "}, "name must be"),
    ],
)
def test_bad_configs_fail_up_front(kw, match):
    with pytest.raises(ValidationError, match=match):
        neo2.AgentConfig(**kw)


def test_the_settings_an_agent_runs_with(tmp_path, home):
    c = neo2.AgentConfig(
        name="acme",
        tools=("web", "browser_*"),
        gemini_api_keys=("k1", " ", "k2", "k3"),
        groq_api_key="g",
        memory=neo2.MemoryConfig(path=tmp_path / "m.sqlite3", cloud="full", playbooks=False, summaries=True),
        persona="You are Shopbot.",
        instructions="Answer in French.",
        protected_apps=("MyApp",),
        extra_secret_paths=(tmp_path / "secrets",),
        embeddings="local",
        max_steps=5,
    )
    s = c.library_settings(tmp_path / "data")
    assert s.gemini_keys == ["k1", "k2", "k3"] and s.groq_api_key == "g"
    assert (s.memory_enabled, s.cloud_memory, s.playbooks, s.summaries) == (True, "full", False, True)
    assert s.memory_db == tmp_path / "m.sqlite3"
    assert s.persona == "You are Shopbot." and s.instructions == "Answer in French." and s.max_steps == 5
    assert s.protected_apps == ["MyApp"] and s.extra_secret_paths == [tmp_path / "secrets"]
    assert s.models_dir.is_relative_to(home) and "neo2" in s.models_dir.parts  # the user's cache folder
    assert s.confirm_destructive and not s.learn and s.learn_teacher == "off"
    assert set(s.decide_modes.values()) == {"legacy"} and s.notes_dir == tmp_path / "data" / "notes"
    plain = neo2.AgentConfig(data_dir=tmp_path / "d", memory=True).library_settings(tmp_path / "d")
    assert plain.memory_db == tmp_path / "d" / "memory.sqlite3" and plain.memory_path is None
    assert (plain.cloud_memory, plain.playbooks, plain.summaries) == ("profile", True, False)


def test_from_env_is_an_explicit_opt_in(tmp_path, monkeypatch):
    # The environment's NEO_DATA_DIR is NEO.app's data (here: the suite's own), never an agent's.
    with pytest.raises(ValueError, match="NEO.app's own data"):
        neo2.AgentConfig.from_env()
    monkeypatch.setenv("NEO_DATA_DIR", "")
    env = tmp_path / "neo.env"
    env.write_text("GEMINI_API_KEY=file-key\nNEO_BRAIN=claude\nNEO_MAX_STEPS=7\nANTHROPIC_API_KEY=ant\n")
    later = tmp_path / "later.env"
    later.write_text("NEO_MAX_STEPS=9\n")
    monkeypatch.setenv("GEMINI_API_KEYS", "env-a,env-b")
    monkeypatch.setenv("NEO_TOOLS", "web,browser_read")
    monkeypatch.setenv("NEO_CONFIRM_DESTRUCTIVE", "false")
    monkeypatch.setenv("NEO_INSTRUCTIONS", "Be brief.")
    assert neo2.AgentConfig().gemini_api_keys == ()  # built directly: nothing from the environment
    c = neo2.AgentConfig.from_env(env_files=[env, later], name="from-env")
    assert [k.get_secret_value() for k in c.gemini_api_keys] == ["file-key", "env-a", "env-b"]
    assert c.brain == "claude" and c.max_steps == 9 and c.tools == ("web", "browser_read")
    assert c.anthropic_api_key.get_secret_value() == "ant" and c.instructions == "Be brief."
    assert c.name == "from-env"
    assert c.library_settings(tmp_path / "d").confirm_destructive  # nothing turns confirmation off
    monkeypatch.setenv("NEO_MAX_STEPS", "3")
    assert neo2.AgentConfig.from_env(max_steps=4).max_steps == 4  # overrides win over the environment
    assert neo2.AgentConfig.from_env().max_steps == 3


def test_from_env_never_reads_neo_apps_settings_file(home):
    with pytest.raises(ValueError, match="NEO.app's own data"):
        neo2.AgentConfig.from_env(env_files=[home / ".neo" / ".env"])


def test_from_env_never_follows_a_link_into_neo_apps_settings(tmp_path, monkeypatch):
    """~/project/linked.env -> ~/.neo/.env (a common dotfiles setup) is NEO.app's file all the same."""
    fake_home = tmp_path / "linked-home"
    (fake_home / ".neo").mkdir(parents=True)
    (fake_home / ".neo" / ".env").write_text("GEMINI_API_KEY=neo-apps-own-key\n")
    monkeypatch.setenv("HOME", str(fake_home))
    link = tmp_path / "project" / "linked.env"
    link.parent.mkdir()
    link.symlink_to(fake_home / ".neo" / ".env")
    opened: list = []
    monkeypatch.setattr("neo2.sdk.config._read_env_file", lambda p: opened.append(p) or {})
    with pytest.raises(ValueError, match="NEO.app's own data"):
        neo2.AgentConfig.from_env(env_files=[link])
    assert opened == []


def test_an_agent_needs_a_brain():
    with pytest.raises(ValueError, match="no brain"):
        neo2.AsyncAgent(neo2.AgentConfig())
    with pytest.raises(TypeError, match="isn't a provider"):
        neo2.AsyncAgent(neo2.AgentConfig(), provider=object())
    with pytest.raises(ValueError, match="approver"):
        neo2.AsyncAgent(neo2.AgentConfig(), provider=ScriptedBrain(), approver="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        neo2.AsyncAgent({"tools": "web"}, provider=ScriptedBrain())  # type: ignore[arg-type]


async def test_named_brains_come_from_the_configs_keys_only(monkeypatch):
    pytest.importorskip("google.genai")  # the [gemini] extra
    from neo2.core.providers import gemini

    keys: list[str] = []

    class Client:
        def __init__(self, *, api_key, http_options=None):
            keys.append(api_key)

    monkeypatch.setattr(gemini.genai, "Client", Client)
    monkeypatch.setenv("GEMINI_API_KEY", "host-env-key")
    async with neo2.AsyncAgent(neo2.AgentConfig(gemini_api_keys=("cfg-key", "cfg-key-2"))) as agent:
        with runtime.bind(agent._rt.scope()):
            from neo2.core.providers import brain, make

            p = make("gemini")
            assert isinstance(p, gemini.GeminiProvider) and keys == ["cfg-key", "cfg-key-2"]
            assert brain("agent").names[0] == "gemini"


def test_an_openai_or_openrouter_key_in_the_config_is_a_brain(monkeypatch, tmp_path):
    """Brains & Keys for embedded agents: OpenAI's own brain and OpenRouter's, from the config's own
    keys only (the environment's OPENAI_API_KEY is never read unless from_env asks)."""
    from neo2.sdk.agent import _usable

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-host-env-key")
    c = neo2.AgentConfig(brain="openai", fast_brain="openai", openai_api_key="sk-proj-K3Y-cfg")
    assert _usable(c, "openai") and "K3Y" not in repr(c)
    s = c.library_settings(tmp_path / "d")
    assert s.openai_api_key == "sk-proj-K3Y-cfg" and s.brain == "openai" and s.openrouter_api_key == ""
    assert not _usable(neo2.AgentConfig(), "openai")
    r = neo2.AgentConfig(brain="openrouter", openrouter_api_key="sk-or-K3Y", openrouter_model="deepseek/deepseek-v4-pro")
    assert _usable(r, "openrouter") and r.library_settings(tmp_path / "e").openrouter_model == "deepseek/deepseek-v4-pro"
    assert not _usable(neo2.AgentConfig(brain="openrouter", openrouter_api_key="sk-or-K3Y"), "openrouter")  # (no model)
    monkeypatch.setenv("NEO_DATA_DIR", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    e = neo2.AgentConfig.from_env(data_dir=tmp_path / "f")
    assert e.openai_api_key.get_secret_value() == "sk-proj-host-env-key" and e.openrouter_api_key.get_secret_value() == "sk-or-env"


async def test_openai_client_uses_the_configs_key_or_reports_the_missing_extra(monkeypatch):
    from importlib.util import find_spec

    from neo2.core.providers import make
    from neo2.core.providers.base import Unavailable

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-host-env-key")
    c = neo2.AgentConfig(brain="openai", fast_brain="openai", openai_api_key="sk-proj-K3Y-cfg")
    async with neo2.AsyncAgent(c) as agent:
        with runtime.bind(agent._rt.scope()):
            if find_spec("openai") is None:
                with pytest.raises(Unavailable, match="OpenAI's brain isn't in this build of NEO"):
                    make("openai")
                return
            p = make("openai")
            assert p.name == "openai" and p._client.api_key == "sk-proj-K3Y-cfg"
            assert str(p._client.base_url).rstrip("/") == "https://api.openai.com/v1"


async def test_host_providers_serve_every_purpose():
    main, fast = ScriptedBrain(name="main"), ScriptedBrain(name="fast")
    async with neo2.AsyncAgent(neo2.AgentConfig(), provider=[main], fast_provider=fast) as agent:
        with runtime.bind(agent._rt.scope()):
            from neo2.core.providers import brain

            assert brain("agent").names == [main] and brain("vision").names == [main]
            assert brain("light").names == [main] and brain("fast").names == [fast]
    async with neo2.AsyncAgent(neo2.AgentConfig(), provider=main) as agent:
        with runtime.bind(agent._rt.scope()):
            from neo2.core.providers import brain

            assert brain("fast").names == [main]  # fast defaults to the agent's provider


async def test_tool_selection(monkeypatch):
    with pytest.raises(ValueError, match="play_music"):
        neo2.AsyncAgent(neo2.AgentConfig(tools=("web", "play_music")), provider=ScriptedBrain())
    with pytest.raises(ValueError, match="unknown tool"):
        neo2.AsyncAgent(neo2.AgentConfig(tools="webz"), provider=ScriptedBrain())
    with pytest.raises(ValueError, match="memory on"):
        neo2.AsyncAgent(neo2.AgentConfig(tools=("web", "memory")), provider=ScriptedBrain())
    async with neo2.AsyncAgent(neo2.AgentConfig(tools="web", exclude_tools=("web_*",)), provider=ScriptedBrain()) as a:
        assert {t.name for t in a.tools} == {"weather", "clock"}
    monkeypatch.setattr(agent_mod, "_platform", lambda: "linux")
    with pytest.raises(neo2.UnsupportedPlatform):
        neo2.AsyncAgent(neo2.AgentConfig(tools="mac"), provider=ScriptedBrain())
    with pytest.raises(neo2.UnsupportedPlatform):
        neo2.AsyncAgent(neo2.AgentConfig(tools=("web", "shell")), provider=ScriptedBrain())


async def test_all_off_macos_is_the_portable_tools(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_mod, "_platform", lambda: "linux")
    async with neo2.AsyncAgent(neo2.AgentConfig(tools="all", data_dir=tmp_path / "a", memory=True), provider=ScriptedBrain()) as a:
        names = {t.name for t in a.tools}
    assert {"web_search", "web_fetch", "weather", "clock", "memory"} <= names
    assert not names & {"shell", "click", "screenshot", "volume", "search_site", "mail_send"}
    assert all("macos" not in t.requires for t in a.tools)


async def test_the_browser_needs_playwright(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "playwright" else real(n, *a))
    with pytest.raises(neo2.UnsupportedPlatform, match="playwright"):
        neo2.AsyncAgent(neo2.AgentConfig(tools="browser"), provider=ScriptedBrain())
    async with neo2.AsyncAgent(neo2.AgentConfig(tools="all", data_dir=None), provider=ScriptedBrain()) as a:
        assert not any(t.name.startswith("browser_") for t in a.tools)  # "all": left out, not refused


async def test_the_mac_tools_need_the_mac_extra(monkeypatch):
    """macOS without pyobjc (NEO installed without its [mac] extra): asking for a Mac tool names
    the extra, and "all" leaves the Mac tools out instead of failing to import them."""
    import importlib.util

    from neo2.core.tools import MACOS_ONLY

    real = importlib.util.find_spec
    monkeypatch.setattr(agent_mod, "_platform", lambda: "darwin")
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "AppKit" else real(n, *a))
    with pytest.raises(neo2.UnsupportedPlatform, match=r"\[mac\] extra"):
        neo2.AsyncAgent(neo2.AgentConfig(tools="mac_read"), provider=ScriptedBrain())
    with pytest.raises(neo2.UnsupportedPlatform, match=r"^shell: "):
        neo2.AsyncAgent(neo2.AgentConfig(tools=("web", "shell")), provider=ScriptedBrain())
    async with neo2.AsyncAgent(neo2.AgentConfig(tools="all"), provider=ScriptedBrain()) as a:
        names = {t.name for t in a.tools}
    assert {"web_search", "web_fetch", "weather", "clock"} <= names
    assert not names & MACOS_ONLY


async def test_the_web_tools_need_the_web_extra(monkeypatch, caplog):
    """Installed without NEO's [web] extra (ddgs, trafilatura, pypdf): asking for web_search or
    web_fetch by name names the extra; the "web" preset — the default, and neo2-mcp's — and globs
    leave them out with a warning, instead of answering every search "No results."."""
    import importlib.util
    import logging

    real = importlib.util.find_spec
    monkeypatch.setattr(agent_mod, "_WEB_MODULES", ("ddgs", "trafilatura", "pypdf"))  # conftest: none
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "ddgs" else real(n, *a))
    for tools in (("web_search",), ("web_fetch", "clock"), "web_fetch", ("web", "web_search")):
        with pytest.raises(neo2.UnsupportedPlatform, match=r"\[web\] extra"):
            neo2.AsyncAgent(neo2.AgentConfig(tools=tools), provider=ScriptedBrain())
    for cfg in (neo2.AgentConfig(), neo2.AgentConfig(tools=("web_*", "clock"))):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="neo2"):
            async with neo2.AsyncAgent(cfg, provider=ScriptedBrain()) as a:
                names = {t.name for t in a.tools}
        assert not names & {"web_search", "web_fetch"} and "clock" in names
        assert "web_search" in caplog.text and "[web] extra" in caplog.text


def test_without_ddgs_web_search_says_so_instead_of_no_results(monkeypatch):
    import importlib.util

    from neo2.core.tools import web

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "ddgs" else real(n, *a))

    def never(*a, **kw):
        raise AssertionError("no search may run in this test")

    monkeypatch.setattr(web, "_race", never)
    monkeypatch.setattr(web, "DDGS", never, raising=False)
    for fn in (web._search, web._news):
        out = fn("anything", 3)
        assert out.startswith("Error:") and "ddgs" in out


async def test_without_trafilatura_web_fetch_downloads_nothing(monkeypatch):
    import importlib.util
    import socket

    import httpx

    from neo2.core.agent.registry import ToolContext, catalog
    from neo2.core.tools import load

    load(["web_fetch"])
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "trafilatura" else real(n, *a))

    def never(*a, **kw):
        raise AssertionError("nothing may be fetched in this test")

    monkeypatch.setattr(httpx.AsyncClient, "get", never)
    monkeypatch.setattr(socket, "getaddrinfo", never)
    out = await catalog().get("web_fetch").handler({"url": "https://example.com"}, ToolContext(user_text="x"))
    assert str(out).startswith("Error:") and "trafilatura" in str(out)


def test_provider_factories_read_no_settings(monkeypatch):
    for sdk in ("openai", "google.genai", "anthropic"):  # the [brains] extra
        pytest.importorskip(sdk)
    runtime.set_library_mode()  # any settings() call with no agent bound now raises
    from neo2 import providers

    o = providers.OpenAICompatible(model="m", base_url="http://127.0.0.1:9/v1", api_key="k", vision=True)
    assert o.name == "openai" and o.model == "m" and o.supports_vision and not o._is_local
    g = providers.Groq("gk", model="x")
    assert g.name == "groq" and g.model == "x"
    gem = providers.Gemini(["a", "b"], model="gemini-x", fallback_models=["gemini-y"])
    assert gem.models == ["gemini-x", "gemini-y"] and len(gem._clients) == 2
    c = providers.Claude("ak", model="claude-x")
    assert c.name == "claude" and c.model == "claude-x"
    f = providers.Failover(o, g)
    assert f.name == "openai+groq"
    with pytest.raises(providers.ProviderError):
        providers.Gemini("")
    with pytest.raises(providers.ProviderError):
        providers.Groq("")
    with pytest.raises(ValueError):
        providers.Failover()


def test_a_missing_vendor_sdk_names_the_extra(monkeypatch):
    from neo2 import providers

    real = providers.importlib.import_module

    def no_openai(name, *a):
        if name in ("openai", "neo2.core.providers.openai_compat"):
            raise ImportError("No module named 'openai'")
        return real(name, *a)

    monkeypatch.setattr(providers.importlib, "import_module", no_openai)
    with pytest.raises(providers.ProviderError, match=r"\[openai\] extra"):
        providers.Groq("k")


def test_an_openai_compatible_server_needs_no_key(monkeypatch):
    """Ollama, LM Studio, a local vLLM: no key, and no OPENAI_API_KEY in the environment."""
    pytest.importorskip("openai")
    from neo2 import providers

    p = providers.OpenAICompatible(model="llama3", base_url="http://localhost:11434/v1")
    assert p.model == "llama3" and p._client.api_key == "none" and str(p._client.base_url).startswith("http://localhost:11434")
    with pytest.raises(providers.ProviderError, match="API key"):
        providers.OpenAICompatible(model="gpt-5")  # OpenAI itself does need one
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert providers.OpenAICompatible(model="gpt-5")._client.api_key == "sk-from-env"  # the SDK's own default
    assert providers.OpenAICompatible(model="m", base_url="http://localhost:1/v1", api_key="k")._client.api_key == "k"


def test_small_helpers():
    assert neo2.parse_yes_no("yes please") is True and neo2.parse_yes_no("no, wait") is False
    assert neo2.parse_yes_no("what's the weather") is None
    assert "Only the\n  user can approve" in neo2.SAFETY_RULES
    assert neo2.ToolContext is __import__("neo2.core.agent.registry", fromlist=["x"]).ToolContext
    assert set(neo2.__all__) >= {"AsyncAgent", "Agent", "Approval", "host_tool", "events", "providers"}
    with pytest.raises(AttributeError):
        neo2.nope  # noqa: B018

def test_macos_helpers_never_prompt(monkeypatch):
    """permission_status() runs NEO's real check, which only ever asks the non-prompting APIs
    (faked here: the test reads no real permission and shows no prompt)."""
    from neo2 import macos

    if sys.platform != "darwin":
        assert not macos.available() and macos.permission_status() == {"accessibility": False, "screen_recording": False}
        return
    AS = pytest.importorskip("ApplicationServices")
    Q = pytest.importorskip("Quartz")
    prompted: list[str] = []
    monkeypatch.setattr(AS, "AXIsProcessTrustedWithOptions", lambda *a, **k: prompted.append("accessibility") or True)
    monkeypatch.setattr(Q, "CGRequestScreenCaptureAccess", lambda *a, **k: prompted.append("screen") or True)
    monkeypatch.setattr(AS, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(Q, "CGPreflightScreenCaptureAccess", lambda: False)
    assert macos.permission_status() == {"accessibility": True, "screen_recording": False}
    assert prompted == []
    assert macos.request_permissions() == ["Screen Recording"] and prompted == ["screen"]  # asked for: only the gap


def test_request_permissions_asks_only_for_whats_missing(monkeypatch):
    from neo2 import macos
    from neo2.core import permissions

    monkeypatch.setattr(permissions, "missing", lambda: [])
    assert macos.request_permissions() == []


async def test_a_persona_keeps_the_safety_rules():
    brain = ScriptedBrain(["Bonjour."])
    cfg = neo2.AgentConfig(tools="web", persona="You are Shopbot, Acme's assistant.", instructions="Réponds en français.")
    async with neo2.AsyncAgent(cfg, provider=brain) as agent:
        await agent.ask("hello")
    system = brain.systems[0]
    assert system.startswith("You are Shopbot, Acme's assistant.")
    assert "personal AI agent for their Mac" not in system  # NEO.app's identity paragraph is replaced
    for line in neo2.SAFETY_RULES.splitlines():
        assert line in system
    assert "Réponds en français." in system and "user " not in system.split("[CONTEXT]")[1]
