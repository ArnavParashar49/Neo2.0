"""The providers NEO can use, in one place ("Brains & Keys").

Each :class:`ProviderInfo` says how NEO talks to the provider (its transport), which Settings field
and environment variable hold its key, where to get a key and what one looks like, what it costs,
how a key is checked, its default brain per role (Brain, Quick replies, Eyes) and the brain names
it backs. The OpenAI-compatible endpoints a user adds (``custom:<slug>``) start from a
:data:`TEMPLATES` entry. Default models are pre-selections, not hard-coding: the window's model
pickers read each provider's live list, and drop a default that isn't on it.

Nothing here reads a key's value, a file or the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Cost = Literal["free", "free_tier", "paid", "this_mac"]
Transport = Literal["gemini", "anthropic", "openai_responses", "openai_compat", "cerebras", "local"]
Role = Literal["brain", "quick", "eyes", "camera", "voice"]


@dataclass(frozen=True)
class ModelInfo:
    """What is known of one model before its provider's live list says more."""

    id: str
    label: str
    sees: bool = True
    tools: bool = True
    context: int | None = None
    tier: Literal["recommended", "cheap", "premium", "balanced", "previous", ""] = ""
    price: tuple[float, float] | None = None  # $ per million tokens, in / out
    eyes_only: bool = False
    preview: bool = False


@dataclass(frozen=True)
class ProviderInfo:
    id: str
    label: str
    transport: Transport
    key_field: str | None  # the Settings field its key fills (None: no key, on this Mac)
    env: str | None  # that key's environment variable
    key_url: str
    key_hint: str  # what a key starts with (a soft hint, never a reason to refuse one)
    cost: Cost
    base_url: str
    check: dict[str, str]  # how a key is checked (no tokens spent)
    defaults: dict[str, str]  # role → brain reference
    brains: tuple[str, ...]  # the brain names it backs
    roles: tuple[Role, ...]
    extra_env: str | None = None  # (Gemini: GEMINI_API_KEYS, more keys, comma-separated)
    models: tuple[ModelInfo, ...] = ()
    key_hints: tuple[str, ...] = ()  # every prefix its keys may start with (key_hint first)


PROVIDERS: dict[str, ProviderInfo] = {
    p.id: p
    for p in (
        ProviderInfo(
            id="gemini",
            label="Google Gemini",
            transport="gemini",
            key_field="gemini_api_key",
            env="GEMINI_API_KEY",
            extra_env="GEMINI_API_KEYS",
            key_url="https://aistudio.google.com/apikey",
            key_hint="AIza",
            cost="free_tier",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            check={"method": "GET", "path": "/models?pageSize=1000", "auth": "x-goog-api-key"},
            # Brain: Flash with its own model walk (3.8 → 3.7 → 3.5); Quick: Flash-Lite.
            defaults={"brain": "gemini", "quick": "gemini_lite", "eyes": "gemini"},
            brains=("gemini", "gemini_lite"),
            roles=("brain", "quick", "eyes", "camera", "voice"),
            models=(
                ModelInfo("gemini-3.8-flash", "Gemini 3.8 Flash", tier="recommended"),
                ModelInfo("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", tier="cheap"),
                ModelInfo("gemini-3.7-flash", "Gemini 3.7 Flash"),
                ModelInfo("gemini-3.5-flash", "Gemini 3.5 Flash"),
            ),
        ),
        ProviderInfo(
            id="anthropic",
            label="Anthropic (Claude)",
            transport="anthropic",
            key_field="anthropic_api_key",
            env="ANTHROPIC_API_KEY",
            key_url="https://console.anthropic.com/settings/keys",
            key_hint="sk-ant-",
            cost="paid",
            base_url="https://api.anthropic.com",
            check={"sdk": "anthropic", "call": "models.list"},
            defaults={
                "brain": "claude@claude-opus-5-5",
                "quick": "claude@claude-haiku-5-5",
                "eyes": "claude@claude-opus-5-5",
            },
            brains=("claude",),
            roles=("brain", "quick", "eyes", "camera"),
            models=(
                ModelInfo("claude-opus-5-5", "Claude Opus 5.5", context=1_000_000, tier="recommended", price=(4.0, 20.0)),
                ModelInfo("claude-haiku-5-5", "Claude Haiku 5.5", context=1_000_000, tier="cheap", price=(0.10, 0.50)),
                ModelInfo("claude-sonnet-5-5", "Claude Sonnet 5.5", context=1_000_000, tier="balanced", price=(2.0, 10.0)),
                # (needs 30-day data retention on the account)
                ModelInfo("claude-fable-5-1", "Claude Fable 5.1", context=1_000_000, tier="premium", price=(10.0, 50.0)),
                ModelInfo("claude-opus-5", "Claude Opus 5", context=1_000_000, tier="previous", price=(5.0, 25.0)),
            ),
        ),
        ProviderInfo(
            id="openai",
            label="OpenAI",
            transport="openai_responses",
            key_field="openai_api_key",
            env="OPENAI_API_KEY",
            key_url="https://platform.openai.com/api-keys",
            key_hint="sk-proj-",
            key_hints=("sk-proj-", "sk-"),
            cost="paid",
            base_url="https://api.openai.com/v1",
            check={"sdk": "openai", "call": "models.list"},
            defaults={"brain": "openai@gpt-6.1-sol", "quick": "openai@gpt-6-luna", "eyes": "openai@gpt-6.1-sol"},
            brains=("openai",),
            roles=("brain", "quick", "eyes", "camera"),
            models=(
                ModelInfo("gpt-6.1-sol", "GPT-6.1 Sol", context=400_000, tier="recommended", price=(2.0, 10.0)),
                ModelInfo("gpt-6-luna", "GPT-6 Luna", context=400_000, tier="cheap", price=(0.10, 0.50)),
                ModelInfo("gpt-6-astra", "GPT-6 Astra", context=400_000, tier="premium", price=(10.0, 50.0)),
            ),
        ),
        ProviderInfo(
            id="groq",
            label="Groq",
            transport="openai_compat",
            key_field="groq_api_key",
            env="GROQ_API_KEY",
            key_url="https://console.groq.com/keys",
            key_hint="gsk_",
            cost="free",
            base_url="https://api.groq.com/openai/v1",
            check={"method": "GET", "path": "/models", "auth": "bearer"},
            defaults={"brain": "groq", "quick": "groq", "eyes": "groq_vision"},
            brains=("groq", "groq_vision"),
            roles=("brain", "quick", "eyes"),
            models=(
                ModelInfo("openai/gpt-oss-120b", "GPT-OSS 120B", sees=False, tier="recommended"),
                ModelInfo("qwen/qwen3.8-27b", "Qwen 3.8 27B", eyes_only=True, preview=True),
            ),
        ),
        ProviderInfo(
            id="cerebras",
            label="Cerebras",
            transport="cerebras",
            key_field="cerebras_api_key",
            env="CEREBRAS_API_KEY",
            key_url="https://cloud.cerebras.ai",
            key_hint="csk-",
            cost="paid",  # (capped by NEO_CEREBRAS_DAILY_BUDGET)
            base_url="https://api.cerebras.ai/v1",
            check={"method": "GET", "path": "/models", "auth": "bearer"},
            defaults={"brain": "cerebras", "quick": "cerebras", "eyes": "cerebras_vision"},
            brains=("cerebras", "cerebras_vision"),
            roles=("brain", "quick", "eyes", "camera"),
            models=(
                ModelInfo("gpt-oss-120b", "GPT-OSS 120B", sees=False, tier="recommended"),
                ModelInfo("qwen-3.8-27b", "Qwen 3.8 27B"),
            ),
        ),
        ProviderInfo(
            id="openrouter",
            label="OpenRouter",
            transport="openai_compat",
            key_field="openrouter_api_key",
            env="OPENROUTER_API_KEY",
            key_url="https://openrouter.ai/keys",
            key_hint="sk-or-",
            cost="paid",  # (pay as you go; a few models are free)
            base_url="https://openrouter.ai/api/v1",
            # /models answers without a key: /key is what proves one works (and says its credit)
            check={"method": "GET", "path": "/key", "auth": "bearer"},
            defaults={},  # the user picks a model (its ids are vendor-prefixed)
            brains=("openrouter",),
            roles=("brain", "quick", "eyes"),
        ),
        ProviderInfo(
            id="local",
            label="NEO's model on this Mac (Gemma)",
            transport="local",
            key_field=None,
            env=None,
            key_url="",
            key_hint="",
            cost="this_mac",
            base_url="http://127.0.0.1:8080/v1",  # python -m neo2 --local
            check={"method": "GET", "path": "/models", "auth": "none"},
            defaults={"brain": "local", "quick": "local"},
            brains=("local",),
            roles=("brain", "quick"),
        ),
    )
}


@dataclass(frozen=True)
class Template:
    """What the "Other endpoint (OpenAI-compatible)" form starts from."""

    id: str
    label: str
    base_url: str
    env: str | None = None
    key_url: str = ""
    key_hint: str = ""
    models: dict[str, str] = field(default_factory=dict)  # role → model id ("" or absent: from the live list)
    tools: bool = True
    vision: bool = False
    short_tool_ids: bool = False
    check: dict[str, str] = field(default_factory=lambda: {"method": "GET", "path": "/models", "auth": "bearer"})
    needs_key: bool = True


TEMPLATES: dict[str, Template] = {
    t.id: t
    for t in (
        Template(
            "xai", "xAI (Grok)", "https://api.x.ai/v1", env="XAI_API_KEY", key_url="https://console.x.ai",
            key_hint="xai-", models={"brain": "grok-4.7", "quick": "grok-4.7"},
        ),
        Template(
            "deepseek", "DeepSeek", "https://api.deepseek.com", env="DEEPSEEK_API_KEY",
            key_url="https://platform.deepseek.com/api_keys",
            models={"brain": "deepseek-v4-pro", "quick": "deepseek-flash"},
            check={"method": "GET", "path": "/user/balance", "auth": "bearer"},
        ),
        Template(
            "mistral", "Mistral", "https://api.mistral.ai/v1", env="MISTRAL_API_KEY",
            key_url="https://console.mistral.ai/api-keys", short_tool_ids=True,  # (9-character tool-call ids)
        ),
        Template(
            "together", "Together", "https://api.together.xyz/v1", env="TOGETHER_API_KEY",
            key_url="https://api.together.ai/settings/api-keys",
        ),
        Template(
            "ollama", "Ollama (on this Mac)", "http://localhost:11434/v1", needs_key=False,
            check={"method": "GET", "path": "/models", "auth": "none"},
        ),
        Template(
            "lmstudio", "LM Studio (on this Mac)", "http://localhost:1234/v1", needs_key=False,
            check={"method": "GET", "path": "/models", "auth": "none"},
        ),
        Template("other", "Other endpoint", ""),
    )
}  # fmt: skip


def provider(pid: str) -> ProviderInfo | None:
    return PROVIDERS.get(pid)


def known_model(pid: str, model: str) -> ModelInfo | None:
    p = PROVIDERS.get(pid)
    return next((m for m in p.models if m.id == model), None) if p else None


def as_dict(p: ProviderInfo) -> dict[str, Any]:
    """A provider as the Brains & Keys window lists it (no key, no value of one)."""
    return {
        "id": p.id,
        "label": p.label,
        "transport": p.transport,
        "cost": p.cost,
        "key_url": p.key_url,
        "key_hint": p.key_hint,
        "roles": list(p.roles),
        "env": p.env,
        "check": dict(p.check),
    }


# ---- what a brain can do: attributes, never names -------------------------------------------------

# The seeing fallbacks a step with a picture may ask when the chain's own brains can't (the order
# neo2.core.providers.EYES keeps): Gemini Flash, Flash-Lite, Claude, then Groq's vision model. Kept
# for compatibility — an Anthropic key alone still makes Claude one ("Screenshots: only the brains I
# picked", cloud_eyes="off", turns it off). A provider added since never joins on its own: only
# where the user gave it a role.
IMPLICIT_EYES: tuple[str, ...] = ("gemini", "gemini_lite", "claude", "groq_vision")
# The camera's own fallbacks (neo2.core.vision.answer), after the user's roles: as before.
CAMERA_FALLBACKS: tuple[str, ...] = ("gemini", "cerebras_vision")


@dataclass(frozen=True)
class BrainInfo:
    """What a brain reference can do, from this catalogue and the settings alone (no network, no
    client built). `known`: the brain is defined (a custom endpoint that isn't set up, an OpenRouter
    brain with no model, a placeholder: False)."""

    ref: str
    provider: str  # "gemini", "anthropic", "openai", "groq", "cerebras", "openrouter", "local", "custom:<slug>"
    model: str
    sees: bool
    tools: bool
    eyes_only: bool = False
    on_device: bool = False
    paid: bool = False
    valid: bool = True
    known: bool = True


# The brains NEO had before references, exactly as their name-keyed sets said: (provider, sees,
# eyes_only, on_device, paid, the Settings field of their model).
_LEGACY: dict[str, tuple[str, bool, bool, bool, bool, str]] = {
    "gemini": ("gemini", True, False, False, False, "gemini_model"),
    "gemini_lite": ("gemini", True, False, False, False, "gemini_lite_model"),
    "groq": ("groq", False, False, False, False, "groq_model"),
    "groq_vision": ("groq", True, True, False, False, "groq_vision_model"),
    "cerebras": ("cerebras", False, False, False, True, "cerebras_model"),
    "cerebras_vision": ("cerebras", True, False, False, True, "cerebras_vision_model"),
    "claude": ("anthropic", True, False, False, True, "claude_model"),
    "local": ("local", False, False, True, False, "local_model"),
}
# OpenRouter ids NEO knows to see pictures (its live list says for the rest, in the window).
_OPENROUTER_SEES = ("anthropic/claude", "openai/gpt-", "google/gemini", "x-ai/grok-4")
# What a provider's live model list said a model can do — (sees, calls tools, $/M tokens in and out
# or None) — for the brains whose entry here can't say (OpenRouter's), filled in by
# keycheck.models_list. In memory; what the roles use of it is kept in brains.json too
# (settings.known_models, saved by brains_set), so a restart doesn't forget it.
_LEARNED: dict[tuple[str, str], tuple[bool, bool, tuple[float, float] | None]] = {}
LEARNS = ("openrouter",)


@dataclass(frozen=True)
class Learned:
    sees: bool
    tools: bool
    price: tuple[float, float] | None = None

    def as_note(self) -> dict[str, Any]:
        return {"sees": self.sees, "tools": self.tools, "price": list(self.price) if self.price else None}


def learn(pid: str, model: str, *, sees: bool, tools: bool, price: Any = None) -> bool:
    """Remember what `pid`'s live list said `model` can do and costs (describe and the caps read
    it). True when that differs from what was known: a brain built on the old one is rebuilt."""
    if pid not in LEARNS or not model:
        return False
    pr: tuple[float, float] | None = None
    try:
        if price is not None:
            a, b = (float(x) for x in price)
            pr = (a, b) if a >= 0 and b >= 0 else None
    except (TypeError, ValueError):
        pr = None
    before = learned(pid, model)
    _LEARNED[(pid, model)] = (bool(sees), bool(tools), pr)
    return before != Learned(bool(sees), bool(tools), pr)


def learned(pid: str, model: str, s: Any = None) -> Learned | None:
    """What `pid`'s list said of `model`: this run's (keycheck.models_list), else what brains.json
    kept for the roles (settings.known_models). None: nothing."""
    got = _LEARNED.get((pid, model))
    if got is not None:
        return Learned(*got)
    st = _settings(s)
    note = ((getattr(st, "known_models", None) or {}).get(pid) or {}).get(model) if st is not None else None
    if isinstance(note, dict):
        pr = note.get("price")
        return Learned(bool(note.get("sees")), bool(note.get("tools", True)), tuple(pr) if isinstance(pr, list | tuple) and len(pr) == 2 else None)  # type: ignore[arg-type]
    return None


def learned_prices(pid: str, s: Any = None) -> dict[str, tuple[float, float]]:
    """$/M tokens per model, as `pid`'s list gave them (this run's, and those brains.json kept)."""
    out: dict[str, tuple[float, float]] = {}
    st = _settings(s)
    for model, _note in (((getattr(st, "known_models", None) or {}).get(pid) or {}) if st is not None else {}).items():
        if (got := learned(pid, model, st)) is not None and got.price:
            out[model] = got.price
    for (p, model), (_sees, _tools, price) in _LEARNED.items():
        if p == pid and price:
            out[model] = price
    return out


def _settings(s: Any = None) -> Any:
    if s is not None:
        return s
    try:
        from neo2.core.config import settings

        return settings()
    except Exception:  # noqa: BLE001 — no agent bound in library mode: what a name alone says
        return None


def provider_of(ref: str) -> str:
    """The provider a reference's brain is on ("" for one that can't be read). No settings needed."""
    from neo2.core.brainref import parse

    r = parse(ref)
    if not r.valid or r.empty:
        return ""
    if r.brain in _LEGACY:
        return _LEGACY[r.brain][0]
    return r.brain  # openai, openrouter, custom:<slug>


def custom_endpoint(ref_or_id: str, s: Any = None) -> Any:
    """The CustomProvider a custom:<slug> reference names, from the settings (None: not set up)."""
    from neo2.core.brainref import parse

    r = parse(ref_or_id)
    s = _settings(s)
    if not r.custom or s is None:
        return None
    return next((cp for cp in getattr(s, "custom_providers", None) or () if cp.id == r.brain), None)


def describe(ref: str, s: Any = None) -> BrainInfo:
    """What `ref` can do. A bare legacy name says exactly what NEO's old name lists did."""
    from neo2.core.brainref import parse

    r = parse(ref)
    if not r.valid or r.empty:
        return BrainInfo(r.text, "", "", sees=False, tools=False, valid=False, known=False)
    if r.brain in _LEGACY:
        pid, sees, eyes_only, here, paid, model_field = _LEGACY[r.brain]
        st = _settings(s) if r.model is None else None
        model = r.model or str(getattr(st, model_field, "") or "")
        if r.model is not None and (km := known_model(pid, r.model)) is not None:
            # (a model named by the reference: what the catalogue knows of it — groq@qwen/qwen3.8-27b
            # sees, as groq_vision does; groq_vision@<a text model> doesn't)
            sees, eyes_only = km.sees, km.eyes_only
        return BrainInfo(r.text, pid, model, sees, True, eyes_only, here, paid)
    if r.brain == "openai":
        model = r.model or str(getattr(_settings(s), "openai_model", "") or "")
        m = known_model("openai", model)
        return BrainInfo(r.text, "openai", model, m.sees if m else model.startswith("gpt-"), True, paid=True)
    if r.brain == "openrouter":
        model = r.model or str(getattr(_settings(s), "openrouter_model", "") or "")
        got = learned("openrouter", model, s) if model else None
        sees, tools = (got.sees, got.tools) if got is not None else (model.startswith(_OPENROUTER_SEES), True)
        return BrainInfo(r.text, "openrouter", model, sees, tools, paid=not model.endswith(":free"), known=bool(model))
    cp = custom_endpoint(r.brain, s)
    if cp is None:
        return BrainInfo(r.text, r.brain, r.model or "", sees=False, tools=False, known=False)
    return BrainInfo(
        r.text, r.brain, r.model or cp.model, cp.vision, cp.tools, on_device=cp.on_device, paid=not cp.on_device
    )


def configured(pid: str, s: Any = None) -> bool:
    """`pid` can be asked: its key is set (Gemini: any of its keys), or it runs on this Mac (NEO's
    local model; an endpoint here). Whether something is listening there is another question."""
    s = _settings(s)
    if s is None:
        return False
    if pid.startswith("custom:"):
        cp = custom_endpoint(pid, s)
        return cp is not None and (cp.on_device or bool((getattr(s, "custom_keys", None) or {}).get(cp.id)))
    if pid == "gemini":
        return bool(getattr(s, "gemini_keys", None))
    p = PROVIDERS.get(pid)
    if p is None:
        return False
    if p.key_field is None:
        return True
    return bool(str(getattr(s, p.key_field, "") or "").strip())


def any_key(s: Any = None) -> bool:
    """Some provider's key is set, or an endpoint the user added is: NEO has a model to ask beyond
    its own local one."""
    s = _settings(s)
    if s is None:
        return False
    if any(configured(pid, s) for pid, p in PROVIDERS.items() if p.key_field):
        return True
    return any(configured(cp.id, s) for cp in getattr(s, "custom_providers", None) or ())


def label_for(ref: str, model: str | None = None, s: Any = None) -> str:
    """A brain as the user reads it: "Claude Opus 5.5", "GPT-6 Luna", "Gemini 3.8 Flash", an
    endpoint's own label ("DeepSeek · deepseek-v4-pro"). Every client may hear it: a key a model
    setting held by mistake shows as "••••" (keyshape.scrub)."""
    from neo2.core.keyshape import scrub

    return scrub(_label_for(ref, model, s))


def _label_for(ref: str, model: str | None = None, s: Any = None) -> str:
    info = describe(ref, s)
    if not info.valid:
        return "a brain NEO doesn't know"
    m = model or info.model
    if info.provider.startswith("custom:"):
        cp = custom_endpoint(info.provider, s)
        name = cp.label if cp is not None else info.provider
        return f"{name} · {m}" if m else name
    p = PROVIDERS.get(info.provider)
    if (km := known_model(info.provider, m)) is not None:
        return f"{km.label} on {p.label}" if p is not None and info.provider in ("groq", "cerebras") else km.label
    if info.provider == "local":
        return p.label if p else "NEO's model on this Mac"
    base = "Claude" if info.provider == "anthropic" else (p.label if p else info.provider)
    return f"{base} · {m}" if m else base


_SHORT = {"anthropic": "Claude", "gemini": "Gemini", "local": "the local model"}


def provider_label(pid: str, s: Any = None) -> str:
    """A provider as NEO names it in a sentence ("Claude", "OpenAI", "OpenRouter", an endpoint's
    own label): the health list, a spending note."""
    if pid.startswith("custom:"):
        cp = custom_endpoint(pid, s)
        return cp.label if cp is not None else pid[len("custom:") :]
    if pid in _SHORT:
        return _SHORT[pid]
    p = PROVIDERS.get(pid)
    return p.label if p is not None else pid


def spoken(ref: str, s: Any = None) -> str:
    """A brain reference as NEO says it ("Claude Haiku 5.5", "OpenAI", "DeepSeek"): a model's name
    when it's a known one, else the provider's (a long model id isn't said aloud)."""
    info = describe(ref, s)
    if not info.valid:
        return "an unknown brain"
    if info.provider.startswith("custom:"):
        cp = custom_endpoint(info.provider, s)
        return cp.label if cp is not None else info.provider[len("custom:") :]
    if (km := known_model(info.provider, info.model)) is not None:
        return km.label
    return {"anthropic": "Claude", "gemini": "Gemini", "local": "the local model"}.get(
        info.provider, PROVIDERS[info.provider].label if info.provider in PROVIDERS else info.provider
    )
