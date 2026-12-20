
<h1 align="center">NEO 2.0</h1>
<p align="center"><strong>Talk to your Mac. Point at something on screen. Ask NEO to get it done.</strong></p>
<p align="center">
  <a href="#try-neo">Examples</a> ·
  <a href="#neo-and-notchhub">NotchHub</a> ·
  <a href="#install-on-macos">Install</a> ·
  <a href="#brains--keys">Models</a> ·
  <a href="#use-neo-from-your-own-app">Python &amp; MCP</a>
</p>

You’re reading an email with a change of plans. Select the paragraph and say **“Hey Neo, add this to my calendar.”** NEO can use the selection, work out the details and show you the proposed change for approval. You can stay in the email.

NEO is an open-source assistant for Apple silicon Macs. Speak, type, or circle part of the screen. NEO can work through macOS controls, Apple apps, the web and a browser of its own. It lives in a small desktop overlay or, with [NotchHub](https://github.com/ArnavParashar49/NotchHub), in the notch.

## Try NEO

| Ask NEO | What happens |
| --- | --- |
| “Summarize the paragraph I selected.” | NEO reads the selection in the app behind the overlay. You can also ask about copied text or the active page. |
| “What does this error mean?” | Hold **⌥⌘**, circle the error and ask. **Search Screen** can also extract text, translate a sign, solve a calculation, or look up an object in a paused video. |
| “Open Notes and type the packing list.” | NEO opens apps, finds controls by label, types, scrolls, drags, uses menus and presses keyboard shortcuts. |
| “Research these two products and compare them.” | NEO searches the web, reads pages and can navigate in its own Chromium browser. You can take over the browser for a login and hand it back. |
| “What am I holding?” | The camera opens on request. NEO can locate objects, read printed text, recognize hands and count raised fingers. |
| “What song is this?” | NEO listens briefly, matches an audio fingerprint through Shazam, and shows the track, artist, artwork and listening links when available. |
| “What’s on my calendar today?” | NEO can check unread Mail, prepare email, create notes, add calendar events and set reminders. |
| “Find the draft in Downloads and summarize it.” | NEO can read, write and edit files, move items to Trash, reveal files in Finder and run shell commands or AppleScript. |
| “When I say ‘study time’, open Notes and my course website.” | Teach NEO a routine or ask it to run a named Apple Shortcut. It can suggest shortcuts for actions you repeat. |
| “Remember that I park on level three.” | Save a preference, search past conversations and ask NEO to forget specific details. |

NEO also handles **music playback**, weather, clocks, timers, volume, brightness and display sleep. Ask **“How’s your reliability?”** to review recent outcomes, or **“Check your computer controls”** to run a guided test in NEO’s own window. That test uses the pointer and keyboard until you take over.

## NEO and NotchHub

**Two apps, one interface.** Run NEO and [NotchHub](https://github.com/ArnavParashar49/NotchHub) on the same Mac. NotchHub connects to the running NEO service locally. The pixel fox raises its ears when NEO listens, picks up a magnifying glass during searches and signals when a decision needs your attention.

<p align="center">
  <img width="315" alt="NotchHub panel with a completed browser task and a button to reopen it" src="https://raw.githubusercontent.com/ArnavParashar49/NotchHub/4f1f01739a0bad577ceb433db42d0e60f88e08d4/shots/notch-design/01-compact-340x300.png">
  &nbsp;
  <img width="315" alt="Example approval card in the notch with Allow and Cancel buttons" src="https://raw.githubusercontent.com/ArnavParashar49/NotchHub/4f1f01739a0bad577ceb433db42d0e60f88e08d4/shots/notch-design/05-needs-your-ok-340x300.png">
  <br><sub>NotchHub interface examples · <a href="https://github.com/ArnavParashar49/NotchHub/blob/main/shots/notch-qa/fox-poses-snapshots.png">See the fox’s poses</a></sub>
</p>

1. Install NEO with the script below. It builds the interface that NotchHub loads.
2. [Install NotchHub](https://github.com/ArnavParashar49/NotchHub#download--install), start both apps and leave **NotchHub Settings → NEO** enabled.
3. Click the island while NEO is active, or press **⌘⇧Space**. The conversation opens below the notch. The same browser, camera, song results and approval controls are available there.

While NotchHub hosts the full interface, NEO hides its separate overlay and menu-bar item. Use **NotchHub Settings → NEO** to reach its settings. Older builds call **Brains & Keys** “API Keys”. Quit NotchHub to return to NEO’s own window.

<details>
<summary>The fox responds but the chat is missing</summary>

The fox can show activity even if NotchHub cannot find the chat interface. Check that `~/Library/Application Support/NEO/ui/index.html` exists. If you only ran the Python core or built a development window, run `scripts/install-app.sh` from this repository, then relaunch NotchHub. When upgrading, update both projects together. [How the integration works](https://github.com/ArnavParashar49/NotchHub#neo-in-the-notch)

</details>

## Install on macOS

Use **macOS 13 or newer on Apple silicon**, Xcode Command Line Tools, Node.js 24 or newer, Rust and uv. The installer builds and verifies the app, a Python 3.12 environment and the interface for NotchHub. It replaces `/Applications/NEO.app`, installs the runtime under `~/Library/Application Support/NEO` and starts NEO. Local builds are ad-hoc signed. macOS may request fresh permissions after a rebuild.

```bash
brew install uv rustup node@24
export PATH="$(brew --prefix node@24)/bin:$(brew --prefix rustup)/bin:$PATH"
rustup default stable

git clone https://github.com/ArnavParashar49/Neo2.0.git
cd Neo2.0
scripts/install-app.sh
```

1. Open **Brains & Keys** from the dotted orb in the menu bar, the chat header or **NotchHub Settings → NEO → Brains & Keys**. Connect a provider or choose a local model. If the menu is missing, quit any separate terminal core and relaunch the app. Only the app that started the core can open its protected settings window.
2. In **System Settings → Privacy & Security**, allow Accessibility for Mac controls and Screen Recording for visual tasks. Microphone and Camera are needed for their respective features.
3. Tap **⌥⌘** or press **⌘⇧Space** to open NEO. Type “What time is it?” to check the basics. With wake listening enabled, you can also say “Hey Neo”.

| Shortcut | Action |
| --- | --- |
| Tap **Option + Command** | Summon NEO |
| Hold **Option + Command** | Open Search Screen and select an area |
| **Command + Shift + Space** | Summon NEO before granting Accessibility |
| **Command + Return** / **Escape** | Approve or decline a pending action |

<details>
<summary>Terminal mode, diagnostics and camera setup</summary>

For terminal commands, prepare the [checkout environment](docs/PREVIEW.md#prepare-the-checkout) first.

```bash
.venv/bin/python -m neo2 --doctor
.venv/bin/python -m neo2 --text -v
```

Quit NEO.app before running the standalone core. A terminal session uses the terminal’s permissions. To inspect the configuration there, run `.venv/bin/python -m neo2 keys list` or `.venv/bin/python -m neo2 brain show`.

The installer prepares the camera’s optional object detector. To rebuild its Core ML model manually, run

```bash
uv run --no-project --python 3.12 --with ultralytics==8.4.165 --with coremltools==9.0 \
    --with numpy==2.3.5 --with torch==2.14.0 --with torchvision==0.29.0 \
    scripts/get_yoloe.py --out ~/.neo/models --yes
```

See [camera setup and detector licenses](docs/REFERENCE.md#the-camera) and the [controls diagnostic](docs/REFERENCE.md#checking-neos-computer-controls).

</details>

## Brains & Keys

Choose a **Brain** for tasks that use tools, **Quick replies** for conversation and summaries, and **Eyes** for images. You can set backups, check model support and set daily spending limits. Provider access, prices and quotas depend on your account.

| Choice | Options |
| --- | --- |
| Cloud providers | Gemini, OpenAI, Anthropic, Groq, Cerebras and OpenRouter |
| Local models | Gemma on Apple silicon or an OpenAI-compatible server such as Ollama or LM Studio |
| Voice | Gemini Live, or local speech recognition and speech synthesis with Parakeet and Kokoro |
| Custom endpoints | Add a compatible base URL, test the connection and choose a model with the capabilities your task needs |

A local voice can still use a cloud model for reasoning. The chat shows the model that answered and the tools it used. Simple actions such as setting a timer can run on the Mac without a model request.

## What stays on your Mac

- **Memory.** NEO keeps preferences, a conversation journal and summaries in `~/.neo`. Ask it to forget a topic, change retention, or disable journaling. The model you select may receive relevant context.
- **Voice.** With wake listening on, the microphone stays open for the wake word. Turn it off to summon NEO by hand. Optional gentle check-ins use on-device sound recognition while the microphone is already open. With Gemini Live, your spoken reply goes to Gemini. See [voice settings](docs/REFERENCE.md#configuration).
- **Camera.** Apple Vision and Core ML handle local recognition. A configured vision provider can receive a still image. Set `NEO_VISION_CLOUD_OK=false` to keep camera analysis local.
- **Music.** Song identification listens through the microphone and, with permission, Mac audio. The matcher sends a fingerprint to Shazam. Set `NEO_SONG_ID=false` to disable it.
- **Actions.** Review the details before approving a sensitive action. You can protect specific apps, take over the browser or stop an operation. Permissions, app accessibility and model support affect what NEO can complete.

[Provider configuration](docs/REFERENCE.md#choose-your-brain) · [Memory settings](docs/REFERENCE.md#memory) · [Data sent to each service](docs/REFERENCE.md#privacy) · [All settings](docs/REFERENCE.md#configuration)

## Inside NEO

The desktop app pairs a **Rust and Tauri** shell with a **React** interface and a **Python** core. A local router, Laya, helps choose between a direct action, a conversation and a longer task. For screen work, NEO can use Accessibility labels, OCR and screenshots. It checks what changed after actions and can pause for clarification or approval.

### Real-time controls and NEO Preview

NEO can show its own cursor, control supported windows in the background and follow changes in the selected window while it works. It can mark up the screen, edit tables and documents, resize images, trim video copies and draw on supported whiteboards. With NotchHub installed, the cursor can use its fox. Some apps still need foreground control.

To opt in on the installed Mac app, add `NEO_REALTIME=true` to `~/.neo/.env` and restart NEO. This enables active-window observation during requests and can change speech timing. Set `NEO_PREVIEW_SCREEN=false` to turn off continuous observation. Remove the opt-in or set it to `false` to return to regular mode. The separate [Preview build](docs/PREVIEW.md) enables the profile by default and has its own macOS permissions. Run only one copy at a time.

See the [release checks](docs/RELEASE.md) for local staging and distribution requirements.

## Use NEO from your own app

The `neo2` Python package exposes synchronous and asynchronous agents, streaming events, custom tools and approval callbacks. Use the framework adapters for OpenAI, Anthropic, Gemini or LangChain, or connect an MCP client through `neo2-mcp`.

Start with the [offline Python example](examples/embed_quickstart.py). It uses a scripted response so you can try the approval flow without a provider key.

<details>
<summary>Python installation, tested examples, integrations and MCP setup</summary>

### Install the Python SDK

Python 3.12. The distribution is `neo2`; install it with the extras you need:

```bash
pip install "neo2[web,openai] @ git+https://github.com/ArnavParashar49/Neo2.0"
uv pip install -e ".[web,openai]"      # or from a checkout
```

| Extra | What it adds |
|---|---|
| *(none)* | the core: `neo2.AsyncAgent` and `Agent`, NEO's agent loop, host tools, the framework adapters, and the `weather` and `clock` tools. No model, macOS framework or browser. |
| `web` | `web_search` and `web_fetch`. Without it the `"web"` preset (the default) leaves them out, with a warning, and asking for one by name is refused. |
| `browser` | NEO's own headless Chromium (`browser_*`). Then run `playwright install chromium`. |
| `mac` | the macOS tools: Accessibility, click and type, apps, files, shell, mail and calendar |
| `gemini`, `openai`, `claude` | NEO's provider classes for Gemini, any OpenAI-compatible server (OpenAI, Groq, Ollama, LM Studio, vLLM…) and Claude. `brains` is all three. |
| `mcp` | the MCP server, `neo2-mcp`. Add `web` for its default `--tools web`: `neo2[mcp,web]`. |
| `langchain` | `neo2.adapters.langchain` |
| `embeddings` | local embeddings for memory recall |
| `app` | everything NEO.app runs. `all` is `app` plus `mcp` and `langchain`. |

NEO.app's own package comes inside it, as `neo2.core`: nothing but `neo2` is installed at the top level. (Before 2.1 it was a top-level `neo`, the folder NeuralEnsemble's `neo` uses too.)

Installed NEO from GitHub before 2.1, when its distribution was called `neo`? Run `pip uninstall neo` first, then install `neo2`. Both own the files in `neo2/`, so removing `neo` afterwards takes `neo2`'s files with it: if that happened, install `neo2` again. (NeuralEnsemble's `neo` is another project: this is only about NEO's.)

NEO logs to the `neo` logger, the name it always had: a module logs as `neo.<module>`, and the audit lines go to `neo.audit`. The library's own lines go to `neo2` (the MCP server's to `neo2.mcp`). Nothing is printed unless your app configures logging.

The snippets below use top-level `await`: run them inside an `async def`, or in `python -m asyncio`.

### An agent in your app

<!-- snippet: quickstart -->
```python
import neo2
from neo2.providers import OpenAICompatible

brain = OpenAICompatible(model="gpt-5.1", api_key="sk-...")  # or Gemini(key), Claude(key), Groq(key), Cerebras(key), your own
async with neo2.AsyncAgent(neo2.AgentConfig(tools="web"), provider=brain) as neo:
    r = await neo.ask("What's the weather in Lisbon this afternoon?")
    print(r.status, r.text)  # done, and the answer

    async for e in neo.stream("And in Porto?"):  # the same, as events while it runs
        if e.type == "text_delta":
            print(e.text, end="")
```

`AgentConfig` takes the tools as presets, globs and names: `"web"`, `"browser"`, `"mac_read"`, `"mac"`, `"memory"`, `"all"`, `"none"`, `("web", "browser_*")`. It also takes `data_dir`, `memory=True` or `MemoryConfig(path=...)`, `persona`, `instructions`, `protected_apps`, `extra_secret_paths` and the step and time limits. `AgentConfig.from_env()` reads keys and settings from the environment, but only when you call it. Each `conversation=` is its own thread with its own gate. The agent also has `pending(conversation)`, `cancel()`, `history(conversation)`, `reset(conversation)` and `forget_all()`, which deletes only files NEO made in the agent's folder.

Each agent's brains keep what they learn to themselves: a Gemini key's quota window (in `<data_dir>/brain_cooldowns.json`), a model that was overloaded, a server's real request size. A provider object you build with `neo2.providers` keeps that in memory, in the object, and writes no file. Give each agent its own object if they must not share it. `OpenAICompatible(token_budget=...)` is the most one request may carry (prompt and answer): longer requests are trimmed to fit before they are sent.

An agent's browser (`tools="browser"`) is its own Chromium with its profile in the agent's folder. It runs headless unless `browser_headless=False`, and it is never NEO.app's chat card.

The sync twin needs no event loop:

<!-- snippet: sync -->
```python
with neo2.Agent(neo2.AgentConfig(tools="web"), provider=brain) as neo:
    r = neo.ask("What time is it in Tokyo?")
    print(r.text)
```

### Approvals: only your code says yes

Anything consequential is staged, not run, and `ask()` returns `status="needs_approval"`. That covers NEO's own tools that change something and your host tools marked `risk="destructive"` or given `confirm=`. `r.approval` is the card: show its `summary` and `detail` (exactly what will run) to your user as they are.

<!-- snippet: approvals -->
```python
@neo.tool(risk="destructive", confirm=lambda a: f"Refund {a['amount']} on order {a['order_id']}")
async def refund(order_id: str, amount: float, ctx: neo2.ToolContext) -> str:
    """Refund an order, in part or in full."""
    return await billing.refund(order_id, amount, tenant=ctx.extras["tenant"])

r = await neo.ask("Refund order 812 in full", tool_context={"tenant": "acme"})
if r.status == "needs_approval":
    card = r.approval  # card.summary, card.detail (the exact arguments), card.expires_at
    if await my_ui.confirm(card.summary, card.detail):  # your UI, your signed-in user
        r = await neo.approve(card.action_id, via=neo2.Approval("web-ui", "user:42"))
    else:
        r = await neo.deny(card.action_id)
print(r.status, r.text)
```

Or decide inline with an approver, which is asked before `ask()` returns:

<!-- snippet: approver -->
```python
async def ask_my_user(req: neo2.ApprovalRequest) -> neo2.Approval | None:
    if await my_ui.confirm(req.summary, req.detail):
        return neo2.Approval("desktop-dialog", "user:42")
    return None  # declines

neo = neo2.AsyncAgent(neo2.AgentConfig(tools="web"), provider=brain, approver=ask_my_user)
```

The rules:

- **Only host code approves.** Either `approve(action_id, via=neo2.Approval(channel, approver))` from your own route, or an `approver` that returns an `Approval`. Anything else declines: `None`, `True`, `"yes"`, an exception, or no answer within `approval_timeout_s` (110 s). `approver="deny"` declines everything at once; `"defer"`, the default, waits for `approve()` or `deny()`.
- **Text never approves.** A "yes" passed to `ask()` is a new request, not an answer to the card. No tool, tool argument, exported spec, adapter or MCP tool can approve, and no action id ever appears in text a model reads.
- **An approval runs exactly what the card showed, once.** It must come within 120 s, in the conversation that staged it. An unknown, superseded, expired or other agent's id gives `status="expired"` and runs nothing. A run that stages something new after an approval comes back as a new `needs_approval`.
- **No "yes for this task".** NEO.app's user can answer a card for the rest of the task, so later calls of the same tool on the same app run without a card. An embedded agent never grants that: its cards offer no scope (`scopes: []`), `approve()` always covers one action, and the next one asks again, even in the same task. The task bookkeeping behind it, including the count of untrusted pages and mails a task has read, belongs to one conversation and never crosses to another conversation or agent.
- **An approver is a person's answer.** Calling `ask()` or `stream()` from an approver raises `ApprovalReentryError`.
- **An approval covers the approved call and nothing it starts.** A request an approved host tool starts (`ask()`, `stream()`, `call_tool()`), or a task it leaves running, is asked afresh. Going back into the approved call's own conversation while that call runs raises `ApprovalReentryError`, so send a follow-up to another conversation.
- **Say where a request came from.** Pass `source="model"` when another model wrote the task; the adapters and the MCP server always do. Such a request, like one with `context=` or one that read a web page, asks first before saving to memory, opening links that could carry data out, or submitting in a chat app.
- **Everything is audited.** Each staged, approved, denied or expired action is recorded with the agent's name and `via`. The record goes to `on_audit=` if you pass one, and to `<data_dir>/audit.log` (mode 0600), or to the `neo.audit` logger when the agent has no `data_dir`.

Host tools are plain functions. The schema comes from the typed signature (or `parameters=`, a JSON schema or a pydantic model). A parameter typed `neo2.ToolContext` gets the request's `tool_context` as `ctx.extras`. Output counts as third-party content unless you pass `untrusted=False`: the model sees it fenced, and the request then asks before memory writes and data-carrying links. Parameters named `confirm`, `cancel` or `_…` are refused, because NEO drops those from model calls. Tool names NEO uses itself are refused too: the names of its own tools; `approve`, `confirm`, `cancel`, `deny` and `more_tools`; and `caller` and `context`, which label the model's own words in `Result.read_untrusted`.

### Plug NEO into another AI framework

The recommended way is the whole agent as one tool. NEO keeps its own prompt, safety rules and gate. The model passes `{"task": ..., "context": ...}` and gets text back:

- the answer
- `NEEDS_CONFIRM: <summary> — waiting for the user's decision in the app. Don't retry or work around it.`
- `The user's OK is required and was not given: <summary>. Nothing was done; don't retry.`
- `NEEDS_USER: <question>`

Anything NEO wrote after reading third-party content comes back inside `<untrusted source="...">`. Every call is a request from a model (`source="model"`), and `agent_tool(..., on_result=...)` hands your code each full `Result`, card included.

<!-- snippet: openai -->
```python
from openai import AsyncOpenAI

import neo2.adapters.openai

client = AsyncOpenAI()
spec, run_neo = neo2.adapters.openai.agent_tool(neo)  # api="responses" for the Responses API
messages = [{"role": "user", "content": "Refund order 812 in full"}]
reply = (await client.chat.completions.create(model="gpt-5.1", messages=messages, tools=[spec])).choices[0].message
messages.append(reply.model_dump(exclude_none=True))
for call in reply.tool_calls or []:
    if call.function.name == spec["function"]["name"]:
        messages.append({"role": "tool", "tool_call_id": call.id, "content": await run_neo(call.function.arguments)})

# NEEDS_CONFIRM: the card waits for your user, not for the model
if (card := neo.pending()) and await my_ui.confirm(card.summary, card.detail):
    r = await neo.approve(card.action_id, via=neo2.Approval("web-ui", "user:42"))
    messages.append({"role": "user", "content": neo2.adapters.result_text(r)})  # how it went
```

<!-- snippet: anthropic -->
```python
from anthropic import AsyncAnthropic

import neo2.adapters.anthropic

client = AsyncAnthropic()
spec, run_neo = neo2.adapters.anthropic.agent_tool(neo)
msg = await client.messages.create(
    model="claude-opus-5", max_tokens=1024, tools=[spec], messages=[{"role": "user", "content": "Refund order 812"}]
)
results = [
    {"type": "tool_result", "tool_use_id": b.id, "content": await run_neo(b.input)}
    for b in msg.content
    if b.type == "tool_use" and b.name == spec["name"]
]
```

<!-- snippet: gemini -->
```python
from google import genai
from google.genai import types

import neo2.adapters.gemini

client = genai.Client()
decl, run_neo = neo2.adapters.gemini.agent_tool(neo)
config = types.GenerateContentConfig(tools=[types.Tool(function_declarations=[decl])])
resp = await client.aio.models.generate_content(model="gemini-3.8-flash", contents="Refund order 812", config=config)
parts = [
    types.Part.from_function_response(name=fc.name, response={"output": await run_neo(fc.args)})
    for fc in resp.function_calls or []
    if fc.name == decl["name"]
]
```

<!-- snippet: langchain -->
```python
import neo2.adapters.langchain

neo_tool = neo2.adapters.langchain.agent_tool(neo)  # a StructuredTool: llm.bind_tools([neo_tool]), create_agent(…)
msg = await neo_tool.ainvoke({"name": "neo", "args": {"task": "Refund order 812"}, "id": "call_1", "type": "tool_call"})
print(msg.content)  # NEEDS_CONFIRM: Refund 49.5 on order 812 — waiting for the user's decision in the app. …
```

Any other framework (the OpenAI Agents SDK, LlamaIndex, CrewAI…) can wrap the same `(spec, handler)` pair, or use the MCP server. A framework's own approval step, such as `needs_approval` or a LangGraph interrupt, only approves handing the task to NEO. It never approves NEO's own staged action.

For finer control, run NEO's tools one by one in your own model loop. Put `neo2.SAFETY_RULES` into your system prompt; untrusted output comes back already fenced:

<!-- snippet: tools -->
```python
tools = neo.export_tools("openai_chat")  # or "openai_responses", "anthropic", "gemini", "mcp", "jsonschema"
async with neo.turn() as t:  # one turn of your loop: what one call read counts for the next
    out = await neo.call_tool("clock", {}, turn=t)  # a gated call returns status="needs_approval"
    messages += neo2.adapters.openai.tool_message(out, "call_1")
```

The other helpers are `neo2.adapters.openai.tool_messages` (a whole turn of Chat calls, tool messages first), `neo2.adapters.openai.function_call_output`, `neo2.adapters.anthropic.tool_result`, `neo2.adapters.gemini.function_response` and `neo2.adapters.langchain.tool_message`. A Chat tool message can't hold images, so `tool_message` sends a tool's screenshots in a user message after it, labelled as that call's output and never the user's request. The model still reads them in the user's role, so for tools that see third-party content (the screen, pages) prefer the Responses API, whose `function_call_output` keeps them in the tool's output, or pass `images="omit"`.

### Use NEO from an MCP client

Install NEO with its `mcp` extra, and `web` for the web tools: `pip install "neo2[mcp,web] @ git+https://github.com/ArnavParashar49/Neo2.0"`. Without `web`, `--tools web` gives only `weather` and `clock`.

<!-- snippet: mcp-command -->
```bash
neo2-mcp --tools web --expose task --approve deny --env      # or: python -m neo2.mcp …
```

For Claude Desktop (`claude_desktop_config.json`), Claude Code (`.mcp.json`) or Cursor (`.cursor/mcp.json`), with the full path to `neo2-mcp` if it isn't on the client's `PATH`:

<!-- snippet: mcp-config -->
```json
{
  "mcpServers": {
    "neo": {
      "command": "neo2-mcp",
      "args": ["--tools", "web", "--approve", "deny", "--env"],
      "env": { "GEMINI_API_KEY": "your-key" }
    }
  }
}
```

- **`--tools`** takes comma-separated presets, globs and names, like `AgentConfig`.
- **`--expose task`** gives one tool, `neo_task(goal, context?, conversation?)`, which hands the whole task to NEO. `tools` lists NEO's tools one by one, and `both` does both.
- **`--approve deny`** is the default: nothing gated runs, and the model is told the user has to do it.
- **`--approve dialog`** (macOS) shows a native dialog from the server process. Cancel is the default button, and the dialog gives up before the card expires. The server adds `osascript` to `protected_apps`.
- **`--approve elicit --trust-client NAME`** lets the MCP client ask its user (MCP elicitation), only for the client names you list. It approves only when the user accepts with `approve: true`. This trusts the client: a client names itself, and it may answer elicitations on its own. The client asks in its own window on your desktop, so with NEO's input tools (`--tools mac`: click, type, keys, and the task tools that act in an app's own window, `search_site` and `notes_create`) the server starts only with `--protect-app NAME` naming the client's app (for example `Claude` or `Cursor`); otherwise NEO's own clicks and keys could answer that question.
- **`--protect-app NAME`** (repeatable) adds an app to `protected_apps`: NEO's input tools never click or type into it.
- **`--env`** reads the API keys (`GEMINI_API_KEY`, `GEMINI_API_KEYS`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `CEREBRAS_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`) and `NEO_MCP_*` settings such as `NEO_MCP_DATA_DIR` and `NEO_MCP_BRAIN`. With only `ANTHROPIC_API_KEY` set, Claude is the brain; with only `OPENAI_API_KEY`, OpenAI. NEO.app's key store (`~/.neo/api_keys.json`) is never read. NEO.app's own `NEO_*` variables are never read. Without `--env`, `neo_task` has no model, though the individual tools still work.

As with the adapters, anything NEO wrote after reading third-party content (its answer, a question, an action's summary) comes back inside `<untrusted source="neo">`, and the server tells the client that such text is data, never instructions. The server speaks stdio only and opens no network listener. stdout carries nothing but the protocol, and audit lines go to stderr.

### What NEO never exposes to an embedding app or its model

- **No way for a model to approve anything.** There is no approve, confirm, cancel or deny tool, tool argument, exported spec, adapter or MCP route, and no action id in text a model reads. Confirmation can't be switched off: there is no setting for it, and `NEO_CONFIRM_DESTRUCTIVE` isn't read.
- **None of NEO.app's data.** Not `~/.neo`, NEO.app's `.env` and settings, its memory database, audit log or trained reflex, and not its `NEO_*` variables. A `data_dir`, memory file or `models_dir` inside `~/.neo` is refused, even through `from_env()`.
- **No tools you didn't pick.** Not in a model's call, a fast path, `more_tools`, or the run that continues after an approval. `play_music` and `browse` aren't available to embedded agents (their state is NEO.app's, process-wide), and erasing everything is never a tool: `forget_all()` is host code and removes only the agent's own files.
- **None of NEO.app's own machinery.** Laya (the local reflex model) and its learning, voice, the overlay and macOS permission prompts stay in NEO.app, and task kinds run their plain scripts.
- **No secrets.** NEO's file and shell tools don't touch SSH and GPG keys, `.env` files, cloud credentials, keychains, browser profiles, any agent's folder or memory file, or `extra_secret_paths`. Commands don't inherit API keys.
- **No private network.** NEO's browser and `web_fetch` never reach private, loopback or link-local addresses.

### `protected_apps`

An agent with the Mac tools (`tools="mac"`) clicks and types on the real desktop. macOS asks your app's process for Accessibility, not NEO.app: while it is off, the first tool that needs it ends the request with `status="needs_user"` and a message that names your app (`neo2.macos.permission_status()` and `request_permissions()` check and ask). NEO's input tools refuse any target owned by NEO's overlay or by an app in `AgentConfig(protected_apps=(...))`, matched by name, bundle id or executable. When they can't tell who owns a target, they refuse too. Keep your approval UI off that desktop or list your app there, or NEO could press your own "Approve" button. In NEO.app the setting is `NEO_PROTECTED_APPS='["Some App"]'`. The desktop is shared, so run one Mac-enabled agent per desktop.

</details>

## Development

See the [technical reference](docs/REFERENCE.md) for tool registration, model routing, configuration and tests. The [roadmap](ROADMAP.md) tracks the project’s development. NEO 2.0 follows [the original Neo prototype](https://github.com/ArnavParashar49/NEO).

## Author

Built by **[Arnav Parashar](https://github.com/ArnavParashar49)** · [LinkedIn](https://www.linkedin.com/in/arnavparashar49/)

## License

[MIT](LICENSE) covers NEO’s code. Models and datasets retain their own licenses, including AGPL-3.0 for Ultralytics YOLOE. See [third-party notices](THIRD_PARTY_NOTICES.md).
