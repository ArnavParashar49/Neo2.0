# NEO technical reference

[Back to NEO](../README.md) · [Install](../README.md#install-on-macos) · [NotchHub](../README.md#neo-and-notchhub) · [SDK and MCP](../README.md#use-neo-from-your-own-app)

This reference covers the public macOS app. Run examples from the project root with the Python environment activated. Check the model list in **Brains & Keys** for the models your provider currently offers.

| Topic | Sections |
| --- | --- |
| Using NEO | [Desktop controls](#run) · [Controls test](#checking-neos-computer-controls) · [Camera](#the-camera) · [Song identification](#naming-a-song) |
| Your data | [Memory](#memory) · [Privacy](#privacy) |
| Settings | [Providers and roles](#choose-your-brain) · [Environment variables](#configuration) |
| Building | [Routing](#training-the-reflex) · [Add a tool](#adding-a-tool) · [Source map](#project-layout) · [Development](#development) |

## Run

```bash
.venv/bin/python -m neo2                 # voice + core; the overlay connects to it
.venv/bin/python -m neo2 --text -v       # terminal REPL that shows routing and every tool call
cd ui && npm install && npm run tauri dev   # the overlay (npm run tauri build → NEO.app)
```

The overlay lives in the bottom-right corner as a small pill (orb + status + last reply) and expands into a card on
**⌥⌘** (press both, let go), a click, or whenever NEO needs a confirmation; it folds back to the pill after a quiet stretch unless you
pin it. The card shows the conversation as a timeline — your messages, the tools NEO ran (as chips), rendered
markdown replies, and under each reply which brain answered and how long it took (*Groq gpt-oss-120b · 1.4 s*,
*quick action · no model*). Anything that needs your OK surfaces a card showing exactly what will run; ⌘⏎ approves, Esc declines. Setup problems (no API key, microphone blocked, voice down) show at the top of the card. While a turn is in
flight the header shows what's happening ("Gemini 3.8 Flash overloaded, trying next"). The thinking-orb mirrors
NEO's state:

| NEO state | Orb animation |
|---|---|
| idle | breathing |
| listening (mic open) | listening |
| thinking | solving |
| working (running tools) | solving |
| searching (web / search) | searching |
| speaking | composing |
| connecting (opening a voice session) | connecting |
| confirming (waiting for your OK) | shaping |

The mapping lives in `ui/src/App.tsx` (`ORB`).

### Checking NEO's computer controls

If clicking, typing or dragging doesn't seem to work, say **"Neo, check your computer controls"** (or type it
in the overlay; Hinglish works too: *"apne computer controls check karo"*). NEO then spends under a minute on
its own **test window** — a small separate app it starts, top-left on your main display — and drives it only
through its own tools, exactly as a model would: click at a point, right and double click, a screenshot turned
into coordinates (a region and the whole screen), `ax_tree` → click by id, `ax_press`, `ax_set_value`,
`type_text` with Hindi and emoji and with two lines, `hotkey` (Return and a menu shortcut), scrolling down and
up, dragging a piece on a Chess-like board, drag and drop, bringing the window forward with `activate_app`, and
a click on a second display if you have one. The window starts *behind* your app, so the first click shows
whether a click on a window that isn't in front gets through (Chess's board ignores that click).

While it runs, keep your hands off the mouse and keyboard: the first move, click or key press of yours stops it
at once. It never clicks, scrolls or types anywhere but its test window — every event is checked before it is
sent — and it won't start if something covers that window, while another NEO job is still at work, or while a
mouse button is held down. Afterwards it closes the window, puts the pointer back and brings back the app you
were in — unless you've taken over the mouse or keyboard (even as it finishes) or gone to another app: then
it leaves both as they are. The reply lists what worked and what didn't, with what NEO sent, what its tool
answered and what actually arrived; the full report is saved in `~/.neo/selftest/`.

Only your own words start it ("your computer controls", "NEO's", *apne* — "test the input controls" could be
about a game), once per request: no model can, and a model handing your earlier words back doesn't run it
again. For developers, `python -m neo2.core.selftest controls` runs the same test from your own Terminal window, with
that terminal's permissions (Accessibility; Screen Recording for the screenshot checks); it refuses to run as a
command NEO itself runs (its shell tool) or without an interactive terminal.

## The camera

Ask NEO *"what am I holding?"*, *"how many fingers?"* or *"what does this say?"* and it turns on the
Mac's camera. It does this only when you ask it yourself. The camera shows live in the chat, and NEO
answers from one still. On the Mac, Apple Vision reads the picture's labels, the words printed on
things, and your hands and raised fingers. The object detector draws its boxes on the live card, the
way NEO 1 did: everything it's sure of, people as "person", at most ten, each box following its thing.
The answer comes from Gemini,
or from Cerebras's vision model when Gemini is slow or down, with what the Mac found as hints.
`NEO_VISION_CLOUD_OK=false` keeps the still on the Mac and answers from the on-device labels alone.
The camera turns off 20 s after an answer (`NEO_CAMERA_FOLLOW_S`), on the stop button, or on the
card's own stop.

**The object detector** is YOLOE-26s prompt-free by Ultralytics, from NEO 1's YOLO family. Its
vocabulary is open, 4,585 words, but most of them are photo tags rather than things ("fairy",
"share", "jazz artist"), and on camera frames its confident answers in those words were mostly
wrong. So by default it may name only everyday things: about 230 you hold up to a camera or keep on
a desk, COCO's 80 among them, with people as "person". `NEO_VISION_WORDS=all` gives it the whole
vocabulary. NEO runs it through Core ML on the Neural Engine: about 9 ms a frame on an M3 Pro, with
no GPU and no PyTorch.

`scripts/install-app.sh` makes its model the first time, from Ultralytics' weights (40 MB, checked by
size and SHA-256), in a throwaway environment of its own: a minute or two and about 1 GB of memory.
By hand:

```bash
uv run --no-project --python 3.12 --with ultralytics==8.4.165 --with coremltools==9.0 \
    --with numpy==2.3.5 --with torch==2.14.0 --with torchvision==0.29.0 \
    scripts/get_yoloe.py --out ~/.neo/models --yes
```

That writes `~/.neo/models/yoloe-26s-pf.mlpackage` (23 MB). The first time the camera turns on, NEO
compiles it for the Neural Engine (about 2 s, once). Without it, or if it won't load, NEO uses
D-FINE small instead, which knows COCO's 80 objects and runs on the CPU, if its weights are in
`~/.neo/models/dfine-small-coco`. Without either, the card shows no boxes and the answer comes from
Apple Vision and the cloud brain. `NEO_VISION_DETECTOR` picks the detector: `auto` (the default),
`yoloe`, or a D-FINE repo id or folder. YOLOE's weights and the model made from them are AGPL-3.0:
see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Naming a song

Ask NEO *"what song is this?"*, *"which song is playing?"* or *"ye kaunsa gaana hai"* and it listens
for a few seconds and names it: *"That's Blinding Lights by The Weeknd, from After Hours, 2020."* It
listens only when you ask it yourself. While it listens, the chat shows a card with a meter of how loud
the sound is. Then the card shows the song, its cover, and links to it on Apple Music and Shazam.

NEO listens to the room through the microphone. While your Mac is playing something, it also listens
to the Mac's own sound, so it can name a song you hear in headphones. For that it uses the Screen
Recording permission it already asks for; without it, only the microphone listens. It tries to match
after about 3.5 seconds, again at 7 and 11, and stops at the first match. After 12 seconds
(`NEO_SONG_LISTEN_S`) with no match it says it couldn't recognise the song. The stop button, saying
"stop" or the card's own stop end it at once.

What NEO hears stays in memory: it is never saved or logged. Only Shazam's fingerprint of it goes to
Shazam, which is a summary of the sound's strongest frequencies that can't be played back. NEO fetches
the cover art itself. `NEO_SONG_ID=false` turns this off. It uses
[shazamio](https://github.com/dotX12/ShazamIO) (MIT), an unofficial client for Shazam: see
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Memory

NEO remembers three kinds of things, all in one SQLite file on this Mac (`~/.neo/memory.sqlite3`):

- **Facts** about you — your name, your people, what you like, how you want NEO to behave. You can tell it ("remember that I park on level 3"), and it also picks them up from what you say: sentences that state a fact in so many words ("my sister's name is Priya", "I live in Dubai", "mujhe adrak wali chai pasand hai") are read by rules on this Mac the moment you say them, and while NEO is idle the fast brain reads the new lines for the rest. Each fact knows which lines it came from. A newer value replaces the old one (the old one is kept, marked superseded): never two that contradict.
- **The journal** — every line you say or type and every line NEO says, written as it happens (within a quarter of a second, by a background writer: nothing waits for it). A voice session that closes, a quit or a crash loses nothing. Lines of NEO's that quote a page, a mail or a file are marked and never fed back into a prompt; tool outputs are never journaled, only which tools ran.
- **Summaries** — one per conversation, written from the journal once it goes quiet. A conversation that never got one (NEO was killed) gets it at the next start.

**Recall.** Every request — typed, spoken to the on-device voice, or spoken to Gemini Live — starts with a memory block: your profile and lessons, the last three conversation summaries, the last lines said today, and the best search hits for what you just asked. Gemini Live gets it fresh every time a session opens, so "Neo" ten seconds later continues the same conversation. For anything older, the models call `memory_search` (and are told never to say "I don't remember" without it). You can ask directly: "what do you remember about my sister", "what did we talk about yesterday / last week / on Monday", "what do you know about me", "kal humne kya baat ki thi".

**Search** is keyword and meaning together: SQLite FTS5 (Unicode words — Devanagari included — with diacritics folded and English endings stemmed, plus a trigram index for substrings) and MiniLM embeddings held in RAM, fused, then ordered by how much of the question a row covers (rare words count for more), how recent and important it is, and what it is (a fact over a summary over a line). Time phrases ("yesterday", "last week", "kal", "pichle hafte") become a time window. A warm search takes about a millisecond on 20,000 journal lines; the embedding model is never loaded on a request's path (keywords only until it is ready).

**Secrets are never stored.** Passwords, PINs, one-time codes, API keys, tokens and card numbers are masked before anything is written, and "remember my password is …" is refused out loud.

**Forgetting.** "Forget what I said about the Goa trip" finds the facts, the journal lines and the summaries about it, shows you exactly what will go, and deletes them when you say yes; the conversations that lost a line are summarised again without it. *Erase NEO's Memory…* removes everything (see [Privacy](#privacy)).

When an older database is first opened by this version it is upgraded in place, after a copy is kept next to it (`memory.sqlite3.bak-v2`); every memory it held is still there.

| Setting | Default | |
|---|---|---|
| `NEO_MEMORY_JOURNAL` | `true` | keep the journal (off: only what NEO is told to remember is kept) |
| `NEO_MEMORY_RETENTION_DAYS` | `365` | journal lines older than this are deleted; facts and summaries stay (`0` keeps everything) |
| `NEO_MEMORY_EXTRACT` | `rules+llm` | `rules+llm` · `rules` (on this Mac only) · `off` — how facts are taken from what you say |
| `NEO_MEMORY_RECALL_K` | `6` | search hits a request's memory block may carry |
| `NEO_MEMORY_LIVE_INJECT` | `false` | Gemini Live: also send what memory has about a sentence as a note before the model answers. Off until measured on your connection: the log line `[memory] live recall: …` says, for each sentence, whether the note would have arrived in time — a late one would cut the answer short |
| `NEO_CLOUD_MEMORY` | `full` | what of all this goes to cloud models: `full` · `profile` (only your profile facts ride along with requests) · `off` (nothing: no memory block, no search results; summaries are made locally, and no model reads the journal) |

## Choose your brain

NEO thinks with the provider you pick, on your own key. In NEO.app open **Brains & Keys…** from the menu (or NotchHub's Settings → NEO → *Brains & Keys…*): paste a key, test it (no tokens spent), and choose which brain does what. With no model set up yet it opens on a quick setup — pick a provider, paste its key, done — with Gemini preselected (free, no card).

Provider links for setting up a key include [Gemini](https://aistudio.google.com/apikey), [OpenAI](https://platform.openai.com/api-keys), [Anthropic](https://console.anthropic.com/settings/keys), [Groq](https://console.groq.com/keys), [Cerebras](https://cloud.cerebras.ai) and [OpenRouter](https://openrouter.ai/keys). Check billing and data policies directly with the provider. Names in the configuration examples below refer to the models configured by this release. They may change.

**The roles.** *Brain* does tasks with tools. *Quick replies* answers chat turns, writes conversation summaries and memory facts, and cleans up dictation. *Eyes* is the first brain asked for any step with a screenshot or a photo, and for camera questions (empty: the Brain if it sees, then the other brains that see). *Backups* (Automatic by default) are tried when those fail. *Screenshots* — *Only the brains I picked* (`NEO_CLOUD_EYES=off`) or *Other brains with a key may help* — decides whether a configured brain you didn't name may look at a picture when yours can't. *Voice*: with a Gemini key, Gemini Live stays the voice whatever the brain (it answers simple spoken questions itself and hands tasks to your brain); *On this Mac* lets your brain answer everything. NEO checks every choice again: a brain that can't call tools can't be the Brain or a Backup, and Eyes has to see.

What a brain that lacks something means:

- **No tool calling** (some endpoints and local models): Quick replies only; a step that offers tools passes it over.
- **Text only** (Groq's or Cerebras's `gpt-oss`, DeepSeek, most local models): NEO works through the Accessibility tree; a step that must look at the screen goes to Eyes, and with no Eyes it stops and says no brain can see the screen.
- **No Gemini key**: no Gemini Live — the on-device voice (Parakeet, your brain, Kokoro) takes over — and no Laya *lite* mode.
- **A paid Quick replies brain** costs money on every summary and memory extraction: the window suggests the cheap tier (Haiku 5.5, GPT-6 Luna) and marks it *Paid*.

**Where keys live.** A key you paste in Brains & Keys (or `python -m neo2 keys set`) goes to `~/.neo/api_keys.json`; your choices of brain, the endpoints you add and the daily caps go to `~/.neo/brains.json` (no keys in it). Both are mode 0600 in the 0700 `~/.neo`, written whole or not at all, and made only when you save something: NEO never copies a key from a `.env` file or your environment into them, and never writes a brain choice into `.env`. That's *readable only by your Mac account* — any program running as you can read it, just like `~/.neo/.env`; it isn't the Keychain. NEO's own tools never read either file, and a key goes only to the provider (or the endpoint's own host) it was saved for. The window shows a key's last four characters at most; every other client hears only whether one is set.

**Which one wins**, setting by setting: an environment variable, then what was saved in NEO, then a checkout's `.env` (running from source), then `~/.neo/.env`, then the default. So a setup made with `.env` lines keeps working as it was, and the window says when an environment variable wins over what you save there (*Set by environment variable ANTHROPIC_API_KEY*). *Replace* on a key from `~/.neo/.env` saves the new one in NEO, which wins; the `.env` line stays. A brain setting NEO can't read (`NEO_BRAIN=claud`) never stops it from starting: that role is skipped, and the problem list says so. If `api_keys.json` can't be read, NEO treats it as empty and sets it aside as `api_keys.json.bad-<date>` when you next save; the window and `--doctor` say while such copies are there — delete them yourself, they may hold keys. An agent embedded in another app (the `neo2` library, the MCP server) never reads these files.

**In a terminal** (a core you started yourself has no window):

```bash
python -m neo2 keys list                  # each provider: where its key comes from, its last 4
python -m neo2 keys set anthropic         # typed without an echo, never an argument; tested first
python -m neo2 keys test openai           # does it work? (no tokens spent)
python -m neo2 keys remove anthropic
python -m neo2 brain show
python -m neo2 brain set --brain claude@claude-opus-5-5 --quick claude@claude-haiku-5-5 --eyes claude@claude-opus-5-5
python -m neo2 brain set --budget anthropic=5
```

A running NEO picks the change up at once. `python -m neo2 --doctor` lists every provider with where its key comes from, the roles and whether each can answer; `--doctor --test` asks each provider.

**Brain references.** A role holds `<brain>[@<model>]`: `gemini`, `gemini_lite`, `groq`, `groq_vision`, `cerebras`, `cerebras_vision`, `claude` (or `anthropic`), `openai`, `openrouter`, `local` or `custom:<name>`, and after `@` a model id — `claude@claude-haiku-5-5`, `openai@gpt-6-luna`, `openrouter@deepseek/deepseek-v4-pro`, `custom:ollama@qwen3:14b`. A bare name is exactly the brain it always was.

**Daily caps.** Each paid provider can have one (the window's *Spending*, `brain set --budget`, or `NEO_DAILY_BUDGETS='{"anthropic": 2}'`). A paid key saved in Brains & Keys gets $2 a day on its own (Anthropic, OpenAI, OpenRouter); a key from an environment variable or a `.env` file stays uncapped. Each answer's token usage is counted at the catalogue's prices — OpenRouter's at the price its list gives each model — and a model with no known price at the dearest. At 80% NEO says so; once it's spent NEO skips that provider until midnight and says why. An endpoint you add has no price list, so its cap is only suggested (and counts at the dearest price NEO knows). Cerebras keeps its own budget (`NEO_CEREBRAS_DAILY_BUDGET`).

**Other endpoints.** The base URL must be `https://` (`http://` only on this Mac: `localhost`, `127.0.0.1`, `[::1]`), with no user, password or query in it. Set whether it calls tools and whether it sees pictures; *Check tools* sends one tiny request to prove it (it uses a few tokens). A template's own variable (`XAI_API_KEY`, `DEEPSEEK_API_KEY`, `MISTRAL_API_KEY`, `TOGETHER_API_KEY`) wins over a key saved for it, but only at that template's own host; moving an endpoint to another host asks for its key again. A key whose shape names another provider (an `sk-ant-` key in OpenRouter's card) isn't sent at all. From a terminal: `NEO_CUSTOM_PROVIDERS` takes the same endpoints as JSON.

**Claude as the brain.**

1. Get a key at [console.anthropic.com](https://console.anthropic.com/settings/keys).
2. Brains & Keys → *Claude* (or *Providers* → Anthropic → *Add key*) → paste → *Connect*. NEO tests the key, saves it, and makes Claude Opus 5.5 the Brain and Eyes and Claude Haiku 5.5 Quick replies, with a $2 a day cap.
3. With a Gemini key too, Gemini Live stays the voice and Gemini can still look at a screenshot Claude can't take; *Voice → On this Mac* lets Claude answer everything, and *Screenshots → Only the brains I picked* keeps every picture with Claude.

With `.env` lines instead: `ANTHROPIC_API_KEY=…` and `NEO_BRAIN=claude` (Claude Opus 5, or `NEO_CLAUDE_MODEL`; `NEO_FAST_BRAIN=claude@claude-haiku-5-5` and `NEO_EYES_BRAIN=claude@claude-opus-5-5` for the rest). As before, an Anthropic key alone only makes Claude a screenshot fallback.

**OpenAI as the brain.**

1. Get a key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
2. Brains & Keys → *OpenAI* → paste → *Connect*: GPT-6.1 Sol becomes the Brain and Eyes and GPT-6 Luna Quick replies, with a $2 a day cap.
3. The voice and screenshots work as for Claude above.

With `.env` lines: `OPENAI_API_KEY=…`, `NEO_BRAIN=openai@gpt-6.1-sol`, `NEO_FAST_BRAIN=openai@gpt-6-luna`, `NEO_EYES_BRAIN=openai@gpt-6.1-sol`. An OpenAI (or OpenRouter, or endpoint) key alone sends nothing anywhere: only the roles you give it.

## Configuration

Everything is an environment variable with the `NEO_` prefix (or a line in `.env`). The useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `NEO_BRAIN` | `gemini` | the Brain, as a [brain reference](#choose-your-brain): `gemini` · `groq` · `local` · `claude` · `openai` · `openrouter` · `custom:<name>`, each with an optional `@<model>` · `cerebras` (its text model `gpt-oss-120b` for text steps, chat and single actions, ahead of Groq; steps that carry a screenshot go to Cerebras' own `qwen` first, then the other brains that see) · `cerebras_vision` |
| `NEO_FAST_BRAIN` | `groq` | Quick replies: chat-only turns, summaries, memory facts, dictation |
| `NEO_EYES_BRAIN` | — | Eyes: the first brain asked for a step with a screenshot or photo, and for the camera (empty: the Brain if it sees, then the other brains that see) |
| `NEO_BACKUP_BRAINS` | automatic | up to four brains tried after the Brain (and Quick replies): `claude,groq`; `none` for none; automatic: Quick replies backs up the Brain |
| `NEO_LIGHT_BRAIN` | `gemini_lite` | one-step commands that missed the regex fast path; empty: Quick replies' brain (the window empties it when Quick replies isn't Gemini) |
| `OPENAI_API_KEY` · `OPENROUTER_API_KEY` | — | used only where a role names `openai` or `openrouter` (a key alone sends nothing) |
| `NEO_CLAUDE_MODEL` · `NEO_OPENAI_MODEL` · `NEO_OPENROUTER_MODEL` | `claude-opus-5` · `gpt-6.1-sol` · — | the model a bare `claude`, `openai` or `openrouter` means |
| `NEO_DAILY_BUDGETS` | — | dollars a day per provider (JSON or `anthropic=2,openai=1`): see [daily caps](#choose-your-brain) |
| `NEO_CUSTOM_PROVIDERS` | — | OpenAI-compatible endpoints as JSON: `[{"id": "custom:ollama", "label": "Ollama", "template": "ollama", "base_url": "http://localhost:11434/v1", "model": "qwen3:14b"}]` (Brains & Keys saves them in `~/.neo/brains.json` instead) |
| `NEO_GROQ_VISION_MODEL` | `qwen/qwen3.8-27b` | Groq's model that sees: with a Groq key, the last model a screenshot goes to when Gemini (and Flash-Lite, Claude) can't answer; empty turns it off |
| `NEO_CLOUD_EYES` | `auto` | whether a configured brain you didn't name may look at a picture yours can't (Gemini, Flash-Lite, Claude, Groq's vision model). `auto`: yes, except with `NEO_BRAIN=local` and no cloud brain that sees named (the step stops and says so); `on`: yes; `off`: never — only the brains you picked see a picture (before Brains & Keys, `off` read as `auto`) |
| `CEREBRAS_API_KEY` | — | a paid [Cerebras](https://cloud.cerebras.ai) key: `gpt-oss-120b` takes chat and text-only steps wherever Groq would (tried just ahead of it); `qwen-3.8-27b` sees the screen when Gemini is overloaded (ahead of Groq). Never ahead of the local brain when you put it first; with only the local brain named (`NEO_BRAIN`/`NEO_FAST_BRAIN=local`) Cerebras isn't used, and your screenshots go to it only if you also named a cloud brain that sees. No key: nothing changes |
| `NEO_CEREBRAS_DAILY_BUDGET` | `0.50` | dollars a day NEO may spend on Cerebras (usage × price, counted per answer). At 80% it says so; once spent it skips Cerebras until midnight and says why. `0` or `off` turns Cerebras off (no chain names it); so does a value that isn't a dollar amount (a negative number, a typo), with a warning in the log |
| `NEO_CEREBRAS_MODEL` / `NEO_CEREBRAS_VISION_MODEL` | `gpt-oss-120b` / `qwen-3.8-27b` | the text and seeing models (one that `/v1/models` doesn't list for your key is skipped) |
| `NEO_CEREBRAS_PRICES` | published prices | JSON, $ per million tokens: `{"gpt-oss-120b": [0.35, 0.75], "qwen-3.8-27b": [0.99, 1.49]}` (entries override or add models; an unknown model counts at the dearest price) |
| `NEO_VOICE` | `auto` | `auto` (Live if the key allows it, else local) · `live` · `local` · `off` |
| `NEO_REFLEX` | `laya` | `laya` · `lite` (Gemini Flash-Lite) · `off` |
| `NEO_LISTEN_TIMEOUT_S` | `5` | stop listening after this many seconds without speech from you (silero VAD; noise doesn't count) |
| `NEO_WAKE_WORD` | `true` | listen for “Neo”. `true`: the microphone stays open so the wake word can be heard (macOS shows its orange microphone dot all the time). `false`: the microphone is closed while NEO is idle and opens only when you summon NEO by hand — the summon keys (⌥⌘), the orb, push-to-talk — until NEO is idle again (`NEO_LISTEN_TIMEOUT_S`); typed requests never open it, and “what song is this?” opens it just for the listen. Switched while NEO runs from NotchHub's Settings → NEO (“Listen for “Neo””), which writes this line itself (`{"cmd": "set", "name": "wake_word"}`) |
| `NEO_WELLBEING_CHECKINS` | `false` | gentle check-ins: a couple of coughs or sneezes, sniffles, or a few seconds of crying make NEO ask a short, kind question and listen about 5 s for your answer. Detection stays on-device (Apple's sound classifier hears only what NEO's microphone captures while it is open anyway: it never opens it, and with `NEO_WAKE_WORD=false` it hears only the sessions you start, and NEO doesn't listen for a reply). With Gemini Live, the check-in line and ~5 s of your reply audio go to Gemini; neither goes to NEO's journal. The same kind waits 10 min, then 1 h, then 4 h; at most 3 a day; none for the rest of the day after a “no” or two unanswered ones; only while NEO is idle and no other app is playing sound. Switched from NotchHub's Settings → NEO (“Gentle check-ins”) |
| `NEO_WAKE_GATE` | `shadow` | after “Neo”, does anyone actually speak? `shadow` only measures it (shown in “how's NEO doing?”); `on` sends no audio to Gemini until you start speaking (within `NEO_WAKE_GATE_S`, default `3` s; at least `NEO_WAKE_GATE_SPEECH_MS`, default `300` ms of speech), so a false wake costs nothing; `off` turns the check off. Switch to `on` once the report shows few false drops |
| `NEO_MIC_ESCALATE` | `true` | when the microphone goes silent, NEO checks that a reopened stream really hears, retries with growing gaps, tells you once (a note and a notification) if it stays deaf, and says when it is back |
| `NEO_STUCK_BREAKER` | `true` | in computer-control tasks, a step that failed the same way twice is not tried a third time; NEO is told to try something else |
| `NEO_CONTEXT_CAPTURE` | `true` | “this”: when your own words ask about what you selected, copied or are looking at (“summarize what I copied”, “translate this”, “what does this say”), NEO reads the selection, the clipboard or the front window for that one request. It never reads password fields or password-manager copies, keeps nothing, and the text is handled as untrusted content |
| `NEO_CONTEXT_COPY_FALLBACK` | `true` | when a web page doesn't share its selection through Accessibility (Google Chrome, other Chromium browsers, Electron apps), NEO copies it: ⌘C sent to that app alone, the copy's plain text read, then your clipboard put back exactly as it was (every item, every format; an empty one stays empty), even if something fails on the way — and put back again over a copy that lands up to a second late. Only on web pages, never in a text view, a terminal or a password manager's list (where ⌘C may do something else). It never does this while your clipboard holds a private copy (a password manager's), a copy from another device, more than 32 MB or anything it can't keep whole, never on a Mac set to ask before apps read the clipboard, never in a password field, and never reads a copy marked private; if your clipboard couldn't be put back, NEO says so. An app behind NEO's window (you typed to NEO there) may not copy at all — NEO then says it isn't in front; ask by voice or from the notch panel with the app in front. A page may copy something of its own for ⌘C, and a clipboard-history app may keep the copy. `false`: only what Accessibility gives |
| `NEO_SHORTCUTS` | `true` | your macOS Shortcuts as commands: “run my <name> shortcut”. A shortcut the model picks by itself asks first |
| `NEO_SHORTCUTS_NAMES_IN_PROMPT` | `false` | also tell the model your shortcuts' names, so it can suggest them |
| `NEO_LOCAL_MODEL` | `mlx-community/gemma-4-12B-it-4bit` | offline model served by `--local` |
| `NEO_CONFIRM_DESTRUCTIVE` | `true` | set `false` only if you enjoy surprises |
| `NEO_CLOUD_MEMORY` | `full` | what NEO's memory sends to cloud models: `full` · `profile` (stable facts only) · `off` |
| `NEO_LEARN` | `on` | `off` stops Laya recording your requests to learn from (a reflex with no head for its encoder still gets one, trained on the public data alone) |
| `NEO_WORKFLOW_SUGGESTIONS` | `true` | offer a spoken shortcut after the same successful app/site setup repeats three times; stores only a local hash and count |
| `NEO_LEARN_TEACHER` | `off` | `local` · `cloud`: while NEO is idle, a model re-checks up to 50 a day of the requests Laya was least sure about — `local` only with the local model, `cloud` only with the provider that already handled that request |
| `NEO_HOME_LOCATION` | — | where "the weather" means if NEO doesn't know your city (else it guesses from your IP) |
| `NEO_DATA_DIR` | `~/.neo` | memory DB, audit log, models, trained reflex head |
| `NEO_UI_HOST` | `window` | where NEO's UI lives: `window` (NEO.app's own orb and card) · `notch` (NotchHub hosts the same page in the notch; NEO.app keeps its window hidden and its hotkeys; its menu-bar item goes while NotchHub is connected, whose Settings carry the menu). Written by the core itself when NotchHub asks (`{"cmd": "ui_host"}`) and put back to `window` when NotchHub quits — nothing to set by hand |

With NEO.app, keys and brains are set in the menu's *Brains & Keys…* (they apply at once; a change to the Gemini key or the voice asks for a restart). The rest of the settings live in `~/.neo/.env` (menu → *Edit settings file…*, then *Restart NEO*).

## Privacy

NEO keeps its data on this Mac, in `~/.neo` (readable only by you). What leaves it, and where:

| Goes to | What | When |
|---|---|---|
| **Google** (Gemini API, Gemini Live) | what you say and type, the recent conversation, NEO's memory about you (see `NEO_CLOUD_MEMORY`), tool results, and screenshots when a task needs to see the screen | every request that needs a model; voice sessions stream your microphone audio while listening; with gentle check-ins on (`NEO_WELLBEING_CHECKINS`), the check-in line and ~5 s of your reply audio (the sound detection itself stays on the Mac) |
| **Groq** (optional key) | chat turns, and the conversation text when NEO writes a conversation summary or reads it for facts while idle (not with `NEO_CLOUD_MEMORY=off`); a screenshot only when no other model that sees can answer (its vision model, `NEO_GROQ_VISION_MODEL`) | quick answers and summaries; a screen step while Gemini is overloaded or out of quota |
| **Cerebras** (optional paid key) | the same as a Gemini request (what you say and type, the conversation, NEO's memory per `NEO_CLOUD_MEMORY`, tool results); screenshots only to its seeing model, at most two per request | steps and chat turns it answers (ahead of Groq), and screen steps when Gemini is overloaded |
| **Anthropic** (Claude, optional paid key) | the same as a Gemini request, and screenshots and camera stills when it has a role that sees | the roles you gave it; an Anthropic key alone (kept from before) makes Claude a screenshot fallback when no brain you named that sees can answer — *Screenshots → Only the brains I picked* turns that off |
| **OpenAI** (optional paid key) | the same as a Gemini request, and screenshots and camera stills when it has a role that sees | only the roles you gave it |
| **OpenRouter** (optional key) and the company behind the model you picked | the same as a Gemini request, and screenshots when that model sees; OpenRouter passes each request on to the model's own provider | only the roles you gave it |
| **an endpoint you added** (xAI, DeepSeek, Mistral, Together, any URL) | the same as a Gemini request; screenshots only when you said it sees | only the roles you gave it; one on this Mac (Ollama, LM Studio) keeps it all on the Mac |
| **the provider of a key you test** | the key (in a header), for its list of models — no conversation, no tokens; *Check tools* sends one tiny request | when you press *Test*, save a key, or open Brains & Keys (it lists each key's models, kept 10 minutes) |
| **DuckDuckGo, Brave, Bing** | your search queries (raced for speed) | web searches |
| **Open-Meteo**, and **ipinfo.io** if NEO doesn't know your city | the place, or your IP address to guess it | weather |
| any website NEO opens or fetches for you | normal web requests | browsing tasks |

Review the data policies of each provider you enable. Set `NEO_CLOUD_MEMORY=profile` to limit shared context or `NEO_CLOUD_MEMORY=off` to exclude memory from cloud requests. Choosing a local speech engine alone still allows cloud reasoning.

What NEO keeps, and for how long:

- **Memory**: facts and preferences until you delete them ("forget …"); **the journal** of what was said — `NEO_MEMORY_RETENTION_DAYS` (a year), never passwords, codes, keys or card numbers; **conversation summaries** until you erase; **playbooks** (the path of past tasks, without message text) — the newest 300; **spoken routines** (the trigger phrase and app/site launch list) until you delete them. `NEO_MEMORY_JOURNAL=false` keeps no journal at all.
- **Requests Laya learns from** (`reflex_extra.jsonl`: no dictated text, notes, memories, mail, or anything that looks like a code or password) — the latest 2,000 within 180 days; `NEO_LEARN=off` stops it.
- **Logs** (`~/.neo/logs`) record which tools ran and whether they worked — never what you typed, said, sent or read. The **audit log** records confirmed actions (not the words of messages).
- **Your keys**: in `~/.neo/api_keys.json` (see [where keys live](#choose-your-brain)), never in a log — a loaded key that turns up in an error message or a provider's answer is written as `••••` and its last 4 — and never in memory: text you type that starts with a key is sent to no model ("That looks like an API key, so I didn't send it anywhere").
- The overlay and the Brains & Keys window are hidden from screen sharing, recordings and screenshots.

**Erase everything:** menu → *Erase NEO's Memory…* (or `python -m neo2 --forget-all`) deletes memories, the journal, conversation summaries (and the copy of the database kept from before an upgrade), playbooks, spoken routines, workflow-suggestion counters, learned requests and their cached features, logs, the audit log and the logins in NEO's own browser. Your settings and keys stay. No model or web page can trigger it.

## Training the reflex

The heads are trained locally in a few minutes (plus feature extraction the first time):

```bash
.venv/bin/python -m neo2.core.reflex.hf_data    # optional: ~45k public phrasings (English, Hindi, Hinglish) + a benchmark
.venv/bin/python -m neo2.core.reflex.generate   # optional: grow the dataset with Gemini + Groq, cross-labelled
.venv/bin/python -m neo2.core.reflex.generate --focus chat:quick_action   # or --from-confusion FILE, --lang hinglish: ≤300 rows at one weak boundary
.venv/bin/python -m neo2.core.reflex.finetune   # embed (cached per text), fit the heads, gate, save
.venv/bin/python -m neo2.core.reflex.evaluate   # the head on the benchmark: by language and source, recalls, tool/kind, ECE, latency
```

`hf_data` maps open intent, dialogue, function-calling and computer-use sets (CLINC150, MASSIVE en/hi, Hinglish-TOP, TOPv2, MTOP en/hi, Schema-Guided Dialogue, glaive, AgentNet, OmniACT, …) onto NEO's labels — route, tool, task kind, destructive, needs the screen, wants a reply — and writes `~/.neo/reflex_hf.jsonl`. Every source is pinned to a revision and only the columns or byte ranges it needs are downloaded; `neo2/core/reflex/sources.py` lists each one's licence. Some are CC-BY-SA (Hinglish-TOP too: it translates TOPv2), so the rows are built on your Mac and never committed. The Hinglish-TOP, MTOP, CLINC and MASSIVE test splits go to `reflex_eval.jsonl`, a benchmark whose sentences — and their translations and re-punctuated copies, from any source — are never trained on, whichever sources a build uses. NEO's own templates share a few short sentences with it ("next song", "ruk jao"): evaluate on `dataset.benchmark(rows)`, which drops what the head trained on. Leyzer is opt-in (`--with leyzer`): the repository hosting its data is licensed non-commercial, no-derivatives. So is `sentence_types` (no licence stated). Romanised-Hindi templates for every class, including destructive requests and stop phrases ("bas karo", "ruk jao"), are part of NEO's own data (`neo2/core/reflex/templates_hi.py`).

`finetune` embeds every sentence once with Laya's multilingual checkpoint (`NEO_REFLEX_ENCODER=english` keeps the older English one; a head only ever runs on the encoder it was trained for) and fits six small MLP heads on it — intent, destructive, needs the screen, wants a reply, tool and task kind — each a 3-seed ensemble with its loss and temperature chosen on held-out rows. Rows are split by hashes, so every run agrees: a fixed base slice of the public and NEO rows (the anchors), 20% of your verified requests (the user slice), and a calibration slice (10% of your requests plus 1 in 20 public groups). A new head replaces the current one only if it clears absolute floors and ceilings — every time, not just the first: how many destructive, stop and screen requests it catches (judged only on rows whose label a rule didn't write), and how often it goes off by mistake (a short command it would cancel every job on, conversation it would send to the vision agent) — and, against the current head, nothing gets worse by more than a row or two (or a couple of points) or significantly (paired McNemar): your requests, Hinglish and Devanagari, and each of those signals; nor may any of them drift from the first head's numbers (the anchors), so losses too small to reject one at a time can't pile up. Calibration (measured on rows that chose no temperature) alone never keeps NEO without a head. Every run also fits the head a run without your requests would fit — on none of your rows or labels — and "forget everything" puts that one back. With the public data (~50k rows), the multilingual head scores 0.86 on the benchmark (English 0.87, Hinglish 0.89, Devanagari 0.81) at ~12 ms a decision; the English checkpoint's 0.84 (Devanagari 0.70) at ~22 ms.

The best training data is your own usage. When NEO misroutes something, add a line to `~/.neo/reflex_extra.jsonl`:

```json
{"text": "turn off wifi", "intent": "quick_action"}
```

and retrain. Intents are `chat`, `quick_action`, `agent_task`, `stop`.

## Adding a tool

```python
# neo2/core/tools/mine.py
from neo2.core.agent.registry import ToolContext, tool

@tool(
    "wifi",
    "Turn Wi-Fi on or off.",
    {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]},
    risk="reversible", category="system",
    fast_path=[(r"^\s*turn (?P<on>on|off) wi-?fi\s*$", {"on": "<on>"})],
)
async def wifi(a: dict, c: ToolContext) -> str:
    ...
    return "Wi-Fi off."
```

Register the module in `neo2/core/tools/__init__.py` and it is available to every brain, to Gemini Live, and to the zero-LLM fast path. Return `confirm.gated(...)` from a handler to put it behind the confirmation gate.

## Project layout

```
neo2/           the package: `python -m neo2` is NEO.app's core
  core/         NEO itself (the top-level `neo` before 2.1)
    agent/      loop.py (the one agent loop) · session.py (routing) · confirm.py · registry.py · prompt.py
    providers/  catalog.py (every provider, what each brain can do) · gemini.py · claude.py · openai_responses.py · openai_compat.py (Groq, OpenRouter, endpoints, local) · cerebras.py + spend.py (daily caps) · keycheck.py (key tests, model lists) · base.py (neutral message format)
    keystore.py · brains.py · brainref.py · cli_keys.py    Brains & Keys: the key store, the roles, brain references, `neo2 keys` / `neo2 brain`
    reflex/     laya_reflex.py · features.py · finetune.py · generate.py · dataset.py · schema.py · templates_hi.py · hf_data.py + sources.py (public data)
    tools/      computer/ (gates: every check, frozen · tools_ax/pointer/keys/label/apps · ax, input, pointer, screen, apps, shell) · browser.py · browser_live.py (the chat's live card) · system.py · web.py · memory_tool.py · music/ (naming a song: capture, recognize, the song card)
    voice/      wake.py · local.py · live.py · audio.py · pipeline.py
    vision/     the camera's eyes: apple.py (Apple Vision) · yolo.py + detect.py (object boxes) · pipeline.py · answer.py
    memory/     store.py (SQLite: facts, journal, summaries, playbooks; hybrid search) · journal.py (the background writer) · extract.py (facts from what is said) · summarize.py · redact.py (secrets never stored) · timephrase.py · embed.py
    server/     ws.py (websocket to the overlay)
    selftest/   controls.py ("check your computer controls") · testwin.py (its test window) · watch.py (its safety)
  sdk/ · adapters/ · mcp/ · providers.py    the library other apps embed (AsyncAgent, Agent, host tools)
neo             a checkout's compatibility shim for the old name (not in the wheel)
ui/             Tauri 2 + React overlay (src/App.tsx, src/ws.ts, src-tauri/src/lib.rs)
tests/          2,100+ tests, no network or real model (tests/sdk: the library)
```

## Development

For the full macOS suite, use Python 3.12 with the same test dependencies as CI. The control tests also check the MCP server’s tools.

```bash
uv venv --python 3.12
uv pip install -r requirements.lock
uv pip install -c requirements.lock -e ".[dev,mcp]"
.venv/bin/python -m pytest -q
.venv/bin/ruff check neo neo2 tests scripts  # neo2-codemod: keep (check the neo compatibility shim too)
cd ui && npx tsc --noEmit && (cd src-tauri && cargo check)
```

The suite can't act on your Mac: in NEO's own test runs (`tests/conftest.py` turns the switch on first thing, and so does any pytest run of NEO from its source tree), `neo2/core/effects.py` refuses every real effect (opening apps or pages, AppleScript, keystrokes and clicks, Accessibility actions, sound, permission prompts, model and web requests including web searches and loopback servers the suite didn't start, loading Laya or the on-device voice…) with `EffectRefused`, so a test fakes the step it needs; a test that means the real thing opts in for itself with `with neo2.core.effects.allow(kind):`. A scratch script gets the same with `NEO_NO_EFFECTS=1` in its environment (plus `NEO_DATA_DIR` pointing somewhere temporary), and never reads `~/.neo/.env` or the checkout's `.env`; NEO.app never sets it.

NEO's package moved from `neo/` to `neo2/core/` in 2.1 (the distribution from `neo` to `neo2`). A checkout keeps a small `neo` shim, so an old import or `python -m neo` still works, with a DeprecationWarning, as the very same modules; the wheel has no `neo`. A branch from before the move: if it is older than `c475799` (main just before the move), merge that into it first, then main, so git follows the move and leaves only ordinary conflicts (merged straight in, files the branch changed a lot come back whole under `neo/`). Then run `python scripts/codemod_neo2.py`, `git add` what it moved and any "file location" conflict, run `ruff check --fix neo neo2 tests scripts` (a rewritten import can sort differently) and review the diff. The codemod rewrites imports, module paths in strings and docs, `neo/…` paths and, in NEO's package, `logging.getLogger(__name__)` (to `logger(__name__)`, so the module still logs as `neo.<module>`), and lists anything it can't decide (`--check` changes nothing). A checkout's venv from before 2.1: `uv pip uninstall neo`, then install again; `scripts/install-app.sh` does the same for NEO.app's runtime. After pulling 2.1, run it before `npm run tauri dev` too: a dev build uses that runtime when there is one (or set `NEO_HOME` to a checkout with `neo2` installed), and one from before 2.1 can't start `-m neo2`. <!-- neo2-codemod: keep (names the old paths on purpose) -->

An app with NEO installed isn't one of NEO's test runs, even under its own pytest: its programs and connections, and the actions its users approve for its agents, happen for real. To refuse them in its tests, it starts the test process with `NEO_NO_EFFECTS=1`. That covers the whole process, the app's own programs and connections too, and it takes effect when NEO is first imported. Wrap each step a test really means to make in `with neo2.core.effects.allow("network"):` (or another kind). The allowance is process-wide while the block runs and ends with it.
