<div align="center">

# 🎙️ Omadive

### Talk. Your Omarchy desktop moves.

**Real-time voice control and MCP desktop automation for [Omarchy Linux](https://omarchy.org) (Hyprland / Wayland)** — inspired by OpenAI Skydive & Freefall, built from the ground up for Linux, privacy-first Push-to-Talk, and any AI provider.

[![CI](https://github.com/webmatze/omadive/actions/workflows/ci.yml/badge.svg)](https://github.com/webmatze/omadive/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Omarchy / Hyprland](https://img.shields.io/badge/Omarchy-Hyprland%200.55%2B-89b4fa)](https://omarchy.org)
[![MCP Compatible](https://img.shields.io/badge/MCP-stdio%20%26%20HTTP-a6e3a1)](https://modelcontextprotocol.io)
[![Status: Phase 3 Complete](https://img.shields.io/badge/Status-Phase%203%20Complete-brightgreen)](#-roadmap)

[Why Omadive](#-why-omadive) · [What You Can Say](#-just-say-it) · [60-Second Quick Start](#-60-second-quick-start) · [MCP Server](#-built-in-mcp-server) · [Architecture](#-architecture) · [Roadmap](#-roadmap)

</div>

---

## ✨ Why Omadive?

OpenAI's **Skydive** showed what real-time voice control feels like — locked to macOS and a ChatGPT Pro subscription. **Freefall** brought bring-your-own-AI to macOS.

**Omadive brings it natively to Omarchy Linux** — and takes advantage of what makes Hyprland special:

- ⚡ **Deterministic Hyprland IPC first, pixels second:** Window management, workspaces, app launching, resizing, splits, floating, and audio run directly over Hyprland's Lua IPC (`hyprctl` JSON state + `hl.dsp.*`) — **no screenshots, no coordinate guessing, sub-second execution.**
- 🔒 **Privacy-first Push-to-Talk by default:** Your microphone stays **100% off** until you hold your PTT key (`F9` or `ALT + SPACE`). Accidental taps (< `350 ms`) and silent holds are discarded locally — **0 bytes ever leave your machine.**
- 🟢 **Native Omarchy Top-Bar Widget:** A Quickshell / QML icon right in your status bar shows live state at a glance (*Off · Ready · Recording · Working · Error*). Left-click toggles; right-click is an instant kill-switch.
- 🔌 **Built-in MCP Server (`stdio` + Streamable HTTP):** Every single desktop tool is automatically exposed via the **Model Context Protocol** — so Claude Code, Gemini CLI, Antigravity, Cursor, or your own agents can drive your desktop too.
- 🧠 **Bring Your Own AI (Cloud or 100% Local):** Works out of the box with **Google Gemini, OpenAI, Anthropic, OpenRouter, Ollama, and `omarchy models`** — plus real-time bidirectional streaming (`omadive mode live`), low-latency local ASR (`whisper-cli` / `sherpa-onnx` / `faster-whisper`), and pluggable local/Tailnet vision-motor workers (`Dexter-1` / `Valen-Decision-1.5`).

### How Omadive Compares

| Feature | OpenAI Skydive | Freefall | **Omadive** |
|---|:---:|:---:|:---:|
| **Operating System** | macOS 26+ | macOS | **Omarchy Linux (Hyprland / Wayland)** |
| **Native Window Manager IPC** | Accessibility / Pixels | Accessibility / Pixels | **Hyprland JSON + Lua IPC (`hl.dsp.*`)** |
| **Native Top-Bar Integration** | ChatGPT Overlay | macOS Menu Bar | **Omarchy Quickshell Plugin (`BarWidget.qml`)** |
| **Push-to-Talk Privacy Guard** | Always-on stream | Voice / Text | **Mic off until held + local silence filter** |
| **Bring Your Own AI Model** | ❌ OpenAI only | ✅ Multi-provider | **✅ Gemini · OpenAI · Claude · OpenRouter · Ollama · `omarchy models`** |
| **100% Local / Offline Stack** | ❌ | ✅ Ollama / vLLM | **✅ Ollama / `omarchy models` + `whisper-cli` / `sherpa-onnx` / `faster-whisper`** |
| **Built-in MCP Server** | ❌ | ❌ | **✅ `stdio` + Streamable HTTP (47 tools + state)** |
| **Screen Vision & Mouse Control** | ✅ Real-time video | ✅ Screenshots + clicks | **✅ AT-SPI + `grim` + `zwlr_virtual_pointer_v1` + Dexter/Valen motor** |
| **License** | Proprietary (Pro tier) | MIT | **MIT (Open Source)** |

---

## 🗣️ Just Say It

Hold `F9` (or `ALT + SPACE`), speak naturally in **English, German, or any language your model supports**, and let go:

> *"Open the browser on workspace 2 and maximize it."*
>
> *"Send the terminal silently to workspace 5 and make this window wider."*
>
> *"Focus Firefox, press Control T, and open github.com."*
>
> *"Toggle floating, make the window smaller, and pin it across all workspaces."*
>
> *"Set volume to 40 percent, pause the music, and focus my editor."*
>
> *"Type git status and press enter."*

👉 Browse **40+ ready-to-use voice commands** in [**EXAMPLES.md**](EXAMPLES.md).

---

## 🧩 What Works Today (23 Desktop Tools)

| Category | Capabilities | Backend |
|---|---|---|
| **Windows & Workspaces** | Open apps (even single-instance browsers on any workspace, following or silently), switch workspaces (`1..10`, `next`, `prev`, `empty`), focus by app/title/direction, move & swap tiled windows, resize by presets or exact pixels, float & center, fullscreen/maximize, toggle split, pin, close | Hyprland Lua IPC (`hyprctl`) |
| **Desktop Awareness** | Live JSON snapshot of active window, open windows, workspaces, and monitors injected on every turn | `hyprctl -j` |
| **Keyboard & Clipboard** | Dictate/type UTF-8 text (with optional Enter), send key chords (`ctrl+shift+t`, `alt+Tab`, `Escape`), read & write system clipboard | `wtype`, `wl-copy`, `wl-paste` |
| **Audio, Media & Web** | Absolute/relative volume (`+10%`, `-15%`), mute/toggle, play/pause/next/previous, desktop notifications, open URLs | `wpctl`, `playerctl`, `notify-send`, `xdg-open` |
| **Safety & Control** | `--dry-run` planning mode, destructive-action guardrails, instant right-click / hotkey cancel | Built-in `ToolRegistry` |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Bar["Omarchy Top Bar (Quickshell QML)"] <-->|Unix Socket JSON-Lines| Daemon["Omadive Daemon (asyncio)"]
    PTT["Hyprland Keybind (F9 / ALT+SPACE)"] -->|ptt-start / ptt-stop| Daemon
    Mic["PipeWire Mic (pw-record / parec)"] -->|PCM only while held| Daemon
    Daemon --> Agent["Desktop Agent + Live Hyprland Snapshot"]
    Agent <--> Providers["AI Providers (Gemini, OpenAI, Claude, Ollama)"]
    Agent --> Registry["Canonical Tool Registry (23 Tools + Safety)"]
    MCP["External AI Agents (Claude Code, Gemini CLI, Cursor)"] <-->|MCP stdio / HTTP| MCPServer["Omadive MCP Server"]
    MCPServer --> Registry
    Registry --> OS["Omarchy Desktop (Hyprland IPC, wtype, wl-copy, wpctl)"]
```

One canonical `ToolRegistry` powers **both** your live voice assistant and the **MCP server** — every new tool added in Phase 2 (screen vision, mouse clicks, scrolling) automatically becomes available to voice *and* external AI agents at once.

---

## 🚀 60-Second Quick Start

### Prerequisites

- **Omarchy Linux** (Hyprland 0.55+ Lua API & Quickshell)
- **PipeWire** (`pw-record` / `wpctl`), `wtype`, `wl-copy`, `playerctl` (pre-installed on Omarchy)
- **[`uv`](https://docs.astral.sh/uv/)** (Python 3.11+)
- A **Google Gemini API key** (free tier works great with `gemini-3.5-flash-lite`)

### 1. Clone & Install

```bash
git clone https://github.com/webmatze/omadive.git
cd omadive
uv tool install --editable .
```

### 2. Add Your Gemini API Key

```bash
mkdir -p ~/.config/omadive
cp .env.example ~/.config/omadive/.env
# Edit ~/.config/omadive/.env and set GEMINI_API_KEY=...
```

### 3. Install the Omarchy Top-Bar Icon

```bash
omadive install-plugin --enable
omarchy-restart-shell
```

Click the new microphone icon in your top bar to arm Omadive:

| Bar Icon Color | State | Meaning |
|---|---|---|
| Theme default (`󰍭`) | `off` / `stopped` | Inactive — microphone disabled |
| 🔵 Blue (`󰍬`) | `armed` / `listening` | Ready (in PTT mode, mic is **still off** until you hold your key) |
| 🟢 Green (`󰍬`) | `recording` / `speech` | Actively recording your voice command |
| 🟡 Yellow (`󰔟`) | `thinking` / `executing` | AI planning & executing desktop actions |
| 🟠 Orange (`󰀦`) | `confirming` | Waiting for local approval (Left-click: Approve · Right-click: Reject) |
| 🔴 Red (`󰍭`) | `error` | Error (hover tooltip for details) |

> **Left-click:** Toggle On/Off (or Approve when confirming) · **Right-click:** Open/close Quick-Settings Popup (mode, providers, TTS, history, Approve/Reject) · **Middle-click:** Instant stop / cancel

### 4. Add Push-to-Talk to `~/.config/hypr/hyprland.lua`

```lua
-- Option 1: Hold F9 to speak (single key, 100% reliable press + release)
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Option 2: Hold ALT + SPACE to speak (Spotlight/Skydive feel; release Space first)
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Optional: Toggle armed state & instant abort (keeps Omadive armed; use `omadive cancel` to also disarm)
hl.bind("SUPER + V", hl.dsp.exec_cmd("omadive toggle --autostart"))
hl.bind("SUPER + Escape", hl.dsp.exec_cmd("omadive abort"))
```

Reload Hyprland and start talking:

```bash
hyprctl reload
```

*(Tip: If `~/.local/bin` isn't in your Hyprland session `PATH`, use `/home/<your-user>/.local/bin/omadive` in the binds above.)*

---

## 🔌 Built-in MCP Server

Want **Claude Code, Gemini CLI, Antigravity, Cursor, or OpenCode** to organize your windows, launch dev environments across workspaces, or inspect your desktop?

### stdio Transport

```json
{
  "mcpServers": {
    "omadive": {
      "command": "omadive",
      "args": ["mcp"]
    }
  }
}
```

Or directly from a local clone via `uv`:

```json
{
  "mcpServers": {
    "omadive": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/omadive", "omadive", "mcp"]
    }
  }
}
```

### Streamable HTTP Transport

```bash
omadive mcp --transport http --host 127.0.0.1 --port 8765
# MCP endpoint: http://127.0.0.1:8765/mcp
```

**Exposed MCP Resources:**
- `omadive://state/desktop` — Live snapshot of active window, open windows, workspaces, and monitors
- `omadive://state/windows` — All open Hyprland windows
- `omadive://state/workspaces` — All workspaces and active workspace ID

---

## ⚙️ Configuration & CLI

### Optional `~/.config/omadive/config.toml`

```toml
language = "en" # "en", "de", "auto", etc.

[provider]
provider = "gemini"
model = "gemini-3.5-flash-lite"
temperature = 0.1
# Optional real-time bidirectional streaming (`omadive mode live`) settings:
# live_model = "gemini-2.5-flash-native-audio-preview-12-2025"  # or "gpt-realtime" for OpenAI
# live_voice = "alloy"   # Optional voice override (OpenAI defaults to "alloy"; omit for Gemini's default voice)
# live_audio_output = true  # Tip: use headphones or PipeWire AEC so speaker output doesn't trigger barge-in

# Optional local STT backends (`whisper-cli` default, or `sherpa-onnx` / `faster-whisper`):
# stt_provider = "sherpa-onnx"         # SenseVoice-Small int8 (~20-40 ms local ASR for EN/ZH/JA/KO/YUE; `uv pip install sherpa-onnx`)
# sherpa_model_dir = "~/.local/share/omadive/models/sherpa-onnx-sense-voice-int8"
# stt_provider = "faster-whisper"      # CTranslate2 Whisper (multilingual incl. German; `uv pip install faster-whisper`)
# faster_whisper_model = "small"

[audio]
activation_mode = "ptt" # "ptt" (Push-to-Talk, default) | "vad" (always-on) | "live" (full-duplex streaming)
ptt_min_ms = 350        # Discard accidental taps shorter than 350 ms
ptt_require_speech = true
backend = "pw-record"   # "pw-record" (PipeWire native) | "parec" (pipewire-pulse)
vad_backend = "rms"     # "rms" (zero-dependency default) | "silero" (neural VAD, `uv pip install silero-vad torch`)
vad_threshold = 0.5
wake_word_enabled = false # Optional local `openWakeWord` gate for hands-free `vad` mode (`uv pip install openwakeword numpy`)
wake_word_models = ["hey_jarvis"] # Built-in openWakeWord model names or custom .onnx/.tflite paths
wake_word_threshold = 0.5
wake_word_window_seconds = 8.0

[safety]
mode = "standard"       # "standard" | "dry-run" | "permissive"
allow_close_window = true
confirm_destructive = true
confirm_pointer = false
notify_on_action = false
osd_feedback = true
speak_replies = false   # Optional spoken confirmations via `omarchy voice say`
# tts_voice = "woman"   # Optional Omarchy voice name (`omarchy voice voice --list`)
audit_max_bytes = 5242880
audit_backup_count = 3
coding_agent = "auto"   # "auto" (prefers direct CLIs) | "claude" | "codex" | "opencode" | "gemini" | "agy" | "omarchy" (uses Omarchy launcher auto-approve)

[fast_path]
enabled = true          # <30ms local pre-router (0 LLM tokens for common commands)

# Optional pluggable live vision-motor worker (e.g. Dexter-1 0.8B / Valen-Decision-1.5)
# Point at a local CUDA GPU, a remote Tailnet GPU (`omarchy models network`), or `"auto"` for `omarchy models`:
[motor]
# endpoint = "ws://127.0.0.1:8766/ws"          # WebSocket motor worker (or ws://<tailnet-host>:8766/ws)
# endpoint = "http://127.0.0.1:8767/mcp"       # Or Streamable HTTP MCP motor server (or "stdio:dexter-mcp")
# endpoint = "auto"                            # Auto-discover running motor worker via `omarchy models status --json`
transport = "auto"                             # "auto" | "websocket" | "mcp"
model_hint = "dexter-1"                        # "dexter-1" | "valen-decision-1.5" | "auto"
allow_keyboard = false                         # Keep false so worker type/key actions escalate to planner safety gates
target_fps = 5.0
max_steps = 40
min_confidence = 0.35

# Optional custom instant voice macros
[[fast_path.macros]]
phrases = ["focus mode", "deep focus"]
reply = "Focus mode enabled on workspace 5."
actions = [
  { tool = "switch_workspace", arguments = { target = "5" } },
  { tool = "toggle_dnd", arguments = {} },
]
```

> **Note on voice + fast-path:** Fast-path always runs on text commands (`omadive run`) and on voice commands whenever speech-to-text transcription runs first (`whisper-cli`, `sherpa-onnx`, `faster-whisper`, `openai-whisper`, or any non-Gemini LLM). In default Gemini native-audio mode (`provider = "gemini"` + `stt_provider = "auto"`), raw audio is sent directly to Gemini without local transcription; set `stt_provider = "whisper-cli"` (or `"sherpa-onnx"` / `"faster-whisper"`) under `[provider]` if you want local `<30ms` fast-path routing for voice even with Gemini as the fallback planner.
>
> **Environment overrides for local speech & vision-motor stack:** `OMADIVE_STT_PROVIDER`, `OMADIVE_SHERPA_MODEL`, `OMADIVE_FASTER_WHISPER_MODEL`, `OMADIVE_VAD_BACKEND`, `OMADIVE_VAD_THRESHOLD`, `OMADIVE_WAKE_WORD`, `OMADIVE_WAKE_WORD_MODELS`, `OMADIVE_WAKE_WORD_THRESHOLD`, `OMADIVE_WAKE_WORD_WINDOW_SECONDS`, `OMADIVE_MOTOR_ENDPOINT`, `OMADIVE_MOTOR_TRANSPORT`, `OMADIVE_MOTOR_MODEL`, `OMADIVE_MOTOR_FPS`, `OMADIVE_MOTOR_MAX_STEPS`, `OMADIVE_MOTOR_MIN_CONFIDENCE`, `OMADIVE_MOTOR_ALLOW_KEYBOARD`.

### One-Command Setup & Packaging

```bash
# Guided setup: installs & enables Omarchy bar plugin, starter .env, optional whisper model & systemd unit
omadive setup --download-whisper turbo --install-service

# Or install the Omarchy bar widget directly from GitHub:
omarchy plugin add https://github.com/webmatze/omadive.git --enable

# Arch / AUR package recipe available in packaging/PKGBUILD
```

### Useful CLI Commands

```bash
# Inspect all 47 registered tools (Hyprland, Wayland, Vision, Pointer, Vision-Motor, Coding, System, and Omarchy-native)
omadive tools

# Preview where Omadive would click on the click-through overlay without actually clicking
omadive --show run --daemon "Click the search bar"

# Verify Hyprland, PipeWire, whisper-cli, Omarchy, and provider readiness
omadive doctor

# Hot-swap your running daemon to 100% local Ollama or Omarchy Models without restarting
omadive provider ollama --model qwen2.5:7b --stt whisper-cli
omadive provider omarchy --stt whisper-cli
omadive provider gemini

# Switch activation mode live (PTT default, always-on VAD, or full-duplex Live streaming with barge-in)
omadive mode ptt
omadive mode vad
omadive mode live

# Toggle optional spoken replies (`omarchy voice say`) live
omadive tts on
omadive tts off
omadive tts toggle --voice woman

# Approve / reject pending destructive actions or abort immediately
omadive confirm
omadive reject
omadive abort

# Inspect auditable command history
omadive history -n 20

# Dry-run any command safely without touching your desktop
omadive --dry-run run "Switch theme to Nord and move Firefox to workspace 3"
omadive run "Open a terminal on workspace 2"

# Switch live between Push-to-Talk and continuous VAD listening
omadive mode ptt
omadive mode vad

# Capture a single spoken command directly from PipeWire
omadive listen-once

# Inspect PipeWire / PulseAudio microphone sources
omadive audio-sources

# Watch live daemon JSON status stream
omadive status --watch
```

### Optional: Auto-Start Daemon via `systemd`

```bash
mkdir -p ~/.config/systemd/user
cp contrib/omadive.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omadive.service
```

---

## 🤖 AI Provider Support

| Provider | Audio Input | Status |
|---|---|---|
| **Google Gemini** (`google-genai`) | Native audio + tool calling (single roundtrip) | ✅ **Available now** |
| **OpenAI** (GPT-4.1 / GPT-4o) | Local `whisper-cli` or OpenAI Whisper + Tools | ✅ **Available now** |
| **Anthropic Claude** | Local `whisper-cli` + Claude Tool Use | ✅ **Available now** |
| **OpenRouter** | Local `whisper-cli` + any OpenRouter model | ✅ **Available now** |
| **100% Local Offline (`Ollama` / `vLLM` / `LM Studio`)** | Local `whisper-cli` (whisper.cpp), zero cloud traffic | ✅ **Available now** |
| **Omarchy Models (`omarchy models`)** | Auto-discovers local & Tailnet models + `whisper-cli` | ✅ **Available now** |

---

## 🗺️ Roadmap

### Phase 1 — Voice Window Manager & MCP Server *(✅ Shipped)*
- [x] 23 deterministic Hyprland (Lua API 0.55+), Wayland keyboard/clipboard, PipeWire audio & media tools
- [x] Native Omarchy Quickshell top-bar widget (`webmatze.omadive`) with live state & tooltip
- [x] Privacy-first Push-to-Talk (`ptt-start` / `ptt-stop`) + optional continuous VAD mode
- [x] Single-instance browser workspace targeting (foreground & silent background launch)
- [x] Google Gemini native audio-to-tool-calling provider
- [x] Full MCP server (`stdio` + Streamable HTTP) exposing all tools & desktop state resources

### Phase 2A — Local-First, Omarchy Superpowers & Safety Gates *(✅ Shipped)*
- [x] Multi-provider support: **Gemini, OpenAI, Anthropic, OpenRouter, Ollama, and `omarchy models`** with live hot-swap (`omadive provider ...`)
- [x] **100% Local Offline Mode:** Zero-dependency `whisper-cli` (whisper.cpp) STT + Ollama / `omarchy models`
- [x] **14 Omarchy-native tools** (37 total): themes, nightlight, DND, stay-awake, zen fullscreen desktop, bar, window gaps, transparency, workspace layouts, brightness, power profiles, reminders, and OSD
- [x] **Hardware-gated local confirmation** for destructive actions (click Omarchy bar icon or `omadive confirm`/`reject`), loop circuit-breakers, `omadive abort`, structured JSONL audit log (`omadive history`), and `omadive doctor`
- [x] Short-term cross-app session memory for natural follow-up commands & native `omarchy osd` feedback

### Phase 2B — Computer Use: Eyes & Hands on Wayland *(✅ Shipped)*
- [x] **Semantic Screen Perception ("Semantic-First, Pixels-Second"):** Linux AT-SPI 2.0 accessibility tree (`get_ui_elements`) + privacy-first window-scoped `grim` screenshots (`capture_screen`) with normalized `0–1000` coordinates and HiDPI/multi-monitor scaling
- [x] **Multimodal Vision Across All Providers & MCP:** Gemini, OpenAI, OpenRouter, Anthropic, Ollama/Omarchy VLMs, and MCP `ImageContent`
- [x] **Zero-Dependency Native Wayland Pointer Control:** Pure-Python `zwlr_virtual_pointer_v1` client (no root, no `uinput`, no `ydotool` required; `ydotool` fallback supported) for `move_mouse`, `click_at`, `drag_mouse`, and `scroll_at`
- [x] **Instant Physical Takeover Guard:** Automatically releases held buttons and aborts automated drags if you move your physical mouse
- [x] **Click-Through Quickshell Target Overlay (`wlr-layer-shell`):** Live reticle & bounding-box highlights, `--show` visual preview mode, and optional `safety.confirm_pointer` click confirmation

### Phase 3 — Real-Time Streaming, Speed & Ecosystem *(✅ Shipped)*
- [x] **Local Fast-Path Pre-Router & Custom Macros:** <30 ms zero-LLM execution for common EN/DE commands & user-defined `config.toml` macros ([#5](https://github.com/webmatze/omadive/issues/5))
- [x] **One-Command Setup, AUR `PKGBUILD` & `omarchy plugin add` Support** ([#10](https://github.com/webmatze/omadive/issues/10))
- [x] **GitHub Actions CI & Offline Evaluation Suite** ([#13](https://github.com/webmatze/omadive/issues/13))
- [x] **Quickshell Quick-Settings Popup & Optional `omarchy voice say` TTS** ([#11](https://github.com/webmatze/omadive/issues/11))
- [x] **XDG `.desktop` App Allowlist, OpenAI Reasoning Models & Audit Log Rotation** ([#12](https://github.com/webmatze/omadive/issues/12))
- [x] **Real-Time Bidirectional Voice:** Gemini Live API & OpenAI Realtime API with instant barge-in (`omadive mode live`) ([#4](https://github.com/webmatze/omadive/issues/4))
- [x] **Coding-Agent Handoff Tool:** Guarded `handoff_coding_task` with active Hyprland project CWD detection for `omarchy agent`, Claude Code, Codex, OpenCode, Gemini CLI & Antigravity ([#9](https://github.com/webmatze/omadive/issues/9))
- [x] **Low-Latency Local ASR (`sherpa-onnx` / `SenseVoice-Small` & `faster-whisper`)** ([#8](https://github.com/webmatze/omadive/issues/8))
- [x] **Local Neural VAD (`Silero VAD`) & Optional Offline Wake Word (`openWakeWord`)** ([#7](https://github.com/webmatze/omadive/issues/7))
- [x] **Pluggable Live Vision-Motor Workers (`Dexter-1 0.8B` / `Valen-Decision-1.5`) via WebSocket & MCP** ([#6](https://github.com/webmatze/omadive/issues/6))

---

## 🧪 Development & Contributing

PRs, ideas, and bug reports are very welcome — especially new provider adapters (`src/omadive/providers/`) and Phase 2 vision/pointer tools!

```bash
uv sync --extra dev
uv run pytest -v
omarchy plugin validate ./plugin/omadive
```

---

<div align="center">

**If Omadive makes your Omarchy setup feel like the future, consider giving it a ⭐ on GitHub!**

*MIT License · Built for the Omarchy & Hyprland community*

</div>
