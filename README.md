<div align="center">

# 🎙️ Omadive

### The intent layer for Omarchy Linux.

**Talk, type, or let your AI coding agents drive your entire Hyprland desktop — at deterministic IPC speed, cloud or 100% offline.**

Inspired by OpenAI Skydive & Freefall, built from the ground up for [Omarchy Linux](https://omarchy.org) (Hyprland / Wayland), privacy-first Push-to-Talk, native Quickshell UI, and any AI provider.

[![CI](https://github.com/webmatze/omadive/actions/workflows/ci.yml/badge.svg)](https://github.com/webmatze/omadive/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Omarchy / Hyprland](https://img.shields.io/badge/Omarchy-Hyprland%200.55%2B-89b4fa)](https://omarchy.org)
[![47 Tools · MCP](https://img.shields.io/badge/47%20Tools-MCP%20stdio%20%26%20HTTP-a6e3a1)](https://modelcontextprotocol.io)
[![Status: Phase 3 Complete](https://img.shields.io/badge/Status-All%203%20Phases%20Shipped-brightgreen)](#-roadmap)

[Why Omadive](#-why-omadive) · [Showcase](#-see-what-one-sentence-can-do) · [47 Tools](#-47-desktop-tools-at-a-glance) · [Safety & Privacy](#-safety--privacy) · [60-Second Quick Start](#-60-second-quick-start) · [MCP Server](#-built-in-mcp-server) · [Architecture](#-architecture) · [Roadmap](#-roadmap)

<br/>

<img src="docs/assets/omadive-demo-preview.gif" alt="Omadive real-time demo preview: compound Omarchy workflow, theme switch, Quick-Settings popup, and Wayland pointer control" width="880" />

<sub>*Real-time capture on Omarchy Linux: compound Hyprland + Omarchy voice command, live theme switch & Night Light, and native Quickshell Quick-Settings popup.*</sub>

</div>

---

## ✨ Why Omadive?

Most "AI desktop assistants" take slow screenshots, guess random pixel coordinates, lock you into one cloud vendor, and leave your microphone hot all day.

**Omadive is built the Omarchy way** — fast, deterministic, keyboard-respecting, privacy-first, and native to Hyprland & Quickshell:

- ⚡ **<30 ms Fast Path + Deterministic Hyprland IPC:** Everyday commands (*"workspace 2"*, *"volume 40%"*, *"float and center"*, custom voice macros) run locally in **under 30 ms with 0 LLM tokens**. Complex multi-step window and system commands execute over Hyprland's Lua IPC (`hyprctl` + `hl.dsp.*`) and the Omarchy CLI — **no screenshot guessing.**
- 🎨 **Feels Like First-Party Omarchy:** Ships with a native **Quickshell top-bar widget** (`BarWidget.qml`) with live state colors, a right-click **Quick-Settings popup** (switch modes, providers, TTS, inspect history, approve/reject right in the bar), and **14 Omarchy-native tools** (themes, night light, DND, zen fullscreen, gaps, transparency, layouts, brightness, power profiles, reminders, OSD).
- 👁️ **Semantic-First Vision & Native Wayland Hands:** Reads Linux **AT-SPI 2.0** accessibility trees first. When pixels are actually needed, captures window-scoped `grim` frames, drives a zero-dependency pure-Python **`zwlr_virtual_pointer_v1`** pointer (no root, no `uinput`), renders click-through layer-shell target overlays, and delegates continuous visual drags to pluggable **Dexter-1 / Valen-Decision-1.5** vision-motor workers.
- 🎙️ **Speak Your Way — PTT, Wake Word, or Full-Duplex Live:** Privacy-first **Push-to-Talk** by default (mic stays 100% off until held), hands-free **Silero neural VAD + openWakeWord**, or bidirectional **Gemini Live / OpenAI Realtime** streaming with instant barge-in (`omadive mode live`) and optional `omarchy voice say` spoken replies.
- 🤖 **Coding-Agent Handoff + 47-Tool MCP Server:** Hand off repo tasks from voice straight to **Claude Code, Codex, OpenCode, Gemini CLI, `agy`, or `omarchy agent`** with automatic project detection — *or* connect any of those agents to `omadive mcp` so **they** get all 47 safety-gated Omarchy desktop tools, even if you never touch a microphone.
- 🔒 **Cloud or 100% Offline Local:** Works with **Gemini, OpenAI, Anthropic, and OpenRouter** — or zero-cloud local with **Ollama / `omarchy models` + `whisper-cli` / `sherpa-onnx` / `faster-whisper` + Silero VAD + openWakeWord + local/Tailnet vision-motor GPUs.**

### How Omadive Compares

| Capability | OpenAI Skydive | Freefall | **Omadive** |
|---|:---:|:---:|:---:|
| **Operating System** | macOS 26+ | macOS | **Omarchy Linux (Hyprland / Wayland)** |
| **<30 ms Zero-LLM Fast Path & Macros** | ❌ | ❌ | **✅ Local pre-router + custom `config.toml` macros** |
| **Native Window Manager & OS IPC** | Accessibility / Pixels | Accessibility / Pixels | **Hyprland JSON + Lua IPC (`hl.dsp.*`) + 14 Omarchy tools** |
| **Native Top-Bar Integration** | ChatGPT Overlay | macOS Menu Bar | **Omarchy Quickshell widget + Quick-Settings popup** |
| **Voice Modes** | Always-on stream | Voice / Text | **PTT (default) · Silero VAD · Wake Word · Full-Duplex Live** |
| **Bring Your Own AI Model** | ❌ OpenAI only | ✅ Multi-provider | **✅ Gemini · OpenAI · Claude · OpenRouter · Ollama · `omarchy models`** |
| **100% Local / Offline Stack** | ❌ | ✅ Ollama / vLLM | **✅ Ollama / `omarchy models` + `whisper-cli` / `sherpa-onnx` / `faster-whisper` + local TTS** |
| **Screen Vision & Wayland Pointer** | ✅ Real-time video | ✅ Screenshots + clicks | **✅ AT-SPI + `grim` + `zwlr_virtual_pointer_v1` + Dexter/Valen motor** |
| **Safety & Physical Takeover Guard** | Basic | Basic | **✅ Instant mouse takeover · Bar approval gate · `--dry-run` · `--show` · Audit log** |
| **Coding-Agent Handoff** | ❌ | ❌ | **✅ Guarded handoff to Claude Code, Codex, OpenCode, Gemini CLI, `agy`** |
| **Built-in MCP Server** | ❌ | ❌ | **✅ `stdio` + Streamable HTTP (47 tools + live desktop resources)** |
| **License** | Proprietary (Pro tier) | MIT | **MIT (Open Source)** |

---

## 🎬 See What One Sentence Can Do

Keep your Hyprland keybinds for single actions. Use Omadive for **instant multi-step intent**, **hands-free flow**, **GUI apps without shortcuts**, and **giving your AI agents hands**:

### 1. Instant Speed (<30 ms, 0 LLM Tokens)
Common commands and your own `config.toml` macros bypass the LLM completely:
> *"Workspace 2."* · *"Volume 40 percent."* · *"Float and center."* · *"Focus mode."* *(custom macro → Workspace 5 + Do Not Disturb)*

### 2. Compound Omarchy + Hyprland Workflows
One breath replaces six keybinds and three menus — executed deterministically over Hyprland Lua IPC & Omarchy CLI:
> *"Open Firefox on workspace 2, send this terminal silently to workspace 5, switch the theme to Tokyo Night, and turn on night light."*
>
> *"Remind me in 20 minutes to check the deployment, set power profile to performance, and pause the music."*

### 3. Screen Vision & Wayland Mouse — Only When Needed
For messy web apps, settings dialogs, or sliders without shortcuts, Omadive inspects the AT-SPI UI tree first, falls back to window-scoped `grim` screenshots, and moves a native Wayland pointer — or hands off continuous drags to a Dexter-1 / Valen-Decision-1.5 worker:
> *"Click the Export button and scroll down."*
>
> *"Drag the exposure slider to about 75 percent."* *(preview first with `omadive --show` without clicking)*

### 4. Hands-Free Live Mode + Coding-Agent Handoff
Switch to `omadive mode live` (Gemini Live / OpenAI Realtime with barge-in), lean back, and delegate real engineering work straight from your active terminal or editor project:
> *"Look at what's failing in this repo and hand off fixing the unit test to Claude Code."*

### 5. Even Without a Microphone: 47-Tool MCP Server
Point **Claude Code, Gemini CLI, Antigravity, Cursor, or OpenCode** at `omadive mcp`. Your agents immediately gain deterministic window management, clipboard, screenshots, AT-SPI UI inspection, Wayland pointer control, and Omarchy system controls — all protected by the same safety gates.

👉 Browse **40+ ready-to-use voice commands** in [**EXAMPLES.md**](EXAMPLES.md).

---

## 🧩 47 Desktop Tools at a Glance

One canonical `ToolRegistry` powers **voice**, **CLI**, **full-duplex live**, and the **MCP server** simultaneously:

| Category | Count | Capabilities | Backend |
|---|:---:|---|---|
| **Hyprland Windows & Workspaces** | **15** | Live desktop/window/workspace/monitor snapshots, launch apps (XDG `.desktop` allowlist + single-instance browser workspace targeting, foreground or silent), switch workspaces (`1..10`, `next`, `prev`, `empty`), focus by app/title/direction, move & swap tiled windows, resize by presets or pixel deltas, float & center, fullscreen/maximize, toggle split, pin, close | Hyprland JSON + Lua IPC (`hyprctl`) |
| **Omarchy Native Controls** | **14** | List & switch themes, toggle night light, Do Not Disturb, stay-awake, zen fullscreen desktop, top bar, window gaps, active-window transparency, workspace layouts (`dwindle`/`floating`/`scrolling`), monitor brightness, power profiles, desktop reminders, themed OSD banners | `omarchy` CLI + Quickshell OSD |
| **Wayland Pointer & Vision-Motor** | **7** | Cursor position, move, click (left/right/middle, single/double), smooth drag with physical takeover abort, vertical/horizontal scroll, click-through Quickshell target reticle/box overlay, and continuous visual-motor loop (`run_vision_motor` for Dexter-1 / Valen-Decision-1.5) | Pure-Python `zwlr_virtual_pointer_v1` (`ydotool` fallback) + `wlr-layer-shell` + WebSocket/MCP |
| **Keyboard & Clipboard** | **4** | UTF-8 dictation/typing (with optional Enter), key chords (`ctrl+shift+t`, `alt+Tab`, `Escape`), read & write system clipboard | `wtype`, `wl-copy`, `wl-paste` |
| **Audio, Media & Web** | **4** | Absolute/relative volume (`+10%`, `-15%`), mute/toggle, media play/pause/next/prev/stop, desktop notifications, open URLs | `wpctl`, `playerctl`, `notify-send`, `xdg-open` |
| **Semantic Vision & Screen** | **2** | Fast zero-screenshot **AT-SPI 2.0** interactive UI tree (`get_ui_elements`) + privacy-first active-window `grim` screenshots (`capture_screen`) with normalized `0–1000` HiDPI/multi-monitor coordinates | Linux AT-SPI 2.0 + `grim` |
| **Coding-Agent Handoff** | **1** | Active Hyprland repo CWD detection + pinned, confirmation-gated handoff (`handoff_coding_task`) to Claude Code, Codex, OpenCode, Gemini CLI, `agy`, or `omarchy agent` | Local coding CLIs / `omarchy agent` |

Run `omadive tools` anytime to inspect every registered tool, its risk tier, and its schema.

---

## 🛡️ Safety & Privacy

Giving an AI access to your desktop only works if **you** stay 100% in control at all times:

- **Microphone Off by Default:** In Push-to-Talk mode, PipeWire capture does not even start until you hold your PTT key (`F9` or `ALT + SPACE`). Accidental taps (`< 350 ms`) and silent holds are discarded locally — **0 bytes ever leave your machine.**
- **Instant Physical Mouse Takeover:** Move your physical mouse at any moment during a drag or vision-motor run and Omadive immediately aborts, releases held buttons, and returns control to you.
- **Hardware-Gated Top-Bar Approval:** Destructive actions (`close_window`, `handoff_coding_task`, and optionally pointer clicks via `confirm_pointer = true`) pause and turn the top-bar icon **Orange** with pinned target details — **Left-click** (or `omadive confirm`) to approve, **Right-click** (or `omadive reject`) to deny.
- **Dry-Run, Visual Preview & Instant Kill-Switch:** Plan safely with `omadive --dry-run`, preview click/motor targets on a click-through overlay with `omadive --show` without clicking, abort anything mid-flight with `SUPER + F9` / middle-click / `omadive abort`, and keep vision-motor worker keyboard injection disabled by default (`allow_keyboard = false`).
- **Rotating Local Audit Log:** Every tool execution, decision, and approval is logged locally (`omadive history -n 20`) with automatic log rotation.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Bar["Omarchy Top Bar + Quick-Settings (Quickshell QML)"] <-->|Unix Socket JSON-Lines| Daemon["Omadive Daemon (asyncio)"]
    PTT["PTT / Silero VAD / Wake Word / Live Audio"] -->|PipeWire PCM| Daemon
    Daemon --> FastPath["<30 ms Local Fast Path & Macros"]
    Daemon --> Agent["Desktop Agent + Live Hyprland Snapshot"]
    Agent <--> Providers["AI Providers (Gemini, OpenAI, Claude, OpenRouter, Ollama, Omarchy Models)"]
    FastPath --> Registry["Canonical Tool Registry (47 Tools + Safety & Approval Gates)"]
    Agent --> Registry
    MCP["External Agents (Claude Code, Gemini CLI, Cursor, Codex)"] <-->|MCP stdio / HTTP| MCPServer["Omadive MCP Server"]
    MCPServer --> Registry
    Registry --> OS["Omarchy OS (Hyprland Lua IPC · Omarchy CLI · AT-SPI · grim · zwlr_virtual_pointer_v1 · Vision-Motor · Coding CLIs)"]
```

One daemon and one `ToolRegistry` serve every interface — voice, CLI, full-duplex streaming, and MCP.

---

## 🚀 60-Second Quick Start

### Prerequisites & External Dependencies

- **Core (pre-installed on Omarchy Linux):** Hyprland 0.55+ Lua API, Quickshell, `pipewire-audio` (`pw-record`), `wireplumber` (`wpctl`), `grim`, `wtype`, `wl-clipboard` (`wl-copy`), and the `omarchy` CLI
- **Python runtime:** Python 3.11+ via **[`uv`](https://docs.astral.sh/uv/)** (or Arch packages via [`packaging/PKGBUILD`](packaging/PKGBUILD))
- **AI backend:** Any supported provider — e.g. a free-tier **Google Gemini API key** (`gemini-3.5-flash-lite`), OpenAI, Anthropic, OpenRouter, or **100% local Ollama / `omarchy models`**
- **Optional external tools:** `whisper-cpp` (`whisper-cli`) for offline STT, `ollama` for offline LLMs, `playerctl` for media controls, `libnotify` for desktop notifications, `at-spi2-core` + `python-gobject` for AT-SPI semantic UI trees, and `ydotool` as a fallback pointer backend on non-wlroots compositors

### 1. Download, Verify & Install (Immutable `v0.2.0` Release)

Releases are published as GitHub Immutable Releases (`v0.2.0` = `86e06ccc59108ad220201165c5fbe1ca6671101a`) with a published SHA-256 checksum and a committed `uv.lock` dependency lockfile. The command below chains download, checksum verification, extraction, and lockfile-enforced install with `&&` so nothing unpacks or installs if verification fails:

```bash
curl -fsSLO https://github.com/webmatze/omadive/releases/download/v0.2.0/omadive-0.2.0.tar.gz && \
echo "e4d1bd7cdb3b90d45c5cc8eb5b89d6f7e958f6b5c7214ebd151de7c2d269c2b9  omadive-0.2.0.tar.gz" | sha256sum -c - && \
mkdir -p ~/.local/share/omadive-src ~/.local/bin && \
tar -xzf omadive-0.2.0.tar.gz -C ~/.local/share/omadive-src && \
cd ~/.local/share/omadive-src/omadive-0.2.0 && \
uv sync --locked --no-dev && \
ln -sf "$PWD/.venv/bin/omadive" ~/.local/bin/omadive
```

### 2. One-Command Guided Setup (Recommended — Zero API Keys)

By default, Omadive uses **`provider = "auto"`** and **`stt_provider = "auto"`**: it picks a running local or paired-Tailnet **`omarchy models`** server (or the Omarchy model you name in `model`, started if needed), then any cloud API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`), then local Ollama, then an installed-but-stopped Omarchy model (started on demand) — with zero manual config files to edit. A pinned `model` such as `gpt-4.1` selects its own vendor when that key is set, and a reachable `base_url` always wins (contacted without an API key; set `provider` explicitly if it needs one).

```bash
# Sets up local Omarchy text + voice models (via `omarchy models`), installs & enables
# the top-bar plugin, adds F9 Push-to-Talk binds to ~/.config/hypr/bindings.lua,
# and installs the systemd user service:
omadive setup --setup-omarchy --install-bindings --install-service
omarchy-restart-shell
```

*(Already using a cloud API key or existing `omarchy models`? Just run `omadive setup --install-bindings --install-service` — Omadive auto-detects what you already have!)*

<details>
<summary>Or install step by step manually / build the Arch package (`packaging/PKGBUILD`)</summary>

```bash
# Option A: Build & install the SHA-256-verified Arch package from packaging/PKGBUILD
cd ~/.local/share/omadive-src/omadive-0.2.0/packaging
makepkg -si

# Option B: Configure manually from the verified release directory
mkdir -p ~/.config/omadive
cp .env.example ~/.config/omadive/.env
# Optional: edit ~/.config/omadive/.env to add GEMINI_API_KEY=... (not needed if using `omarchy models` or Ollama)

# Optional: download a standalone whisper.cpp GGML model instead of `omarchy voice setup`
omadive setup --download-whisper turbo

# Install & enable the Omarchy top-bar icon from the verified release checkout
omadive install-plugin --enable
omarchy-restart-shell

# Verify everything is ready
omadive doctor
```

</details>

### 3. Push-to-Talk & Kill-Switch (`~/.config/hypr/bindings.lua`)

`omadive setup --install-bindings` adds this block automatically (using `F9` / `SUPER + F9`, which Omarchy leaves free by default; if you already bind them in `~/.config/hypr/*.lua`, it lists those lines and skips) and registers it in Omarchy's `SUPER + K` keybindings menu:

```lua
-- >>> omadive bindings >>>
o.bind_hold("F9", "Omadive Push-to-Talk", "omadive ptt-start --autostart", "Omadive release", "omadive ptt-stop")
o.bind("SUPER + F9", "Omadive abort", "omadive abort")
-- <<< omadive bindings <<<
```

If the daemon isn't running, the first `F9` press only starts and arms it; hold `F9` again to talk.

If you edited `bindings.lua` manually, reload Hyprland and check readiness:

```bash
hyprctl reload
omadive doctor
```

*(Tip: If `~/.local/bin` isn't in your Hyprland session `PATH`, `--install-bindings` automatically writes the full path to `omadive`.)*

### 4. Top-Bar States & Controls

Click the microphone icon in your Omarchy top bar to arm Omadive:

| Bar Icon Color | State | Meaning |
|---|---|---|
| Theme default (`󰍭`) | `off` / `stopped` | Inactive — microphone disabled |
| 🔵 Blue (`󰍬`) | `armed` / `listening` | Ready (in PTT mode, mic is **still off** until you hold your key) |
| 🟢 Green (`󰍬`) | `recording` / `speech` | Actively recording your voice command |
| 🟡 Yellow (`󰔟`) | `thinking` / `executing` | AI planning & executing desktop actions |
| 🟠 Orange (`󰀦`) | `confirming` | Waiting for local approval (interactive **Cancel / Approve** countdown OSD, or bar icon click) |
| 🔴 Red (`󰍭`) | `error` | Error (hover tooltip or open Quick-Settings popup for details) |

> **Left-click:** Toggle On/Off (or Approve when confirming) · **Right-click:** Open/close Quick-Settings Popup (activation mode, providers, TTS, history, Approve/Reject) · **Middle-click:** Instant stop / cancel · **Native OSD:** Multi-line click-through status toast plus an interactive **Cancel / Approve** countdown dialog for guarded actions

### 5. Uninstall / Removal

```bash
# 1. Remove the Omarchy top-bar plugin and reload the shell
omarchy plugin remove webmatze.omadive
omarchy-restart-shell

# 2. Stop and remove the optional systemd user service (if installed)
systemctl --user disable --now omadive.service 2>/dev/null || true
rm -f ~/.config/systemd/user/omadive.service
systemctl --user daemon-reload

# 3. Uninstall the CLI backend (choose whichever method you used)
rm -f ~/.local/bin/omadive
rm -rf ~/.local/share/omadive-src
# or if installed via packaging/PKGBUILD:
# pacman -Rns omadive

# 4. (Optional) Remove saved config, API keys, and audit logs
rm -rf ~/.config/omadive ~/.local/share/omadive
```

*(Also remove the `omadive` keybinds you added to `~/.config/hypr/hyprland.lua` and run `hyprctl reload`.)*

---

## 🔌 Built-in MCP Server

Want **Claude Code, Gemini CLI, Antigravity, Cursor, or OpenCode** to organize your windows, inspect AT-SPI UI trees, capture active-window screenshots, or launch dev setups across workspaces?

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

### Streamable HTTP Transport (Optional, Authenticated)

`stdio` is the default and recommended transport. If you explicitly opt into Streamable HTTP, Omadive requires a strong printable-ASCII Bearer token (`>= 32` chars via `OMADIVE_MCP_AUTH_TOKEN` or a `0600` `--auth-token-file`), rejects all requests carrying a browser `Origin` header (no CORS), validates loopback `Host` headers (with optional `--allowed-host` for local reverse proxies), and **requires TLS (`--tls-certfile` + `0600` `--tls-keyfile`)** for any non-loopback bind host:

- **`--http-scope read` (default):** Read-only desktop state and inspection tools — note this includes `capture_screen`, `get_ui_elements`, and `get_clipboard` (can inspect visible screen and clipboard contents).
- **`--http-scope control`:** Adds desktop action tools — including `open_app`, `type_text`, `press_keys`, and pointer input (effectively interactive desktop control as your user). Destructive tools (`close_window`, `handoff_coding_task`) and `safety.confirm_tools` remain blocked over HTTP unless `--allow-destructive` is also explicitly passed on the CLI (never inherited from `safety.mode = "permissive"`).

```bash
export OMADIVE_MCP_AUTH_TOKEN="$(openssl rand -hex 32)"

# Loopback read-only (default scope):
omadive mcp --transport http --host 127.0.0.1 --port 8765

# Loopback with explicit desktop control authorization:
omadive mcp --transport http --host 127.0.0.1 --port 8765 --http-scope control

# Non-loopback listener requires TLS:
omadive mcp --transport http --host 0.0.0.0 --port 8765 \
  --tls-certfile /path/to/cert.pem --tls-keyfile /path/to/key.pem
```

Clients must send `Authorization: Bearer <token>` on every request to `/mcp`.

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

### Essential CLI Commands

```bash
# Inspect all 47 registered tools (Hyprland, Omarchy, Vision, Pointer, Vision-Motor, Coding, System)
omadive tools

# Verify Hyprland, PipeWire, STT, Wayland virtual pointer, screencopy, vision-motor & provider readiness
omadive doctor

# Preview click / vision-motor targets on the click-through overlay without actually clicking
omadive --show run --daemon "Click the search bar"

# Dry-run any command safely without touching your desktop
omadive --dry-run run "Switch theme to Nord and move Firefox to workspace 3"
omadive run "Open a terminal on workspace 2"

# Hot-swap your running daemon to 100% local Ollama or Omarchy Models without restarting
omadive provider ollama --model qwen2.5:7b --stt whisper-cli
omadive provider omarchy --stt whisper-cli
omadive provider gemini

# Switch activation mode live (PTT default, continuous VAD/wake-word, or full-duplex Live with barge-in)
omadive mode ptt
omadive mode vad
omadive mode live

# Toggle optional spoken replies (`omarchy voice say`) live
omadive tts on
omadive tts off
omadive tts toggle --voice woman

# Approve / reject pending confirmations or abort any action immediately
omadive confirm
omadive reject
omadive abort

# Inspect auditable command history & live daemon state
omadive history -n 20
omadive status --watch

# Single-shot PipeWire capture & microphone inspection
omadive listen-once
omadive audio-sources
```

### Optional: Auto-Start Daemon via `systemd`

```bash
mkdir -p ~/.config/systemd/user
cp contrib/omadive.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omadive.service
```

---

## 🤖 AI Provider & Speech Stack

| Provider / Backend | Voice & Multimodal Support | Status |
|---|---|---|
| **Google Gemini** (`google-genai`) | Native audio-to-tools + **Gemini Live API** (`mode live`) + Vision | ✅ **Available now** |
| **OpenAI** (GPT-4.1 / GPT-4o / o-series reasoning) | Local STT or OpenAI Whisper + **OpenAI Realtime API** (`mode live`) + Vision | ✅ **Available now** |
| **Anthropic Claude** | Local STT (`whisper-cli` / `sherpa-onnx` / `faster-whisper`) + Claude Tool Use + Vision | ✅ **Available now** |
| **OpenRouter** | Local STT + any OpenRouter tool/vision model | ✅ **Available now** |
| **100% Local Offline (`Ollama` / `vLLM` / `LM Studio`)** | Local STT + Silero VAD + openWakeWord + local TTS — **zero cloud traffic** | ✅ **Available now** |
| **Omarchy Models (`omarchy models`)** | Auto-discovers local & Tailnet LLMs, VLMs, and vision-motor workers | ✅ **Available now** |
| **Vision-Motor Workers** (`Dexter-1 0.8B` / `Valen-Decision-1.5`) | WebSocket (`ws://`/`wss://`) & MCP (Streamable HTTP / `stdio:`), local or Tailnet GPU | ✅ **Available now** |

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
- [x] **14 Omarchy-native tools** (37 total): themes, night light, DND, stay-awake, zen fullscreen desktop, bar, window gaps, transparency, workspace layouts, brightness, power profiles, reminders, and OSD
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

PRs, ideas, and bug reports are very welcome — especially new provider adapters (`src/omadive/providers/`), fast-path rules, vision-motor worker integrations, and Omarchy workflows!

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
