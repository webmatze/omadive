# Omadive

**Omadive** brings real-time voice control (inspired by OpenAI Skydive and Freefall) directly to **Omarchy Linux (Hyprland / Wayland)** — complete with a native top-bar toggle widget and a full **MCP (Model Context Protocol) server**, allowing external AI agents (Claude Code, Gemini CLI, Antigravity, Cursor, etc.) to control your desktop as well.

## Phase 1 Features

- **Hyprland Window & Workspace Control (`hyprctl` Lua API / 0.55+)**
  - Launch apps (including friendly aliases like `browser`, `terminal`, `files`, `calculator`, optionally on a target workspace and/or silently in the background)
  - Switch workspaces (`1..10`, `next`, `previous`, `empty`)
  - Focus windows by app class, title, address, or direction
  - Move windows to other workspaces (following or silently)
  - Resize windows using presets (`larger`, `smaller`, `wider`, `narrower`, `taller`, `shorter`) or pixel deltas
  - Move/swap tiled windows, toggle split, float & center, fullscreen/maximize, pin, and close windows
- **Keyboard & Clipboard (Wayland)**
  - Dictate / type text (`wtype`), send keyboard shortcuts (`ctrl+c`, `ctrl+shift+t`, `Return`, …), and read/write the Wayland clipboard (`wl-copy` / `wl-paste`)
- **System & Media**
  - Volume & mute (`wpctl`), media playback (`playerctl`), desktop notifications (`notify-send`), and opening URLs (`xdg-open`)
- **Omarchy Top-Bar Plugin (`plugin/omadive/`)**
  - Native microphone icon right in the Omarchy status bar (Quickshell / QML)
  - Left-click toggles voice control (auto-starting the daemon when needed); right-click immediately stops/cancels
  - Live color status indicator and tooltip (*Inactive / Ready [PTT] / Recording / Working / Error*)
- **Push-to-Talk (Default) & Continuous VAD Mode**
  - In **Push-to-Talk (`ptt`)** mode (default), the microphone stays completely off until you hold your PTT key; accidental short taps (< `350 ms`) and silent holds are discarded locally (0 bytes sent to AI)
  - Switch to continuous Voice Activity Detection (`vad`) anytime via `omadive mode vad`
- **Provider-Agnostic AI Architecture (Starting with Gemini)**
  - Native audio-to-tool-calling pipeline with **Google Gemini** (`google-genai`, default: `gemini-2.5-flash`)
  - Clean `LLMProvider` and `STTProvider` interfaces ready for OpenAI, Anthropic, OpenRouter, and local offline models (Ollama + local Whisper)
- **MCP Server (`omadive mcp`)**
  - Dynamically exposes **every** registered desktop tool and live desktop state resources (`omadive://state/desktop`, `windows`, `workspaces`) over **stdio** and **Streamable HTTP**.

> **Planned for Phase 2:** Screen vision (`grim` / PipeWire screencopy), mouse control (click/scroll/drag via `wlr-virtual-pointer` / `ydotool`), visual overlay feedback, plus OpenAI, Anthropic, and fully local offline mode (Ollama + faster-whisper).

---

## Installation & Setup

### 1. Install Dependencies (with `uv`)

```bash
uv sync
# Optional: install `omadive` globally on PATH (recommended for the bar plugin & Hyprland binds)
uv tool install --editable .
```

### 2. Configure Your Gemini API Key

```bash
mkdir -p ~/.config/omadive
cp .env.example ~/.config/omadive/.env
# Add your GEMINI_API_KEY=... to ~/.config/omadive/.env (or ./.env in this repo)
```

Optionally create `~/.config/omadive/config.toml`:

```toml
language = "en" # or "de", "auto", etc.

[provider]
provider = "gemini"
model = "gemini-2.5-flash"
temperature = 0.1

[audio]
activation_mode = "ptt" # "ptt" (Push-to-Talk) | "vad" (always-on)
ptt_min_ms = 350

[safety]
mode = "standard" # "standard" | "dry-run" | "permissive"
allow_close_window = true
notify_on_action = false
```

### 3. Install & Enable the Omarchy Bar Plugin

```bash
omadive install-plugin --enable
omarchy-restart-shell
```

This links the plugin to `~/.config/omarchy/plugins/webmatze.omadive`, rescans plugins in `omarchy-shell`, enables it, and places it in the right bar section. You can validate the plugin manifest anytime with:

```bash
omarchy plugin validate ./plugin/omadive
```

### 4. Set Up Push-to-Talk Hyprland Keybindings

Add your preferred Push-to-Talk keybinding to `~/.config/hypr/hyprland.lua` (Hyprland 0.55+) and reload with `hyprctl reload`:

```lua
-- Option 1: Hold F9 to speak (single key, 100% reliable press + release)
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Option 2: Hold ALT + SPACE to speak (ergonomic Spotlight/Skydive-style; release Space first)
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Optional: Toggle voice bar state & emergency stop
hl.bind("SUPER + V", hl.dsp.exec_cmd("omadive toggle --autostart"))
hl.bind("SUPER + Escape", hl.dsp.exec_cmd("omadive cancel"))
```

*(If `~/.local/bin` is not in your Hyprland session `PATH`, use the full path `/home/<user>/.local/bin/omadive`.)*

You can switch between Push-to-Talk (`ptt`, default) and continuous listening (`vad`) live at any time:

```bash
omadive mode ptt   # Microphone only opens while holding the PTT key
omadive mode vad   # Continuous listening with local VAD
```

### 5. Optional: Auto-Start the Daemon with systemd

```bash
mkdir -p ~/.config/systemd/user
cp contrib/omadive.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omadive.service
```

---

## Usage

> See [EXAMPLES.md](EXAMPLES.md) for a comprehensive list of voice commands you can use right away.

```bash
# List all registered desktop tools
omadive tools

# List available PipeWire / PulseAudio microphone sources
omadive audio-sources

# Test a text command safely with --dry-run (no desktop mutations)
omadive --dry-run run "Move Firefox to workspace 3 and make the terminal wider"
omadive run "Open a terminal on workspace 2"

# Capture one spoken command from PipeWire and execute it
omadive listen-once

# Run and control the background daemon
omadive daemon
omadive toggle --autostart
omadive status --watch
omadive cancel
```

---

## MCP Server Integration

### stdio (Claude Code, Gemini CLI, Antigravity, Cursor, etc.)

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

Or directly from a local checkout using `uv`:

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

### Streamable HTTP

```bash
omadive mcp --transport http --host 127.0.0.1 --port 8765
# Endpoint: http://127.0.0.1:8765/mcp
```

---

## Running Tests

```bash
uv run pytest
```
