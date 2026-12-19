# Omadive – Voice, Macro & MCP Command Examples

A practical showcase of what you can do with **Omadive** across all **47 desktop tools** — via Push-to-Talk (`F9` / `ALT + SPACE`), continuous Silero VAD / Wake Word, full-duplex Live streaming (`omadive mode live`), the CLI (`omadive run "..."`), or external AI agents over **MCP**.

Omadive understands natural phrasing in **English, German, and other languages** supported by your configured AI provider (`OMADIVE_LANGUAGE` or `language` in `~/.config/omadive/config.toml`) — there is no rigid syntax to memorize.

---

## 1. `<30 ms` Instant Fast-Path & Custom Voice Macros (0 LLM Tokens)

Everyday single commands bypass the LLM completely and execute locally in under 30 ms (works on `omadive run` and whenever local/text STT runs before planning):

| Voice Command (EN / DE) | Instant Action |
|---|---|
| *"Workspace 2."* / *"Arbeitsfläche 2."* | Switches directly to workspace 2 (`switch_workspace`) |
| *"Next workspace."* / *"Empty workspace."* | Jumps to next or next unused workspace |
| *"Volume 40 percent."* / *"Volume up."* / *"Mute."* | Adjusts or mutes PipeWire audio (`set_volume`) |
| *"Pause music."* / *"Next track."* / *"Resume."* | Controls active media player (`media_control`) |
| *"Night light on."* / *"Do Not Disturb."* / *"Zen mode."* | Toggles Omarchy night light, DND, or fullscreen desktop |
| *"Hide top bar."* / *"Toggle window gaps."* / *"Stay awake."* | Toggles bar visibility, Hyprland gaps, or caffeine mode |
| *"Toggle floating."* / *"Maximize."* / *"Fullscreen."* / *"Pin window."* | Instant Hyprland window toggles |

### Ready-to-Paste Custom Macros (`~/.config/omadive/config.toml`)

Chain **any** of the 47 tools behind a single custom phrase — zero tokens, zero latency:

```toml
[[fast_path.macros]]
phrases = ["focus mode", "deep focus"]
reply = "Focus mode enabled on workspace 5."
actions = [
  { tool = "switch_workspace", arguments = { target = "5" } },
  { tool = "toggle_dnd", arguments = {} },
  { tool = "toggle_fullscreen_desktop", arguments = { state = "on" } },
]

[[fast_path.macros]]
phrases = ["presentation mode", "demo mode"]
reply = "Presentation mode active."
actions = [
  { tool = "toggle_dnd", arguments = {} },
  { tool = "toggle_stay_awake", arguments = { mode = "stay-awake" } },
  { tool = "toggle_bar", arguments = { state = "hide" } },
]

[[fast_path.macros]]
phrases = ["night coding", "late night mode"]
reply = "Switched to Tokyo Night with night light on."
actions = [
  { tool = "set_theme", arguments = { theme = "Tokyo Night" } },
  { tool = "toggle_nightlight", arguments = { state = "on" } },
  { tool = "set_brightness", arguments = { percent = 45 } },
]
```

---

## 2. Compound Multi-Step Workflows (The "One Breath" Superpower)

Instead of six keybinds and three menus, say the whole intent in one sentence:

- *"Open Firefox on workspace 2, send this terminal silently to workspace 5, switch the theme to Tokyo Night, and turn on night light."*
- *"Remind me in 20 minutes to check the deployment, set power profile to performance, and pause the music."*
- *"Open a terminal on workspace 2, make it wider, type `htop`, and press enter."*
- *"Move Firefox to workspace 3, switch to workspace 1, and mute the audio."*
- *"Focus the browser, open news.ycombinator.com, and maximize the window."*
- *"Toggle floating, make this window smaller, and pin it across all workspaces."*

---

## 3. Launching Apps & Websites

Omadive launches friendly aliases and any installed XDG `.desktop` application safely (including single-instance browsers targeted to a specific workspace, foreground or silent):

| Voice Command | Action |
|---|---|
| *"Open a terminal."* | Launches your default terminal (`open_app`) |
| *"Open the browser on workspace 2."* | Switches to workspace 2 and opens the browser |
| *"Launch Spotify silently on workspace 4."* | Starts Spotify on workspace 4 without leaving your current workspace |
| *"Open the calculator."* / *"Open the file manager."* | Launches `calculator` or `files` alias |
| *"Start Obsidian."* | Launches any installed `.desktop` application by name |
| *"Open github.com in the browser."* | Opens `https://github.com` in your default browser (`open_url`) |

---

## 4. Workspaces, Windows, Resizing & Layout

| Voice Command | Action |
|---|---|
| *"Switch to workspace 3."* / *"Open an empty workspace."* | Switches to workspace 3 or the next unused workspace (`switch_workspace`) |
| *"Focus Firefox."* / *"Focus the window on the left."* | Focuses by app/title query or direction (`focus_window`) |
| *"Move this window to workspace 3."* | Moves the active window and follows it (`move_window_to_workspace`) |
| *"Send the terminal silently to workspace 5."* | Moves the terminal without switching your active workspace (`follow: false`) |
| *"Move this window to the right."* / *"Swap with the window on the left."* | Moves or swaps tiled windows (`move_window_direction`) |
| *"Make this window larger."* / *"Make the terminal wider."* | Resizes by preset (`resize_window`) |
| *"Make this window 200 pixels taller."* | Resizes by exact pixel delta (`dy: 200`) |
| *"Toggle floating."* / *"Pin this window across all workspaces."* | Floats/centers or pins across workspaces (`toggle_floating`, `pin_window`) |
| *"Go fullscreen."* / *"Maximize this window."* | True fullscreen or bar-preserving maximize (`toggle_fullscreen`) |
| *"Toggle the split direction."* | Switches horizontal/vertical dwindle split (`toggle_split`) |
| *"Close this window."* / *"Close the calculator."* | Confirmation-gated close in standard mode (`close_window`) |

---

## 5. Omarchy Native Controls (14 Built-in Tools)

| Voice Command | Action |
|---|---|
| *"Which themes are installed?"* | Lists all installed Omarchy themes and the active one (`list_themes`) |
| *"Switch theme to Nord."* / *"Change theme to Rose Pine."* | Switches the live Omarchy desktop theme (`set_theme`) |
| *"Turn on night light."* / *"Toggle night light."* | Controls warm screen color temperature (`toggle_nightlight`) |
| *"Toggle Do Not Disturb."* | Silences or restores notifications (`toggle_dnd`) |
| *"Keep the computer awake."* / *"Allow idle again."* | Enables or disables stay-awake mode (`toggle_stay_awake`) |
| *"Enable zen mode."* / *"Toggle fullscreen desktop."* | Hides the top bar and removes window gaps together (`toggle_fullscreen_desktop`) |
| *"Hide the top bar."* / *"Show the top bar."* | Controls Omarchy bar visibility (`toggle_bar`) |
| *"Toggle window gaps."* | Switches Hyprland gaps between zero and default (`toggle_window_gaps`) |
| *"Toggle window transparency."* | Toggles transparency for only the focused window (`toggle_window_transparency`) |
| *"Switch workspace layout to scrolling."* | Sets or cycles workspace layout (`cycle_workspace_layout`) |
| *"Set brightness to 70 percent."* / *"Dim screen by 15 percent."* | Adjusts display brightness (`set_brightness`) |
| *"Switch power profile to performance."* | Sets `power-saver`, `balanced`, or `performance` (`set_power_profile`) |
| *"Remind me in 15 minutes to check the build."* | Creates an Omarchy desktop reminder (`manage_reminders`) |
| *"Show my reminders."* / *"Clear all reminders."* | Lists or clears active reminders (`manage_reminders`) |
| *"Show an OSD message: Recording started."* | Displays a themed Quickshell OSD banner (`show_osd`) |

---

## 6. Dictation, Keyboard Shortcuts, Clipboard, Audio & Media

| Voice Command | Action |
|---|---|
| *"Type: Hello, I'll be right there."* | Types UTF-8 text into the focused window (`type_text`) |
| *"Type git status and press enter."* | Types `git status` followed by `Return` (`press_enter: true`) |
| *"Press Control T."* / *"Press Control Shift T."* | Sends keyboard chords (`press_keys`) |
| *"Copy."* / *"Paste."* / *"Press Escape."* | Sends `ctrl+c`, `ctrl+v`, or `Escape` |
| *"Copy this text to the clipboard: ..."* | Copies text into the Wayland clipboard (`set_clipboard`) |
| *"What is currently in my clipboard?"* | Reads current clipboard text (`get_clipboard`) |
| *"Set volume to 50 percent."* / *"Lower volume by 15 percent."* | Absolute or relative PipeWire volume (`set_volume`) |
| *"Mute audio."* / *"Toggle mute."* | Mutes or toggles audio (`set_volume`) |
| *"Pause the music."* / *"Next track."* / *"Previous song."* | Controls active MPRIS players (`media_control`) |
| *"Show a notification: Standup starts in 10 minutes."* | Sends a desktop notification (`send_notification`) |

---

## 7. Screen Vision, Wayland Pointer & Live Vision-Motor Workers

Omadive prefers **zero-screenshot AT-SPI 2.0 accessibility inspection** first, falls back to privacy-scoped active-window `grim` screenshots only when needed, drives a pure-Python `zwlr_virtual_pointer_v1` cursor, and can delegate continuous visual drags to a configured **Dexter-1 0.8B / Valen-Decision-1.5** vision-motor worker:

| Voice Command | Action |
|---|---|
| *"What buttons are in this window?"* | Queries the Linux AT-SPI accessibility tree with zero screenshots (`get_ui_elements`) |
| *"Look at this window and tell me what error is shown."* | Captures an active-window-only screenshot (`capture_screen`) |
| *"Click the Submit button."* | Locates via AT-SPI or vision and clicks via `zwlr_virtual_pointer_v1` (`click_at`) |
| *"Double-click the second file."* / *"Right-click on the link."* | Double-click or right-click at target coordinates (`click_at`) |
| *"Scroll down on this page."* | Sends Wayland scroll wheel events (`scroll_at`) |
| *"Drag the slider to the right."* | Smooth drag with instant physical mouse takeover abort (`drag_mouse`) |
| *"Show me where the Settings icon is."* | Highlights the target on the click-through Quickshell overlay without clicking (`show_target_overlay`) |
| *"Use the vision motor to drag the exposure slider to 75 percent."* | Runs a closed-loop visual-motor worker (`run_vision_motor`) with physical takeover & `omadive abort` guardrails |

> **Preview before clicking:** Run `omadive --show run --daemon "Click the Search box"` (or `"Drag the slider"`) to render the target reticle / Valen bounding box on the click-through overlay without actually clicking.
>
> **Instant takeover:** Nudge your physical mouse at any point during a drag or vision-motor loop and Omadive immediately releases held buttons and hands control back.

---

## 8. Coding-Agent Handoff (Developer Workflows)

Instead of editing code with mouse clicks, Omadive detects your active Hyprland terminal's git repository, pins the repo and target agent for one-click confirmation, and hands the task directly to your local coding CLI (**Claude Code**, **Codex**, **OpenCode**, **Gemini CLI**, **`agy`**, or **`omarchy agent`**):

| Voice Command | Action |
|---|---|
| *"Hand off to my coding agent: fix the failing unit tests."* | Detects the active git repo and launches your preferred coding CLI after local confirmation (`handoff_coding_task`) |
| *"Ask Claude Code to refactor the config loader."* | Launches Claude Code interactively in the active project (`agent: "claude"`) |
| *"Have Codex review the uncommitted git diff and summarize it."* | Runs `codex exec` in print mode and returns a concise summary (`agent: "codex"`, `mode: "print"`) |
| *"Ask OpenCode to add type annotations to parser.py."* | Delegates the task to OpenCode in the detected project root (`agent: "opencode"`) |
| *"Ask Gemini CLI to write tests for the fast-path router."* | Delegates the task to Gemini CLI in the detected repo (`agent: "gemini"`) |

> **Safety gate:** `handoff_coding_task` turns the Omarchy bar icon **Orange** in `standard` mode with the pinned project path and agent — **Left-click** (or `omadive confirm`) to approve, **Right-click** (or `omadive reject`) to cancel.

---

## 9. Hands-Free Modes: Full-Duplex Live, Wake Word & 100% Local Offline

### Full-Duplex Bidirectional Streaming (`omadive mode live`)
Switch live from the CLI or the top-bar Quick-Settings popup to talk naturally with **Gemini Live API** or **OpenAI Realtime API** (with instant barge-in when you interrupt mid-sentence):

```bash
omadive mode live
```

- *"Hey, what's open on workspace 2? ... Actually, move the browser over here and maximize it."*
- *"Look at this error in the active window — explain it briefly and hand off a fix to Claude Code."*

### Hands-Free Wake Word + Local Speech (Zero Cloud Traffic)
Run completely offline with **Ollama / `omarchy models`**, **`sherpa-onnx` / `faster-whisper` / `whisper-cli`**, **Silero VAD**, **openWakeWord**, and optional **`omarchy voice say`** spoken confirmations:

```bash
# Hot-swap to local Ollama or Omarchy Models without restarting the daemon
omadive provider ollama --model qwen2.5:7b --stt faster-whisper
# Or auto-discover local / Tailnet models from `omarchy models`
omadive provider omarchy --stt sherpa-onnx

# Enable optional spoken replies via `omarchy voice say`
omadive tts on
```

---

## 10. Querying Desktop State

| Voice Command | Action |
|---|---|
| *"Which windows are currently open?"* | Lists all open Hyprland windows (`list_windows`) |
| *"What is running on workspace 2?"* | Filters open windows by workspace 2 |
| *"Which workspace am I on?"* | Checks the active workspace (`list_workspaces`) |
| *"Which monitors are connected?"* | Lists connected monitors and resolutions (`list_monitors`) |
| *"Where is my cursor right now?"* | Returns logical Hyprland cursor coordinates (`get_cursor_position`) |

---

## 11. Zero-Voice Superpower: MCP Prompts for Your Coding Agents

Even if you never touch a microphone, connecting **Claude Code, Gemini CLI, Antigravity, Cursor, or OpenCode** to `omadive mcp` lets you type prompts like these inside your agent:

- *"Check `omadive://state/desktop`, open my local dev server `http://localhost:3000` on workspace 2, take an active-window screenshot, and verify the header layout."*
- *"Inspect the active app's UI elements via AT-SPI, click the 'Run Checks' button, and tell me what changed."*
- *"Move my browser next to this terminal on workspace 1, set the Omarchy theme to Nord, and copy the generated SQL query to my clipboard."*
- *"Send me an Omarchy notification and OSD banner when the test suite finishes."*

---

## Tips for Best Results

- **Push-to-Talk stays private:** Hold `F9` (or `ALT + SPACE`), speak naturally, and release. Taps shorter than `350 ms` and silent holds are dropped locally.
- **Dry-run before executing:** `omadive --dry-run run "<command>"` shows the exact planned tool calls without touching your desktop.
- **Visual preview before clicking:** `omadive --show run --daemon "<command>"` highlights pointer/motor targets on the overlay without clicking.
- **Bar Quick-Settings & kill-switch:** **Right-click** the top-bar icon to switch modes, providers, TTS, inspect history, or Approve/Reject; **middle-click** (or press `SUPER + Escape` / run `omadive abort`) to halt any running action immediately.
