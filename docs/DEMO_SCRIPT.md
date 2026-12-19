# Omadive — 60-Second Showcase Demo Script

A shot-by-shot recording script designed to showcase **Omadive** in one crisp 60-second take — optimized for **muted autoplay** (X/Twitter, Reddit, Discord) and embedding directly in [README.md](../README.md).

---

## 0. Pre-Flight Checklist (2 Minutes Before Recording)

- **Resolution:** `1920×1080 @ 60fps` (16:9 keeps the Quickshell top bar and terminal text sharp on mobile).
- **Desktop Layout:**
  - **Workspace 1:** One clean terminal inside a git repo (e.g., `omadive`), plus a second tab/pane ready with Claude Code or Gemini CLI connected to `omadive mcp`.
  - **Workspace 2:** Empty (Firefox will launch here in Beat 2).
  - **Starting Theme:** Pick a distinct starting theme (e.g., `Catppuccin` or `Nord`) so switching to `Tokyo Night`, `Gruvbox`, or `Rose Pine` creates an unmistakable visual transition on screen.
- **Omadive Settings (`~/.config/omadive/config.toml`):**
  - `osd_feedback = true` — gives viewers instant themed Omarchy OSD confirmation for every action.
  - `confirm_destructive = true` — enables the Orange top-bar approval gate showcased in Beats 3 & 4.
  - Use `stt_provider = "sherpa-onnx"` or `"faster-whisper"` (or `"whisper-cli"` with `turbo`) + `provider = "gemini"` so Beat 1 triggers the `<30 ms` local fast path while Beats 2–4 stay snappy.
- **Health Check:** Run `omadive doctor` once to verify everything is green, then arm Omadive (🔵 Blue microphone icon in the top bar).

---

## 🎬 Shot-by-Shot Script (60 Seconds Total)

### Beat 1 — Instant Speed, Zero AI Lag *(0:00 – 0:08)*
- **On screen:** Clean Omarchy desktop on Workspace 1 with one terminal open. Top-bar Omadive icon is glowing 🔵 Blue.
- **Hold `F9` and speak (3 rapid commands):**
  1. *"Workspace 2."* *(instant jump)*
  2. *"Workspace 1."* *(instant jump back)*
  3. *"Toggle floating."* *(terminal snaps to centered float)*
- **On-screen captions:**
  - `0:00`: **Omadive — The intent layer for Omarchy Linux.**
  - `0:04`: **<30 ms local fast path · 0 LLM tokens.**
- **Why it hooks:** Kills the *"voice AI is slow"* objection in the first 5 seconds.

---

### Beat 2 — Compound Omarchy + Hyprland Workflow *(0:08 – 0:22)*
- **On screen:** Still on Workspace 1.
- **Hold `F9` and speak (one breath):**
  > *"Open Firefox on workspace 2, switch the theme to Tokyo Night, and turn on night light."*
  *(Swap `Tokyo Night` for `Gruvbox` or `Rose Pine` if you are already on Tokyo Night.)*
- **What happens:** Top-bar icon shifts 🟢 Green → 🟡 Yellow → Firefox opens cleanly on Workspace 2, the entire Omarchy shell & terminal repaint live to the new theme, night light warms the screen, and the native Omarchy OSD confirms.
- **Quick flex (`0:19 – 0:22`):** **Right-click** the Omadive top-bar icon for 2 seconds to reveal the native-themed Quick-Settings popup (PTT/VAD/Live, providers, TTS, history), then right-click to close.
- **On-screen captions:**
  - `0:10`: **One sentence → Deterministic Hyprland Lua IPC + 14 Omarchy tools.**
  - `0:19`: **Native Quickshell bar widget & Quick-Settings popup.**

---

### Beat 3 — Semantic Vision, Native Wayland Mouse & Safety Gate *(0:22 – 0:36)*
- **On screen:** Firefox on Workspace 2 with a clean webpage open (e.g., `github.com/webmatze/omadive`).
- **Hold `F9` and speak:**
  1. *"Show me where the Issues tab is."*
     *(Click-through Quickshell target reticle highlights **Issues** without clicking.)*
  2. *"Click it and scroll down."*
     *(Pure-Python `zwlr_virtual_pointer_v1` clicks **Issues** and smoothly scrolls.)*
  3. *"Close this window."*
     *(Top-bar icon turns **🟠 Orange** — waiting for local approval. **Right-click** the icon to **Reject** — the window stays safely open.)*
- **On-screen captions:**
  - `0:23`: **AT-SPI accessibility + Wayland virtual pointer (no root, no uinput).**
  - `0:31`: **Hardware-gated safety: Destructive actions wait for your click.**

---

### Beat 4 — Coding-Agent Handoff *(0:36 – 0:47)*
- **On screen:** Switch back to Workspace 1 (terminal in your git repo).
- **Hold `F9` and speak:**
  > *"Ask Claude Code to summarize the latest commit."*
  *(Or *"Have Codex review the uncommitted git diff"* — whichever CLI you have logged in and fastest.)*
- **What happens:** Omadive detects your active git repo, pins the directory and agent, and turns the bar icon **🟠 Orange**. **Left-click** the bar icon to approve → the coding agent launches directly in your repo with the task.
- **On-screen caption:**
  - `0:37`: **Talk to your repo → Guarded handoff to Claude Code, Codex, Gemini CLI & OpenCode.**

---

### Beat 5 — The Plot Twist: 47-Tool MCP Server *(0:47 – 0:57)*
- **On screen:** Focus your AI coding agent terminal (Claude Code / Gemini CLI / Antigravity) already connected to `omadive mcp`. Send a pre-typed prompt:
  > *"Switch my Omarchy theme back to Catppuccin, turn off night light, and show an OSD banner saying Omadive MCP ready."*
- **What happens:** Without touching the microphone, the agent invokes Omadive's MCP tools — the theme snaps back, night light turns off, and the themed Omarchy OSD banner flashes across the screen.
- **On-screen caption:**
  - `0:47`: **Never use a mic? Expose all 47 tools over MCP to any AI agent.**

---

### End Card *(0:57 – 1:00)*
- **On screen:** Clean desktop settles for 3 seconds with a minimal centered overlay:
  > **🎙️ Omadive**
  > `47 Tools · Hyprland IPC · Cloud or 100% Local · MCP Server`
  > `github.com/webmatze/omadive` *(MIT Open Source)*

---

## 🎥 Recording & Export Tips

1. **Keep it uncut if possible (add a subtle `"Real-time"` badge):** Watching the Quickshell top-bar icon transition live proves it isn't a mocked concept video.
2. **Brief 1.5× top-bar callout during Beat 2 & Beat 3:** A subtle zoom on the Blue → Green → Yellow → Orange state transitions makes the native integration unmistakable.
3. **Export two assets:**
   - **MP4 (`1920×1080`, `60fps`)** for X/Twitter, Reddit (`r/hyprland`), Omarchy Discord, and GitHub's native video player in [README.md](../README.md) (drop the MP4 into a GitHub issue/PR comment to get a hosted `user-attachments` URL).
   - **Optional 15-second silent GIF** of Beat 2 + Beat 3 for instant inline preview.

---

## 📣 Companion Launch Post Copy

> **I built Omadive — OpenAI Skydive for Omarchy Linux, built the Linux way.**
>
> - `<30 ms` local fast-path & custom voice macros (0 LLM tokens)
> - Deterministic Hyprland Lua IPC + 14 Omarchy-native tools (themes, gaps, zen mode, night light, reminders)
> - Native Quickshell top-bar widget & Quick-Settings popup
> - AT-SPI + pure-Python Wayland virtual pointer + Dexter/Valen vision-motor support
> - Privacy-first Push-to-Talk, Full-Duplex Live mode, or 100% offline local (`Ollama` / `omarchy models` + `sherpa-onnx` / `faster-whisper`)
> - Guarded handoff to Claude Code, Codex, OpenCode & Gemini CLI
> - Built-in **47-tool MCP server** (`stdio` + HTTP) — useful even if you never touch a mic
>
> MIT open source: https://github.com/webmatze/omadive
