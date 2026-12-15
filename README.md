# Omadive

**Omadive** bringt Echtzeit-Sprachsteuerung (inspiriert von OpenAI Skydive / Freefall) direkt in **Omarchy Linux (Hyprland / Wayland)** – inklusive Top-Bar-Icon und vollständigem **MCP-Server**, damit auch externe KI-Agenten (Claude Code, Gemini CLI, Antigravity, Cursor usw.) alle Desktop-Funktionen nutzen können.

## Phase 1 – Funktionsumfang

- **Hyprland Fenster- & Workspace-Steuerung (`hyprctl`)**
  - Apps starten (inkl. Aliase wie `browser`, `terminal`, `files`, `calculator`, optional direkt auf Ziel-Workspace)
  - Zwischen Workspaces wechseln (`1..10`, `next`, `previous`, `empty`)
  - Fenster fokussieren (per App-Name, Titel, Adresse oder Richtung)
  - Fenster in andere Workspaces verschieben (mit oder ohne Folgen)
  - Fenster vergrößern, verkleinern, breiter/schmaler/höher/flacher machen (Presets & Pixel-Deltas)
  - Tiled-Fenster verschieben/tauschen, Split umschalten, Floating/Zentrieren, Fullscreen/Maximieren, Pinnen, Schließen
- **Tastatur & Zwischenablage (Wayland)**
  - Text diktieren / tippen (`wtype`), Shortcuts senden (`ctrl+c`, `ctrl+shift+t`, `Return`, …), Clipboard lesen/schreiben (`wl-copy` / `wl-paste`)
- **System & Medien**
  - Lautstärke & Mute (`wpctl`), Mediensteuerung (`playerctl`), Benachrichtigungen (`notify-send`), URLs öffnen (`xdg-open`)
- **Omarchy Statusleisten-Plugin (`plugin/omadive/`)**
  - Mikrofon-Icon direkt in der oberen Omarchy-Bar (Quickshell / QML)
  - Linksklick toggelt Voice-Control (startet den Daemon bei Bedarf automatisch), Rechtsklick stoppt sofort
  - Live-Statusfarbe & Tooltip (*Inaktiv / Bereit [PTT] / Aufnahme / Arbeitet / Fehler*)
- **Push-to-Talk (Standard) & VAD-Modus**
  - Im Standardmodus **Push-to-Talk (`ptt`)** bleibt das Mikrofon komplett aus, bis die PTT-Taste gedrückt gehalten wird; zu kurze Drücke (< `350 ms`) und Stille werden lokal verworfen (0 Bytes an die KI)
  - Optional jederzeit per `omadive mode vad` auf automatisches Dauer-Zuhören umschaltbar
- **Provider-agnostische KI-Architektur (Start mit Gemini)**
  - Native Audio-zu-Tool-Calling-Pipeline mit **Google Gemini** (`google-genai`, Standard: `gemini-2.5-flash`)
  - Saubere `LLMProvider`- und `STTProvider`-Interfaces vorbereitet für OpenAI, Anthropic, OpenRouter sowie lokale Modelle (Ollama + lokales Whisper)
- **MCP-Server (`omadive mcp`)**
  - Stellt **alle** registrierten Desktop-Tools sowie Live-Desktop-State-Ressourcen (`omadive://state/desktop`, `windows`, `workspaces`) per **stdio** und **Streamable HTTP** bereit.

> **Geplant für Phase 2:** Screen-Vision (`grim` / PipeWire-Screencopy), Maussteuerung (Klick/Scroll/Drag via `wlr-virtual-pointer` / `ydotool`), visuelles Overlay sowie OpenAI-, Anthropic- und lokaler Offline-Betrieb (Ollama + faster-whisper).

---

## Installation & Einrichtung

### 1. Abhängigkeiten installieren (mit `uv`)

```bash
uv sync
# Optional global als `omadive` CLI verfügbar machen (empfohlen für das Bar-Plugin):
uv tool install --editable .
```

### 2. Gemini API-Key hinterlegen

```bash
cp .env.example .env
# GEMINI_API_KEY=... in .env oder ~/.config/omadive/.env eintragen
```

Optional lässt sich `~/.config/omadive/config.toml` anlegen:

```toml
language = "de"

[provider]
provider = "gemini"
model = "gemini-2.5-flash"
temperature = 0.1

[safety]
mode = "standard" # "standard" | "dry-run" | "permissive"
allow_close_window = true
notify_on_action = false
```

### 3. Omarchy Bar-Plugin installieren & aktivieren

```bash
omadive install-plugin --enable
```

Das Plugin wird nach `~/.config/omarchy/plugins/webmatze.omadive` verlinkt und über `omarchy plugin enable webmatze.omadive` aktiviert. Validieren lässt es sich jederzeit mit:

```bash
omarchy plugin validate ./plugin/omadive
```

### 4. Push-to-Talk & Hyprland-Shortcuts einrichten

Trage deine bevorzugte Push-to-Talk-Taste in `~/.config/hypr/hyprland.lua` (Hyprland 0.55+) ein und lade mit `hyprctl reload` neu:

```lua
-- Option 1: F9 gedrückt halten (einzelne Taste, 100% zuverlässiges Press + Release)
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Option 2: ALT + SPACE gedrückt halten (ergonomisch wie Spotlight/Skydive; Space zuerst loslassen)
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-start"))
hl.bind("ALT + SPACE", hl.dsp.exec_cmd("omadive ptt-stop"), { release = true })

-- Optional: Voice-Bar-Status umschalten & Not-Aus
hl.bind("SUPER + V", hl.dsp.exec_cmd("omadive toggle --autostart"))
hl.bind("SUPER + Escape", hl.dsp.exec_cmd("omadive cancel"))
```

*(Falls `~/.local/bin` in deiner Hyprland-Session nicht im `PATH` liegt, verwende den vollständigen Pfad `~/.local/bin/omadive` bzw. `/home/<user>/.local/bin/omadive`.)*

Zwischen Push-to-Talk (`ptt`, Standard) und Dauer-Zuhören (`vad`) lässt sich jederzeit live wechseln:

```bash
omadive mode ptt   # Mikrofon öffnet nur beim Gedrückthalten der PTT-Taste
omadive mode vad   # Automatisches Dauer-Zuhören per VAD
```

### 5. Optional: Daemon per systemd automatisch starten

```bash
mkdir -p ~/.config/systemd/user
cp contrib/omadive.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now omadive.service
```

---

## Verwendung

> Eine vollständige Sammlung mit Sprachbefehlen für den Alltag findest du in [EXAMPLES.md](EXAMPLES.md).

```bash
# Alle verfügbaren Desktop-Tools anzeigen
omadive tools

# Einzelnen Textbefehl testen (erstmal gefahrlos mit --dry-run)
omadive --dry-run run "Verschiebe Firefox auf Workspace 3 und mach das Terminal breiter"
omadive run "Öffne ein Terminal auf Workspace 2"

# Einen gesprochenen Befehl über PipeWire aufnehmen und ausführen
omadive listen-once

# Dauerhaften Hintergrund-Daemon starten & steuern
omadive daemon
omadive toggle --autostart
omadive status --watch
omadive cancel
```

---

## MCP-Server einbinden

### stdio (z. B. Claude Code, Gemini CLI, Antigravity, Cursor)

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

Oder direkt aus dem Repository über `uv`:

```json
{
  "mcpServers": {
    "omadive": {
      "command": "uv",
      "args": ["run", "--directory", "/home/webmatze/Workspace/github/webmatze/omadive", "omadive", "mcp"]
    }
  }
}
```

### Streamable HTTP

```bash
omadive mcp --transport http --host 127.0.0.1 --port 8765
# Endpunkt: http://127.0.0.1:8765/mcp
```

---

## Tests ausführen

```bash
uv run pytest
```
