# Omadive – Sprachbefehl-Beispiele

Hier findest du eine Übersicht über Sprachbefehle, die du mit **Omadive** (per Push-to-Talk mit `F9` / `ALT + SPACE`, per `omadive listen-once` oder per `omadive run "..."`) direkt auf deinem Omarchy-Desktop ausführen kannst.

Omadive versteht natürliche Formulierungen auf **Deutsch und Englisch** – du musst keine starren Befehle auswendig lernen.

---

## 1. Apps & Webseiten öffnen

| Sprachbefehl | Was passiert |
|---|---|
| *„Öffne ein Terminal.“* | Startet dein Standard-Terminal (`open_app`) |
| *„Öffne den Browser auf Workspace 2.“* | Wechselt auf Workspace 2 und öffnet den Browser |
| *„Starte Spotify still auf Workspace 4.“* | Startet Spotify im Hintergrund auf Workspace 4, ohne den aktuellen Workspace zu verlassen |
| *„Mach den Taschenrechner auf.“* | Öffnet den Rechner (Alias: `calculator` / `rechner` / `taschenrechner`) |
| *„Öffne den Dateimanager.“* | Startet deinen Dateimanager (`files` / `dateimanager`) |
| *„Starte Obsidian.“* | Startet eine beliebige installierte App nach Namen |
| *„Öffne github.com im Browser.“* | Öffnet `https://github.com` im Standardbrowser (`open_url`) |

---

## 2. Workspaces wechseln

| Sprachbefehl | Was passiert |
|---|---|
| *„Wechsle auf Workspace 3.“* | Springt direkt zu Workspace 3 (`switch_workspace`) |
| *„Geh einen Workspace weiter.“* | Wechselt zum nächsten Workspace (`e+1`) |
| *„Zurück zum vorherigen Workspace.“* | Wechselt zum vorherigen Workspace (`e-1`) |
| *„Öffne einen leeren Workspace.“* | Springt zum nächsten freien Workspace (`empty`) |

---

## 3. Fenster fokussieren, verschieben & schließen

| Sprachbefehl | Was passiert |
|---|---|
| *„Fokussiere Firefox.“* | Aktiviert das Firefox-Fenster (`focus_window`) |
| *„Wechsle zum Fenster links.“* | Bewegt den Fokus nach links (`left` / `right` / `up` / `down`) |
| *„Verschiebe dieses Fenster auf Workspace 3.“* | Verschiebt das aktive Fenster auf Workspace 3 und folgt ihm |
| *„Schieb das Terminal still auf Workspace 5.“* | Verschiebt das Terminal auf Workspace 5, ohne selbst zu wechseln (`follow: false`) |
| *„Verschiebe das Fenster nach rechts.“* | Bewegt das aktive Kachel-Fenster im Layout nach rechts (`move_window_direction`) |
| *„Tausche dieses Fenster mit dem linken.“* | Tauscht die Position mit dem Nachbarfenster (`swap: true`) |
| *„Schließe dieses Fenster.“* | Schließt das aktive Fenster (`close_window`) |
| *„Schließe den Taschenrechner.“* | Schließt gezielt ein bestimmtes Fenster nach App-Name/Titel |

---

## 4. Fenstergröße, Floating, Fullscreen & Layout

| Sprachbefehl | Was passiert |
|---|---|
| *„Mach das Fenster größer.“* | Vergrößert das aktive Fenster (`resize_window`, Preset `larger`) |
| *„Mach das Fenster kleiner.“* | Verkleinert das aktive Fenster (`smaller`) |
| *„Mach das Terminal breiter.“* | Verbreitert das Terminal-Fenster (`wider`) |
| *„Mach das Fenster deutlich schmaler.“* | Verringert die Breite (mit größerem Pixel-Schritt) |
| *„Mach das Fenster 200 Pixel höher.“* | Passt die Höhe exakt um `+200 px` an (`dy: 200`) |
| *„Schalte Floating ein.“* | Macht das Fenster schwebend und zentriert es (`toggle_floating`) |
| *„Pinne dieses Fenster auf allen Workspaces.“* | Pinnt ein schwebendes Fenster über alle Workspaces (`pin_window`) |
| *„Vollbild an.“* | Schaltet echtes Vollbild um (`toggle_fullscreen`, Mode `full`) |
| *„Maximiere das Fenster.“* | Maximiert das Fenster, während die Omarchy-Bar sichtbar bleibt (`maximize`) |
| *„Dreh den Split um.“* | Wechselt zwischen horizontalem und vertikalem Split (`toggle_split`) |

---

## 5. Text diktieren, Shortcuts & Zwischenablage

| Sprachbefehl | Was passiert |
|---|---|
| *„Tippe: Hallo, ich bin gleich im Meeting.“* | Tippt den Text in das aktuell fokussierte Fenster (`type_text`) |
| *„Schreib git status und drück Enter.“* | Tippt `git status` und bestätigt mit `Return` (`press_enter: true`) |
| *„Drück Steuerung T.“* | Öffnet z. B. einen neuen Browser-Tab (`press_keys`: `ctrl+t`) |
| *„Drück Steuerung Shift T.“* | Stellt den zuletzt geschlossenen Tab wieder her (`ctrl+shift+t`) |
| *„Kopieren.“* / *„Einfügen.“* | Sendet `ctrl+c` bzw. `ctrl+v` |
| *„Drück Escape.“* | Sendet die Escape-Taste (`Escape`) |
| *„Kopiere folgenden Text in die Zwischenablage: …“* | Legt den Text direkt ins Wayland-Clipboard (`set_clipboard`) |
| *„Was ist gerade in meiner Zwischenablage?“* | Liest das Clipboard aus (`get_clipboard`) |

---

## 6. Lautstärke, Medien & Benachrichtigungen

| Sprachbefehl | Was passiert |
|---|---|
| *„Stell die Lautstärke auf 50 Prozent.“* | Setzt die Systemlautstärke auf 50 % (`set_volume`) |
| *„Mach etwas lauter.“* / *„Mach 15 Prozent leiser.“* | Ändert die Lautstärke relativ (`+10` / `-15`) |
| *„Ton aus.“* / *„Stummschaltung umschalten.“* | Mutet oder toggelt den Audio-Ausgang (`mute`) |
| *„Musik pausieren.“* / *„Weiter abspielen.“* | Steuert laufende Medienplayer via `playerctl` (`media_control`) |
| *„Nächster Song.“* / *„Vorheriger Titel.“* | Springt zum nächsten/vorherigen Track |
| *„Zeig mir eine Benachrichtigung: In 10 Minuten startet der Call.“* | Sendet eine Desktop-Notification (`send_notification`) |

---

## 7. Desktop-Zustand abfragen

| Sprachbefehl | Was passiert |
|---|---|
| *„Welche Fenster sind gerade offen?“* | Liest alle offenen Hyprland-Fenster (`list_windows`) |
| *„Was läuft auf Workspace 2?“* | Filtert offene Fenster nach Workspace 2 |
| *„Auf welchem Workspace bin ich gerade?“* | Prüft den aktiven Workspace (`list_workspaces`) |
| *„Welche Monitore sind angeschlossen?“* | Listet Monitore und Auflösungen (`list_monitors`) |

---

## 8. Kombinierte Befehle (Multi-Step)

Omadive kann mehrere Aktionen aus einem einzigen gesprochenen Satz nacheinander ausführen:

- *„Öffne ein Terminal auf Workspace 2 und mach es danach breiter.“*
- *„Verschiebe Firefox auf Workspace 3, wechsle auf Workspace 1 und mach die Musik aus.“*
- *„Starte den Browser, öffne news.ycombinator.com und schalte auf Maximieren.“*
- *„Fokussiere das Terminal, tippe `htop` und drück Enter.“*
- *„Schalte Floating ein, mach das Fenster etwas kleiner und pinne es an.“*

---

## Tipps für beste Ergebnisse

- **Kurz & klar sprechen:** Im Push-to-Talk-Modus einfach `F9` (oder `ALT + SPACE`) gedrückt halten, normal sprechen und kurz nach dem letzten Wort loslassen.
- **Trockentest per CLI:** Mit `omadive --dry-run run "<Befehl>"` kannst du jederzeit gefahrlos testen, welche Tools Omadive für eine Formulierung auswählen würde, ohne etwas am Desktop zu verändern.
- **Not-Aus:** Ein **Rechtsklick** aufs Mikrofon-Icon in der Omarchy-Bar (oder `omadive cancel`) bricht laufende Aktionen sofort ab.
