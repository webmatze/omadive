# Omadive – Voice Command Examples

Here is a collection of voice commands you can execute with **Omadive** on your Omarchy desktop (via Push-to-Talk with `F9` / `ALT + SPACE`, `omadive listen-once`, or `omadive run "..."`).

Omadive understands natural phrasing in **English, German, and other languages** supported by your configured AI provider (configure your preferred language via `OMADIVE_LANGUAGE` or `config.toml`) — there is no rigid syntax to memorize.

---

## 1. Launching Apps & Websites

| Voice Command | Action |
|---|---|
| *"Open a terminal."* | Launches your default terminal (`open_app`) |
| *"Open the browser on workspace 2."* | Switches to workspace 2 and opens the browser |
| *"Launch Spotify silently on workspace 4."* | Starts Spotify on workspace 4 without leaving your current workspace |
| *"Open the calculator."* | Launches the calculator (`calculator` alias) |
| *"Open the file manager."* | Launches your file manager (`files` alias) |
| *"Start Obsidian."* | Launches any installed application by name |
| *"Open github.com in the browser."* | Opens `https://github.com` in your default browser (`open_url`) |

---

## 2. Switching Workspaces

| Voice Command | Action |
|---|---|
| *"Switch to workspace 3."* | Jumps directly to workspace 3 (`switch_workspace`) |
| *"Go to the next workspace."* | Moves to the next workspace (`e+1`) |
| *"Go back to the previous workspace."* | Moves to the previous workspace (`e-1`) |
| *"Open an empty workspace."* | Switches to the next unused workspace (`empty`) |

---

## 3. Focusing, Moving & Closing Windows

| Voice Command | Action |
|---|---|
| *"Focus Firefox."* | Activates the Firefox window (`focus_window`) |
| *"Focus the window on the left."* | Moves focus left (`left` / `right` / `up` / `down`) |
| *"Move this window to workspace 3."* | Moves the active window to workspace 3 and follows it |
| *"Send the terminal silently to workspace 5."* | Moves the terminal to workspace 5 without switching view (`follow: false`) |
| *"Move this window to the right."* | Moves the active tiled window right (`move_window_direction`) |
| *"Swap this window with the one on the left."* | Swaps positions with the neighboring window (`swap: true`) |
| *"Close this window."* | Closes the active window (`close_window`) |
| *"Close the calculator."* | Closes a specific window matched by app class or title |

---

## 4. Resizing, Floating, Fullscreen & Layout

| Voice Command | Action |
|---|---|
| *"Make this window larger."* | Enlarges the active window (`resize_window`, preset `larger`) |
| *"Make this window smaller."* | Shrinks the active window (`smaller`) |
| *"Make the terminal wider."* | Widens the terminal window (`wider`) |
| *"Make this window much narrower."* | Narrows the active window with a larger pixel step |
| *"Make this window 200 pixels taller."* | Increases window height by `+200 px` (`dy: 200`) |
| *"Toggle floating."* | Toggles floating mode and centers the window (`toggle_floating`) |
| *"Pin this window across all workspaces."* | Pins a floating window on every workspace (`pin_window`) |
| *"Go fullscreen."* | Toggles true fullscreen mode (`toggle_fullscreen`, mode `full`) |
| *"Maximize this window."* | Maximizes the window while keeping the Omarchy bar visible (`maximize`) |
| *"Toggle the split direction."* | Switches between horizontal and vertical dwindle split (`toggle_split`) |

---

## 5. Dictation, Shortcuts & Clipboard

| Voice Command | Action |
|---|---|
| *"Type: Hello, I'll be right there."* | Types text into the currently focused window (`type_text`) |
| *"Type git status and press enter."* | Types `git status` followed by `Return` (`press_enter: true`) |
| *"Press Control T."* | Opens a new tab (`press_keys`: `ctrl+t`) |
| *"Press Control Shift T."* | Reopens the last closed tab (`ctrl+shift+t`) |
| *"Copy."* / *"Paste."* | Sends `ctrl+c` or `ctrl+v` |
| *"Press Escape."* | Sends the Escape key (`Escape`) |
| *"Copy this text to the clipboard: ..."* | Places text onto the Wayland clipboard (`set_clipboard`) |
| *"What is currently in my clipboard?"* | Reads the Wayland clipboard (`get_clipboard`) |

---

## 6. Volume, Media & Notifications

| Voice Command | Action |
|---|---|
| *"Set volume to 50 percent."* | Sets system volume to 50% (`set_volume`) |
| *"Turn the volume up."* / *"Lower volume by 15 percent."* | Adjusts volume relatively (`+10` / `-15`) |
| *"Mute audio."* / *"Toggle mute."* | Mutes or toggles system audio (`mute`) |
| *"Pause the music."* / *"Resume playback."* | Controls active media players via `playerctl` (`media_control`) |
| *"Next track."* / *"Previous song."* | Skips forward or backward |
| *"Show a notification: Standup starts in 10 minutes."* | Sends a desktop notification (`send_notification`) |

---

## 7. Omarchy Native Controls (Themes, Toggles, Brightness, Reminders & Power)

| Voice Command | Action |
|---|---|
| *"Which themes are installed?"* | Lists available Omarchy themes and the active theme (`list_themes`) |
| *"Switch theme to Nord."* / *"Change theme to Rose Pine."* | Applies any installed Omarchy theme (`set_theme`) |
| *"Turn on nightlight."* / *"Toggle nightlight."* | Sets or toggles screen color temperature (`toggle_nightlight`) |
| *"Toggle Do Not Disturb."* | Toggles notification silencing (`toggle_dnd`) |
| *"Keep the computer awake."* | Enables stay-awake / caffeine mode (`toggle_stay_awake`) |
| *"Enable zen mode."* / *"Toggle fullscreen desktop."* | Hides the top bar and removes window gaps (`toggle_fullscreen_desktop`) |
| *"Hide the top bar."* / *"Show the top bar."* | Hides, shows, or toggles Omarchy bar visibility (`toggle_bar`) |
| *"Toggle window gaps."* | Switches Hyprland gaps between zero and default (`toggle_window_gaps`) |
| *"Toggle window transparency."* | Toggles transparency for the currently focused window (`toggle_window_transparency`) |
| *"Switch workspace layout to scrolling."* | Changes Hyprland workspace layout (`cycle_workspace_layout`) |
| *"Set brightness to 70 percent."* / *"Dim screen by 15 percent."* | Adjusts display brightness (`set_brightness`) |
| *"Switch power profile to performance."* | Sets Omarchy power profile (`set_power_profile`) |
| *"Remind me in 15 minutes to check the build."* | Creates an Omarchy desktop reminder (`manage_reminders`) |
| *"Show my reminders."* / *"Clear all reminders."* | Lists or clears pending reminders (`manage_reminders`) |

---

## 8. Screen Vision, UI Elements & Wayland Mouse Control

| Voice Command | Action |
|---|---|
| *"What buttons are in this window?"* | Queries the Linux AT-SPI accessibility tree without taking a screenshot (`get_ui_elements`) |
| *"Look at this window and tell me what error is shown."* | Captures a privacy-scoped screenshot of only the active window (`capture_screen`) |
| *"Click the Submit button."* | Locates the button via AT-SPI or window-scoped vision and clicks it via native Wayland `zwlr_virtual_pointer_v1` (`click_at`) |
| *"Double-click the second file."* | Double-clicks at target coordinates (`click_at`, `clicks: 2`) |
| *"Right-click on the link."* | Opens context menu (`click_at`, `button: "right"`) |
| *"Scroll down on this page."* | Sends Wayland wheel scroll events (`scroll_at`, `vertical: 5`) |
| *"Drag the slider to the right."* | Smoothly drags with automatic physical mouse takeover protection (`drag_mouse`) |
| *"Show me where the Settings icon is."* | Highlights the target on the click-through Quickshell overlay without clicking (`show_target_overlay`) |

*(Tip: Run `omadive --show run --daemon "Click the Search box"` to preview pointer targets visually on the overlay without clicking!)*

---

## 9. Coding-Agent Handoff (Developer Workflows)

Instead of trying to edit code with mouse clicks, Omadive can hand off engineering tasks directly to your local coding agent (`omarchy agent`, **Claude Code**, **Codex**, **OpenCode**, **Gemini CLI**, or **Antigravity**) in the currently active Hyprland terminal's git repository.

| Voice Command | Action |
|---|---|
| *"Hand off to my coding agent: fix the failing unit tests."* | Detects the active project directory and launches your configured coding CLI (`claude`/`codex`/`opencode`/`gemini`/`agy`, or `omarchy` if opted in) after pinning target repo & agent for local confirmation (`handoff_coding_task`) |
| *"Ask Claude Code to refactor the config loader."* | Launches Claude Code interactively in the active project directory (`agent: "claude"`) |
| *"Have Codex review the uncommitted git diff and summarize it."* | Runs `codex exec` in print mode and returns a concise summary (`agent: "codex"`, `mode: "print"`) |
| *"Ask OpenCode to add type annotations to parser.py."* | Delegates the task to OpenCode in the detected project root (`agent: "opencode"`) |

*(Safety note: `handoff_coding_task` requires local confirmation in `standard` mode by default — click the Omarchy bar icon or run `omadive confirm` to approve.)*

---

## 10. Querying Desktop State

| Voice Command | Action |
|---|---|
| *"Which windows are currently open?"* | Lists all open Hyprland windows (`list_windows`) |
| *"What is running on workspace 2?"* | Filters open windows by workspace 2 |
| *"Which workspace am I on?"* | Checks the active workspace (`list_workspaces`) |
| *"Which monitors are connected?"* | Lists connected monitors and resolutions (`list_monitors`) |

---

## 11. Multi-Step Chained Commands

Omadive can chain multiple tool calls from a single spoken sentence:

- *"Open a terminal on workspace 2 and make it wider."*
- *"Move Firefox to workspace 3, switch to workspace 1, and pause the music."*
- *"Open the browser, go to news.ycombinator.com, and maximize the window."*
- *"Focus the terminal, type htop, and press enter."*
- *"Toggle floating, make the window smaller, and pin it."*

---

## Tips for Best Results

- **Speak naturally while holding Push-to-Talk:** Hold `F9` (or `ALT + SPACE`), speak your command, and release right after finishing.
- **Dry-run from the CLI:** Run `omadive --dry-run run "<command>"` to inspect which tools Omadive would invoke without modifying your desktop.
- **Quick settings & instant stop:** **Right-click** the Omadive icon in the Omarchy bar to open Quick Settings (mode, provider, TTS, history, Approve/Reject), or **middle-click** (or run `omadive abort` / `omadive cancel`) to stop immediately.
