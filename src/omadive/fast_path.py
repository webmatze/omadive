"""Deterministic <30ms local fast-path pre-router and custom voice macros (zero LLM tokens)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from omadive.config import FastPathConfig

_MULTI_CLAUSE_RE = re.compile(r"\b(?:and|und|then|dann|afterwards|danach)\b|[,;]", re.IGNORECASE)


@dataclass(slots=True)
class FastPathMatch:
    """Resolved deterministic tool plan produced without invoking an LLM."""

    actions: list[tuple[str, dict[str, Any]]]
    reply: str
    rule: str


def normalize_utterance(text: str) -> str:
    """Normalize punctuation and whitespace for deterministic matching."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[.!?,;:]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class FastPathRouter:
    """Matches unambiguous everyday commands and user-defined macros in <1ms locally."""

    def __init__(self, config: FastPathConfig | None = None) -> None:
        self.config = config or FastPathConfig()
        self._macro_lookup: dict[str, FastPathMatch] = {}
        for idx, macro in enumerate(self.config.macros):
            acts = [(a.tool, dict(a.arguments)) for a in macro.actions if a.tool]
            if not acts:
                continue
            reply = macro.reply.strip() or f"Ran macro ({', '.join(t for t, _ in acts)})."
            match = FastPathMatch(actions=acts, reply=reply, rule=f"macro:{idx}")
            for phrase in macro.phrases:
                norm = normalize_utterance(phrase)
                if norm:
                    self._macro_lookup[norm] = match

    def match(self, raw_text: str) -> FastPathMatch | None:
        """Return a FastPathMatch if the command is unambiguous, else None (fall through to LLM)."""
        if not self.config.enabled:
            return None
        norm = normalize_utterance(raw_text)
        if not norm:
            return None

        # 1. Explicit user-defined macros always take priority (even multi-word/multi-step)
        if macro := self._macro_lookup.get(norm):
            return macro

        # 2. Never intercept multi-clause sentences with built-in rules — let the LLM plan them
        if _MULTI_CLAUSE_RE.search(norm):
            return None

        # --- Workspaces ---
        if m := re.match(
            r"^(?:(?:switch|go|jump|change)\s+to\s+|open\s+|wechs(?:el|le|ele)\s+(?:auf|zu)\s+|geh(?:e)?\s+(?:auf|zu)\s+)?"
            r"(?:workspace|arbeitsfläche)\s+(\d{1,2})$",
            norm,
        ):
            ws = m.group(1)
            return FastPathMatch(
                actions=[("switch_workspace", {"target": ws})],
                reply=f"Switched to workspace {ws}.",
                rule="workspace_number",
            )
        if norm in {"next workspace", "go to next workspace", "nächster workspace", "nächste arbeitsfläche"}:
            return FastPathMatch(
                actions=[("switch_workspace", {"target": "next"})],
                reply="Switched to next workspace.",
                rule="workspace_next",
            )
        if norm in {
            "previous workspace",
            "prev workspace",
            "go to previous workspace",
            "vorheriger workspace",
            "letzter workspace",
            "vorherige arbeitsfläche",
        }:
            return FastPathMatch(
                actions=[("switch_workspace", {"target": "previous"})],
                reply="Switched to previous workspace.",
                rule="workspace_previous",
            )
        if norm in {"empty workspace", "new workspace", "open empty workspace", "leerer workspace", "neuer workspace"}:
            return FastPathMatch(
                actions=[("switch_workspace", {"target": "empty"})],
                reply="Switched to an empty workspace.",
                rule="workspace_empty",
            )

        # --- Volume & Mute ---
        if norm in {"mute", "mute audio", "mute sound", "ton aus", "stumm", "stummschalten"}:
            return FastPathMatch(
                actions=[("set_volume", {"mute": "on"})],
                reply="Audio muted.",
                rule="volume_mute",
            )
        if norm in {"unmute", "unmute audio", "unmute sound", "ton an"}:
            return FastPathMatch(
                actions=[("set_volume", {"mute": "off"})],
                reply="Audio unmuted.",
                rule="volume_unmute",
            )
        if norm in {"toggle mute", "stumm umschalten"}:
            return FastPathMatch(
                actions=[("set_volume", {"mute": "toggle"})],
                reply="Toggled audio mute.",
                rule="volume_toggle_mute",
            )
        if norm in {"volume up", "louder", "turn volume up", "turn the volume up", "lauter", "lautstärke hoch"}:
            return FastPathMatch(
                actions=[("set_volume", {"delta": 10})],
                reply="Volume increased by 10%.",
                rule="volume_up",
            )
        if norm in {"volume down", "quieter", "turn volume down", "turn the volume down", "leiser", "lautstärke runter"}:
            return FastPathMatch(
                actions=[("set_volume", {"delta": -10})],
                reply="Volume decreased by 10%.",
                rule="volume_down",
            )
        if m := re.match(
            r"^(?:set\s+)?(?:the\s+)?(?:volume|lautstärke)(?:\s+(?:to|auf))?\s+(\d{1,3})\s*(?:%|percent|prozent)?$",
            norm,
        ):
            pct = max(0, min(150, int(m.group(1))))
            return FastPathMatch(
                actions=[("set_volume", {"percent": pct})],
                reply=f"Volume set to {pct}%.",
                rule="volume_percent",
            )

        # --- Media Playback ---
        if norm in {"pause", "pause music", "pause playback", "musik pausieren"}:
            return FastPathMatch(
                actions=[("media_control", {"action": "pause"})],
                reply="Paused playback.",
                rule="media_pause",
            )
        if norm in {"play", "resume", "resume playback", "play music", "musik abspielen"}:
            return FastPathMatch(
                actions=[("media_control", {"action": "play"})],
                reply="Resumed playback.",
                rule="media_play",
            )
        if norm in {"play pause", "toggle playback", "toggle music"}:
            return FastPathMatch(
                actions=[("media_control", {"action": "play-pause"})],
                reply="Toggled playback.",
                rule="media_play_pause",
            )
        if norm in {"next track", "next song", "nächster song", "nächstes lied", "nächster track"}:
            return FastPathMatch(
                actions=[("media_control", {"action": "next"})],
                reply="Skipped to next track.",
                rule="media_next",
            )
        if norm in {"previous track", "previous song", "prev track", "vorheriger song", "vorheriges lied"}:
            return FastPathMatch(
                actions=[("media_control", {"action": "previous"})],
                reply="Went back to previous track.",
                rule="media_previous",
            )

        # --- Omarchy Native Toggles ---
        if norm in {"toggle nightlight", "toggle night light", "nightlight", "nachtlicht", "nachtlicht umschalten"}:
            return FastPathMatch(
                actions=[("toggle_nightlight", {"state": "toggle"})],
                reply="Toggled nightlight.",
                rule="omarchy_nightlight_toggle",
            )
        if norm in {
            "nightlight on",
            "night light on",
            "turn on nightlight",
            "turn on night light",
            "enable nightlight",
            "nachtlicht an",
            "nachtlicht ein",
        }:
            return FastPathMatch(
                actions=[("toggle_nightlight", {"state": "on"})],
                reply="Nightlight enabled.",
                rule="omarchy_nightlight_on",
            )
        if norm in {
            "nightlight off",
            "night light off",
            "turn off nightlight",
            "turn off night light",
            "disable nightlight",
            "nachtlicht aus",
        }:
            return FastPathMatch(
                actions=[("toggle_nightlight", {"state": "off"})],
                reply="Nightlight disabled.",
                rule="omarchy_nightlight_off",
            )
        if norm in {"toggle dnd", "toggle do not disturb", "do not disturb", "nicht stören"}:
            return FastPathMatch(
                actions=[("toggle_dnd", {})],
                reply="Toggled Do Not Disturb.",
                rule="omarchy_dnd",
            )
        if norm in {"toggle gaps", "toggle window gaps", "fensterabstände umschalten"}:
            return FastPathMatch(
                actions=[("toggle_window_gaps", {})],
                reply="Toggled window gaps.",
                rule="omarchy_gaps",
            )
        if norm in {"zen mode", "toggle zen mode", "fullscreen desktop", "toggle fullscreen desktop"}:
            return FastPathMatch(
                actions=[("toggle_fullscreen_desktop", {"state": "toggle"})],
                reply="Toggled fullscreen desktop mode.",
                rule="omarchy_zen",
            )
        if norm in {"hide bar", "hide top bar", "hide the bar", "hide the top bar", "leiste ausblenden"}:
            return FastPathMatch(
                actions=[("toggle_bar", {"state": "hide"})],
                reply="Hid the top bar.",
                rule="omarchy_bar_hide",
            )
        if norm in {"show bar", "show top bar", "show the bar", "show the top bar", "leiste einblenden"}:
            return FastPathMatch(
                actions=[("toggle_bar", {"state": "show"})],
                reply="Showed the top bar.",
                rule="omarchy_bar_show",
            )
        if norm in {"toggle bar", "toggle top bar", "toggle the top bar"}:
            return FastPathMatch(
                actions=[("toggle_bar", {"state": "toggle"})],
                reply="Toggled the top bar.",
                rule="omarchy_bar_toggle",
            )
        if norm in {"stay awake", "caffeine on", "keep computer awake", "wach bleiben"}:
            return FastPathMatch(
                actions=[("toggle_stay_awake", {"mode": "stay-awake"})],
                reply="Stay-awake mode enabled.",
                rule="omarchy_stay_awake",
            )
        if norm in {"allow idle", "caffeine off"}:
            return FastPathMatch(
                actions=[("toggle_stay_awake", {"mode": "allow-idle"})],
                reply="Normal idle behavior restored.",
                rule="omarchy_allow_idle",
            )

        # --- Quick Window Actions ---
        if norm in {"toggle floating", "float window", "floating umschalten"}:
            return FastPathMatch(
                actions=[("toggle_floating", {})],
                reply="Toggled floating mode.",
                rule="window_floating",
            )
        if norm in {"fullscreen", "toggle fullscreen", "go fullscreen", "vollbild"}:
            return FastPathMatch(
                actions=[("toggle_fullscreen", {"mode": "full"})],
                reply="Toggled fullscreen.",
                rule="window_fullscreen",
            )
        if norm in {"maximize", "maximize window", "maximize this window", "maximieren"}:
            return FastPathMatch(
                actions=[("toggle_fullscreen", {"mode": "maximize"})],
                reply="Toggled maximize.",
                rule="window_maximize",
            )
        if norm in {"toggle split", "split umschalten"}:
            return FastPathMatch(
                actions=[("toggle_split", {})],
                reply="Toggled split direction.",
                rule="window_split",
            )
        if norm in {"pin window", "pin this window", "fenster anpinnen"}:
            return FastPathMatch(
                actions=[("pin_window", {})],
                reply="Toggled window pin.",
                rule="window_pin",
            )

        return None
