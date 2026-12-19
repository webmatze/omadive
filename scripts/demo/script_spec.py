"""Shared specification for the automated Omadive showcase demo."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VoiceCue:
    """Single spoken command synthesized via TTS and fed into Omadive's virtual PipeWire mic."""

    cue_id: str
    beat: int
    text: str
    short_label: str


@dataclass(frozen=True, slots=True)
class BeatCardSpec:
    """Full-screen chapter title card displayed before each beat's live action."""

    beat: int
    start_event_key: str
    eyebrow: str
    headline: str
    goal: str
    accent_rgb: tuple[int, int, int]
    duration_s: float = 2.5


DEMO_MONITOR_NAME = "OMADIVE-DEMO"
DEMO_WIDTH = 1920
DEMO_HEIGHT = 1080
DEMO_FPS = 60

START_THEME = "Catppuccin"
TARGET_THEME = "Tokyo Night"
DEMO_URL = "https://github.com/webmatze/omadive"

VOICE_CUES: tuple[VoiceCue, ...] = (
    # Beat 1 — Instant Speed, Zero AI Lag (<30 ms local fast path)
    VoiceCue("b1_ws2", 1, "Workspace 2.", "Workspace 2"),
    VoiceCue("b1_ws1", 1, "Workspace 1.", "Workspace 1"),
    VoiceCue("b1_float", 1, "Toggle floating.", "Toggle floating"),
    # Beat 2 — Compound Omarchy + Hyprland Workflow
    VoiceCue(
        "b2_compound",
        2,
        f"Open Chromium on workspace 2, switch the theme to {TARGET_THEME}, and turn on night light.",
        f"Open Chromium on WS 2 + {TARGET_THEME} + night light",
    ),
    # Beat 3 — Semantic Vision, Native Wayland Mouse & Safety Gate
    VoiceCue(
        "b3_show_issues",
        3,
        "Show me where the Issues tab is.",
        "Highlight Issues tab (preview)",
    ),
    VoiceCue(
        "b3_click_issues",
        3,
        "Click the Issues tab.",
        "Click Issues tab",
    ),
    VoiceCue(
        "b3_scroll_down",
        3,
        "Scroll down the page.",
        "Smooth Wayland scroll down",
    ),
    VoiceCue(
        "b3_close",
        3,
        "Close this window.",
        "Close window → safety gate",
    ),
    # Beat 4 — Coding-Agent Handoff
    VoiceCue(
        "b4_handoff",
        4,
        "Hand off a coding task to Antigravity to summarize the latest commit.",
        "Handoff to Antigravity (agy)",
    ),
)

BEAT5_MCP_PROMPT = (
    f"Use the omadive MCP tools to switch my Omarchy theme back to {START_THEME}, "
    "turn off night light, and show an OSD banner saying Omadive MCP ready."
)

# Big, crisp full-screen chapter title cards shown right BEFORE each beat's live action
BEAT_CARDS: tuple[BeatCardSpec, ...] = (
    BeatCardSpec(
        beat=1,
        start_event_key="beat1_start",
        eyebrow="OMADIVE  ·  01 / 05  ·  LOCAL FAST PATH",
        headline="Instant Speed, Zero AI Lag",
        goal="Switch workspaces and float windows in <30 ms — 0 LLM tokens.",
        accent_rgb=(137, 180, 250),  # Blue
        duration_s=2.6,
    ),
    BeatCardSpec(
        beat=2,
        start_event_key="beat2_start",
        eyebrow="02 / 05  ·  COMPOUND WORKFLOW",
        headline="One Sentence, Full Desktop Control",
        goal="Open Chromium on Workspace 2, switch to Tokyo Night, enable Night Light & inspect Quick-Settings.",
        accent_rgb=(203, 166, 247),  # Mauve
        duration_s=2.6,
    ),
    BeatCardSpec(
        beat=3,
        start_event_key="beat3_start",
        eyebrow="03 / 05  ·  VISION, POINTER & SAFETY GATE",
        headline="See, Click & Gate Destructive Actions",
        goal="Highlight & click GitHub Issues with Wayland virtual pointer, then cancel closing the window right in the OSD.",
        accent_rgb=(250, 179, 135),  # Peach / Orange
        duration_s=2.6,
    ),
    BeatCardSpec(
        beat=4,
        start_event_key="beat4_start",
        eyebrow="04 / 05  ·  CODING-AGENT HANDOFF",
        headline="Talk Directly to Your Git Repo",
        goal="Auto-detect the active repo, click Approve in the OSD & hand off the commit summary to Antigravity.",
        accent_rgb=(166, 227, 161),  # Green
        duration_s=2.6,
    ),
    BeatCardSpec(
        beat=5,
        start_event_key="beat5_start",
        eyebrow="05 / 05  ·  47-TOOL MCP SERVER",
        headline="No Mic? Control Everything via MCP",
        goal="Let Antigravity call Omadive's MCP tools to restore Catppuccin, turn off Night Light & show OSD.",
        accent_rgb=(116, 199, 236),  # Sky
        duration_s=2.6,
    ),
)
