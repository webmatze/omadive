#!/usr/bin/env python3
"""Automated FFmpeg + Pillow post-production renderer for the Omadive showcase demo.

Structure:
  For each of the 5 beats:
    [Large, bold Chapter Title Card explaining what we want to achieve (2.6s)]
      -> [Unobstructed real-time live desktop action with big MIC subtitle pill,
          REAL-TIME badge, and 2x top-bar state zoom callouts]
  Followed by a crisp 3.2s End Card.

Outputs:
  1. `demo_output/omadive-demo.mp4` (1920x1080@60fps H.264 + 48kHz AAC studio TTS audio)
  2. `demo_output/omadive-demo-preview.gif` (15-second palette-optimized preview of Beats 2-3)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from script_spec import BEAT_CARDS, BeatCardSpec, DEMO_FPS, DEMO_HEIGHT, DEMO_WIDTH, VOICE_CUES

DEFAULT_OUT_DIR = REPO_ROOT / "demo_output"

BOLD_FONTS = (
    "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
)
REGULAR_FONTS = (
    "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)
MONO_FONTS = (
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Medium.ttf",
    "/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Medium.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
)

CUE_BEAT_MAP: dict[str, int] = {cue.cue_id: cue.beat for cue in VOICE_CUES}


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        bb = draw.textbbox((0, 0), trial, font=font)
        if bb[2] - bb[0] <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _render_beat_card_png(
    out_path: Path,
    spec: BeatCardSpec,
    bg_frame_path: Path | None,
) -> None:
    """Render a bold, large-typography full-screen Chapter Title Card (1920x1080)."""
    if bg_frame_path is not None and bg_frame_path.is_file():
        bg = Image.open(bg_frame_path).convert("RGBA").resize((DEMO_WIDTH, DEMO_HEIGHT))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=22))
        dim = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (12, 13, 22, 202))
        img = Image.alpha_composite(bg, dim)
    else:
        img = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (17, 17, 27, 255))

    ar, ag, ab = spec.accent_rgb
    f_eyebrow = _load_font(BOLD_FONTS, 24)
    f_head = _load_font(BOLD_FONTS, 68)
    f_goal = _load_font(REGULAR_FONTS, 34)

    card_w = 1480
    inner_max_w = card_w - 140
    tmp_draw = ImageDraw.Draw(img)

    eyebrow_bb = tmp_draw.textbbox((0, 0), spec.eyebrow, font=f_eyebrow)
    ew, eh = eyebrow_bb[2] - eyebrow_bb[0], eyebrow_bb[3] - eyebrow_bb[1]

    head_lines = _wrap_text(tmp_draw, spec.headline, f_head, inner_max_w)
    goal_lines = _wrap_text(tmp_draw, spec.goal, f_goal, inner_max_w)

    line_h_head = 82
    line_h_goal = 48
    pill_h = eh + 24
    head_block_h = len(head_lines) * line_h_head
    goal_block_h = len(goal_lines) * line_h_goal

    card_h = 68 + pill_h + 36 + head_block_h + 26 + goal_block_h + 64
    cx0 = (DEMO_WIDTH - card_w) // 2
    cy0 = (DEMO_HEIGHT - card_h) // 2
    cx1 = cx0 + card_w
    cy1 = cy0 + card_h

    # Soft shadow behind glass card
    shadow = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle((cx0 + 4, cy0 + 12, cx1 + 4, cy1 + 12), radius=32, fill=(0, 0, 0, 160))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=22))
    img = Image.alpha_composite(img, shadow)

    # Glass panel
    card_layer = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(card_layer)
    cdraw.rounded_rectangle(
        (cx0, cy0, cx1, cy1),
        radius=30,
        fill=(22, 23, 36, 238),
        outline=(ar, ag, ab, 210),
        width=3,
    )
    # Top accent bar inside card
    cdraw.rounded_rectangle(
        (cx0 + 60, cy0, cx1 - 60, cy0 + 6),
        radius=3,
        fill=(ar, ag, ab, 255),
    )
    img = Image.alpha_composite(img, card_layer)
    draw = ImageDraw.Draw(img)

    # Eyebrow badge pill (opaque dark tint so text never washes out)
    pill_w = ew + 46
    px0 = (DEMO_WIDTH - pill_w) // 2
    py0 = cy0 + 58
    pill_fill = (
        max(18, int(22 + ar * 0.14)),
        max(18, int(23 + ag * 0.14)),
        max(28, int(36 + ab * 0.14)),
        255,
    )
    draw.rounded_rectangle(
        (px0, py0, px0 + pill_w, py0 + pill_h),
        radius=pill_h // 2,
        fill=pill_fill,
        outline=(ar, ag, ab, 210),
        width=2,
    )
    draw.text(
        ((DEMO_WIDTH - ew) // 2, py0 + 12 - eyebrow_bb[1]),
        spec.eyebrow,
        font=f_eyebrow,
        fill=(ar, ag, ab, 255),
    )

    # Giant bold headline
    y_cursor = py0 + pill_h + 38
    for line in head_lines:
        bb = draw.textbbox((0, 0), line, font=f_head)
        lw = bb[2] - bb[0]
        draw.text(((DEMO_WIDTH - lw) // 2, y_cursor - bb[1]), line, font=f_head, fill=(248, 250, 255, 255))
        y_cursor += line_h_head

    # Goal description
    y_cursor += 22
    for line in goal_lines:
        bb = draw.textbbox((0, 0), line, font=f_goal)
        lw = bb[2] - bb[0]
        draw.text(((DEMO_WIDTH - lw) // 2, y_cursor - bb[1]), line, font=f_goal, fill=(198, 208, 238, 250))
        y_cursor += line_h_goal

    img.convert("RGB").save(out_path)


def _render_voice_pill_png(out_path: Path, spoken_text: str) -> None:
    """Render a large, super-legible top-left voice command pill shown while PTT is active."""
    img = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    f_label = _load_font(BOLD_FONTS, 26)
    label = f"MIC   \"{spoken_text}\""
    max_w = DEMO_WIDTH - 140
    lines = _wrap_text(draw, label, f_label, max_w - 64)

    line_h = 34
    widths = [draw.textbbox((0, 0), ln, font=f_label)[2] - draw.textbbox((0, 0), ln, font=f_label)[0] for ln in lines]
    tw = max(widths) if widths else 200
    pad_x = 26
    pad_y = 14
    box_w = min(max_w, tw + pad_x * 2 + 24)
    box_h = len(lines) * line_h + pad_y * 2 - 4
    # Center cleanly near the bottom so it never overlaps the 2x top-bar zoom callout
    x0 = (DEMO_WIDTH - box_w) // 2
    y0 = DEMO_HEIGHT - box_h - 28
    x1 = x0 + box_w
    y1 = y0 + box_h

    shadow = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle((x0 + 2, y0 + 5, x1 + 2, y1 + 5), radius=16, fill=(0, 0, 0, 140))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(img, shadow)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=15,
        fill=(17, 17, 27, 232),
        outline=(166, 227, 161, 225),
        width=2,
    )
    # Bright green recording dot
    draw.ellipse((x0 + 18, y0 + 22, x0 + 32, y0 + 36), fill=(166, 227, 161, 255))

    y_cur = y0 + pad_y
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=f_label)
        draw.text((x0 + 44, y_cur - bb[1]), ln, font=f_label, fill=(240, 248, 242, 255))
        y_cur += line_h

    img.save(out_path)


def _render_realtime_badge_png(out_path: Path) -> None:
    """Render a subtle 'REAL-TIME' badge in the bottom-right corner."""
    img = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    f_badge = _load_font(BOLD_FONTS, 18)
    text = "REAL-TIME"
    bb = draw.textbbox((0, 0), text, font=f_badge)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]

    box_w = tw + 46
    box_h = th + 20
    x1 = DEMO_WIDTH - 28
    y1 = DEMO_HEIGHT - 24
    x0 = x1 - box_w
    y0 = y1 - box_h

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=11,
        fill=(17, 17, 27, 205),
        outline=(166, 227, 161, 160),
        width=2,
    )
    draw.ellipse((x0 + 13, y0 + box_h // 2 - 5, x0 + 23, y0 + box_h // 2 + 5), fill=(166, 227, 161, 255))
    draw.text((x0 + 32, y0 + 9 - bb[1]), text, font=f_badge, fill=(220, 228, 248, 245))
    img.save(out_path)


def _render_endcard_png(out_path: Path, bg_frame_path: Path | None) -> None:
    """Render a clean, bold 1920x1080 End Card over a softly blurred final desktop frame."""
    if bg_frame_path is not None and bg_frame_path.is_file():
        bg = Image.open(bg_frame_path).convert("RGBA").resize((DEMO_WIDTH, DEMO_HEIGHT))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=20))
        dim = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (12, 13, 22, 185))
        img = Image.alpha_composite(bg, dim)
    else:
        img = Image.new("RGBA", (DEMO_WIDTH, DEMO_HEIGHT), (17, 17, 27, 255))

    draw = ImageDraw.Draw(img)

    f_title = _load_font(BOLD_FONTS, 82)
    f_sub = _load_font(REGULAR_FONTS, 30)
    f_mono = _load_font(MONO_FONTS, 28)
    f_tag = _load_font(REGULAR_FONTS, 22)

    card_w, card_h = 1180, 430
    cx0 = (DEMO_WIDTH - card_w) // 2
    cy0 = (DEMO_HEIGHT - card_h) // 2
    cx1 = cx0 + card_w
    cy1 = cy0 + card_h

    draw.rounded_rectangle(
        (cx0, cy0, cx1, cy1),
        radius=30,
        fill=(22, 23, 36, 238),
        outline=(137, 180, 250, 195),
        width=3,
    )

    title = "Omadive"
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(
        ((DEMO_WIDTH - (tb[2] - tb[0])) // 2, cy0 + 56 - tb[1]),
        title,
        font=f_title,
        fill=(248, 250, 255, 255),
    )

    subtitle = "47 Tools  ·  Hyprland IPC  ·  Cloud or 100% Local  ·  MCP Server"
    sb = draw.textbbox((0, 0), subtitle, font=f_sub)
    draw.text(
        ((DEMO_WIDTH - (sb[2] - sb[0])) // 2, cy0 + 182 - sb[1]),
        subtitle,
        font=f_sub,
        fill=(196, 206, 235, 248),
    )

    repo = "github.com/webmatze/omadive"
    rb = draw.textbbox((0, 0), repo, font=f_mono)
    rw, rh = rb[2] - rb[0], rb[3] - rb[1]
    px0 = (DEMO_WIDTH - (rw + 60)) // 2
    py0 = cy0 + 256
    draw.rounded_rectangle(
        (px0, py0, px0 + rw + 60, py0 + rh + 26),
        radius=15,
        fill=(32, 42, 68, 255),
        outline=(137, 180, 250, 225),
        width=2,
    )
    draw.text((px0 + 30, py0 + 13 - rb[1]), repo, font=f_mono, fill=(185, 216, 255, 255))

    foot = "MIT Open Source  ·  Built for Omarchy Linux"
    fb = draw.textbbox((0, 0), foot, font=f_tag)
    draw.text(
        ((DEMO_WIDTH - (fb[2] - fb[0])) // 2, cy0 + 356 - fb[1]),
        foot,
        font=f_tag,
        fill=(155, 163, 190, 225),
    )

    img.convert("RGB").save(out_path)


def _probe_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _extract_frame(video_path: Path, timestamp_s: float, out_png: Path) -> Path | None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, timestamp_s):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=False,
    )
    return out_png if out_png.is_file() else None


def render_demo(
    *,
    timestamps_path: Path,
    out_mp4: Path,
    out_gif: Path | None,
    silent: bool = False,
    endcard_seconds: float = 3.2,
    bar_zoom: bool = False,
) -> None:
    meta: dict[str, Any] = json.loads(timestamps_path.read_text(encoding="utf-8"))
    raw_video = Path(meta["raw_video"])
    if not raw_video.is_file():
        raise FileNotFoundError(f"Raw video not found: {raw_video}")

    raw_dur = _probe_duration(raw_video)
    events: dict[str, float] = meta.get("events") or {}
    audio_cues: list[dict[str, Any]] = meta.get("audio_cues") or []
    bar_icon = meta.get("bar_icon") or {"local_x": 1308, "local_y": 26}

    # Resolve contiguous beat intervals [seg_start, seg_end] in raw video time
    active_beats: list[tuple[BeatCardSpec, float, float]] = []
    ordered_specs = [spec for spec in BEAT_CARDS if spec.start_event_key in events]
    for idx, spec in enumerate(ordered_specs):
        seg_start = float(events[spec.start_event_key])
        if idx == 0:
            seg_start = 0.0
        seg_end = float(events[ordered_specs[idx + 1].start_event_key]) if idx + 1 < len(ordered_specs) else raw_dur
        seg_end = min(raw_dur, max(seg_start + 0.5, seg_end))
        active_beats.append((spec, seg_start, seg_end))

    if not active_beats:
        raise RuntimeError(f"No beat timestamps found in {timestamps_path}")

    with tempfile.TemporaryDirectory(prefix="omadive-render-") as tmpdir_str:
        tmpdir = Path(tmpdir_str)

        # 1. Generate per-beat full-screen Chapter Title Cards over softly blurred preview frames
        beat_card_paths: list[Path] = []
        for spec, seg_start, _ in active_beats:
            bg_frame = _extract_frame(raw_video, seg_start + 0.15, tmpdir / f"bg_beat{spec.beat}.png")
            card_png = tmpdir / f"card_beat{spec.beat}.png"
            _render_beat_card_png(card_png, spec, bg_frame)
            beat_card_paths.append(card_png)

        # 2. Generate End Card over final frame
        last_frame = _extract_frame(raw_video, max(0.0, raw_dur - 0.25), tmpdir / "last_frame.png")
        endcard_png = tmpdir / "endcard.png"
        _render_endcard_png(endcard_png, last_frame)

        # 3. Generate live overlays (REAL-TIME badge + large MIC pills)
        badge_png = tmpdir / "badge.png"
        _render_realtime_badge_png(badge_png)

        live_overlays: list[tuple[Path, float, float]] = [(badge_png, 0.0, raw_dur)]
        for idx, cue in enumerate(audio_cues):
            s = max(0.0, float(cue["start_s"]) - 0.12)
            e = min(raw_dur - 0.05, float(cue["start_s"]) + float(cue["duration_s"]) + 0.65)
            pill_png = tmpdir / f"voice_{idx:02d}.png"
            _render_voice_pill_png(pill_png, str(cue["text"]))
            live_overlays.append((pill_png, s, e))

        # 4. Optional top-bar 2x zoom callout windows (disabled by default to keep live scenes uncluttered)
        zoom_windows: list[tuple[float, float]] = []
        if bar_zoom:
            if "b2_compound_start" in events and "b2_compound_done" in events:
                zoom_windows.append((max(0.0, events["b2_compound_start"]), min(raw_dur, events["b2_compound_done"] + 0.8)))
            if "b3_close_start" in events and "b3_reject_click" in events:
                zoom_windows.append((max(0.0, events["b3_close_start"]), min(raw_dur, events["b3_reject_click"] + 1.0)))
            if "b4_handoff_confirming" in events and "b4_approve_click" in events:
                zoom_windows.append((max(0.0, events["b4_handoff_confirming"] - 0.3), min(raw_dur, events["b4_approve_click"] + 1.0)))

        # Build FFmpeg inputs:
        #   0: raw_video
        #   1..N_ov: live overlay PNGs
        #   card_idx_start..: per-beat title card PNGs
        #   endcard_idx: endcard PNG
        #   audio_idx..: 48kHz TTS WAV cues
        ffmpeg_inputs: list[str] = ["-i", str(raw_video)]
        for png_path, _, _ in live_overlays:
            ffmpeg_inputs.extend(["-loop", "1", "-t", f"{raw_dur:.3f}", "-i", str(png_path)])

        card_input_indices: list[int] = []
        next_idx = 1 + len(live_overlays)
        for (spec, _, _), card_png in zip(active_beats, beat_card_paths, strict=True):
            ffmpeg_inputs.extend(["-loop", "1", "-t", f"{spec.duration_s:.3f}", "-i", str(card_png)])
            card_input_indices.append(next_idx)
            next_idx += 1

        endcard_idx = next_idx
        ffmpeg_inputs.extend(["-loop", "1", "-t", f"{endcard_seconds:.3f}", "-i", str(endcard_png)])
        next_idx += 1

        # Compute exact cumulative title-card time offset before each beat for frame-exact audio sync
        beat_time_offset: dict[int, float] = {}
        cum_cards = 0.0
        for spec, _, _ in active_beats:
            cum_cards += spec.duration_s
            beat_time_offset[spec.beat] = cum_cards

        audio_input_entries: list[tuple[int, float]] = []
        if not silent:
            for cue in audio_cues:
                wav_path = Path(cue["wav_48k"])
                if not wav_path.is_file():
                    continue
                beat_num = int(cue.get("beat") or CUE_BEAT_MAP.get(str(cue.get("cue_id", "")), 1))
                # Shift cue start by exact cumulative title-card duration preceding its beat
                shifted_start = float(cue["start_s"]) + beat_time_offset.get(beat_num, 0.0)
                ffmpeg_inputs.extend(["-i", str(wav_path)])
                audio_input_entries.append((next_idx, shifted_start))
                next_idx += 1

        # Build filter_complex:
        # Phase A: decorate raw live stream with 2x top-bar zoom + badge + big MIC pills
        filters: list[str] = ["[0:v]setpts=PTS-STARTPTS,format=rgba[v_base]"]
        cur = "v_base"

        if zoom_windows:
            crop_w, crop_h = 260, 44
            icon_x = int(bar_icon.get("local_x", 1308))
            crop_x = max(0, min(DEMO_WIDTH - crop_w, icon_x - crop_w // 2))
            enable_expr = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in zoom_windows)
            filters.append(
                f"[0:v]crop={crop_w}:{crop_h}:{crop_x}:0,"
                f"scale={crop_w * 2}:{crop_h * 2}:flags=lanczos,"
                f"pad={crop_w * 2 + 6}:{crop_h * 2 + 6}:3:3:color=0x89b4fa@0.85[pip_bar]"
            )
            dst_x = (DEMO_WIDTH - (crop_w * 2 + 6)) // 2
            filters.append(f"[{cur}][pip_bar]overlay=x={dst_x}:y=54:enable='{enable_expr}'[v_pip]")
            cur = "v_pip"

        for i, (_, s, e) in enumerate(live_overlays):
            in_idx = 1 + i
            nxt = f"v_ov_{i}"
            filters.append(f"[{cur}][{in_idx}:v]overlay=0:0:enable='between(t,{s:.3f},{e:.3f})'[{nxt}]")
            cur = nxt

        # Split decorated live stream into N beat slices
        n_beats = len(active_beats)
        split_labels = "".join(f"[v_live_src_{i}]" for i in range(n_beats))
        filters.append(f"[{cur}]format=yuv420p,fps={DEMO_FPS},split={n_beats}{split_labels}")

        concat_inputs: list[str] = []
        beat2_out_start = 0.0
        running_out_t = 0.0
        for i, ((spec, seg_start, seg_end), card_in_idx) in enumerate(
            zip(active_beats, card_input_indices, strict=True)
        ):
            if spec.beat == 2:
                beat2_out_start = running_out_t
            fade_out_st = max(0.0, spec.duration_s - 0.25)
            card_lbl = f"v_card_{i}"
            filters.append(
                f"[{card_in_idx}:v]scale={DEMO_WIDTH}:{DEMO_HEIGHT},format=yuv420p,fps={DEMO_FPS},"
                f"fade=t=in:st=0:d=0.25,fade=t=out:st={fade_out_st:.3f}:d=0.25[{card_lbl}]"
            )
            seg_lbl = f"v_seg_{i}"
            seg_len = max(0.2, seg_end - seg_start)
            filters.append(
                f"[v_live_src_{i}]trim=start={seg_start:.3f}:end={seg_end:.3f},setpts=PTS-STARTPTS,"
                f"fade=t=in:st=0:d=0.18[{seg_lbl}]"
            )
            concat_inputs.extend([f"[{card_lbl}]", f"[{seg_lbl}]"])
            running_out_t += spec.duration_s + seg_len

        # End Card
        filters.append(
            f"[{endcard_idx}:v]scale={DEMO_WIDTH}:{DEMO_HEIGHT},format=yuv420p,fps={DEMO_FPS},"
            f"fade=t=in:st=0:d=0.35[v_end]"
        )
        concat_inputs.append("[v_end]")
        total_out_dur = running_out_t + endcard_seconds

        filters.append(f"{''.join(concat_inputs)}concat=n={len(concat_inputs)}:v=1:a=0[v_out]")

        map_args = ["-map", "[v_out]"]
        if not silent and audio_input_entries:
            filters.append(f"anullsrc=r=48000:cl=stereo:d={total_out_dur:.3f}[a_sil]")
            mix_labels = ["[a_sil]"]
            for idx, (in_idx, start_s) in enumerate(audio_input_entries):
                ms = max(0, int(round(start_s * 1000)))
                lbl = f"a_cue_{idx}"
                filters.append(
                    f"[{in_idx}:a]aformat=sample_rates=48000:channel_layouts=stereo,adelay={ms}|{ms}[{lbl}]"
                )
                mix_labels.append(f"[{lbl}]")
            filters.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
                f"alimiter=limit=0.95[a_out]"
            )
            map_args.extend(["-map", "[a_out]", "-c:a", "aac", "-b:a", "192k"])
        else:
            map_args.append("-an")

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            *ffmpeg_inputs,
            "-filter_complex",
            ";".join(filters),
            *map_args,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        print(f"[render] Rendering chaptered MP4 -> {out_mp4} ...", file=sys.stderr, flush=True)
        subprocess.run(cmd, check=True)
        print(f"[render] Final MP4 complete: {out_mp4}", file=sys.stderr, flush=True)

        if out_gif is not None:
            gif_start = beat2_out_start
            gif_dur = min(15.0, max(5.0, total_out_dur - gif_start))
            palette_png = tmpdir / "palette.png"
            vf_base = "fps=15,scale=960:-1:flags=lanczos"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{gif_start:.3f}",
                    "-t",
                    f"{gif_dur:.3f}",
                    "-i",
                    str(out_mp4),
                    "-vf",
                    f"{vf_base},palettegen=stats_mode=diff",
                    str(palette_png),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{gif_start:.3f}",
                    "-t",
                    f"{gif_dur:.3f}",
                    "-i",
                    str(out_mp4),
                    "-i",
                    str(palette_png),
                    "-lavfi",
                    f"{vf_base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
                    str(out_gif),
                ],
                check=True,
            )
            print(f"[render] Preview GIF complete: {out_gif}", file=sys.stderr, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render final chaptered MP4 and preview GIF for Omadive demo.")
    parser.add_argument("--timestamps", type=Path, default=DEFAULT_OUT_DIR / "timestamps.json")
    parser.add_argument("--out-mp4", type=Path, default=DEFAULT_OUT_DIR / "omadive-demo.mp4")
    parser.add_argument("--out-gif", type=Path, default=DEFAULT_OUT_DIR / "omadive-demo-preview.gif")
    parser.add_argument("--no-gif", action="store_true", help="Skip preview GIF export.")
    parser.add_argument("--silent", action="store_true", help="Export muted MP4 without voice audio track.")
    parser.add_argument("--bar-zoom", action="store_true", help="Enable optional 2x top-bar zoom callout overlay.")
    args = parser.parse_args()

    render_demo(
        timestamps_path=args.timestamps,
        out_mp4=args.out_mp4,
        out_gif=None if args.no_gif else args.out_gif,
        silent=args.silent,
        bar_zoom=args.bar_zoom,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
