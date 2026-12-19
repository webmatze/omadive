#!/usr/bin/env python3
"""One-command pipeline to generate TTS voice clips, record the live Omadive demo, and render final assets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full automated Omadive demo video pipeline.")
    parser.add_argument(
        "--tts",
        choices=("auto", "omarchy", "kokoro", "gemini"),
        default="auto",
        help="TTS backend for voice commands (default: auto -> omarchy, kokoro, gemini).",
    )
    parser.add_argument("--voice", default="", help="Optional TTS voice override.")
    parser.add_argument("--force-tts", action="store_true", help="Regenerate TTS clips even if cached.")
    parser.add_argument("--skip-record", action="store_true", help="Skip live recording and only re-render.")
    parser.add_argument("--silent", action="store_true", help="Render muted MP4 without voice audio.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "demo_output")
    args = parser.parse_args()

    tts_py = str(VENV_PY) if VENV_PY.is_file() else sys.executable
    tts_cmd = [
        tts_py,
        str(SCRIPT_DIR / "generate_tts.py"),
        "--backend",
        args.tts,
        "--out-dir",
        str(args.out_dir / "tts"),
    ]
    if args.voice:
        tts_cmd.extend(["--voice", args.voice])
    if args.force_tts:
        tts_cmd.append("--force")

    if not args.skip_record:
        subprocess.run(tts_cmd, check=True)
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "record_demo.py"),
                "--out-dir",
                str(args.out_dir),
                "--tts-dir",
                str(args.out_dir / "tts"),
            ],
            check=True,
        )

    render_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "render_demo.py"),
        "--timestamps",
        str(args.out_dir / "timestamps.json"),
        "--out-mp4",
        str(args.out_dir / "omadive-demo.mp4"),
        "--out-gif",
        str(args.out_dir / "omadive-demo-preview.gif"),
    ]
    if args.silent:
        render_cmd.append("--silent")
    subprocess.run(render_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
