#!/usr/bin/env python3
"""Generate crisp English TTS voice command WAV clips for the automated Omadive demo.

Supports three backends:
- omarchy: Omarchy's native `omarchy_voice` local speech engine (when configured via `omarchy voice setup`)
- kokoro:  Local Kokoro-82M neural TTS (~/.local/share/avp/kokoro-venv/bin/kokoro)
- gemini:  Google Gemini 2.5 Flash Preview TTS via `google-genai` (uses GEMINI_API_KEY from .env)
- auto:    Tries omarchy -> kokoro -> gemini
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from script_spec import VOICE_CUES, VoiceCue

DEFAULT_OUT_DIR = REPO_ROOT / "demo_output" / "tts"
KOKORO_BIN_CANDIDATES = (
    Path.home() / ".local" / "share" / "avp" / "kokoro-venv" / "bin" / "kokoro",
    Path("/usr/local/bin/kokoro"),
    Path("/usr/bin/kokoro"),
)


def _load_dotenv_into_env() -> None:
    """Load GEMINI_API_KEY from repo .env or ~/.config/omadive/.env if not already set."""
    if os.environ.get("GEMINI_API_KEY"):
        return
    for candidate in (REPO_ROOT / ".env", Path.home() / ".config" / "omadive" / ".env"):
        if not candidate.is_file():
            continue
        for raw_line in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val


def _check_omarchy_voice_ready() -> tuple[bool, str]:
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return False, "omarchy CLI not found on PATH"
    try:
        proc = subprocess.run(
            [omarchy_bin, "voice", "doctor", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        data = json.loads(proc.stdout.strip() or "{}")
        if data.get("speech_ready"):
            return True, f"ready ({data.get('voice_model')})"
        return False, "omarchy voice has no local voice model configured (run `omarchy voice setup`)"
    except Exception as exc:
        return False, f"omarchy voice doctor failed: {exc}"


def _find_kokoro_bin() -> Path | None:
    if found := shutil.which("kokoro"):
        return Path(found)
    for cand in KOKORO_BIN_CANDIDATES:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _normalize_wav_ffmpeg(
    src_wav: Path,
    dst_16k: Path,
    dst_hq: Path,
    *,
    pad_lead_s: float = 0.12,
    pad_tail_s: float = 0.18,
) -> float:
    """Normalize loudness, add clean silence padding (so PTT never clips), and write 16kHz + 48kHz WAVs.

    Returns final clip duration in seconds.
    """
    # Filter: slight highpass to remove DC offset, normalize peak to -1.5 dB, add clean silence head/tail
    af_chain = (
        f"highpass=f=70,"
        f"adelay={int(pad_lead_s * 1000)}|{int(pad_lead_s * 1000)},"
        f"apad=pad_dur={pad_tail_s:.3f},"
        f"alimiter=limit=0.92"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_wav),
            "-af",
            af_chain,
            "-ar",
            "48000",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(dst_hq),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(dst_hq),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(dst_16k),
        ],
        check=True,
    )
    with wave.open(str(dst_16k), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _synth_omarchy(cue: VoiceCue, raw_wav: Path, *, voice: str, speed: float) -> None:
    """Synthesize a WAV file directly using Omarchy's internal `omarchy_voice` engine."""
    omarchy_pkg = Path("/usr/share/omarchy/default/voice")
    if not omarchy_pkg.is_dir():
        raise RuntimeError(f"Omarchy voice package not found at {omarchy_pkg}")

    code = (
        "import sys, wave\n"
        f"sys.path.insert(0, {str(omarchy_pkg)!r})\n"
        "from omarchy_voice.engine import (\n"
        "    ModelHold, VoiceAPIClient, ensure_voice_model_running,\n"
        "    find_voice_plugin, load_voice_preference, normalize_voice_name, synthesize_speech,\n"
        ")\n"
        f"voice_arg = {voice!r}\n"
        "chosen = normalize_voice_name(voice_arg) if voice_arg else load_voice_preference()\n"
        f"text = {cue.text!r}\n"
        f"speed = {float(speed)!r}\n"
        "if find_voice_plugin(chosen) is not None:\n"
        "    pcm, sr = synthesize_speech(None, text, voice=chosen, speed=speed)\n"
        "else:\n"
        "    endpoint = ensure_voice_model_running()\n"
        "    with ModelHold(endpoint):\n"
        "        client = VoiceAPIClient(endpoint)\n"
        "        client.connect()\n"
        "        try:\n"
        "            pcm, sr = synthesize_speech(client, text, voice=chosen, speed=speed)\n"
        "        finally:\n"
        "            client.close()\n"
        f"with wave.open({str(raw_wav)!r}, 'wb') as wf:\n"
        "    wf.setnchannels(1)\n"
        "    wf.setsampwidth(2)\n"
        "    wf.setframerate(int(sr))\n"
        "    wf.writeframes(pcm)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _synth_kokoro(cue: VoiceCue, raw_wav: Path, *, kokoro_bin: Path, voice: str, speed: float) -> None:
    """Synthesize a WAV file via local Kokoro-82M neural TTS."""
    chosen_voice = voice or "am_michael"
    cmd = [
        str(kokoro_bin),
        "-m",
        chosen_voice,
        "-l",
        "a",
        "-s",
        f"{speed:.2f}",
        "-t",
        cue.text,
        "-o",
        str(raw_wav),
    ]
    subprocess.run(cmd, check=True)


def _synth_gemini(
    cue: VoiceCue,
    raw_wav: Path,
    *,
    voice: str,
    model: str = "gemini-2.5-flash-preview-tts",
) -> None:
    """Synthesize a studio-quality English WAV clip via Gemini 2.5 Flash Preview TTS."""
    import time

    _load_dotenv_into_env()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    chosen_voice = voice or "Charon"
    prompt = (
        "Say the following short voice command cleanly, naturally, and briskly "
        "in a clear American English developer voice (say ONLY the exact words, nothing else):\n"
        f"{cue.text}"
    )

    last_err: Exception | None = None
    response = None
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=chosen_voice)
                        )
                    ),
                ),
            )
            break
        except Exception as exc:
            last_err = exc
            if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                wait_s = 12.0 * (attempt + 1)
                print(f"[tts] Rate-limited on {cue.cue_id}, retrying in {wait_s:.0f}s...", file=sys.stderr, flush=True)
                time.sleep(wait_s)
                continue
            raise
    if response is None:
        raise RuntimeError(f"Gemini TTS failed after retries: {last_err}")

    pcm_data: bytes | None = None
    mime_type = "audio/L16;rate=24000"
    for cand in response.candidates or []:
        if not cand.content or not cand.content.parts:
            continue
        for part in cand.content.parts:
            inline = getattr(part, "inline_data", None)
            if inline and inline.data:
                pcm_data = inline.data
                if inline.mime_type:
                    mime_type = inline.mime_type
                break
        if pcm_data:
            break

    if not pcm_data:
        raise RuntimeError(f"Gemini TTS returned no audio payload for cue '{cue.cue_id}'")

    # Gemini TTS returns raw signed 16-bit LE PCM at 24 kHz (or occasionally a WAV container)
    if pcm_data[:4] == b"RIFF":
        raw_wav.write_bytes(pcm_data)
        return

    rate = 24000
    for token in mime_type.split(";"):
        token = token.strip()
        if token.lower().startswith("rate="):
            try:
                rate = int(token.split("=", 1)[1])
            except ValueError:
                pass

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm_data)
    raw_wav.write_bytes(buf.getvalue())


def resolve_backend(requested: str) -> tuple[str, Path | None]:
    norm = requested.strip().lower()
    if norm == "omarchy":
        ok, reason = _check_omarchy_voice_ready()
        if not ok:
            raise RuntimeError(f"Requested --backend omarchy, but {reason}")
        return "omarchy", None
    if norm == "kokoro":
        kbin = _find_kokoro_bin()
        if kbin is None:
            raise RuntimeError("Requested --backend kokoro, but `kokoro` binary was not found.")
        return "kokoro", kbin
    if norm == "gemini":
        _load_dotenv_into_env()
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("Requested --backend gemini, but GEMINI_API_KEY is missing.")
        return "gemini", None

    # auto: try omarchy -> kokoro -> gemini
    ok, reason = _check_omarchy_voice_ready()
    if ok:
        print(f"[tts] Using Omarchy voice ({reason})", file=sys.stderr)
        return "omarchy", None
    print(f"[tts] Omarchy voice unavailable ({reason}); checking local Kokoro...", file=sys.stderr)
    kbin = _find_kokoro_bin()
    if kbin is not None:
        print(f"[tts] Using local Kokoro neural TTS ({kbin})", file=sys.stderr)
        return "kokoro", kbin
    _load_dotenv_into_env()
    if os.environ.get("GEMINI_API_KEY"):
        print("[tts] Using Gemini 2.5 Flash Preview TTS", file=sys.stderr)
        return "gemini", None
    raise RuntimeError("No TTS backend available (omarchy voice not configured, kokoro missing, GEMINI_API_KEY missing).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate TTS voice command WAV clips for Omadive demo.")
    parser.add_argument(
        "--backend",
        choices=("auto", "omarchy", "kokoro", "gemini"),
        default="auto",
        help="TTS backend to use (default: auto -> omarchy, then kokoro, then gemini).",
    )
    parser.add_argument(
        "--voice",
        default="",
        help="Optional voice name (e.g. 'man'/'woman' for omarchy, 'am_michael'/'af_heart' for kokoro, 'Charon'/'Puck'/'Fenrir' for gemini).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.08,
        help="Speech speed multiplier for local TTS (default: 1.08 for crisp demo pacing).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for generated WAV clips (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate clips even if they already exist.",
    )
    args = parser.parse_args()

    backend, kokoro_bin = resolve_backend(args.backend)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "backend": backend,
        "voice": args.voice or ("am_michael" if backend == "kokoro" else "Charon" if backend == "gemini" else "default"),
        "speed": args.speed,
        "clips": {},
    }

    for cue in VOICE_CUES:
        dst_16k = args.out_dir / f"{cue.cue_id}_16k.wav"
        dst_hq = args.out_dir / f"{cue.cue_id}_48k.wav"
        raw_wav = raw_dir / f"{cue.cue_id}_raw.wav"

        if not args.force and dst_16k.is_file() and dst_hq.is_file():
            with wave.open(str(dst_16k), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate())
            print(f"[tts] Reusing {cue.cue_id} ({dur:.2f}s): {cue.text}")
        else:
            print(f"[tts] Synthesizing [{backend}] {cue.cue_id}: {cue.text}", flush=True)
            if backend == "omarchy":
                _synth_omarchy(cue, raw_wav, voice=args.voice, speed=args.speed)
            elif backend == "kokoro":
                assert kokoro_bin is not None
                _synth_kokoro(cue, raw_wav, kokoro_bin=kokoro_bin, voice=args.voice, speed=args.speed)
            else:
                _synth_gemini(cue, raw_wav, voice=args.voice)
            dur = _normalize_wav_ffmpeg(raw_wav, dst_16k, dst_hq)
            print(f"[tts]   -> {dst_16k.name} ({dur:.2f}s)")

        manifest["clips"][cue.cue_id] = {  # type: ignore[index]
            "beat": cue.beat,
            "text": cue.text,
            "short_label": cue.short_label,
            "wav_16k": str(dst_16k),
            "wav_48k": str(dst_hq),
            "duration_s": round(dur, 3),
        }

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[tts] Wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
