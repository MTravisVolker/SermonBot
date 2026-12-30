"""Parse trim times and write a separate sermon-range audio file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sermonbot.paths import AUDIO_SERMON, TRIM_FILE, source_audio_path

TIMESTAMP_RE = re.compile(
    r"^(?:(?P<hours>\d+):)?(?P<minutes>\d+):(?P<seconds>\d+(?:\.\d+)?)$"
)
SECONDS_RE = re.compile(r"^\d+(?:\.\d+)?$")


class TrimError(ValueError):
    pass


def parse_timestamp(value: Any) -> float | None:
    """Return seconds from a number, seconds string, mm:ss, or hh:mm:ss.

    Empty values mean the start of the recording or its end, depending on
    which field the caller is filling in.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TrimError(f"Invalid time: {value}")
    if isinstance(value, (int, float)):
        seconds = float(value)
        if seconds < 0:
            raise TrimError(f"Time cannot be negative: {value}")
        return seconds
    text = str(value).strip()
    if not text:
        return None
    if SECONDS_RE.fullmatch(text):
        return float(text)
    match = TIMESTAMP_RE.fullmatch(text)
    if not match:
        raise TrimError(
            f"Invalid time {value!r}. Use seconds, mm:ss, or hh:mm:ss."
        )
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes"))
    seconds = float(match.group("seconds"))
    if seconds >= 60:
        raise TrimError(f"Seconds must be less than 60 in {value!r}")
    if match.group("hours") is not None and minutes >= 60:
        raise TrimError(f"Minutes must be less than 60 in {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def format_timestamp(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = float(seconds)
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    rest = total % 60
    if hours:
        if rest == int(rest):
            return f"{hours}:{minutes:02d}:{int(rest):02d}"
        return f"{hours}:{minutes:02d}:{rest:06.3f}".rstrip("0").rstrip(".")
    if rest == int(rest):
        return f"{minutes}:{int(rest):02d}"
    return f"{minutes}:{rest:06.3f}".rstrip("0").rstrip(".")


def normalize_trim(start: Any = None, end: Any = None) -> dict[str, Any]:
    start_seconds = parse_timestamp(start)
    end_seconds = parse_timestamp(end)
    if start_seconds is not None and end_seconds is not None and end_seconds <= start_seconds:
        raise TrimError("End time must be after the start time.")
    return {
        "start": start_seconds,
        "end": end_seconds,
        "start_input": "" if start is None else str(start).strip(),
        "end_input": "" if end is None else str(end).strip(),
    }


def trim_is_active(trim: dict[str, Any] | None) -> bool:
    if not trim:
        return False
    return trim.get("start") is not None or trim.get("end") is not None


def trim_path(folder: Path) -> Path:
    return folder / TRIM_FILE


def sermon_audio_path(folder: Path) -> Path:
    return folder / AUDIO_SERMON


def load_trim(folder: Path) -> dict[str, Any] | None:
    path = trim_path(folder)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TrimError(f"Trim file is not an object: {path}")
    start = payload["start_input"] if "start_input" in payload else payload.get("start")
    end = payload["end_input"] if "end_input" in payload else payload.get("end")
    return normalize_trim(start, end)


def save_trim(folder: Path, start: Any = None, end: Any = None) -> dict[str, Any]:
    payload = normalize_trim(start, end)
    folder.mkdir(parents=True, exist_ok=True)
    trim_path(folder).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _ffmpeg_seconds(value: float) -> str:
    return f"{value:.3f}"


def write_sermon_audio(folder: Path, *, force: bool = False) -> Path | None:
    """Keep the original download and write audio.sermon.wav for the trim range.

    Returns the trimmed file, or None when no trim is set and prepare should
    use the original source audio.
    """
    source = source_audio_path(folder)
    if source is None:
        raise FileNotFoundError(f"No source audio in {folder}")
    trim = load_trim(folder)
    dest = sermon_audio_path(folder)
    if not trim_is_active(trim):
        if dest.exists():
            dest.unlink()
        return None
    assert trim is not None
    if dest.is_file() and not force and dest.stat().st_mtime >= max(source.stat().st_mtime, trim_path(folder).stat().st_mtime):
        return dest

    start = trim.get("start")
    end = trim.get("end")
    args = ["-i", str(source), "-vn"]
    if start is not None:
        args.extend(["-ss", _ffmpeg_seconds(float(start))])
    if end is not None:
        if start is not None:
            duration = float(end) - float(start)
            if duration <= 0:
                raise TrimError("End time must be after the start time.")
            args.extend(["-t", _ffmpeg_seconds(duration)])
        else:
            args.extend(["-to", _ffmpeg_seconds(float(end))])
    args.extend(["-c:a", "pcm_s16le", str(dest)])
    from sermonbot.audio import FFmpegError, run_ffmpeg

    run_ffmpeg(args)
    if not dest.is_file():
        raise FFmpegError(f"ffmpeg did not write trimmed audio for {folder}")
    return dest


def prepare_input_path(folder: Path, *, force: bool = False) -> Path:
    trimmed = write_sermon_audio(folder, force=force)
    if trimmed is not None:
        return trimmed
    source = source_audio_path(folder)
    if source is None:
        raise FileNotFoundError(f"No source audio in {folder}")
    return source


def audio_duration(path: Path) -> float | None:
    from sermonbot.audio import probe

    info = probe(path)
    raw = (info.get("format") or {}).get("duration")
    if raw is None:
        return None
    return float(raw)
