"""ffmpeg playback and transcription copies."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from sermonbot.catalog import refresh_from_folder
from sermonbot.paths import (
    AUDIO_ASR,
    AUDIO_PLAY,
    PREPARE_INPUT,
    SOURCE_INFO,
    find_sermon_folder,
    sermons_root,
    source_audio_path,
)

HIGHPASS_HZ = 80
LOUDNORM_I = -16
LOUDNORM_TP = -1.5
LOUDNORM_LRA = 11


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError("ffmpeg is not on PATH. Install ffmpeg and try again.")
    return path


def require_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise FFmpegError("ffprobe is not on PATH. Install ffmpeg and try again.")
    return path


def run_ffmpeg(args: list[str]) -> None:
    ffmpeg = require_ffmpeg()
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-y", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise FFmpegError(detail or f"ffmpeg failed with code {completed.returncode}")


def probe(path: Path) -> dict:
    ffprobe = require_ffprobe()
    completed = subprocess.run(
        [
            ffprobe,
            "-hide_banner",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise FFmpegError(completed.stderr.strip() or f"ffprobe failed for {path}")
    return json.loads(completed.stdout)


def audio_stream(path: Path) -> dict:
    info = probe(path)
    for stream in info.get("streams") or []:
        if stream.get("codec_type") == "audio":
            return stream
    raise FFmpegError(f"No audio stream in {path}")


def _prepare_input_record(folder: Path) -> dict:
    path = folder / PREPARE_INPUT
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def prepare_folder(folder: Path, *, force: bool = False) -> dict[str, Any]:
    from sermonbot.trim import audio_duration, load_trim, normalize_trim, prepare_input_path

    source = source_audio_path(folder)
    if source is None:
        raise FileNotFoundError(f"No source audio in {folder}")
    prepared_from = prepare_input_path(folder, force=force)
    play = folder / AUDIO_PLAY
    asr = folder / AUDIO_ASR
    previous = _prepare_input_record(folder)
    trim = load_trim(folder) or normalize_trim()
    input_changed = previous.get("file") != prepared_from.name
    trim_changed = previous.get("start") != trim.get("start") or previous.get("end") != trim.get("end")
    if previous and "start" not in previous and "end" not in previous:
        trim_changed = True
    rebuild = force or input_changed or trim_changed
    if rebuild or not play.is_file():
        run_ffmpeg(
            [
                "-i",
                str(prepared_from),
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                str(play),
            ]
        )
    if rebuild or not asr.is_file():
        run_ffmpeg(
            [
                "-i",
                str(prepared_from),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-af",
                f"highpass=f={HIGHPASS_HZ},loudnorm=I={LOUDNORM_I}:TP={LOUDNORM_TP}:LRA={LOUDNORM_LRA}",
                "-c:a",
                "flac",
                str(asr),
            ]
        )
    (folder / PREPARE_INPUT).write_text(
        json.dumps(
            {
                "file": prepared_from.name,
                "start": trim.get("start"),
                "end": trim.get("end"),
                "start_input": trim.get("start_input") or "",
                "end_input": trim.get("end_input") or "",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    outputs = {"source": source, "play": play, "asr": asr, "input": prepared_from}
    duration = audio_duration(prepared_from)
    if duration is not None:
        outputs["duration"] = duration  # type: ignore[assignment]
    return outputs


def iter_sermon_folders(archive: Path, sermon_id: str | None = None) -> list[Path]:
    if sermon_id:
        folder = find_sermon_folder(archive, sermon_id)
        if folder is None:
            raise FileNotFoundError(f"No sermon folder for {sermon_id}")
        return [folder]
    root = sermons_root(archive)
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir())


def prepare_archive(archive: Path, sermon_id: str | None = None, *, force: bool = False) -> list[dict]:
    results = []
    for folder in iter_sermon_folders(archive, sermon_id):
        outputs = prepare_folder(folder, force=force)
        video_id = folder.name.split("_", 1)[-1]
        info = {}
        info_path = folder / SOURCE_INFO
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
        refresh_from_folder(
            archive,
            info.get("id") or video_id,
            folder,
            title=info.get("title"),
            channel=info.get("channel"),
            url=info.get("url"),
            upload_date=info.get("upload_date"),
            duration=outputs.get("duration") or info.get("duration"),
        )
        serializable = {k: str(v) for k, v in outputs.items() if k != "duration"}
        results.append({"id": info.get("id") or video_id, "folder": str(folder), **serializable})
    return results
