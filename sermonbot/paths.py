"""Archive layout and sermon-folder paths."""

from __future__ import annotations

import re
from pathlib import Path

SOURCE_INFO = "source.info.json"
AUDIO_SOURCE_PREFIX = "audio.source"
AUDIO_SERMON = "audio.sermon.wav"
AUDIO_PLAY = "audio.play.m4a"
AUDIO_ASR = "audio.asr.flac"
TRIM_FILE = "trim.json"
PREPARE_INPUT = "prepare.input.json"
MACHINE_TRANSCRIPT = "transcript.machine.json"
MACHINE_PASS2_TRANSCRIPT = "transcript.machine.pass2.json"
CORRECTED_TRANSCRIPT = "transcript.corrected.json"
TRANSCRIPT_RESOLUTIONS = "transcript.resolutions.json"
TRANSCRIPT_TXT = "transcript.txt"
TRANSCRIPT_SRT = "transcript.srt"
TRANSCRIPT_DIFF_JSON = "transcript.diff.json"
TRANSCRIPT_DIFF_TXT = "transcript.diff.txt"
REPORT_JSON = "report.analysis.json"
REPORT_MD = "report.analysis.md"
CATALOG_NAME = "catalog.sqlite"
DOWNLOAD_ARCHIVE_NAME = ".download-archive"
SELECTION_FILE = "selection.json"
TRANSCRIBE_STATUS = "transcribe.status.json"
TRANSCRIBE_STATUS_PASS1 = "transcribe.status.pass1.json"
TRANSCRIBE_STATUS_PASS2 = "transcribe.status.pass2.json"
TRANSCRIBE_STOP_PASS1 = "transcribe.stop.pass1"
TRANSCRIBE_STOP_PASS2 = "transcribe.stop.pass2"
SERMONS_DIR = "sermons"

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
FOLDER_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2}|unknown-date)_(?P<id>[A-Za-z0-9_-]{6,20})$")


def default_archive() -> Path:
    return Path.cwd() / "archive"


def sermons_root(archive: Path) -> Path:
    return Path(archive) / SERMONS_DIR


def catalog_path(archive: Path) -> Path:
    return Path(archive) / CATALOG_NAME


def download_archive_path(archive: Path) -> Path:
    return Path(archive) / DOWNLOAD_ARCHIVE_NAME


def format_upload_date(raw: str | None) -> str:
    if not raw:
        return "unknown-date"
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) == 8:
        return f"{digits[0:4]}-{digits[4:6]}-{digits[6:8]}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(raw)):
        return str(raw)
    return "unknown-date"


def sermon_folder_name(upload_date: str | None, video_id: str) -> str:
    return f"{format_upload_date(upload_date)}_{video_id}"


def is_video_id(value: str) -> bool:
    return bool(VIDEO_ID_RE.fullmatch(value))


def find_sermon_folder(archive: Path, video_id: str) -> Path | None:
    root = sermons_root(archive)
    if not root.is_dir():
        return None
    matches = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.endswith(f"_{video_id}")
    )
    return matches[0] if matches else None


def source_audio_path(folder: Path) -> Path | None:
    matches = sorted(folder.glob(f"{AUDIO_SOURCE_PREFIX}.*"))
    return matches[0] if matches else None


def has_complete_download(folder: Path | None) -> bool:
    if folder is None or not folder.is_dir():
        return False
    return (folder / SOURCE_INFO).is_file() and source_audio_path(folder) is not None


def ensure_archive(archive: Path) -> Path:
    archive = Path(archive)
    sermons_root(archive).mkdir(parents=True, exist_ok=True)
    return archive
