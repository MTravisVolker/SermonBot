from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from sermonbot.catalog import refresh_from_folder
from sermonbot.paths import AUDIO_PLAY, SOURCE_INFO, ensure_archive, sermons_root
from sermonbot.transcript import save_machine


def write_wav(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            "-ac",
            "2",
            "-ar",
            "44100",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def sample_transcript(sermon_id: str = "dQw4w9WgXcQ") -> dict:
    return {
        "version": 1,
        "kind": "machine",
        "sermon_id": sermon_id,
        "model": "large-v3",
        "language": "en",
        "duration": 4.0,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 2.0,
                "text": "Grace and peace",
                "words": [
                    {"word": "Grace", "start": 0.0, "end": 0.6, "probability": 0.97},
                    {"word": "and", "start": 0.6, "end": 0.9, "probability": 0.99},
                    {"word": "peace", "start": 0.9, "end": 1.8, "probability": 0.62},
                ],
            },
            {
                "id": 1,
                "start": 2.0,
                "end": 4.0,
                "text": "from Paul",
                "words": [
                    {"word": "from", "start": 2.0, "end": 2.4, "probability": 0.91},
                    {"word": "Paul", "start": 2.4, "end": 3.2, "probability": 0.55},
                ],
            },
        ],
    }


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    root = tmp_path / "archive"
    ensure_archive(root)
    return root


def add_sermon(
    archive: Path,
    *,
    video_id: str = "dQw4w9WgXcQ",
    title: str = "Grace and Peace",
    channel: str = "Example Church",
    upload_date: str = "2026-03-15",
    with_audio: bool = False,
    with_transcript: bool = False,
    transcript_text_extra: str = "",
) -> Path:
    folder = sermons_root(archive) / f"{upload_date}_{video_id}"
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "id": video_id,
        "title": title,
        "channel": channel,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "upload_date": upload_date,
        "duration": 4.0,
        "chapters": [],
    }
    (folder / SOURCE_INFO).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    source = folder / "audio.source.wav"
    write_wav(source, seconds=1.0)
    if with_audio:
        play = folder / AUDIO_PLAY
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(source), "-c:a", "aac", str(play)],
            check=True,
            capture_output=True,
        )
    if with_transcript:
        payload = sample_transcript(video_id)
        if transcript_text_extra:
            payload["segments"][0]["words"].append(
                {"word": transcript_text_extra, "start": 1.8, "end": 2.0, "probability": 0.9}
            )
        save_machine(folder, payload)
    refresh_from_folder(
        archive,
        video_id,
        folder,
        title=title,
        channel=channel,
        url=info["url"],
        upload_date=upload_date,
        duration=4.0,
    )
    return folder
