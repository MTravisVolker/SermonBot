from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from sermonbot.audio import prepare_folder, probe
from sermonbot.download import download_url
from sermonbot.paths import AUDIO_SERMON, TRIM_FILE, find_sermon_folder, source_audio_path
from sermonbot.selection import listed_upload_date, list_available_videos, load_selection, save_selection
from sermonbot.trim import parse_timestamp, save_trim, write_sermon_audio
from tests.conftest import add_sermon, write_wav
from tests.test_channel import ChannelRunner
from tests.test_download import FakeRunner


class ListingOnlyRunner(FakeRunner):
    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        raise AssertionError("listing videos must not download audio")


class ChannelListingOnlyRunner(ChannelRunner):
    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        raise AssertionError("listing videos must not download audio")


def test_parse_timestamp_accepts_seconds_and_clock_times() -> None:
    assert parse_timestamp("") is None
    assert parse_timestamp(None) is None
    assert parse_timestamp("90") == 90
    assert parse_timestamp("12:30") == 750
    assert parse_timestamp("1:02:03") == 3723
    with pytest.raises(ValueError, match="Invalid time"):
        parse_timestamp("noon")


def test_listed_upload_date_reads_listing_dates_and_timestamps() -> None:
    assert listed_upload_date({"upload_date": "20260316"}) == "2026-03-16"
    assert listed_upload_date({"timestamp": 1773619200}) == "2026-03-16"
    assert listed_upload_date({}) is None


class LiveTimestampListingRunner:
    def __init__(self) -> None:
        self.downloads: list[str] = []

    def list_entries(self, url: str) -> list[dict]:
        return [
            {
                "id": "livePAST001",
                "title": "Sunday live service",
                "url": "https://www.youtube.com/watch?v=livePAST001",
                "channel": "Example Church",
                "duration": 3600,
                "live_status": "was_live",
                "source_tab": "streams",
                "timestamp": 1773619200,
            }
        ]

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        raise AssertionError("listing videos must not download audio")


class DifferingDateListingRunner(ListingOnlyRunner):
    def list_entries(self, url: str) -> list[dict]:
        entries = super().list_entries(url)
        for entry in entries:
            if entry.get("id") == "dQw4w9WgXcQ":
                entry["upload_date"] = "20260320"
                entry["timestamp"] = 1773964800
        return entries


def test_listed_live_recording_with_timestamp_gets_upload_date(archive: Path) -> None:
    runner = LiveTimestampListingRunner()
    videos = list_available_videos(
        "https://www.youtube.com/@ExampleChurch/streams",
        archive,
        runner=runner,
    )
    assert len(videos) == 1
    assert videos[0]["id"] == "livePAST001"
    assert videos[0]["live_status"] == "was_live"
    assert videos[0]["upload_date"] == "2026-03-16"
    assert runner.downloads == []


def test_downloaded_video_uses_exact_archive_date(archive: Path) -> None:
    add_sermon(archive, video_id="dQw4w9WgXcQ", upload_date="2026-03-15")
    runner = DifferingDateListingRunner()
    videos = list_available_videos(
        "https://www.youtube.com/playlist?list=PLtest",
        archive,
        runner=runner,
    )
    by_id = {item["id"]: item for item in videos}
    assert by_id["dQw4w9WgXcQ"]["upload_date"] == "2026-03-15"
    assert by_id["dQw4w9WgXcQ"]["already_downloaded"] is True
    assert by_id["abcdefghijk"]["upload_date"] == "2026-03-16"
    assert runner.downloads == []


def test_list_playlist_videos_without_download(archive: Path) -> None:
    runner = ListingOnlyRunner()
    videos = list_available_videos(
        "https://www.youtube.com/playlist?list=PLtest",
        archive,
        runner=runner,
    )
    assert [item["id"] for item in videos] == ["dQw4w9WgXcQ", "abcdefghijk"]
    assert all(item["selected"] is True for item in videos)
    assert videos[0]["upload_date"] == "2026-03-15"
    assert videos[1]["upload_date"] == "2026-03-16"
    assert runner.downloads == []


def test_list_channel_videos_and_live_recordings_without_download(archive: Path) -> None:
    runner = ChannelListingOnlyRunner()
    videos = list_available_videos(
        "https://www.youtube.com/@ExampleChurch",
        archive,
        runner=runner,
    )
    assert [item["id"] for item in videos] == ["vidVIDEO001", "vidVIDEO002", "livePAST001"]
    assert videos[2]["live_status"] == "was_live"
    assert videos[2]["upload_date"] == "2026-03-16"
    assert runner.downloads == []


def test_download_skips_unchecked_videos(archive: Path) -> None:
    runner = FakeRunner()
    selection = {
        "url": "https://www.youtube.com/playlist?list=PLtest",
        "videos": [
            {"id": "dQw4w9WgXcQ", "selected": True, "start": "", "end": ""},
            {"id": "abcdefghijk", "selected": False, "start": "0:10", "end": "0:20"},
        ],
    }
    save_selection(archive, selection)
    messages: list[str] = []
    results = download_url(
        "https://www.youtube.com/playlist?list=PLtest",
        archive,
        runner=runner,
        selection=selection,
        progress=lambda event: messages.append(str(event.get("message") or "")),
    )
    statuses = {item["id"]: item["status"] for item in results}
    assert statuses["dQw4w9WgXcQ"] == "downloaded"
    assert statuses["abcdefghijk"] == "unchecked"
    assert runner.downloads == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert find_sermon_folder(archive, "abcdefghijk") is None
    assert all("Leaving out" not in line for line in messages)
    assert any("Downloading" in line for line in messages)
    assert any("selected video" in line for line in messages)


def test_saved_selection_is_reused_on_later_list(archive: Path) -> None:
    save_selection(
        archive,
        {
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "videos": [
                {"id": "dQw4w9WgXcQ", "selected": False, "start": "1:00", "end": "2:00"},
                {"id": "abcdefghijk", "selected": True, "start": "12", "end": ""},
            ],
        },
    )
    videos = list_available_videos(
        "https://www.youtube.com/playlist?list=PLtest",
        archive,
        runner=ListingOnlyRunner(),
    )
    by_id = {item["id"]: item for item in videos}
    assert by_id["dQw4w9WgXcQ"]["selected"] is False
    assert by_id["dQw4w9WgXcQ"]["start"] == "1:00"
    assert by_id["dQw4w9WgXcQ"]["end"] == "2:00"
    assert by_id["abcdefghijk"]["selected"] is True
    assert by_id["abcdefghijk"]["start"] == "12"
    saved = load_selection(archive)
    assert saved is not None
    assert saved["url"].endswith("PLtest")


def test_trim_writes_separate_sermon_audio(archive: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg is not available")

    folder = add_sermon(archive)
    source = source_audio_path(folder)
    assert source is not None
    write_wav(source, seconds=4.0)
    save_trim(folder, "1", "2.5")
    trimmed = write_sermon_audio(folder)
    assert trimmed is not None
    assert trimmed.name == AUDIO_SERMON
    assert source.is_file()
    source_duration = float(probe(source)["format"]["duration"])
    trim_duration = float(probe(trimmed)["format"]["duration"])
    assert 3.7 <= source_duration <= 4.3
    assert 1.3 <= trim_duration <= 1.8
    assert (folder / TRIM_FILE).is_file()

    outputs = prepare_folder(folder)
    asr_duration = float(probe(outputs["asr"])["format"]["duration"])
    assert 1.3 <= asr_duration <= 1.8
    play_duration = float(probe(outputs["play"])["format"]["duration"])
    assert 1.3 <= play_duration <= 1.8
    assert source_audio_path(folder) == source
    assert json.loads((folder / TRIM_FILE).read_text(encoding="utf-8"))["start"] == 1.0
