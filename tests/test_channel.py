from __future__ import annotations

import json
from pathlib import Path

import pytest

from sermonbot.channel import (
    channel_listing_urls,
    is_channel_url,
    merge_channel_listings,
    parse_channel_listing,
)
from sermonbot.download import download_url
from tests.conftest import add_sermon, write_wav

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_channel_and_tab_urls_expand_to_videos_and_streams() -> None:
    assert is_channel_url("https://www.youtube.com/@ExampleChurch")
    assert is_channel_url("https://www.youtube.com/@ExampleChurch/videos")
    assert is_channel_url("https://www.youtube.com/channel/UCExampleChurch12/streams")
    assert is_channel_url("https://www.youtube.com/c/ExampleChurch/live")
    assert not is_channel_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not is_channel_url("https://www.youtube.com/playlist?list=PLtest")

    expected = [
        "https://www.youtube.com/@ExampleChurch/videos",
        "https://www.youtube.com/@ExampleChurch/streams",
    ]
    assert channel_listing_urls("https://www.youtube.com/@ExampleChurch") == expected
    assert channel_listing_urls("https://www.youtube.com/@ExampleChurch/videos") == expected
    assert channel_listing_urls("https://www.youtube.com/@ExampleChurch/streams") == expected

    with pytest.raises(ValueError, match="shorts"):
        channel_listing_urls("https://www.youtube.com/@ExampleChurch/shorts")


def test_parse_channel_listing_keeps_videos_and_live_skips_shorts() -> None:
    videos = parse_channel_listing(load_fixture("channel_videos_tab.json"), source_tab="videos")
    streams = parse_channel_listing(load_fixture("channel_streams_tab.json"), source_tab="streams")
    nested = parse_channel_listing(load_fixture("channel_root_nested.json"))

    assert [item["id"] for item in videos] == ["vidVIDEO001", "vidVIDEO002"]
    assert [item["id"] for item in streams] == ["livePAST001", "vidVIDEO001"]
    assert streams[0]["live_status"] == "was_live"
    assert [item["id"] for item in nested] == ["vidVIDEO001", "livePAST001"]

    merged = merge_channel_listings(videos, streams)
    assert [item["id"] for item in merged] == [
        "vidVIDEO001",
        "vidVIDEO002",
        "livePAST001",
    ]


class ChannelRunner:
    def __init__(self) -> None:
        self.downloads: list[str] = []
        videos = parse_channel_listing(load_fixture("channel_videos_tab.json"), source_tab="videos")
        streams = parse_channel_listing(load_fixture("channel_streams_tab.json"), source_tab="streams")
        self.entries = merge_channel_listings(videos, streams)

    def list_entries(self, url: str) -> list[dict]:
        assert "ExampleChurch" in url
        return list(self.entries)

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        self.downloads.append(url)
        video_id = url.rsplit("=", 1)[-1]
        audio = dest_dir / f"{video_id}.wav"
        write_wav(audio, seconds=0.4)
        info = {
            "id": video_id,
            "title": video_id,
            "channel": "Example Church",
            "webpage_url": url,
            "upload_date": "20260316",
            "duration": 0.4,
            "chapters": [],
            "ext": "wav",
        }
        return audio, info


def test_channel_download_skips_archive_items(archive: Path) -> None:
    add_sermon(archive, video_id="vidVIDEO001")
    runner = ChannelRunner()
    results = download_url("https://www.youtube.com/@ExampleChurch", archive, runner=runner)
    statuses = {item["id"]: item["status"] for item in results}
    assert statuses["vidVIDEO001"] == "skipped"
    assert statuses["vidVIDEO002"] == "downloaded"
    assert statuses["livePAST001"] == "downloaded"
    assert "liveNOW0002" not in statuses
    assert runner.downloads == [
        "https://www.youtube.com/watch?v=vidVIDEO002",
        "https://www.youtube.com/watch?v=livePAST001",
    ]
