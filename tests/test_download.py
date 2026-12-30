from __future__ import annotations

import json
import sys
import types
from pathlib import Path

from sermonbot.download import YtDlpRunner, already_downloaded, detect_js_runtimes, download_url
from sermonbot.paths import SOURCE_INFO, source_audio_path
from tests.conftest import add_sermon, write_wav


class FakeRunner:
    def __init__(self) -> None:
        self.downloads: list[str] = []

    def list_entries(self, url: str) -> list[dict]:
        if "playlist" in url:
            return [
                {
                    "id": "dQw4w9WgXcQ",
                    "title": "Already saved",
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "channel": "Example Church",
                    "duration": 120,
                    "upload_date": "20260315",
                },
                {
                    "id": "abcdefghijk",
                    "title": "New sermon",
                    "url": "https://www.youtube.com/watch?v=abcdefghijk",
                    "channel": "Example Church",
                    "duration": 2400,
                    "upload_date": "20260316",
                    "live_status": "was_live",
                },
            ]
        return [{"id": "dQw4w9WgXcQ", "title": "Already saved", "url": url}]

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        self.downloads.append(url)
        video_id = url.rsplit("=", 1)[-1]
        audio = dest_dir / f"{video_id}.wav"
        write_wav(audio, seconds=0.4)
        info = {
            "id": video_id,
            "title": "New sermon",
            "channel": "Example Church",
            "webpage_url": url,
            "upload_date": "20260316",
            "duration": 0.4,
            "chapters": [],
            "ext": "wav",
        }
        return audio, info


class ListingRunner(FakeRunner):
    def list_entries(self, url: str) -> list[dict]:
        raise AssertionError("already-downloaded videos should skip before yt-dlp lists them")


def test_detect_js_runtimes_enables_node(monkeypatch) -> None:
    monkeypatch.setattr("sermonbot.download.shutil.which", lambda name: "C:\\node.exe" if name == "node" else None)
    assert detect_js_runtimes() == {"node": {}}


def test_listing_extract_requests_approximate_dates(monkeypatch) -> None:
    captured: dict = {}

    class FakeYoutubeDL:
        def __init__(self, opts):
            captured["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            captured["url"] = url
            captured["download"] = download
            return {"id": "UUExampleChurch", "entries": []}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    monkeypatch.setattr(
        "sermonbot.download.shutil.which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    YtDlpRunner()._extract_flat("https://www.youtube.com/@ExampleChurch/videos")
    opts = captured["opts"]
    assert opts["extract_flat"] == "in_playlist"
    assert opts["skip_download"] is True
    assert captured["download"] is False
    assert opts["extractor_args"]["youtubetab"]["approximate_date"] == [""]


def test_ytdlp_runner_requires_js_runtime(monkeypatch) -> None:
    monkeypatch.setattr("sermonbot.download.shutil.which", lambda name: None)
    try:
        YtDlpRunner()._base_opts()
    except RuntimeError as exc:
        assert "Node.js 22+" in str(exc)
    else:
        raise AssertionError("expected a missing JavaScript runtime to fail")


def test_skip_already_downloaded_item(archive: Path) -> None:
    add_sermon(archive, video_id="dQw4w9WgXcQ")
    runner = ListingRunner()
    results = download_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ", archive, runner=runner)
    assert results[0]["status"] == "skipped"
    assert runner.downloads == []
    assert already_downloaded(archive, "dQw4w9WgXcQ")


def test_playlist_skips_existing_and_downloads_new(archive: Path) -> None:
    add_sermon(archive, video_id="dQw4w9WgXcQ")
    runner = FakeRunner()
    results = download_url("https://www.youtube.com/playlist?list=PLtest", archive, runner=runner)
    statuses = {item["id"]: item["status"] for item in results}
    assert statuses["dQw4w9WgXcQ"] == "skipped"
    assert statuses["abcdefghijk"] == "downloaded"
    assert runner.downloads == ["https://www.youtube.com/watch?v=abcdefghijk"]
    folder = Path(results[1]["folder"])
    assert (folder / SOURCE_INFO).is_file()
    meta = json.loads((folder / SOURCE_INFO).read_text(encoding="utf-8"))
    assert meta["title"] == "New sermon"
    assert meta["channel"] == "Example Church"
    assert source_audio_path(folder) is not None
    archive_file = archive / ".download-archive"
    assert "abcdefghijk" in archive_file.read_text(encoding="utf-8")
