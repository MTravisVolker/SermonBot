from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from sermonbot.catalog import get_sermon, refresh_from_folder
from sermonbot.editor_server import make_server
from sermonbot.paths import AUDIO_ASR, AUDIO_PLAY, find_sermon_folder
from tests.conftest import add_sermon
from tests.test_download import FakeRunner


def start_server(archive: Path, runner: FakeRunner):
    server = make_server(archive, host="127.0.0.1", port=0, runner=runner)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def fetch(url: str, data: bytes | None = None, method: str | None = None, headers: dict | None = None):
    request = Request(url, data=data, method=method, headers=headers or {})
    with urlopen(request) as response:
        body = response.read()
        return response.status, response.headers, body


def test_video_list_page_has_checkboxes_and_time_fields(archive: Path) -> None:
    server, base = start_server(archive, FakeRunner())
    try:
        status, _, html = fetch(f"{base}/videos")
        assert status == 200
        assert b"List videos" in html
        assert b"videos.js" in html
        status, _, script = fetch(f"{base}/static/videos.js")
        assert status == 200
        assert b"video-selected" in script
        assert b"video-start" in script
        assert b"video-end" in script
        assert b"checkbox" in script
        assert b"page-size" in html
        assert b"filter-from" in html
        assert b"filter-title" in html
        assert b"job-panel" in html
        assert b"/api/videos/list" in script
        assert b"persistVisibleEdits" in script
        assert b"video-actions.js" in html
        status, _, helper = fetch(f"{base}/static/video-actions.js")
        assert status == 200
        assert b"YouTube" in helper
        assert b"Find in Folder" in helper
        assert b"already_downloaded" in script
        assert b"Check all shown" not in html
        assert b"Uncheck all shown" not in html
        assert b"Select matching videos" in html
        assert b"select-matching" in html
        assert b"selected-count" in html
        assert b"Check this page" in html
        assert b"Uncheck this page" in html
        assert b"Check all matching" in html
        assert b"Uncheck all matching" in html
        assert b"Uncheck all videos" in html
        assert b"Uncheck already in archive" in html
        assert b"Save selection" in html
        assert b"Download selected" in html
        assert b"indeterminate" in script
        assert b" selected" in script
        assert b"shown of" in script
    finally:
        server.shutdown()
        server.server_close()


def test_video_list_api_does_not_download_and_honors_uncheck(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        status, _, body = fetch(f"{base}/api/videos?url=https://www.youtube.com/playlist?list=PLtest")
        assert status == 200
        payload = json.loads(body)
        assert [item["id"] for item in payload["videos"]] == ["dQw4w9WgXcQ", "abcdefghijk"]
        assert all(item["selected"] is True for item in payload["videos"])
        assert runner.downloads == []

        selection = {
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "videos": [
                {
                    "id": "dQw4w9WgXcQ",
                    "title": "Already saved",
                    "selected": True,
                    "start": "0:00",
                    "end": "",
                },
                {
                    "id": "abcdefghijk",
                    "title": "New sermon",
                    "selected": False,
                    "start": "0:05",
                    "end": "0:10",
                },
            ],
        }
        status, _, body = fetch(
            f"{base}/api/videos/download",
            data=json.dumps(selection).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        deadline = time.time() + 20
        job = {}
        while time.time() < deadline:
            _, _, status_body = fetch(f"{base}/api/videos/status")
            job = json.loads(status_body)
            if job.get("status") in {"done", "error"}:
                break
            time.sleep(0.1)
        assert job.get("status") == "done", job
        statuses = {item["id"]: item["status"] for item in job["results"]}
        assert statuses["dQw4w9WgXcQ"] == "downloaded"
        assert statuses["abcdefghijk"] == "unchecked"
        assert runner.downloads == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
        assert find_sermon_folder(archive, "abcdefghijk") is None
        assert not any("Leaving out" in line for line in job.get("messages") or [])

        status, _, body = fetch(f"{base}/api/videos?url=https://www.youtube.com/playlist?list=PLtest")
        listed = {item["id"]: item for item in json.loads(body)["videos"]}
        assert listed["abcdefghijk"]["selected"] is False
        assert listed["abcdefghijk"]["start"] == "0:05"
        assert listed["dQw4w9WgXcQ"]["already_downloaded"] is True
    finally:
        server.shutdown()
        server.server_close()


def _wait_for_job(base: str, timeout: float = 20) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        _, _, status_body = fetch(f"{base}/api/videos/status")
        job = json.loads(status_body)
        if job.get("status") in {"done", "error"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job}")


def test_video_list_job_reports_status_without_a_progress_bar(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        status, _, body = fetch(
            f"{base}/api/videos/list",
            data=json.dumps({"url": "https://www.youtube.com/playlist?list=PLtest"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        job = _wait_for_job(base)
        assert job["status"] == "done", job
        assert job["kind"] == "list"
        assert job["progress"] is None
        assert job["videos"]
        assert any("Listing videos" in line for line in job["messages"])
        assert any("Listed 2 videos" in line for line in job["messages"])
        assert runner.downloads == []
    finally:
        server.shutdown()
        server.server_close()


def test_download_job_reports_selected_video_progress(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        selection = {
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "videos": [
                {"id": "dQw4w9WgXcQ", "selected": True, "start": "", "end": ""},
                {"id": "abcdefghijk", "selected": False, "start": "", "end": ""},
            ],
        }
        status, _, body = fetch(
            f"{base}/api/videos/download",
            data=json.dumps(selection).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        job = _wait_for_job(base)
        assert job["status"] == "done", job
        assert job["kind"] == "download"
        assert job["progress"] == {"done": 1, "total": 1}
        assert any("selected video" in line for line in job["messages"])
        assert not any("Leaving out" in line for line in job["messages"])
        assert runner.downloads == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    finally:
        server.shutdown()
        server.server_close()


def test_videos_download_refreshes_catalog_status_after_prepare(archive: Path) -> None:
    stale = add_sermon(archive, video_id="abcdefghijk", title="Already saved stale", with_audio=False)
    refresh_from_folder(
        archive,
        "abcdefghijk",
        stale,
        title="Already saved stale",
        status="downloaded",
    )
    assert get_sermon(archive, "abcdefghijk")["status"] == "downloaded"

    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        selection = {
            "url": "https://www.youtube.com/playlist?list=PLtest",
            "videos": [
                {"id": "dQw4w9WgXcQ", "selected": True, "start": "", "end": ""},
                {"id": "abcdefghijk", "selected": True, "start": "", "end": ""},
            ],
        }
        status, _, body = fetch(
            f"{base}/api/videos/download",
            data=json.dumps(selection).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        job = _wait_for_job(base)
        assert job["status"] == "done", job
        statuses = {item["id"]: item["status"] for item in job["results"]}
        assert statuses["dQw4w9WgXcQ"] == "downloaded"
        assert statuses["abcdefghijk"] == "skipped"
        assert "Prepared 2 sermon(s)." in job["message"]

        downloaded = find_sermon_folder(archive, "dQw4w9WgXcQ")
        skipped = find_sermon_folder(archive, "abcdefghijk")
        assert downloaded is not None and skipped is not None
        assert (downloaded / AUDIO_PLAY).is_file()
        assert (downloaded / AUDIO_ASR).is_file()
        assert (skipped / AUDIO_PLAY).is_file()
        assert (skipped / AUDIO_ASR).is_file()

        status, _, body = fetch(f"{base}/api/sermons")
        assert status == 200
        sermons = {item["id"]: item for item in json.loads(body)["sermons"]}
        assert sermons["dQw4w9WgXcQ"]["status"] == "prepared"
        assert sermons["abcdefghijk"]["status"] == "prepared"
    finally:
        server.shutdown()
        server.server_close()


class TwoNewRunner(FakeRunner):
    def list_entries(self, url: str) -> list[dict]:
        return [
            {
                "id": "dQw4w9WgXcQ",
                "title": "First sermon",
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "channel": "Example Church",
                "duration": 120,
                "upload_date": "20260315",
            },
            {
                "id": "abcdefghijk",
                "title": "Second sermon",
                "url": "https://www.youtube.com/watch?v=abcdefghijk",
                "channel": "Example Church",
                "duration": 2400,
                "upload_date": "20260316",
            },
        ]

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        audio, info = super().download_audio(url, dest_dir)
        video_id = str(info.get("id") or "")
        info["title"] = "First sermon" if video_id == "dQw4w9WgXcQ" else "Second sermon"
        return audio, info


def _two_selected() -> dict:
    return {
        "url": "https://www.youtube.com/playlist?list=PLtest",
        "videos": [
            {"id": "dQw4w9WgXcQ", "selected": True, "start": "", "end": ""},
            {"id": "abcdefghijk", "selected": True, "start": "", "end": ""},
        ],
    }


def _start_download(base: str, selection: dict) -> None:
    status, _, _ = fetch(
        f"{base}/api/videos/download",
        data=json.dumps(selection).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    assert status == 200


def test_download_selected_starts_next_download_while_preparing(archive: Path, monkeypatch) -> None:
    from sermonbot.audio import prepare_folder as real_prepare_folder

    runner = TwoNewRunner()
    first_prepare_entered = threading.Event()
    allow_prepare = threading.Event()
    second_download_started = threading.Event()
    active_downloads = 0
    max_active_downloads = 0
    download_lock = threading.Lock()
    original_download = runner.download_audio

    def download_audio(url: str, dest_dir: Path):
        nonlocal active_downloads, max_active_downloads
        with download_lock:
            active_downloads += 1
            max_active_downloads = max(max_active_downloads, active_downloads)
        try:
            if url.endswith("abcdefghijk"):
                second_download_started.set()
            return original_download(url, dest_dir)
        finally:
            with download_lock:
                active_downloads -= 1

    def slow_prepare(folder: Path, *, force: bool = False):
        first_prepare_entered.set()
        assert allow_prepare.wait(10)
        return real_prepare_folder(folder, force=force)

    runner.download_audio = download_audio  # type: ignore[method-assign]
    monkeypatch.setattr("sermonbot.editor_server.prepare_folder", slow_prepare)

    server, base = start_server(archive, runner)
    try:
        _start_download(base, _two_selected())
        assert first_prepare_entered.wait(10)
        assert second_download_started.wait(10)
        assert max_active_downloads == 1
        _, _, status_body = fetch(f"{base}/api/videos/status")
        job = json.loads(status_body)
        assert job["status"] == "running"
        allow_prepare.set()
        job = _wait_for_job(base)
        assert job["status"] == "done", job
        assert "Prepared 2 sermon(s)." in job["message"]
        assert runner.downloads == [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=abcdefghijk",
        ]
        for video_id in ("dQw4w9WgXcQ", "abcdefghijk"):
            folder = find_sermon_folder(archive, video_id)
            assert folder is not None
            assert (folder / AUDIO_PLAY).is_file()
            assert (folder / AUDIO_ASR).is_file()
    finally:
        allow_prepare.set()
        server.shutdown()
        server.server_close()


def test_download_selected_prepares_every_queued_sermon_when_prepare_is_slow(
    archive: Path, monkeypatch
) -> None:
    from sermonbot.audio import prepare_folder as real_prepare_folder

    runner = TwoNewRunner()
    prepared_ids: list[str] = []

    def slow_prepare(folder: Path, *, force: bool = False):
        time.sleep(0.2)
        outputs = real_prepare_folder(folder, force=force)
        prepared_ids.append(folder.name.split("_", 1)[-1])
        return outputs

    monkeypatch.setattr("sermonbot.editor_server.prepare_folder", slow_prepare)
    server, base = start_server(archive, runner)
    try:
        _start_download(base, _two_selected())
        job = _wait_for_job(base, timeout=30)
        assert job["status"] == "done", job
        assert set(prepared_ids) == {"dQw4w9WgXcQ", "abcdefghijk"}
        assert "Prepared 2 sermon(s)." in job["message"]
    finally:
        server.shutdown()
        server.server_close()


def test_download_selected_prepares_earlier_sermon_if_later_download_fails(
    archive: Path,
) -> None:
    runner = TwoNewRunner()
    original_download = runner.download_audio

    def download_audio(url: str, dest_dir: Path):
        if url.endswith("abcdefghijk"):
            raise RuntimeError("second download failed")
        return original_download(url, dest_dir)

    runner.download_audio = download_audio  # type: ignore[method-assign]
    server, base = start_server(archive, runner)
    try:
        _start_download(base, _two_selected())
        job = _wait_for_job(base)
        assert job["status"] == "error", job
        assert "second download failed" in job["message"]
        folder = find_sermon_folder(archive, "dQw4w9WgXcQ")
        assert folder is not None
        assert (folder / AUDIO_PLAY).is_file()
        assert (folder / AUDIO_ASR).is_file()
        assert find_sermon_folder(archive, "abcdefghijk") is None
    finally:
        server.shutdown()
        server.server_close()


class FourNewRunner(FakeRunner):
    def list_entries(self, url: str) -> list[dict]:
        return [
            {
                "id": f"{index:02d}abcdefghi",
                "title": f"Sermon {index}",
                "url": f"https://www.youtube.com/watch?v={index:02d}abcdefghi",
                "channel": "Example Church",
                "duration": 120,
                "upload_date": f"2026031{index}",
            }
            for index in range(4)
        ]

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict]:
        audio, info = super().download_audio(url, dest_dir)
        video_id = str(info.get("id") or "")
        info["title"] = f"Sermon {int(video_id[:2])}"
        info["upload_date"] = f"2026031{video_id[:1]}"
        return audio, info


def test_download_selected_runs_two_prepares_while_later_download_continues(
    archive: Path, monkeypatch
) -> None:
    from sermonbot.audio import PREPARE_CONCURRENCY, prepare_folder as real_prepare_folder

    runner = FourNewRunner()
    original_download = runner.download_audio
    active_prepares = 0
    max_prepares = 0
    prepare_lock = threading.Lock()
    two_prepares = threading.Event()
    later_download_started = threading.Event()

    continue_later_download = threading.Event()

    def download_audio(url: str, dest_dir: Path):
        if url.endswith("02abcdefghi"):
            later_download_started.set()
            assert continue_later_download.wait(10)
        return original_download(url, dest_dir)

    def overlapping_prepare(folder: Path, *, force: bool = False):
        nonlocal active_prepares, max_prepares
        with prepare_lock:
            active_prepares += 1
            max_prepares = max(max_prepares, active_prepares)
            if active_prepares >= 2:
                two_prepares.set()
        assert two_prepares.wait(10), "prepares stayed single-threaded"
        try:
            return real_prepare_folder(folder, force=force)
        finally:
            with prepare_lock:
                active_prepares -= 1

    runner.download_audio = download_audio  # type: ignore[method-assign]
    monkeypatch.setattr("sermonbot.editor_server.prepare_folder", overlapping_prepare)
    selection = {
        "url": "https://www.youtube.com/playlist?list=PLtest",
        "videos": [
            {"id": f"{index:02d}abcdefghi", "selected": True, "start": "", "end": ""}
            for index in range(4)
        ],
    }
    server, base = start_server(archive, runner)
    try:
        _start_download(base, selection)
        assert later_download_started.wait(10)
        assert two_prepares.wait(10), "fewer than two prepares ran before a later download"
        _, _, status_body = fetch(f"{base}/api/videos/status")
        running = json.loads(status_body)
        assert running["status"] == "running", running
        running_messages = running.get("messages") or []
        assert any(line.startswith("Preparing ") for line in running_messages)
        assert any("Downloading 3 of 4" in line or "Sermon 2" in line for line in running_messages)
        continue_later_download.set()
        job = _wait_for_job(base, timeout=40)
        assert job["status"] == "done", job
        assert "Prepared 4 sermon(s)." in job["message"]
        assert max_prepares >= 2
        assert max_prepares <= PREPARE_CONCURRENCY
        assert later_download_started.is_set()
        messages = job.get("messages") or []
        assert not any("Leaving out" in line for line in messages)
        preparing_indexes = [index for index, line in enumerate(messages) if line.startswith("Preparing ")]
        downloading_indexes = [
            index for index, line in enumerate(messages) if line.startswith("Downloading ")
        ]
        assert preparing_indexes
        assert downloading_indexes
        assert min(preparing_indexes) < max(downloading_indexes)
        for index in range(4):
            folder = find_sermon_folder(archive, f"{index:02d}abcdefghi")
            assert folder is not None
            assert (folder / AUDIO_PLAY).is_file()
            assert (folder / AUDIO_ASR).is_file()
    finally:
        continue_later_download.set()
        server.shutdown()
        server.server_close()


def test_download_selected_keeps_preparing_after_one_prepare_fails(
    archive: Path, monkeypatch
) -> None:
    from sermonbot.audio import prepare_folder as real_prepare_folder

    runner = TwoNewRunner()

    def prepare_or_fail(folder: Path, *, force: bool = False):
        if folder.name.endswith("dQw4w9WgXcQ"):
            raise RuntimeError("first prepare failed")
        return real_prepare_folder(folder, force=force)

    monkeypatch.setattr("sermonbot.editor_server.prepare_folder", prepare_or_fail)
    server, base = start_server(archive, runner)
    try:
        _start_download(base, _two_selected())
        job = _wait_for_job(base)
        assert job["status"] == "error", job
        assert "first prepare failed" in job["message"]
        first = find_sermon_folder(archive, "dQw4w9WgXcQ")
        second = find_sermon_folder(archive, "abcdefghijk")
        assert first is not None and second is not None
        assert not (first / AUDIO_PLAY).is_file()
        assert (second / AUDIO_PLAY).is_file()
        assert (second / AUDIO_ASR).is_file()
        assert runner.downloads == [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=abcdefghijk",
        ]
    finally:
        server.shutdown()
        server.server_close()
