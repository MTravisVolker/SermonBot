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
