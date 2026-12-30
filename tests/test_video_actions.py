from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from sermonbot.editor_server import make_server
from sermonbot.paths import find_sermon_folder
from sermonbot.reveal import reveal_command, reveal_sermon_folder, windows_select_command_line
from tests.conftest import add_sermon
from tests.test_download import FakeRunner


def start_server(archive: Path, runner: FakeRunner | None = None):
    server = make_server(archive, host="127.0.0.1", port=0, runner=runner)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def fetch(url: str, data: bytes | None = None, method: str | None = None, headers: dict | None = None):
    request = Request(url, data=data, method=method, headers=headers or {})
    try:
        with urlopen(request) as response:
            return response.status, response.headers, response.read()
    except HTTPError as exc:
        return exc.code, exc.headers, exc.read()


def test_reveal_command_uses_windows_explorer_select() -> None:
    folder = Path(r"C:\archive\sermons\2022-01-02_B2nURfAzG0Q")
    assert reveal_command(folder, platform="win32") == [
        "explorer",
        "/select",
        r"C:\archive\sermons\2022-01-02_B2nURfAzG0Q",
    ]
    assert windows_select_command_line(folder) == (
        r'explorer /select,"C:\archive\sermons\2022-01-02_B2nURfAzG0Q"'
    )


def test_windows_explorer_command_line_quotes_paths_with_spaces() -> None:
    folder = Path(r"C:\My Archive\sermons\2022-01-02_B2nURfAzG0Q")
    assert windows_select_command_line(folder) == (
        r'explorer /select,"C:\My Archive\sermons\2022-01-02_B2nURfAzG0Q"'
    )


def test_reveal_endpoint_selects_existing_folder(archive: Path, monkeypatch) -> None:
    folder = add_sermon(archive)
    launched: list[list[str]] = []
    monkeypatch.setattr("sermonbot.reveal.launch_reveal", lambda command: launched.append(command))
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ/reveal", data=b"", method="POST")
        assert status == 200
        payload = json.loads(body)
        assert payload["ok"] is True
        assert Path(payload["folder"]) == folder.resolve()
        assert launched
        assert str(folder.resolve()) in launched[0][-1] or str(folder.resolve()) in " ".join(launched[0])
    finally:
        server.shutdown()
        server.server_close()


def test_reveal_endpoint_rejects_unknown_and_outside_ids(archive: Path, monkeypatch, tmp_path: Path) -> None:
    add_sermon(archive)
    launched: list[list[str]] = []
    monkeypatch.setattr("sermonbot.reveal.launch_reveal", lambda command: launched.append(command))
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/zzzzzzzzzzz/reveal", data=b"", method="POST")
        assert status == 404
        assert b"not found" in body

        status, _, body = fetch(f"{base}/api/sermons/no/reveal", data=b"", method="POST")
        assert status == 400
        assert b"invalid" in body
        assert launched == []
    finally:
        server.shutdown()
        server.server_close()

    outsider = tmp_path / "outside_dQw4w9WgXcQ"
    outsider.mkdir()
    monkeypatch.setattr("sermonbot.reveal.find_sermon_folder", lambda archive_path, sermon_id: outsider)
    try:
        reveal_sermon_folder(archive, "dQw4w9WgXcQ", launcher=lambda command: launched.append(command))
    except Exception as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("expected a folder outside the archive to be rejected")
    assert launched == []


def test_web_pages_include_youtube_and_find_in_folder_controls(archive: Path) -> None:
    add_sermon(archive, with_audio=True, with_transcript=True)
    server, base = start_server(archive, FakeRunner())
    try:
        pages = {
            "/": "/static/library.js",
            "/sermon/dQw4w9WgXcQ": "/static/editor.js",
            "/sermon/dQw4w9WgXcQ/diff": "/static/diff.js",
            "/videos": "/static/videos.js",
        }
        status, _, helper = fetch(f"{base}/static/video-actions.js")
        assert status == 200
        assert b"YouTube" in helper
        assert b"Find in Folder" in helper
        assert b'target = "_blank"' in helper or b'target="_blank"' in helper
        assert b"noopener noreferrer" in helper
        assert b"/reveal" in helper
        for page, script_path in pages.items():
            status, _, html = fetch(f"{base}{page}")
            assert status == 200
            assert b"video-actions.js" in html
            status, _, script = fetch(f"{base}{script_path}")
            assert status == 200
            assert b"SermonBotActions" in script
            assert b"YouTube" in helper
            assert b"Find in Folder" in helper
        status, _, library = fetch(f"{base}/static/library.js")
        assert b"sermon-open" in library
        assert b"videoActions" in library
    finally:
        server.shutdown()
        server.server_close()


def test_listed_sermon_keeps_stored_url(archive: Path) -> None:
    add_sermon(archive)
    folder = find_sermon_folder(archive, "dQw4w9WgXcQ")
    assert folder is not None
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons")
        assert status == 200
        sermon = json.loads(body)["sermons"][0]
        assert sermon["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert sermon["folder"]
    finally:
        server.shutdown()
        server.server_close()
