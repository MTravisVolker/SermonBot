from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from sermonbot.catalog import connect, get_sermon, search_sermons
from sermonbot.diff import diff_folder
from sermonbot.editor_server import make_server
from sermonbot.paths import (
    CORRECTED_TRANSCRIPT,
    MACHINE_PASS2_TRANSCRIPT,
    MACHINE_TRANSCRIPT,
    TRANSCRIPT_SRT,
    TRANSCRIPT_TXT,
    find_sermon_folder,
)
from sermonbot.transcript import load_corrected, load_machine, save_machine, save_pass2
from tests.conftest import add_sermon, sample_transcript


def start_server(archive: Path):
    server = make_server(archive, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def fetch(url: str, data: bytes | None = None, method: str | None = None, headers: dict | None = None):
    request = Request(url, data=data, method=method, headers=headers or {})
    with urlopen(request) as response:
        body = response.read()
        return response.status, response.headers, body


def test_editor_save_keeps_machine_transcript_and_writes_exports(archive: Path) -> None:
    folder = add_sermon(archive, with_audio=True, with_transcript=True)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        assert status == 200
        payload = json.loads(body)
        assert payload["source"] == "machine"
        working = payload["working"]
        working["segments"][0]["words"][2]["word"] = "Peace"
        working["segments"][0]["words"][2]["edited"] = True

        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/corrected",
            data=json.dumps(working).encode("utf-8"),
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json.loads(body)
        assert saved["ok"] is True

        assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
        corrected = load_corrected(folder)
        assert corrected is not None
        assert corrected["segments"][0]["words"][2]["word"] == "Peace"
        assert "probability" not in corrected["segments"][0]["words"][2]
        machine = load_machine(folder)
        assert machine["segments"][0]["words"][2]["word"] == "peace"
        assert machine["segments"][0]["words"][2]["probability"] == 0.62

        txt = (folder / TRANSCRIPT_TXT).read_text(encoding="utf-8")
        srt = (folder / TRANSCRIPT_SRT).read_text(encoding="utf-8")
        assert "Peace" in txt
        assert "Peace" in srt
        assert "-->" in srt
        assert (folder / CORRECTED_TRANSCRIPT).is_file()

        row = get_sermon(archive, "dQw4w9WgXcQ")
        assert row["status"] == "corrected"
        assert row["has_corrected"] == 1
        assert search_sermons(archive, "Peace")

        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        working = json.loads(body)["working"]
        working["segments"][1]["words"][1]["word"] = "Pauline"
        working["segments"][1]["words"][1]["edited"] = True
        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/corrected",
            data=json.dumps(working).encode("utf-8"),
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        corrected = load_corrected(folder)
        assert corrected is not None
        assert corrected["segments"][0]["words"][2]["word"] == "Peace"
        assert corrected["segments"][1]["words"][1]["word"] == "Pauline"
        assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
    finally:
        server.shutdown()
        server.server_close()


def test_editor_search_and_audio_range(archive: Path) -> None:
    add_sermon(archive, title="Morning Psalm", with_audio=True, with_transcript=True)
    server, base = start_server(archive)

    def find_folder():
        folder = find_sermon_folder(archive, "dQw4w9WgXcQ")
        assert folder is not None
        return folder

    try:
        status, _, body = fetch(f"{base}/api/sermons?q=Psalm")
        assert status == 200
        payload = json.loads(body)
        assert payload["sermons"][0]["title"] == "Morning Psalm"

        status, headers, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/audio",
            headers={"Range": "bytes=0-15"},
        )
        assert status == 206
        assert headers.get("Accept-Ranges") == "bytes"
        assert len(body) == 16

        status, _, html = fetch(f"{base}/sermon/dQw4w9WgXcQ")
        assert status == 200
        assert b"Confidence highlighting" in html
        assert b"View pass differences" in html
        assert b"<title>Correct transcript</title>" not in html

        status, _, diff_html = fetch(f"{base}/sermon/dQw4w9WgXcQ/diff")
        assert status == 200
        assert b"Transcript differences" in diff_html
        assert b"First pass" in diff_html
        assert b"Second pass" in diff_html
        assert b"diff-compare" in diff_html

        folder = find_folder()
        save_machine(folder, sample_transcript())
        second = sample_transcript()
        second["segments"][0]["words"][2]["word"] = "Peace"
        save_pass2(folder, second)
        diff_folder(folder)
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ/diff")
        assert status == 200
        payload = json.loads(body)
        assert payload["difference_count"] >= 1
        assert payload["differences"][0]["first"] == "peace"

        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ/align")
        assert status == 200
        align = json.loads(body)
        assert align["kind"] == "transcript-align"
        assert align["difference_count"] >= 1
        assert any(block["op"] == "equal" for block in align["blocks"])
        changed = next(block for block in align["blocks"] if block["op"] != "equal")
        assert changed["first_words"]
        assert changed["second_words"]
        assert "start" in changed["first_words"][0]
        assert "start" in changed["second_words"][0]

        status, _, _ = fetch(f"{base}/favicon.ico")
        assert status == 204
    finally:
        server.shutdown()
        server.server_close()


def test_editor_fills_missing_catalog_title_from_source_info(archive: Path) -> None:
    title = "Sunday Morning: The Lord Is My Shepherd"
    add_sermon(
        archive,
        title=title,
        channel="Grace Community Church",
        upload_date="2026-03-15",
        with_audio=True,
        with_transcript=True,
    )
    with connect(archive) as conn:
        conn.execute(
            "UPDATE sermons SET title = NULL, channel = NULL, upload_date = NULL WHERE id = ?",
            ("dQw4w9WgXcQ",),
        )
        conn.commit()

    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons")
        assert status == 200
        sermons = json.loads(body)["sermons"]
        assert sermons[0]["title"] == title
        assert sermons[0]["channel"] == "Grace Community Church"
        assert sermons[0]["upload_date"] == "2026-03-15"

        status, _, body = fetch(f"{base}/api/sermons?q=Shepherd")
        assert status == 200
        assert json.loads(body)["sermons"][0]["title"] == title

        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        assert status == 200
        payload = json.loads(body)
        assert payload["title"] == title
        assert payload["channel"] == "Grace Community Church"
        assert payload["upload_date"] == "2026-03-15"

        status, _, html = fetch(f"{base}/sermon/dQw4w9WgXcQ")
        assert status == 200
        assert b"<title>Sermon</title>" in html

        status, _, script = fetch(f"{base}/static/editor.js")
        assert status == 200
        source = script.decode("utf-8")
        load_fn = source.split("async function load()", 1)[1]
        assert load_fn.index("if (payload.has_audio)") < load_fn.index("This sermon does not have a transcript yet.")
        save_fn = source.split("async function saveNow()", 1)[1].split("function selectedRange()", 1)[0]
        assert "clone(payload.working)" in save_fn
        assert "render()" in save_fn
        assert "editRevision !== revision" in save_fn
        assert "wordByIndex" in source
    finally:
        server.shutdown()
        server.server_close()


def _second_pass_peace() -> dict:
    payload = sample_transcript()
    payload["kind"] = "machine-pass2"
    payload["segments"][0]["words"][2]["word"] = "Peace"
    payload["segments"][1]["words"][1]["word"] = "Pauline"
    return payload


def test_resolve_choice_updates_corrected_transcript_and_align_counts(archive: Path) -> None:
    folder = add_sermon(archive, with_audio=True, with_transcript=True)
    save_pass2(folder, _second_pass_peace())
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    pass2_before = (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes()
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ/align")
        assert status == 200
        align = json.loads(body)
        assert align["remaining_count"] == 2
        peace = next(block for block in align["blocks"] if block["first"] == "peace")

        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/resolve",
            data=json.dumps(
                {
                    "op": peace["op"],
                    "first_index": peace["first_index"],
                    "second_index": peace["second_index"],
                    "source": "second",
                }
            ).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json.loads(body)
        assert saved["ok"] is True
        assert saved["remaining_count"] == 1
        assert saved["resolved_count"] == 1
        assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
        assert (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes() == pass2_before
        corrected = load_corrected(folder)
        assert corrected["segments"][0]["words"][2]["word"] == "Peace"

        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        working = json.loads(body)["working"]
        assert working["segments"][0]["words"][2]["word"] == "Peace"

        paul = next(block for block in saved["blocks"] if block["first"] == "Paul")
        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/resolve",
            data=json.dumps(
                {
                    "op": paul["op"],
                    "first_index": paul["first_index"],
                    "second_index": paul["second_index"],
                    "source": "first",
                }
            ).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        kept = json.loads(body)
        assert kept["remaining_count"] == 0
        settled = next(block for block in kept["blocks"] if block["first"] == "Paul")
        assert settled["resolved"] is True
        assert settled["chosen"] == "Paul"
        assert load_corrected(folder)["segments"][1]["words"][1]["word"] == "Paul"
        row = get_sermon(archive, "dQw4w9WgXcQ")
        assert row["status"] == "corrected"
        assert row["has_corrected"] == 1
    finally:
        server.shutdown()
        server.server_close()


def _word_timings(transcript: dict) -> list[tuple[str, float, float]]:
    return [
        (word["word"], word["start"], word["end"])
        for segment in transcript["segments"]
        for word in segment["words"]
    ]


def test_put_corrected_with_one_word_removed_keeps_other_words(archive: Path) -> None:
    folder = add_sermon(archive, with_audio=True, with_transcript=True)
    second = sample_transcript()
    second["kind"] = "machine-pass2"
    save_pass2(folder, second)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    pass2_before = (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes()
    original = sample_transcript()
    remaining = [item for item in _word_timings(original) if item[0] != "and"]
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        assert status == 200
        working = json.loads(body)["working"]
        del working["segments"][0]["words"][1]
        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/corrected",
            data=json.dumps(working).encode("utf-8"),
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json.loads(body)
        assert saved["ok"] is True
        assert _word_timings(saved["working"]) == remaining
        corrected = load_corrected(folder)
        assert corrected is not None
        assert _word_timings(corrected) == remaining
        txt = (folder / TRANSCRIPT_TXT).read_text(encoding="utf-8")
        assert txt == "Grace peace\n\nfrom Paul\n"
        assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
        assert (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes() == pass2_before
        row = get_sermon(archive, "dQw4w9WgXcQ")
        assert row["status"] == "corrected"
        assert row["has_corrected"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_put_corrected_with_word_run_removed_keeps_other_words(archive: Path) -> None:
    folder = add_sermon(archive, with_audio=True, with_transcript=True)
    second = sample_transcript()
    second["kind"] = "machine-pass2"
    save_pass2(folder, second)
    machine_before = (folder / MACHINE_TRANSCRIPT).read_bytes()
    pass2_before = (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes()
    original = sample_transcript()
    remaining = [item for item in _word_timings(original) if item[0] not in {"and", "peace"}]
    server, base = start_server(archive)
    try:
        status, _, body = fetch(f"{base}/api/sermons/dQw4w9WgXcQ")
        working = json.loads(body)["working"]
        del working["segments"][0]["words"][1:3]
        status, _, body = fetch(
            f"{base}/api/sermons/dQw4w9WgXcQ/corrected",
            data=json.dumps(working).encode("utf-8"),
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        saved = json.loads(body)
        assert _word_timings(saved["working"]) == remaining
        corrected = load_corrected(folder)
        assert corrected is not None
        assert _word_timings(corrected) == remaining
        txt = (folder / TRANSCRIPT_TXT).read_text(encoding="utf-8")
        assert txt == "Grace\n\nfrom Paul\n"
        assert (folder / MACHINE_TRANSCRIPT).read_bytes() == machine_before
        assert (folder / MACHINE_PASS2_TRANSCRIPT).read_bytes() == pass2_before
        row = get_sermon(archive, "dQw4w9WgXcQ")
        assert row["status"] == "corrected"
        assert row["has_corrected"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_editor_and_diff_pages_include_word_deletion_controls(archive: Path) -> None:
    add_sermon(archive, with_audio=True, with_transcript=True)
    server, base = start_server(archive)
    try:
        status, _, html = fetch(f"{base}/sermon/dQw4w9WgXcQ")
        assert status == 200
        assert b"Delete selected words" in html
        assert b"Shift-click or drag to select words" in html
        assert b"Delete or Backspace to remove selected words" in html
        assert b"Ctrl+Z undo deletion" in html
        assert b"View pass differences" in html

        status, _, script = fetch(f"{base}/static/editor.js")
        assert status == 200
        source = script.decode("utf-8")
        assert "function deleteSelected()" in source
        assert "function undoDeletion()" in source
        assert "event.shiftKey" in source
        assert 'event.key === "Delete"' in source
        assert 'event.key === "Backspace"' in source
        assert 'event.key.toLowerCase() === "z"' in source
        assert "if (editing" in source
        assert "dblclick" in source

        status, _, diff_html = fetch(f"{base}/sermon/dQw4w9WgXcQ/diff")
        assert status == 200
        assert b"Corrected transcript" in diff_html
        assert b"corrected-transcript" in diff_html
        assert b"Delete selected words" in diff_html
        assert b"First pass" in diff_html
        assert b"Second pass" in diff_html
        assert b"Space play the selected span" in diff_html

        status, _, diff_script = fetch(f"{base}/static/diff.js")
        assert status == 200
        diff_source = diff_script.decode("utf-8")
        assert "function deleteSelected()" in diff_source
        assert "function undoDeletion()" in diff_source
        assert "function renderCorrected()" in diff_source
        assert "/corrected" in diff_source
        assert "event.shiftKey" in diff_source
        assert 'event.key === "Delete"' in diff_source
        assert "playSelectedSpan" in diff_source
        assert 'event.key === "1"' in diff_source
        assert 'event.key === "2"' in diff_source
    finally:
        server.shutdown()
        server.server_close()
