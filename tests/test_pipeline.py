from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from sermonbot.audio import prepare_folder
from sermonbot.catalog import get_sermon
from sermonbot.diff import diff_folder, load_diff
from sermonbot.editor_server import make_server
from sermonbot.paths import (
    AUDIO_ASR,
    AUDIO_PLAY,
    AUDIO_SERMON,
    MACHINE_PASS2_TRANSCRIPT,
    MACHINE_TRANSCRIPT,
    TRANSCRIPT_DIFF_JSON,
    find_sermon_folder,
)
from sermonbot.pipeline import inspect_pipeline
from sermonbot.transcript import load_corrected, save_corrected, save_machine, save_pass2
from sermonbot.trim import load_trim, save_trim, trim_is_active
from tests.conftest import add_sermon, sample_transcript
from tests.test_download import FakeRunner


def fake_transcribe(audio_path, **kwargs):
    payload = sample_transcript(kwargs["sermon_id"])
    payload["model"] = kwargs["model_name"]
    payload["language"] = kwargs["language"]
    payload["settings"] = {
        "model": kwargs["model_name"],
        "language": kwargs["language"],
        "device": kwargs.get("device") or "cpu",
        "compute_type": kwargs.get("compute_type") or "int8",
        "vad_filter": kwargs.get("vad_filter", True),
        "word_timestamps": kwargs.get("word_timestamps", True),
    }
    if kwargs.get("pass_number") == 2:
        payload["kind"] = "machine-pass2"
        payload["pass"] = 2
        payload["segments"][0]["words"][2]["word"] = "Peace"
    payload["audio_name"] = Path(audio_path).name
    return payload


def failing_transcribe(audio_path, **kwargs):
    raise RuntimeError("fake transcription failed")


def start_server(archive: Path, runner: FakeRunner | None = None, transcribe_fn=fake_transcribe):
    server = make_server(
        archive,
        host="127.0.0.1",
        port=0,
        runner=runner or FakeRunner(),
        transcribe_fn=transcribe_fn,
        transcribe_device="cpu",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, f"http://{host}:{port}"


def fetch_raw(url: str, data: bytes | None = None, method: str | None = None, headers: dict | None = None):
    request = Request(url, data=data, method=method, headers=headers or {})
    with urlopen(request) as response:
        return response.status, response.headers, response.read()


def wait_for_job(base: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    job: dict = {}
    while time.time() < deadline:
        _, _, body = fetch_raw(f"{base}/api/pipeline/status")
        job = json.loads(body)
        if job.get("status") in {"done", "error"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job}")


def post_json(url: str, payload: dict) -> dict:
    status, _, body = fetch_raw(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    assert status == 200, body
    return json.loads(body)


def selection_payload(*, selected_new: bool = True, start: str = "", end: str = "") -> dict:
    return {
        "url": "https://www.youtube.com/playlist?list=PLtest",
        "videos": [
            {"id": "dQw4w9WgXcQ", "title": "Already saved", "selected": False, "start": "", "end": ""},
            {
                "id": "abcdefghijk",
                "title": "New sermon",
                "selected": selected_new,
                "start": start,
                "end": end,
            },
        ],
    }


def test_empty_start_and_end_mean_full_recording(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        post_json(f"{base}/api/videos/remaining", selection_payload(start="", end=""))
        job = wait_for_job(base)
        assert job["status"] == "done", job
        folder = find_sermon_folder(archive, "abcdefghijk")
        assert folder is not None
        trim = load_trim(folder)
        assert trim is not None
        assert trim["start"] is None
        assert trim["end"] is None
        assert trim_is_active(trim) is False
        assert not (folder / AUDIO_SERMON).exists()
        record = json.loads((folder / "prepare.input.json").read_text(encoding="utf-8"))
        assert record["start"] is None
        assert record["end"] is None
        assert record["file"].startswith("audio.source.")
    finally:
        server.shutdown()
        server.server_close()


def test_remaining_steps_on_undownloaded_video_runs_full_machine_pipeline(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        post_json(f"{base}/api/videos/remaining", selection_payload())
        job = wait_for_job(base)
        assert job["status"] == "done", job
        assert job["kind"] == "remaining"
        messages = "\n".join(job.get("messages") or [])
        assert "downloading" in messages
        assert "preparing" in messages
        assert "first transcription" in messages
        assert "second transcription" in messages
        assert "writing differences" in messages
        assert "Leaving out" not in messages
        assert runner.downloads == ["https://www.youtube.com/watch?v=abcdefghijk"]
        folder = find_sermon_folder(archive, "abcdefghijk")
        assert folder is not None
        assert (folder / AUDIO_PLAY).is_file()
        assert (folder / AUDIO_ASR).is_file()
        assert (folder / MACHINE_TRANSCRIPT).is_file()
        assert (folder / MACHINE_PASS2_TRANSCRIPT).is_file()
        assert (folder / TRANSCRIPT_DIFF_JSON).is_file()
        assert (folder / "transcript.diff.txt").is_file()
        assert find_sermon_folder(archive, "dQw4w9WgXcQ") is None
        row = get_sermon(archive, "abcdefghijk")
        assert row is not None
        assert row["status"] == "transcribed"
        pipeline = inspect_pipeline(archive, "abcdefghijk")
        assert pipeline["next_action"] == "Review pass differences, then correct the transcript."
        assert pipeline["needs_remaining"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_remaining_steps_skip_download_and_prepare_when_already_prepared(archive: Path) -> None:
    folder = add_sermon(archive, video_id="abcdefghijk", title="Already prepared")
    prepare_folder(folder)
    play_mtime = (folder / AUDIO_PLAY).stat().st_mtime_ns
    asr_mtime = (folder / AUDIO_ASR).stat().st_mtime_ns
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        status, _, body = fetch_raw(f"{base}/api/sermons/abcdefghijk/remaining", method="POST")
        assert status == 200, body
        job = wait_for_job(base)
        assert job["status"] == "done", job
        assert runner.downloads == []
        messages = "\n".join(job.get("messages") or [])
        assert "downloading" not in messages
        assert "preparing" not in messages
        assert "first transcription" in messages
        assert (folder / AUDIO_PLAY).stat().st_mtime_ns == play_mtime
        assert (folder / AUDIO_ASR).stat().st_mtime_ns == asr_mtime
        assert (folder / MACHINE_TRANSCRIPT).is_file()
        assert (folder / MACHINE_PASS2_TRANSCRIPT).is_file()
        assert load_diff(folder) is not None
    finally:
        server.shutdown()
        server.server_close()


def test_failed_step_keeps_earlier_outputs_and_reports_error(archive: Path) -> None:
    runner = FakeRunner()
    server, base = start_server(archive, runner, transcribe_fn=failing_transcribe)
    try:
        post_json(f"{base}/api/videos/remaining", selection_payload())
        job = wait_for_job(base)
        assert job["status"] == "error", job
        assert "fake transcription failed" in (job.get("message") or "")
        folder = find_sermon_folder(archive, "abcdefghijk")
        assert folder is not None
        assert (folder / AUDIO_PLAY).is_file()
        assert (folder / AUDIO_ASR).is_file()
        assert not (folder / MACHINE_TRANSCRIPT).exists()
        assert not (folder / MACHINE_PASS2_TRANSCRIPT).exists()
        assert not (folder / TRANSCRIPT_DIFF_JSON).exists()
        row = get_sermon(archive, "abcdefghijk")
        assert row is not None
        assert row["status"] == "prepared"
    finally:
        server.shutdown()
        server.server_close()


def test_changed_trim_rebuilds_later_machine_outputs(archive: Path) -> None:
    folder = add_sermon(archive, video_id="abcdefghijk", title="Trim later")
    source = folder / "audio.source.wav"
    from tests.conftest import write_wav

    write_wav(source, seconds=4.0)
    save_trim(folder, "", "")
    prepare_folder(folder)
    save_machine(folder, sample_transcript("abcdefghijk"))
    second = sample_transcript("abcdefghijk")
    second["segments"][0]["words"][2]["word"] = "Peace"
    save_pass2(folder, second)
    diff_folder(folder)
    first_bytes = (folder / MACHINE_TRANSCRIPT).read_bytes()
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        save_trim(folder, "1", "2.5")
        status, _, body = fetch_raw(f"{base}/api/sermons/abcdefghijk/remaining", method="POST")
        assert status == 200, body
        job = wait_for_job(base)
        assert job["status"] == "done", job
        messages = "\n".join(job.get("messages") or [])
        assert "preparing" in messages
        assert "first transcription" in messages
        assert (folder / AUDIO_SERMON).is_file()
        record = json.loads((folder / "prepare.input.json").read_text(encoding="utf-8"))
        assert record["start"] == 1.0
        assert record["end"] == 2.5
        assert (folder / MACHINE_TRANSCRIPT).read_bytes() != first_bytes
        pipeline = inspect_pipeline(archive, "abcdefghijk")
        assert pipeline["has_diff"] is True
    finally:
        server.shutdown()
        server.server_close()


def _prepare_states(archive: Path) -> dict[str, Path]:
    downloaded = add_sermon(archive, video_id="downloaded01", title="Downloaded only")
    prepared = add_sermon(archive, video_id="prepared0001", title="Prepared only")
    prepare_folder(prepared)
    first = add_sermon(archive, video_id="firstpass001", title="First transcript")
    prepare_folder(first)
    save_machine(first, sample_transcript("firstpass001"))
    second = add_sermon(archive, video_id="secondpass01", title="Both transcripts")
    prepare_folder(second)
    save_machine(second, sample_transcript("secondpass01"))
    pass2 = sample_transcript("secondpass01")
    pass2["segments"][0]["words"][2]["word"] = "Peace"
    save_pass2(second, pass2)
    diffed = add_sermon(archive, video_id="diffready001", title="Diff ready")
    prepare_folder(diffed)
    save_machine(diffed, sample_transcript("diffready001"))
    ready_pass2 = sample_transcript("diffready001")
    ready_pass2["segments"][0]["words"][2]["word"] = "Peace"
    save_pass2(diffed, ready_pass2)
    diff_folder(diffed)
    corrected = add_sermon(archive, video_id="corrected001", title="Corrected")
    prepare_folder(corrected)
    save_machine(corrected, sample_transcript("corrected001"))
    done_pass2 = sample_transcript("corrected001")
    done_pass2["segments"][0]["words"][2]["word"] = "Peace"
    save_pass2(corrected, done_pass2)
    diff_folder(corrected)
    working = sample_transcript("corrected001")
    working["segments"][0]["words"][2]["word"] = "Peace"
    save_corrected(corrected, working)
    return {
        "downloaded": downloaded,
        "prepared": prepared,
        "first": first,
        "second": second,
        "diff": diffed,
        "corrected": corrected,
    }


def test_pages_and_apis_show_next_action_for_representative_states(archive: Path) -> None:
    _prepare_states(archive)
    runner = FakeRunner()
    server, base = start_server(archive, runner)
    try:
        status, _, html = fetch_raw(f"{base}/")
        assert status == 200
        assert b"pipeline.js" in html
        status, _, html = fetch_raw(f"{base}/videos")
        assert status == 200
        assert b"Run remaining steps" in html
        assert b"beginning of the recording" in html
        assert b"end of the recording" in html
        status, _, script = fetch_raw(f"{base}/static/pipeline.js")
        assert status == 200
        assert b"Run remaining steps" in script
        assert b"Open pass differences" in script
        assert b"Correct the transcript" in script
        assert b"Empty start uses the beginning of the recording" in script

        status, _, body = fetch_raw(f"{base}/api/sermons")
        sermons = {item["id"]: item["pipeline"] for item in json.loads(body)["sermons"]}
        assert sermons["downloaded01"]["next_action"] == "Prepare audio."
        assert sermons["prepared0001"]["next_action"] == "Transcribe."
        assert sermons["firstpass001"]["next_action"] == "Run second transcription."
        assert sermons["secondpass01"]["next_action"] == "Write difference list."
        assert sermons["diffready001"]["next_action"] == "Review pass differences, then correct the transcript."
        assert sermons["corrected001"]["next_action"] == "Review complete."

        status, _, body = fetch_raw(f"{base}/api/videos?url=https://www.youtube.com/playlist?list=PLtest")
        listed = {item["id"]: item["pipeline"] for item in json.loads(body)["videos"]}
        assert listed["dQw4w9WgXcQ"]["next_action"] == "Select this video, set trim times if needed, then run remaining steps."
        assert listed["abcdefghijk"]["next_action"] == "Select this video, set trim times if needed, then run remaining steps."
        assert "beginning of the recording" in listed["abcdefghijk"]["trim_hint"]

        status, _, body = fetch_raw(f"{base}/api/sermons/prepared0001")
        payload = json.loads(body)
        assert payload["pipeline"]["next_action"] == "Transcribe."
        status, _, html = fetch_raw(f"{base}/sermon/prepared0001")
        assert b"pipeline-panel" in html
        status, _, html = fetch_raw(f"{base}/sermon/diffready001/diff")
        assert b"pipeline-panel" in html
        status, _, body = fetch_raw(f"{base}/api/sermons/diffready001")
        assert json.loads(body)["pipeline"]["next_action"] == "Review pass differences, then correct the transcript."
        status, _, body = fetch_raw(f"{base}/api/sermons/corrected001")
        assert json.loads(body)["pipeline"]["has_corrected"] is True
        assert load_corrected(find_sermon_folder(archive, "corrected001")) is not None
    finally:
        server.shutdown()
        server.server_close()
