"""Local browser editor for correcting sermon transcripts."""

from __future__ import annotations

import json
import mimetypes
import posixpath
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from sermonbot.audio import PREPARE_CONCURRENCY, prepare_folder
from sermonbot.catalog import (
    get_sermon,
    list_sermons,
    read_source_info,
    refresh_from_folder,
    resolve_sermon_fields,
    search_sermons,
)
from sermonbot.diff import load_diff
from sermonbot.download import download_url
from sermonbot.paths import AUDIO_PLAY, REPORT_MD, find_sermon_folder, is_video_id
from sermonbot.pipeline import inspect_pipeline, run_remaining_steps
from sermonbot.reveal import RevealError, reveal_sermon_folder
from sermonbot.report import load_report
from sermonbot.resolutions import ResolutionError, aligned_with_resolutions, resolve_span
from sermonbot.selection import list_available_videos, load_selection, save_selection
from sermonbot.transcript import (
    load_corrected,
    load_machine,
    load_pass2,
    save_corrected,
    working_transcript,
)
from sermonbot.transcribe import read_transcribe_status
from sermonbot.trim import TrimError

WEB_DIR = Path(__file__).parent / "web"
JOB_MESSAGE_LIMIT = 40
_PREPARE_QUEUE_STOP = object()


def idle_job() -> dict[str, Any]:
    return {
        "status": "idle",
        "kind": "",
        "message": "",
        "messages": [],
        "progress": None,
        "url": "",
        "videos": [],
        "results": [],
        "step": "",
        "title": "",
        "video_id": "",
    }


def _json_bytes(payload: Any, status: int = 200) -> tuple[int, bytes, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return status, body, "application/json; charset=utf-8"


def sermon_payload(archive: Path, sermon_id: str) -> dict[str, Any] | None:
    folder = find_sermon_folder(archive, sermon_id)
    row = get_sermon(archive, sermon_id)
    if folder is None:
        return None
    info = read_source_info(folder)
    display = resolve_sermon_fields(row, info, sermon_id)
    machine = load_machine(folder)
    corrected = load_corrected(folder)
    working = corrected or machine
    return {
        "id": sermon_id,
        "folder": str(folder),
        "catalog": row,
        "info": info,
        "title": display["title"],
        "channel": display["channel"],
        "upload_date": display["upload_date"],
        "has_audio": (folder / AUDIO_PLAY).is_file(),
        "machine": machine,
        "corrected": corrected,
        "working": working,
        "source": "corrected" if corrected else "machine",
        "pass2": load_pass2(folder),
        "diff": load_diff(folder),
        "report": load_report(folder),
        "has_pass2": load_pass2(folder) is not None,
        "has_diff": load_diff(folder) is not None,
        "has_report": (folder / REPORT_MD).is_file(),
        "pipeline": inspect_pipeline(archive, sermon_id, title=display["title"]),
    }


def with_pipeline(archive: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attached = []
    for row in rows:
        item = dict(row)
        item["pipeline"] = inspect_pipeline(
            archive,
            str(row.get("id") or ""),
            title=row.get("title"),
        )
        attached.append(item)
    return attached


def videos_with_pipeline(archive: Path, videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attached = []
    for video in videos:
        item = dict(video)
        item["pipeline"] = inspect_pipeline(
            archive,
            str(video.get("id") or ""),
            title=video.get("title"),
            start=video.get("start") or "",
            end=video.get("end") or "",
        )
        attached.append(item)
    return attached


class EditorHandler(BaseHTTPRequestHandler):
    archive: Path
    runner: Any = None
    transcribe_fn: Any = None
    transcribe_device: str | None = None
    cookies: str | None = None
    cookies_from_browser: str | None = None
    job: dict[str, Any] = idle_job()
    job_lock = threading.Lock()

    def log_message(self, format: str, *args: Any) -> None:
        sys_stderr = __import__("sys").stderr
        sys_stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        code, body, content_type = _json_bytes(payload, status)
        self._send(code, body, content_type)

    def _read_json(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if path == "/":
            self._serve_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            return
        if path == "/videos":
            self._serve_file(WEB_DIR / "videos.html", "text/html; charset=utf-8")
            return
        if path.startswith("/sermon/") and path.rstrip("/").endswith("/diff"):
            self._serve_file(WEB_DIR / "diff.html", "text/html; charset=utf-8")
            return
        if path.startswith("/sermon/"):
            self._serve_file(WEB_DIR / "editor.html", "text/html; charset=utf-8")
            return
        if path.startswith("/static/"):
            relative = posixpath.normpath(path[len("/static/") :]).lstrip("/")
            if relative.startswith(".."):
                self._send_json({"error": "invalid path"}, 400)
                return
            target = (WEB_DIR / relative).resolve()
            if WEB_DIR.resolve() not in target.parents and target != WEB_DIR.resolve():
                self._send_json({"error": "invalid path"}, 400)
                return
            self._serve_file(target)
            return
        if path == "/api/sermons":
            query = parse_qs(parsed.query).get("q", [""])[0]
            rows = search_sermons(self.archive, query) if query else list_sermons(self.archive)
            self._send_json({"sermons": with_pipeline(self.archive, rows), "query": query})
            return
        if path == "/api/videos":
            self._list_videos(parse_qs(parsed.query).get("url", [""])[0])
            return
        if path == "/api/videos/selection":
            saved = load_selection(self.archive) or {"url": "", "videos": []}
            self._send_json(saved)
            return
        if path in {"/api/videos/status", "/api/pipeline/status"}:
            self._send_json(self._job_snapshot())
            return
        if path == "/api/transcribe/status":
            self._send_json(read_transcribe_status(self.archive))
            return
        if path.startswith("/api/sermons/"):
            self._handle_sermon_get(path)
            return
        self._send_json({"error": "not found"}, 404)

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        prefix = "/api/sermons/"
        suffix = "/corrected"
        if path.startswith(prefix) and path.endswith(suffix):
            sermon_id = path[len(prefix) : -len(suffix)]
            self._save_corrected(sermon_id)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/videos/selection":
            self._save_video_selection()
            return
        if path == "/api/videos/download":
            self._start_video_download()
            return
        if path == "/api/videos/remaining":
            self._start_remaining_selection()
            return
        if path == "/api/videos/list":
            self._start_video_list()
            return
        prefix = "/api/sermons/"
        if path.startswith(prefix) and path.endswith("/reveal"):
            sermon_id = path[len(prefix) : -len("/reveal")]
            self._reveal_sermon(sermon_id)
            return
        if path.startswith(prefix) and path.endswith("/remaining"):
            sermon_id = path[len(prefix) : -len("/remaining")]
            self._start_remaining_sermon(sermon_id)
            return
        if path.startswith(prefix) and path.endswith("/resolve"):
            sermon_id = path[len(prefix) : -len("/resolve")]
            self._resolve_span(sermon_id)
            return
        self.do_PUT()

    def _handle_sermon_get(self, path: str) -> None:
        rest = path[len("/api/sermons/") :]
        parts = [part for part in rest.split("/") if part]
        if not parts or not is_video_id(parts[0]):
            self._send_json({"error": "invalid sermon id"}, 400)
            return
        sermon_id = parts[0]
        if len(parts) == 1:
            payload = sermon_payload(self.archive, sermon_id)
            if payload is None:
                self._send_json({"error": "sermon not found"}, 404)
                return
            self._send_json(payload)
            return
        if parts[1] == "audio":
            self._serve_audio(sermon_id)
            return
        if parts[1] == "machine":
            folder = find_sermon_folder(self.archive, sermon_id)
            machine = load_machine(folder) if folder else None
            if machine is None:
                self._send_json({"error": "machine transcript not found"}, 404)
                return
            self._send_json(machine)
            return
        if parts[1] == "pass2":
            folder = find_sermon_folder(self.archive, sermon_id)
            second = load_pass2(folder) if folder else None
            if second is None:
                self._send_json({"error": "second-pass transcript not found"}, 404)
                return
            self._send_json(second)
            return
        if parts[1] == "diff":
            folder = find_sermon_folder(self.archive, sermon_id)
            payload = load_diff(folder) if folder else None
            if payload is None:
                self._send_json({"error": "difference list not found"}, 404)
                return
            self._send_json(payload)
            return
        if parts[1] == "align":
            folder = find_sermon_folder(self.archive, sermon_id)
            if folder is None:
                self._send_json({"error": "sermon not found"}, 404)
                return
            first = load_machine(folder)
            second = load_pass2(folder)
            if first is None:
                self._send_json({"error": "machine transcript not found"}, 404)
                return
            if second is None:
                self._send_json(
                    {"error": "second-pass transcript not found. Run the second transcription pass."},
                    404,
                )
                return
            self._send_json(aligned_with_resolutions(folder, sermon_id=sermon_id))
            return
        if parts[1] == "report":
            folder = find_sermon_folder(self.archive, sermon_id)
            payload = load_report(folder) if folder else None
            if payload is None:
                self._send_json({"error": "analysis report not found"}, 404)
                return
            self._send_json(payload)
            return
        self._send_json({"error": "not found"}, 404)

    def _job_snapshot(self) -> dict[str, Any]:
        handler_cls = type(self)
        with handler_cls.job_lock:
            job = dict(handler_cls.job)
            job["messages"] = list(job.get("messages") or [])
            job["videos"] = list(job.get("videos") or [])
            job["results"] = list(job.get("results") or [])
            progress = job.get("progress")
            job["progress"] = dict(progress) if isinstance(progress, dict) else None
            job["step"] = str(job.get("step") or "")
            job["title"] = str(job.get("title") or "")
            job["video_id"] = str(job.get("video_id") or "")
            return job

    def _set_job(self, payload: dict[str, Any]) -> None:
        handler_cls = type(self)
        with handler_cls.job_lock:
            handler_cls.job = payload

    def _update_job(self, event: dict[str, Any]) -> None:
        handler_cls = type(self)
        message = str(event.get("message") or "").strip()
        with handler_cls.job_lock:
            job = dict(handler_cls.job)
            messages = list(job.get("messages") or [])
            if message:
                if event.get("replace_last") and messages:
                    messages[-1] = message
                elif not messages or messages[-1] != message:
                    messages.append(message)
                job["messages"] = messages[-JOB_MESSAGE_LIMIT:]
                job["message"] = message
            if "progress" in event:
                progress = event.get("progress")
                job["progress"] = dict(progress) if isinstance(progress, dict) else None
            for key in ("step", "title", "video_id"):
                if key in event and event.get(key) is not None:
                    job[key] = str(event.get(key) or "")
            handler_cls.job = job

    def _begin_job(self, kind: str, message: str, *, url: str = "") -> bool:
        handler_cls = type(self)
        with handler_cls.job_lock:
            if handler_cls.job.get("status") == "running":
                return False
            handler_cls.job = {
                "status": "running",
                "kind": kind,
                "message": message,
                "messages": [message],
                "progress": None,
                "url": url,
                "videos": [],
                "results": [],
                "step": "",
                "title": "",
                "video_id": "",
            }
            return True

    def _list_videos(self, url: str) -> None:
        url = (url or "").strip()
        if not url:
            saved = load_selection(self.archive)
            url = str((saved or {}).get("url") or "")
        if not url:
            self._send_json({"error": "Paste a channel, playlist, or video URL."}, 400)
            return
        try:
            videos = list_available_videos(
                url,
                self.archive,
                runner=self.runner,
                cookies=self.cookies,
                cookies_from_browser=self.cookies_from_browser,
            )
        except (RuntimeError, TrimError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        self._send_json({"url": url, "videos": videos_with_pipeline(self.archive, videos)})

    def _start_video_list(self) -> None:
        try:
            payload = self._read_json()
        except json.JSONDecodeError as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        url = str(payload.get("url") or "").strip()
        if not url:
            saved = load_selection(self.archive)
            url = str((saved or {}).get("url") or "")
        if not url:
            self._send_json({"error": "Paste a channel, playlist, or video URL."}, 400)
            return
        if not self._begin_job("list", "Listing videos…", url=url):
            self._send_json({"error": "A listing, download, or remaining-steps job is already running."}, 409)
            return
        thread = threading.Thread(target=self._run_video_list, args=(url,), daemon=True)
        thread.start()
        self._send_json({"ok": True, "status": "running", "kind": "list"})

    def _run_video_list(self, url: str) -> None:
        try:
            videos = list_available_videos(
                url,
                self.archive,
                runner=self.runner,
                cookies=self.cookies,
                cookies_from_browser=self.cookies_from_browser,
                progress=self._update_job,
            )
            snapshot = self._job_snapshot()
            message = f"Listed {len(videos)} video{'' if len(videos) == 1 else 's'}."
            messages = list(snapshot.get("messages") or [])
            if not messages or messages[-1] != message:
                messages.append(message)
            self._set_job(
                {
                    "status": "done",
                    "kind": "list",
                    "message": message,
                    "messages": messages[-JOB_MESSAGE_LIMIT:],
                    "progress": None,
                    "url": url,
                    "videos": videos_with_pipeline(self.archive, videos),
                    "results": [],
                    "step": "",
                    "title": "",
                    "video_id": "",
                }
            )
        except Exception as exc:
            snapshot = self._job_snapshot()
            messages = list(snapshot.get("messages") or [])
            messages.append(str(exc))
            self._set_job(
                {
                    "status": "error",
                    "kind": "list",
                    "message": str(exc),
                    "messages": messages[-JOB_MESSAGE_LIMIT:],
                    "progress": None,
                    "url": url,
                    "videos": [],
                    "results": [],
                    "step": "",
                    "title": "",
                    "video_id": "",
                }
            )

    def _save_video_selection(self) -> None:
        try:
            payload = self._read_json()
            saved = save_selection(self.archive, payload)
        except (json.JSONDecodeError, TrimError, RuntimeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        self._send_json({"ok": True, **saved})

    def _start_video_download(self) -> None:
        try:
            payload = self._read_json()
            saved = save_selection(self.archive, payload)
        except (json.JSONDecodeError, TrimError, RuntimeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        url = str(saved.get("url") or "")
        if not url:
            self._send_json({"error": "A channel, playlist, or video URL is required."}, 400)
            return
        if not self._begin_job("download", "Downloading selected videos…", url=url):
            self._send_json({"error": "A listing, download, or remaining-steps job is already running."}, 409)
            return
        thread = threading.Thread(
            target=self._run_video_download,
            args=(url, saved),
            daemon=True,
        )
        thread.start()
        self._send_json({"ok": True, "status": "running", "kind": "download"})

    def _prepare_download_item(self, item: dict[str, Any]) -> str:
        folder = Path(item["folder"]) if item.get("folder") else None
        if folder is None:
            raise RuntimeError(f"No folder to prepare for {item.get('id') or 'sermon'}.")
        title = item.get("title") or item.get("id") or "sermon"
        self._update_job({"message": f"Preparing {title}."})
        prepare_folder(folder)
        info = read_source_info(folder)
        refresh_from_folder(
            self.archive,
            str(item.get("id") or info.get("id") or ""),
            folder,
            title=info.get("title") or item.get("title"),
            channel=info.get("channel"),
            url=info.get("url"),
            upload_date=info.get("upload_date"),
            duration=info.get("duration"),
        )
        self._update_job({"message": f"Prepared {title}."})
        return str(item.get("id") or info.get("id") or "")

    def _run_prepare_queue(
        self,
        prepare_queue: queue.Queue[Any],
        prepared: list[str],
        failed_ids: list[str],
        prepare_errors: list[str],
        result_lock: threading.Lock,
    ) -> None:
        while True:
            item = prepare_queue.get()
            try:
                if item is _PREPARE_QUEUE_STOP:
                    return
                video_id = str(item.get("id") or "")
                try:
                    prepared_id = self._prepare_download_item(item)
                    with result_lock:
                        prepared.append(prepared_id)
                except Exception as exc:
                    title = item.get("title") or video_id or "sermon"
                    message = f"{title}: {exc}"
                    with result_lock:
                        failed_ids.append(video_id)
                        prepare_errors.append(message)
                    self._update_job({"message": message})
            finally:
                prepare_queue.task_done()

    def _run_video_download(self, url: str, selection: dict[str, Any]) -> None:
        prepare_queue: queue.Queue[Any] = queue.Queue()
        prepared: list[str] = []
        failed_ids: list[str] = []
        prepare_errors: list[str] = []
        queued_ids: list[str] = []
        results: list[dict[str, Any]] = []
        download_error: Exception | None = None
        result_lock = threading.Lock()
        workers = [
            threading.Thread(
                target=self._run_prepare_queue,
                args=(prepare_queue, prepared, failed_ids, prepare_errors, result_lock),
                daemon=True,
            )
            for _ in range(PREPARE_CONCURRENCY)
        ]
        for worker in workers:
            worker.start()
        try:
            def after_item(item: dict[str, Any]) -> None:
                if item.get("status") not in {"downloaded", "skipped"}:
                    return
                folder = Path(item["folder"]) if item.get("folder") else None
                if folder is None:
                    return
                queued_ids.append(str(item.get("id") or ""))
                prepare_queue.put(item)

            try:
                results = download_url(
                    url,
                    self.archive,
                    runner=self.runner,
                    cookies=self.cookies,
                    cookies_from_browser=self.cookies_from_browser,
                    selection=selection,
                    progress=self._update_job,
                    on_result=after_item,
                )
            except Exception as exc:
                download_error = exc
                self._update_job({"message": str(exc)})
        finally:
            for _ in workers:
                prepare_queue.put(_PREPARE_QUEUE_STOP)
            prepare_queue.join()
            for worker in workers:
                worker.join()

        accounted = set(prepared) | set(failed_ids)
        missing = [video_id for video_id in queued_ids if video_id and video_id not in accounted]

        downloaded = sum(1 for item in results if item["status"] == "downloaded")
        skipped = sum(1 for item in results if item["status"] == "skipped")
        unchecked = sum(1 for item in results if item["status"] == "unchecked")
        snapshot = self._job_snapshot()
        messages = list(snapshot.get("messages") or [])
        total = snapshot.get("progress", {}) or {}
        done_total = total.get("total")
        progress = (
            {"done": done_total, "total": done_total}
            if isinstance(done_total, int) and done_total
            else snapshot.get("progress")
        )

        errors = []
        if download_error is not None:
            errors.append(str(download_error))
        errors.extend(prepare_errors)
        if missing:
            errors.append(
                "Prepare queue missed "
                + ", ".join(missing)
                + "."
            )
        if any(worker.is_alive() for worker in workers):
            errors.append("Prepare worker did not finish.")

        if errors:
            message = " ".join(errors)
            if not messages or messages[-1] != message:
                messages.append(message)
            self._set_job(
                {
                    "status": "error",
                    "kind": "download",
                    "message": message,
                    "messages": messages[-JOB_MESSAGE_LIMIT:],
                    "progress": snapshot.get("progress"),
                    "url": url,
                    "videos": [],
                    "results": results,
                    "step": snapshot.get("step") or "",
                    "title": snapshot.get("title") or "",
                    "video_id": snapshot.get("video_id") or "",
                }
            )
            return

        message = (
            f"Downloaded {downloaded}, skipped {skipped}, left out {unchecked}. "
            f"Prepared {len(prepared)} sermon(s)."
        )
        if not messages or messages[-1] != message:
            messages.append(message)
        self._set_job(
            {
                "status": "done",
                "kind": "download",
                "message": message,
                "messages": messages[-JOB_MESSAGE_LIMIT:],
                "progress": progress,
                "url": url,
                "videos": [],
                "results": results,
                "step": "",
                "title": "",
                "video_id": "",
            }
        )

    def _start_remaining_selection(self) -> None:
        try:
            payload = self._read_json()
            saved = save_selection(self.archive, payload)
        except (json.JSONDecodeError, TrimError, RuntimeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        url = str(saved.get("url") or "")
        if not url:
            self._send_json({"error": "A channel, playlist, or video URL is required."}, 400)
            return
        if not self._begin_job("remaining", "Running remaining machine steps…", url=url):
            self._send_json({"error": "A listing, download, or remaining-steps job is already running."}, 409)
            return
        thread = threading.Thread(
            target=self._run_remaining_job,
            args=(url, saved, None),
            daemon=True,
        )
        thread.start()
        self._send_json({"ok": True, "status": "running", "kind": "remaining"})

    def _start_remaining_sermon(self, sermon_id: str) -> None:
        if not is_video_id(sermon_id):
            self._send_json({"error": "invalid sermon id"}, 400)
            return
        folder = find_sermon_folder(self.archive, sermon_id)
        if folder is None:
            self._send_json({"error": "sermon not found"}, 404)
            return
        if not self._begin_job("remaining", "Running remaining machine steps…"):
            self._send_json({"error": "A listing, download, or remaining-steps job is already running."}, 409)
            return
        thread = threading.Thread(
            target=self._run_remaining_job,
            args=("", None, [sermon_id]),
            daemon=True,
        )
        thread.start()
        self._send_json({"ok": True, "status": "running", "kind": "remaining"})

    def _run_remaining_job(
        self,
        url: str,
        selection: dict[str, Any] | None,
        video_ids: list[str] | None,
    ) -> None:
        try:
            handler_cls = type(self)
            outcome = run_remaining_steps(
                self.archive,
                video_ids=video_ids,
                url=url,
                selection=selection,
                runner=handler_cls.runner,
                cookies=handler_cls.cookies,
                cookies_from_browser=handler_cls.cookies_from_browser,
                transcribe_fn=handler_cls.transcribe_fn,
                device=handler_cls.transcribe_device,
                progress=self._update_job,
            )
            snapshot = self._job_snapshot()
            messages = list(snapshot.get("messages") or [])
            message = str(outcome.get("message") or "")
            if message and (not messages or messages[-1] != message):
                messages.append(message)
            self._set_job(
                {
                    "status": outcome.get("status") or "done",
                    "kind": "remaining",
                    "message": message,
                    "messages": messages[-JOB_MESSAGE_LIMIT:],
                    "progress": outcome.get("progress") or snapshot.get("progress"),
                    "url": url,
                    "videos": [],
                    "results": outcome.get("results") or [],
                    "step": snapshot.get("step") or "",
                    "title": snapshot.get("title") or "",
                    "video_id": snapshot.get("video_id") or "",
                }
            )
        except Exception as exc:
            snapshot = self._job_snapshot()
            messages = list(snapshot.get("messages") or [])
            messages.append(str(exc))
            self._set_job(
                {
                    "status": "error",
                    "kind": "remaining",
                    "message": str(exc),
                    "messages": messages[-JOB_MESSAGE_LIMIT:],
                    "progress": snapshot.get("progress"),
                    "url": url,
                    "videos": [],
                    "results": [],
                    "step": snapshot.get("step") or "",
                    "title": snapshot.get("title") or "",
                    "video_id": snapshot.get("video_id") or "",
                }
            )

    def _reveal_sermon(self, sermon_id: str) -> None:
        try:
            folder = reveal_sermon_folder(self.archive, sermon_id)
        except RevealError as exc:
            message = str(exc)
            status = 400 if "invalid" in message or "outside" in message else 404
            if "Could not open" in message or "No file manager" in message:
                status = 500
            self._send_json({"error": message}, status)
            return
        except Exception as exc:
            self._send_json({"error": f"Could not open the sermon folder: {exc}"}, 500)
            return
        self._send_json({"ok": True, "id": sermon_id, "folder": str(folder)})

    def _save_corrected(self, sermon_id: str) -> None:
        if not is_video_id(sermon_id):
            self._send_json({"error": "invalid sermon id"}, 400)
            return
        folder = find_sermon_folder(self.archive, sermon_id)
        if folder is None:
            self._send_json({"error": "sermon not found"}, 404)
            return
        if load_machine(folder) is None:
            self._send_json({"error": "machine transcript is required before saving corrections"}, 400)
            return
        try:
            payload = self._read_json()
            saved = save_corrected(folder, payload)
        except (json.JSONDecodeError, FileNotFoundError, RuntimeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        info = read_source_info(folder)
        refresh_from_folder(
            self.archive,
            sermon_id,
            folder,
            title=info.get("title"),
            channel=info.get("channel"),
            url=info.get("url"),
            upload_date=info.get("upload_date"),
            duration=info.get("duration"),
            status="corrected",
            has_corrected=True,
        )
        working = working_transcript(folder)
        self._send_json(
            {
                "ok": True,
                "source": "corrected",
                "updated_at": saved.get("updated_at"),
                "working": working,
            }
        )

    def _resolve_span(self, sermon_id: str) -> None:
        if not is_video_id(sermon_id):
            self._send_json({"error": "invalid sermon id"}, 400)
            return
        folder = find_sermon_folder(self.archive, sermon_id)
        if folder is None:
            self._send_json({"error": "sermon not found"}, 404)
            return
        if load_machine(folder) is None:
            self._send_json({"error": "machine transcript is required before saving corrections"}, 400)
            return
        if load_pass2(folder) is None:
            self._send_json(
                {"error": "second-pass transcript not found. Run the second transcription pass."},
                404,
            )
            return
        try:
            payload = self._read_json()
            saved = resolve_span(
                folder,
                op=str(payload.get("op") or ""),
                first_index=int(payload.get("first_index")),
                second_index=int(payload.get("second_index")),
                source=str(payload.get("source") or ""),
                text=payload.get("text"),
                sermon_id=sermon_id,
            )
        except (json.JSONDecodeError, FileNotFoundError, ResolutionError, RuntimeError, TypeError, ValueError) as exc:
            self._send_json({"error": str(exc)}, 400)
            return
        info = read_source_info(folder)
        refresh_from_folder(
            self.archive,
            sermon_id,
            folder,
            title=info.get("title"),
            channel=info.get("channel"),
            url=info.get("url"),
            upload_date=info.get("upload_date"),
            duration=info.get("duration"),
            status="corrected",
            has_corrected=True,
        )
        self._send_json(saved)

    def _serve_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self._send_json({"error": "not found"}, 404)
            return
        data = path.read_bytes()
        guessed = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(200, data, guessed)

    def _serve_audio(self, sermon_id: str) -> None:
        folder = find_sermon_folder(self.archive, sermon_id)
        if folder is None:
            self._send_json({"error": "sermon not found"}, 404)
            return
        audio = folder / AUDIO_PLAY
        if not audio.is_file():
            self._send_json({"error": "playback audio not found"}, 404)
            return
        data = audio.read_bytes()
        size = len(data)
        range_header = self.headers.get("Range")
        content_type = "audio/mp4"
        if range_header and range_header.startswith("bytes="):
            spec = range_header.split("=", 1)[1]
            start_s, _, end_s = spec.partition("-")
            start = int(start_s) if start_s else 0
            end = int(end_s) if end_s else size - 1
            start = max(0, start)
            end = min(size - 1, end)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)


def make_server(
    archive: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    runner: Any = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    transcribe_fn: Any = None,
    transcribe_device: str | None = None,
) -> ThreadingHTTPServer:
    archive = Path(archive)

    class BoundHandler(EditorHandler):
        pass

    BoundHandler.archive = archive
    BoundHandler.runner = runner
    BoundHandler.transcribe_fn = transcribe_fn
    BoundHandler.transcribe_device = transcribe_device
    BoundHandler.cookies = cookies
    BoundHandler.cookies_from_browser = cookies_from_browser
    BoundHandler.job = idle_job()
    BoundHandler.job_lock = threading.Lock()
    return ThreadingHTTPServer((host, port), BoundHandler)


def serve_editor(
    archive: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
) -> None:
    server = make_server(
        archive,
        host=host,
        port=port,
        cookies=cookies,
        cookies_from_browser=cookies_from_browser,
    )
    bound_host, bound_port = server.server_address[:2]
    print(f"Sermon editor: http://{bound_host}:{bound_port}/")
    print(f"Video list: http://{bound_host}:{bound_port}/videos")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEditor stopped.")
    finally:
        server.server_close()
