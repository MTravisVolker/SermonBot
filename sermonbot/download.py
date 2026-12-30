"""Download sermon audio and metadata with yt-dlp."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from sermonbot.catalog import get_sermon, refresh_from_folder
from sermonbot.channel import (
    channel_listing_urls,
    is_channel_url,
    merge_channel_listings,
    parse_channel_listing,
)
from sermonbot.paths import (
    SOURCE_INFO,
    download_archive_path,
    ensure_archive,
    find_sermon_folder,
    format_upload_date,
    has_complete_download,
    sermon_folder_name,
    sermons_root,
    source_audio_path,
)


class DownloadRunner(Protocol):
    def list_entries(self, url: str) -> list[dict[str, Any]]:
        ...

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict[str, Any]]:
        ...


def detect_js_runtimes() -> dict[str, dict[str, Any]]:
    """Enable every supported JS runtime found on PATH.

    yt-dlp only turns on Deno by default. Node 22+ is common on Windows and
    must be named explicitly or YouTube extraction falls back to clients that
    return HTTP 403 for the media URL.
    """
    runtimes: dict[str, dict[str, Any]] = {}
    if shutil.which("deno"):
        runtimes["deno"] = {}
    if shutil.which("node"):
        runtimes["node"] = {}
    if shutil.which("qjs"):
        runtimes["quickjs"] = {}
    return runtimes


def public_info(info: dict[str, Any]) -> dict[str, Any]:
    video_id = str(info.get("id") or "")
    upload_date = format_upload_date(info.get("upload_date") or info.get("release_date"))
    return {
        "id": video_id,
        "title": info.get("title") or video_id,
        "channel": info.get("channel") or info.get("uploader") or info.get("playlist_uploader"),
        "url": info.get("webpage_url") or info.get("original_url") or info.get("url"),
        "upload_date": None if upload_date == "unknown-date" else upload_date,
        "duration": info.get("duration"),
        "chapters": info.get("chapters") or [],
        "ext": info.get("ext"),
    }


def read_download_archive(archive: Path) -> set[str]:
    path = download_archive_path(archive)
    if not path.is_file():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            ids.add(parts[-1])
        elif parts:
            ids.add(parts[0])
    return ids


def remember_download(archive: Path, video_id: str, extractor: str = "youtube") -> None:
    path = download_archive_path(archive)
    existing = read_download_archive(archive)
    if video_id in existing:
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{extractor} {video_id}\n")


def already_downloaded(archive: Path, video_id: str) -> bool:
    folder = find_sermon_folder(archive, video_id)
    if has_complete_download(folder):
        return True
    if video_id in read_download_archive(archive) and has_complete_download(folder):
        return True
    catalog_row = get_sermon(archive, video_id) if catalog_path_exists(archive) else None
    if catalog_row and has_complete_download(Path(catalog_row["folder"])):
        return True
    return False


def catalog_path_exists(archive: Path) -> bool:
    from sermonbot.paths import catalog_path

    return catalog_path(archive).is_file()


YOUTUBE_ID_RE = re.compile(
    r"(?:v=|/shorts/|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})"
)


def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url)
    query_id = parse_qs(parsed.query).get("v", [None])[0]
    if query_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", query_id):
        return query_id
    match = YOUTUBE_ID_RE.search(url)
    return match.group(1) if match else None


def is_playlist_url(url: str) -> bool:
    if is_channel_url(url):
        return True
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if query.get("list"):
        return True
    path = parsed.path.lower()
    return "/playlist" in path or path.rstrip("/").endswith("/videos")


# yt-dlp's documented defaults for retries. Sleep values pace listing and
# downloads without changing how yt-dlp identifies the client.
YTDLP_RETRIES = 10
YTDLP_FRAGMENT_RETRIES = 10
YTDLP_EXTRACTOR_RETRIES = 3
YTDLP_SLEEP_REQUESTS = 0.75
YTDLP_SLEEP_INTERVAL = 1.0
YTDLP_MAX_SLEEP_INTERVAL = 3.0


class YtDlpRunner:
    def __init__(
        self,
        *,
        cookies: str | None = None,
        cookies_from_browser: str | None = None,
    ) -> None:
        self.cookies = cookies
        self.cookies_from_browser = cookies_from_browser

    def _base_opts(self) -> dict[str, Any]:
        js_runtimes = detect_js_runtimes()
        if not js_runtimes:
            raise RuntimeError(
                "YouTube downloads need Deno 2.3+ or Node.js 22+ on PATH. "
                "Install one of those, then try again."
            )
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": False,
            "js_runtimes": js_runtimes,
            "retries": YTDLP_RETRIES,
            "fragment_retries": YTDLP_FRAGMENT_RETRIES,
            "extractor_retries": YTDLP_EXTRACTOR_RETRIES,
            "sleep_interval_requests": YTDLP_SLEEP_REQUESTS,
        }
        if self.cookies:
            opts["cookiefile"] = self.cookies
        if self.cookies_from_browser:
            opts["cookiesfrombrowser"] = (self.cookies_from_browser,)
        return opts

    def _extract_flat(self, url: str) -> dict[str, Any]:
        import yt_dlp

        opts = {
            **self._base_opts(),
            "extract_flat": "in_playlist",
            "skip_download": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if info is None:
            raise RuntimeError(f"Could not read metadata for {url}")
        return info

    def list_channel_entries(self, url: str) -> list[dict[str, Any]]:
        listings: list[list[dict[str, Any]]] = []
        errors: list[str] = []
        for tab_url in channel_listing_urls(url):
            try:
                info = self._extract_flat(tab_url)
            except Exception as exc:
                # Some channels have no Live tab. Keep going if the other tab works.
                if tab_url.endswith("/streams"):
                    live_url = tab_url[: -len("/streams")] + "/live"
                    try:
                        info = self._extract_flat(live_url)
                    except Exception as live_exc:
                        errors.append(f"{tab_url}: {exc}; {live_url}: {live_exc}")
                        continue
                else:
                    errors.append(f"{tab_url}: {exc}")
                    continue
            tab = "streams" if tab_url.rstrip("/").endswith(("/streams", "/live")) else "videos"
            listings.append(parse_channel_listing(info, source_tab=tab))
        merged = merge_channel_listings(*listings)
        if not merged:
            detail = "; ".join(errors) if errors else url
            raise RuntimeError(f"No regular or live videos found at {url}. {detail}")
        return merged

    def list_entries(self, url: str) -> list[dict[str, Any]]:
        if is_channel_url(url):
            return self.list_channel_entries(url)
        info = self._extract_flat(url)
        entries = info.get("entries")
        if entries is None:
            return [info]
        resolved: list[dict[str, Any]] = []
        for entry in entries:
            if not entry:
                continue
            resolved.append(entry)
        return resolved

    def download_audio(self, url: str, dest_dir: Path) -> tuple[Path, dict[str, Any]]:
        import yt_dlp

        dest_dir.mkdir(parents=True, exist_ok=True)
        opts = {
            **self._base_opts(),
            "format": "bestaudio/best",
            "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
            "noplaylist": True,
            "writethumbnail": False,
            "writeinfojson": True,
            "quiet": False,
            "noprogress": False,
            "sleep_interval": YTDLP_SLEEP_INTERVAL,
            "max_sleep_interval": YTDLP_MAX_SLEEP_INTERVAL,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"Download failed for {url}")
        video_id = str(info.get("id") or "")
        audio = _find_downloaded_audio(dest_dir, video_id)
        if audio is None:
            raise RuntimeError(f"yt-dlp did not write an audio file for {video_id or url}")
        return audio, info


def _find_downloaded_audio(dest_dir: Path, video_id: str) -> Path | None:
    skip_suffixes = {".json", ".jpg", ".jpeg", ".png", ".webp", ".vtt", ".srt", ".description"}
    candidates = [
        path
        for path in dest_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in skip_suffixes and path.stem == video_id
    ]
    if candidates:
        return sorted(candidates)[0]
    leftovers = [
        path
        for path in dest_dir.iterdir()
        if path.is_file() and path.suffix.lower() not in skip_suffixes
    ]
    return sorted(leftovers)[0] if leftovers else None


def _entry_url(entry: dict[str, Any], fallback: str) -> str:
    return str(
        entry.get("webpage_url")
        or entry.get("url")
        or (f"https://www.youtube.com/watch?v={entry['id']}" if entry.get("id") else fallback)
    )


def organize_download(
    archive: Path,
    audio_path: Path,
    info: dict[str, Any],
) -> Path:
    meta = public_info(info)
    video_id = meta["id"]
    if not video_id:
        raise RuntimeError("Downloaded item is missing a video id")
    folder = sermons_root(archive) / sermon_folder_name(meta.get("upload_date"), video_id)
    folder.mkdir(parents=True, exist_ok=True)
    ext = audio_path.suffix.lstrip(".") or (meta.get("ext") or "webm")
    dest_audio = folder / f"audio.source.{ext}"
    if audio_path.resolve() != dest_audio.resolve():
        shutil.move(str(audio_path), dest_audio)
    (folder / SOURCE_INFO).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    remember_download(archive, video_id)
    refresh_from_folder(
        archive,
        video_id,
        folder,
        title=meta.get("title"),
        channel=meta.get("channel"),
        url=meta.get("url"),
        upload_date=meta.get("upload_date"),
        duration=meta.get("duration"),
        status="downloaded",
    )
    return folder


def _skipped_result(archive: Path, video_id: str, title: str | None = None) -> dict[str, Any]:
    folder = find_sermon_folder(archive, video_id)
    meta: dict[str, Any] = {}
    if folder is not None:
        info_path = folder / SOURCE_INFO
        if info_path.is_file():
            meta = json.loads(info_path.read_text(encoding="utf-8"))
        refresh_from_folder(
            archive,
            video_id,
            folder,
            title=meta.get("title") or title,
            channel=meta.get("channel"),
            url=meta.get("url"),
            upload_date=meta.get("upload_date"),
            duration=meta.get("duration"),
        )
        remember_download(archive, video_id)
    return {
        "id": video_id,
        "title": meta.get("title") or title or video_id,
        "status": "skipped",
        "folder": str(folder) if folder else None,
    }


def download_url(
    url: str,
    archive: Path,
    *,
    runner: DownloadRunner | None = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    selection: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    archive = ensure_archive(archive)
    runner = runner or YtDlpRunner(cookies=cookies, cookies_from_browser=cookies_from_browser)

    video_id = extract_youtube_id(url)
    if (
        selection is None
        and video_id
        and not is_playlist_url(url)
        and already_downloaded(archive, video_id)
    ):
        return [_skipped_result(archive, video_id)]

    results: list[dict[str, Any]] = []
    entries = runner.list_entries(url)
    if not entries:
        raise RuntimeError(f"No videos found at {url}")

    from sermonbot.selection import choice_for, selected_ids, write_choice_trim

    allowed = selected_ids(selection)
    tmp_root = archive / ".download-tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    for entry in entries:
        video_id = str(entry.get("id") or "")
        title = entry.get("title") or video_id or url
        if allowed is not None and video_id not in allowed:
            results.append(
                {
                    "id": video_id,
                    "title": title,
                    "status": "unchecked",
                    "folder": None,
                }
            )
            continue
        choice = choice_for(selection, video_id) if selection is not None else None
        if video_id and already_downloaded(archive, video_id):
            skipped = _skipped_result(archive, video_id, title=title)
            folder = find_sermon_folder(archive, video_id)
            if folder is not None:
                write_choice_trim(folder, choice)
            results.append(skipped)
            continue

        item_url = _entry_url(entry, url)
        item_tmp = tmp_root / (video_id or "item")
        if item_tmp.exists():
            shutil.rmtree(item_tmp)
        item_tmp.mkdir(parents=True, exist_ok=True)
        try:
            audio_path, info = runner.download_audio(item_url, item_tmp)
            downloaded_id = str(info.get("id") or video_id)
            if downloaded_id and already_downloaded(archive, downloaded_id):
                folder = find_sermon_folder(archive, downloaded_id)
                if folder is not None:
                    write_choice_trim(folder, choice)
                results.append(
                    {
                        "id": downloaded_id,
                        "title": info.get("title") or title,
                        "status": "skipped",
                        "folder": str(folder),
                    }
                )
                continue
            folder = organize_download(archive, audio_path, info)
            write_choice_trim(folder, choice)
            results.append(
                {
                    "id": downloaded_id,
                    "title": info.get("title") or title,
                    "status": "downloaded",
                    "folder": str(folder),
                    "audio": str(source_audio_path(folder)),
                }
            )
        finally:
            if item_tmp.exists():
                shutil.rmtree(item_tmp, ignore_errors=True)

    if tmp_root.exists() and not any(tmp_root.iterdir()):
        tmp_root.rmdir()
    return results
