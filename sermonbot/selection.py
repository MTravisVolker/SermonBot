"""List channel or playlist videos and save which ones to download and trim."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sermonbot.catalog import read_source_info
from sermonbot.channel import video_id_from_entry
from sermonbot.download import (
    DownloadRunner,
    YtDlpRunner,
    already_downloaded,
    extract_youtube_id,
)
from sermonbot.paths import SELECTION_FILE, ensure_archive, find_sermon_folder, format_upload_date
from sermonbot.trim import TrimError, load_trim, normalize_trim, save_trim

ProgressFn = Callable[[dict[str, Any]], None]


def _notify(callback: ProgressFn | None, message: str, **extra: Any) -> None:
    if callback is None:
        return
    callback({"message": message, **extra})


def listed_upload_date(entry: dict[str, Any]) -> str | None:
    raw = entry.get("upload_date") or entry.get("release_date")
    if raw:
        formatted = format_upload_date(str(raw))
        if formatted != "unknown-date":
            return formatted
    stamp = entry.get("timestamp") or entry.get("release_timestamp")
    try:
        if stamp is not None and str(stamp).strip():
            return datetime.fromtimestamp(int(stamp), tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OSError, OverflowError):
        return None
    return None


def selection_path(archive: Path) -> Path:
    return Path(archive) / SELECTION_FILE


def _entry_url(entry: dict[str, Any], fallback: str) -> str:
    return str(
        entry.get("webpage_url")
        or entry.get("url")
        or (f"https://www.youtube.com/watch?v={entry['id']}" if entry.get("id") else fallback)
    )


def listed_video(entry: dict[str, Any], fallback_url: str) -> dict[str, Any] | None:
    video_id = str(entry.get("id") or "") or (video_id_from_entry(entry) or "")
    if not video_id:
        video_id = extract_youtube_id(_entry_url(entry, fallback_url)) or ""
    if not video_id:
        return None
    url = _entry_url(entry, fallback_url)
    if not url.startswith("http"):
        url = f"https://www.youtube.com/watch?v={video_id}"
    duration = entry.get("duration")
    try:
        duration_value = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration_value = None
    view_count = entry.get("view_count")
    try:
        view_value = int(view_count) if view_count is not None else None
    except (TypeError, ValueError):
        view_value = None
    return {
        "id": video_id,
        "title": entry.get("title") or video_id,
        "url": url,
        "channel": entry.get("channel") or entry.get("uploader") or entry.get("playlist_channel"),
        "duration": duration_value,
        "live_status": entry.get("live_status"),
        "source_tab": entry.get("source_tab"),
        "upload_date": listed_upload_date(entry),
        "view_count": view_value,
    }


def empty_choice() -> dict[str, Any]:
    return {"selected": True, "start": "", "end": ""}


def load_selection(archive: Path) -> dict[str, Any] | None:
    path = selection_path(archive)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Selection file is not an object: {path}")
    return payload


def load_selection_file(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Selection file is not an object: {path}")
    return payload


def videos_from_selection(payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not payload:
        return {}
    raw = payload.get("videos")
    choices: dict[str, dict[str, Any]] = {}
    if isinstance(raw, dict):
        items = []
        for video_id, item in raw.items():
            if isinstance(item, dict):
                items.append({"id": video_id, **item})
            else:
                items.append({"id": video_id, "selected": bool(item)})
        raw = items
    if not isinstance(raw, list):
        return {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        video_id = str(item.get("id") or "")
        if not video_id:
            continue
        selected = item.get("selected")
        if selected is None:
            selected = True
        start = item.get("start_input", item.get("start", ""))
        end = item.get("end_input", item.get("end", ""))
        trim = normalize_trim(start, end)
        choices[video_id] = {
            "id": video_id,
            "selected": bool(selected),
            "start": trim["start_input"] or ("" if trim["start"] is None else str(trim["start"])),
            "end": trim["end_input"] or ("" if trim["end"] is None else str(trim["end"])),
            "start_seconds": trim["start"],
            "end_seconds": trim["end"],
            "title": item.get("title"),
            "url": item.get("url"),
        }
    return choices


def save_selection(archive: Path, payload: dict[str, Any]) -> dict[str, Any]:
    archive = ensure_archive(archive)
    url = str(payload.get("url") or "")
    choices = videos_from_selection(payload)
    stored_videos = []
    for video_id, choice in choices.items():
        stored_videos.append(
            {
                "id": video_id,
                "title": choice.get("title"),
                "url": choice.get("url"),
                "selected": choice["selected"],
                "start": choice["start"],
                "end": choice["end"],
            }
        )
        folder = find_sermon_folder(archive, video_id)
        if folder is not None:
            save_trim(folder, choice["start"], choice["end"])
    stored = {"url": url, "videos": stored_videos}
    selection_path(archive).write_text(json.dumps(stored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stored


def apply_saved_choices(archive: Path, videos: list[dict[str, Any]], *, url: str | None = None) -> list[dict[str, Any]]:
    saved = load_selection(archive)
    choices = videos_from_selection(saved) if saved else {}
    merged = []
    for video in videos:
        video_id = video["id"]
        choice = choices.get(video_id) or empty_choice()
        folder = find_sermon_folder(archive, video_id)
        trim = load_trim(folder) if folder is not None else None
        start = choice.get("start") or ""
        end = choice.get("end") or ""
        if trim and not start and not end:
            start = trim.get("start_input") or ""
            end = trim.get("end_input") or ""
            if not start and trim.get("start") is not None:
                start = str(trim["start"])
            if not end and trim.get("end") is not None:
                end = str(trim["end"])
        filled = dict(video)
        if folder is not None:
            info = read_source_info(folder)
            archive_date = listed_upload_date(info) or info.get("upload_date")
            if archive_date:
                filled["upload_date"] = archive_date
            if not filled.get("channel") and info.get("channel"):
                filled["channel"] = info.get("channel")
            if filled.get("duration") is None and info.get("duration") is not None:
                filled["duration"] = info.get("duration")
        merged.append(
            {
                **filled,
                "selected": bool(choice.get("selected", True)),
                "start": start,
                "end": end,
                "already_downloaded": already_downloaded(archive, video_id),
            }
        )
    return merged


def list_available_videos(
    url: str,
    archive: Path,
    *,
    runner: DownloadRunner | None = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    progress: ProgressFn | None = None,
) -> list[dict[str, Any]]:
    """List videos for a URL without downloading audio."""
    archive = ensure_archive(archive)
    runner = runner or YtDlpRunner(cookies=cookies, cookies_from_browser=cookies_from_browser)
    if progress is not None:
        setattr(runner, "progress", progress)
    _notify(progress, f"Listing videos at {url}")
    entries = runner.list_entries(url)
    _notify(progress, f"Read {len(entries)} listing item{'' if len(entries) == 1 else 's'}.")
    videos: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not entry:
            continue
        item = listed_video(entry, url)
        if item is None or item["id"] in seen:
            continue
        seen.add(item["id"])
        videos.append(item)
    if not videos:
        raise RuntimeError(f"No videos found at {url}")
    _notify(progress, "Applying saved checks and trim times.")
    listed = apply_saved_choices(archive, videos, url=url)
    _notify(progress, f"Listed {len(listed)} video{'' if len(listed) == 1 else 's'}.")
    return listed


def selected_ids(selection: dict[str, Any] | None) -> set[str] | None:
    if selection is None:
        return None
    choices = videos_from_selection(selection)
    return {video_id for video_id, choice in choices.items() if choice.get("selected")}


def choice_for(selection: dict[str, Any] | None, video_id: str) -> dict[str, Any] | None:
    if selection is None:
        return None
    return videos_from_selection(selection).get(video_id)


def write_choice_trim(folder: Path, choice: dict[str, Any] | None) -> None:
    if choice is None:
        return
    try:
        save_trim(folder, choice.get("start"), choice.get("end"))
    except TrimError as exc:
        raise RuntimeError(str(exc)) from exc
