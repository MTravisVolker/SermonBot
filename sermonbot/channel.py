"""Parse YouTube channel and channel-tab listings into sermon video entries."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse, urlunparse

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
CHANNEL_PATH_RE = re.compile(
    r"^/(?:@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)(?:/(?P<tab>[^/]+))?/?$",
    re.IGNORECASE,
)
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}
SKIP_TABS = {"shorts", "community", "posts", "playlists", "about", "channels", "store"}
UNFINISHED_LIVE = {"is_live", "is_upcoming"}


def is_youtube_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host in YOUTUBE_HOSTS or host.endswith(".youtube.com")


def channel_path_match(url: str) -> re.Match[str] | None:
    if not is_youtube_url(url):
        return None
    return CHANNEL_PATH_RE.fullmatch(urlparse(url).path)


def is_channel_url(url: str) -> bool:
    return channel_path_match(url) is not None


def channel_tab(url: str) -> str | None:
    match = channel_path_match(url)
    if match is None:
        return None
    tab = match.group("tab")
    return tab.lower() if tab else None


def channel_base_url(url: str) -> str:
    parsed = urlparse(url)
    match = channel_path_match(url)
    if match is None:
        raise ValueError(f"Not a YouTube channel URL: {url}")
    path = parsed.path.rstrip("/")
    tab = match.group("tab")
    if tab:
        path = path[: -len(tab)].rstrip("/")
    return urlunparse((parsed.scheme or "https", parsed.netloc, path, "", "", ""))


def channel_listing_urls(url: str) -> list[str]:
    """Return the Videos and Live/past-live tab URLs for a channel or channel tab.

    A channel root, /videos, /streams, /live, or /featured all expand to both
    regular uploads and live recordings. Shorts, playlists, and community tabs
    are not sermon listings.
    """
    if not is_channel_url(url):
        raise ValueError(f"Not a YouTube channel URL: {url}")
    tab = channel_tab(url)
    if tab in SKIP_TABS:
        raise ValueError(
            f"{url} is a {tab} tab. Pass the channel URL, /videos, or /streams "
            "to collect regular videos and live recordings."
        )
    base = channel_base_url(url)
    return [f"{base}/videos", f"{base}/streams"]


def _entry_url(entry: dict[str, Any]) -> str:
    return str(entry.get("webpage_url") or entry.get("url") or entry.get("original_url") or "")


def _looks_like_video_id(value: str | None) -> bool:
    return bool(value and VIDEO_ID_RE.fullmatch(value))


def is_short_entry(entry: dict[str, Any]) -> bool:
    url = _entry_url(entry).lower()
    if "/shorts/" in url:
        return True
    title = str(entry.get("title") or "").lower()
    if entry.get("ie_key") == "YoutubeTab" and "short" in title:
        return True
    return False


def is_video_entry(entry: dict[str, Any]) -> bool:
    if not entry:
        return False
    if is_short_entry(entry):
        return False
    if str(entry.get("live_status") or "") in UNFINISHED_LIVE:
        return False
    entry_type = str(entry.get("_type") or entry.get("ie_key") or "")
    url = _entry_url(entry)
    if "/shorts/" in url.lower():
        return False
    if entry_type in {"playlist", "multi_video", "YoutubeTab"} and not _looks_like_video_id(
        str(entry.get("id") or "")
    ):
        return False
    video_id = str(entry.get("id") or "")
    if _looks_like_video_id(video_id):
        return True
    match = re.search(r"(?:v=|/shorts/|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return bool(match)


def video_id_from_entry(entry: dict[str, Any]) -> str | None:
    video_id = str(entry.get("id") or "")
    if _looks_like_video_id(video_id):
        return video_id
    url = _entry_url(entry)
    match = re.search(r"(?:v=|/embed/|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


def normalize_video_entry(entry: dict[str, Any], *, source_tab: str | None = None) -> dict[str, Any] | None:
    if not is_video_entry(entry):
        return None
    video_id = video_id_from_entry(entry)
    if not video_id:
        return None
    url = _entry_url(entry)
    if not url.startswith("http") or ("youtube.com" not in url and "youtu.be" not in url):
        url = f"https://www.youtube.com/watch?v={video_id}"
    live_status = entry.get("live_status")
    return {
        "id": video_id,
        "title": entry.get("title") or video_id,
        "url": url,
        "webpage_url": url,
        "channel": entry.get("channel") or entry.get("uploader") or entry.get("playlist_channel"),
        "duration": entry.get("duration"),
        "live_status": live_status,
        "source_tab": source_tab,
        "upload_date": entry.get("upload_date") or entry.get("release_date"),
        "timestamp": entry.get("timestamp") or entry.get("release_timestamp"),
        "view_count": entry.get("view_count"),
    }


def _nested_entries(payload: Any) -> list[Any]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    entries = payload.get("entries")
    if entries is None:
        return [payload]
    if isinstance(entries, list):
        return entries
    return list(entries)


def parse_channel_listing(payload: Any, *, source_tab: str | None = None) -> list[dict[str, Any]]:
    """Flatten a yt-dlp channel, tab, or nested playlist extract into video entries."""
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    default_channel = None
    if isinstance(payload, dict):
        default_channel = payload.get("channel") or payload.get("uploader") or payload.get("playlist_channel")

    def walk(node: Any, tab: str | None) -> None:
        if node is None:
            return
        if isinstance(node, list):
            for item in node:
                walk(item, tab)
            return
        if not isinstance(node, dict):
            return
        title = str(node.get("title") or "").lower()
        url = _entry_url(node).lower()
        next_tab = tab
        if "/shorts" in url or title in {"shorts", "short"}:
            next_tab = "shorts"
        elif "/streams" in url or "/live" in url or "live" in title:
            next_tab = next_tab or "streams"
        elif url.rstrip("/").endswith("/videos") or title in {"videos", "uploads"}:
            next_tab = next_tab or "videos"
        if next_tab == "shorts" and not is_video_entry(node):
            for child in _nested_entries(node) if node.get("entries") is not None else []:
                walk(child, "shorts")
            return
        normalized = normalize_video_entry(node, source_tab=next_tab or source_tab)
        if normalized and normalized["id"] not in seen:
            if default_channel and not normalized.get("channel"):
                normalized["channel"] = default_channel
            seen.add(normalized["id"])
            found.append(normalized)
            return
        if node.get("entries") is not None:
            for child in _nested_entries(node):
                walk(child, next_tab)

    walk(payload, source_tab)
    return found


def merge_channel_listings(*listings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for listing in listings:
        for entry in listing:
            video_id = entry.get("id")
            if not video_id or video_id in seen:
                continue
            seen.add(str(video_id))
            merged.append(entry)
    return merged
