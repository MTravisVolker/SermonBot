"""SQLite catalog for sermon status and search."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from sermonbot.paths import SOURCE_INFO, catalog_path, ensure_archive, find_sermon_folder, format_upload_date
from sermonbot.transcript import transcript_search_text, utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS sermons (
    id TEXT PRIMARY KEY,
    folder TEXT NOT NULL,
    title TEXT,
    channel TEXT,
    url TEXT,
    upload_date TEXT,
    duration REAL,
    status TEXT NOT NULL,
    language TEXT,
    model TEXT,
    audio_source TEXT,
    audio_play TEXT,
    audio_asr TEXT,
    transcript_text TEXT,
    has_corrected INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS sermons_upload_date ON sermons(upload_date);
CREATE INDEX IF NOT EXISTS sermons_status ON sermons(status);
"""


def connect(archive: Path) -> sqlite3.Connection:
    ensure_archive(archive)
    conn = sqlite3.connect(catalog_path(archive), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def read_source_info(folder: Path | None) -> dict[str, Any]:
    if folder is None:
        return {}
    path = Path(folder) / SOURCE_INFO
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def info_upload_date(info: dict[str, Any]) -> str | None:
    raw = info.get("upload_date") or info.get("release_date")
    if not raw:
        return None
    formatted = format_upload_date(str(raw))
    return None if formatted == "unknown-date" else formatted


def resolve_sermon_fields(
    row: dict[str, Any] | None,
    info: dict[str, Any],
    sermon_id: str,
) -> dict[str, str | None]:
    catalog = row or {}
    title = _text(catalog.get("title")) or _text(info.get("title")) or sermon_id
    channel = _text(catalog.get("channel")) or _text(info.get("channel")) or _text(info.get("uploader"))
    upload_date = _text(catalog.get("upload_date")) or info_upload_date(info)
    return {"title": title, "channel": channel, "upload_date": upload_date}


def _sermon_folder(archive: Path, row: dict[str, Any]) -> Path | None:
    folder_value = row.get("folder")
    if folder_value:
        folder = Path(folder_value)
        if folder.is_dir():
            return folder
    return find_sermon_folder(archive, str(row["id"]))


def _get_sermon_row(archive: Path, sermon_id: str) -> dict[str, Any] | None:
    with connect(archive) as conn:
        row = conn.execute("SELECT * FROM sermons WHERE id = ?", (sermon_id,)).fetchone()
    return row_to_dict(row)


def hydrate_sermon_row(archive: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Fill a missing catalog title, channel, or date from source.info.json."""
    folder = _sermon_folder(archive, row)
    info = read_source_info(folder)
    updates: dict[str, Any] = {}
    if not _text(row.get("title")):
        title = _text(info.get("title"))
        if title:
            updates["title"] = title
    if not _text(row.get("channel")):
        channel = _text(info.get("channel")) or _text(info.get("uploader"))
        if channel:
            updates["channel"] = channel
    if not _text(row.get("upload_date")):
        upload_date = info_upload_date(info)
        if upload_date:
            updates["upload_date"] = upload_date
    hydrated = dict(row)
    if updates:
        upsert_sermon(archive, {**row, **updates})
        stored = _get_sermon_row(archive, str(row["id"]))
        if stored is not None:
            hydrated = stored
    display = resolve_sermon_fields(hydrated, info, str(row["id"]))
    if not _text(hydrated.get("title")):
        hydrated["title"] = display["title"]
    if not _text(hydrated.get("channel")) and display["channel"]:
        hydrated["channel"] = display["channel"]
    if not _text(hydrated.get("upload_date")) and display["upload_date"]:
        hydrated["upload_date"] = display["upload_date"]
    if not _text(hydrated.get("url")):
        url = _text(info.get("url"))
        if url:
            hydrated["url"] = url
    return hydrated


def upsert_sermon(archive: Path, record: dict[str, Any]) -> dict[str, Any]:
    folder = Path(record["folder"])
    payload = {
        "id": record["id"],
        "folder": str(folder),
        "title": record.get("title"),
        "channel": record.get("channel"),
        "url": record.get("url"),
        "upload_date": record.get("upload_date"),
        "duration": record.get("duration"),
        "status": record.get("status") or "downloaded",
        "language": record.get("language"),
        "model": record.get("model"),
        "audio_source": record.get("audio_source"),
        "audio_play": record.get("audio_play"),
        "audio_asr": record.get("audio_asr"),
        "transcript_text": record.get("transcript_text")
        if "transcript_text" in record
        else transcript_search_text(folder),
        "has_corrected": 1 if record.get("has_corrected") else 0,
        "updated_at": utc_now(),
    }
    with connect(archive) as conn:
        existing = conn.execute("SELECT * FROM sermons WHERE id = ?", (payload["id"],)).fetchone()
        if existing:
            merged = row_to_dict(existing) or {}
            for key, value in payload.items():
                if key == "updated_at":
                    merged[key] = value
                elif value is not None or key in {"has_corrected", "transcript_text", "status"}:
                    merged[key] = value
            payload = merged
            payload["updated_at"] = utc_now()
        conn.execute(
            """
            INSERT INTO sermons (
                id, folder, title, channel, url, upload_date, duration, status,
                language, model, audio_source, audio_play, audio_asr, transcript_text,
                has_corrected, updated_at
            ) VALUES (
                :id, :folder, :title, :channel, :url, :upload_date, :duration, :status,
                :language, :model, :audio_source, :audio_play, :audio_asr, :transcript_text,
                :has_corrected, :updated_at
            )
            ON CONFLICT(id) DO UPDATE SET
                folder = excluded.folder,
                title = excluded.title,
                channel = excluded.channel,
                url = excluded.url,
                upload_date = excluded.upload_date,
                duration = excluded.duration,
                status = excluded.status,
                language = excluded.language,
                model = excluded.model,
                audio_source = excluded.audio_source,
                audio_play = excluded.audio_play,
                audio_asr = excluded.audio_asr,
                transcript_text = excluded.transcript_text,
                has_corrected = excluded.has_corrected,
                updated_at = excluded.updated_at
            """,
            payload,
        )
        conn.commit()
        stored = conn.execute("SELECT * FROM sermons WHERE id = ?", (payload["id"],)).fetchone()
    result = row_to_dict(stored)
    assert result is not None
    return result


def get_sermon(archive: Path, sermon_id: str) -> dict[str, Any] | None:
    row = _get_sermon_row(archive, sermon_id)
    if row is None:
        return None
    return hydrate_sermon_row(archive, row)


def list_sermons(archive: Path) -> list[dict[str, Any]]:
    with connect(archive) as conn:
        rows = conn.execute(
            "SELECT * FROM sermons ORDER BY upload_date DESC, title COLLATE NOCASE"
        ).fetchall()
    return [hydrate_sermon_row(archive, item) for item in (row_to_dict(row) for row in rows) if item is not None]


def search_sermons(archive: Path, query: str) -> list[dict[str, Any]]:
    needle = (query or "").strip()
    if not needle:
        return list_sermons(archive)
    # Fill missing titles before the title search so a sermon can be found by
    # the YouTube title saved in source.info.json.
    list_sermons(archive)
    like = f"%{needle}%"
    with connect(archive) as conn:
        rows = conn.execute(
            """
            SELECT * FROM sermons
            WHERE title LIKE ? COLLATE NOCASE
               OR channel LIKE ? COLLATE NOCASE
               OR upload_date LIKE ?
               OR id LIKE ?
               OR url LIKE ? COLLATE NOCASE
               OR transcript_text LIKE ? COLLATE NOCASE
            ORDER BY upload_date DESC, title COLLATE NOCASE
            """,
            (like, like, like, like, like, like),
        ).fetchall()
    return [hydrate_sermon_row(archive, item) for item in (row_to_dict(row) for row in rows) if item is not None]


def refresh_from_folder(archive: Path, sermon_id: str, folder: Path, **fields: Any) -> dict[str, Any]:
    from sermonbot.paths import AUDIO_ASR, AUDIO_PLAY, CORRECTED_TRANSCRIPT, source_audio_path
    from sermonbot.transcript import load_corrected, load_machine

    source = source_audio_path(folder)
    machine = load_machine(folder)
    corrected = load_corrected(folder)
    status = fields.pop("status", None)
    if status is None:
        if corrected:
            status = "corrected"
        elif machine:
            status = "transcribed"
        elif (folder / AUDIO_ASR).is_file() and (folder / AUDIO_PLAY).is_file():
            status = "prepared"
        else:
            status = "downloaded"
    record = {
        "id": sermon_id,
        "folder": str(folder),
        "status": status,
        "audio_source": str(source) if source else None,
        "audio_play": str(folder / AUDIO_PLAY) if (folder / AUDIO_PLAY).is_file() else None,
        "audio_asr": str(folder / AUDIO_ASR) if (folder / AUDIO_ASR).is_file() else None,
        "has_corrected": bool(corrected),
        "transcript_text": transcript_search_text(folder),
        "language": (corrected or machine or {}).get("language"),
        "model": (machine or {}).get("model"),
        **fields,
    }
    if (folder / CORRECTED_TRANSCRIPT).is_file():
        record["has_corrected"] = True
    return upsert_sermon(archive, record)
