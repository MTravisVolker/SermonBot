from __future__ import annotations

import json
import threading
from pathlib import Path

from sermonbot.audio import prepare_archive
from sermonbot.catalog import connect, get_sermon, list_sermons, refresh_from_folder, search_sermons
from sermonbot.paths import SOURCE_INFO
from tests.conftest import add_sermon


def test_catalog_search_by_title_channel_date_and_transcript(archive: Path) -> None:
    add_sermon(
        archive,
        video_id="dQw4w9WgXcQ",
        title="The Good Shepherd",
        channel="North Church",
        upload_date="2026-03-15",
        with_transcript=True,
        transcript_text_extra="Melchizedek",
    )
    add_sermon(
        archive,
        video_id="abcdefghijk",
        title="Evening Prayer",
        channel="South Chapel",
        upload_date="2026-04-02",
        with_transcript=True,
    )

    assert len(list_sermons(archive)) == 2
    assert get_sermon(archive, "dQw4w9WgXcQ")["title"] == "The Good Shepherd"

    by_title = search_sermons(archive, "Shepherd")
    assert [row["id"] for row in by_title] == ["dQw4w9WgXcQ"]

    by_channel = search_sermons(archive, "South Chapel")
    assert [row["id"] for row in by_channel] == ["abcdefghijk"]

    by_date = search_sermons(archive, "2026-04-02")
    assert [row["id"] for row in by_date] == ["abcdefghijk"]

    by_text = search_sermons(archive, "Melchizedek")
    assert [row["id"] for row in by_text] == ["dQw4w9WgXcQ"]

    none = search_sermons(archive, "no-such-phrase")
    assert none == []


def _clear_catalog_fields(archive: Path, sermon_id: str, *fields: str) -> None:
    assignments = ", ".join(f"{field} = NULL" for field in fields)
    with connect(archive) as conn:
        conn.execute(f"UPDATE sermons SET {assignments} WHERE id = ?", (sermon_id,))
        conn.commit()


def test_missing_catalog_title_is_filled_from_source_info(archive: Path) -> None:
    title = "Sunday Morning: The Lord Is My Shepherd"
    folder = add_sermon(
        archive,
        video_id="dQw4w9WgXcQ",
        title=title,
        channel="Grace Community Church",
        upload_date="2026-03-15",
    )
    _clear_catalog_fields(archive, "dQw4w9WgXcQ", "title", "channel", "upload_date")

    row = get_sermon(archive, "dQw4w9WgXcQ")
    assert row is not None
    assert row["title"] == title
    assert row["channel"] == "Grace Community Church"
    assert row["upload_date"] == "2026-03-15"

    with connect(archive) as conn:
        stored = conn.execute("SELECT title, channel, upload_date FROM sermons WHERE id = ?", ("dQw4w9WgXcQ",)).fetchone()
    assert stored["title"] == title
    assert stored["channel"] == "Grace Community Church"
    assert stored["upload_date"] == "2026-03-15"
    assert json.loads((folder / SOURCE_INFO).read_text(encoding="utf-8"))["title"] == title

    listed = list_sermons(archive)
    assert listed[0]["title"] == title
    found = search_sermons(archive, "Shepherd")
    assert [item["id"] for item in found] == ["dQw4w9WgXcQ"]


def test_missing_title_falls_back_to_video_id(archive: Path) -> None:
    folder = add_sermon(archive, video_id="dQw4w9WgXcQ", title="Temporary title")
    info_path = folder / SOURCE_INFO
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["title"] = ""
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _clear_catalog_fields(archive, "dQw4w9WgXcQ", "title")

    row = get_sermon(archive, "dQw4w9WgXcQ")
    assert row is not None
    assert row["title"] == "dQw4w9WgXcQ"
    with connect(archive) as conn:
        stored = conn.execute("SELECT title FROM sermons WHERE id = ?", ("dQw4w9WgXcQ",)).fetchone()
    assert stored["title"] is None


def test_prepare_does_not_downgrade_transcribed_status(archive: Path) -> None:
    add_sermon(archive, with_transcript=True)
    assert get_sermon(archive, "dQw4w9WgXcQ")["status"] == "transcribed"
    prepare_archive(archive, "dQw4w9WgXcQ")
    assert get_sermon(archive, "dQw4w9WgXcQ")["status"] == "transcribed"


def test_concurrent_refresh_from_folder_keeps_every_row(archive: Path) -> None:
    folders = []
    ids = [f"{index:011d}" for index in range(12)]
    for index, video_id in enumerate(ids):
        folders.append(
            (
                video_id,
                add_sermon(
                    archive,
                    video_id=video_id,
                    title=f"Concurrent {index}",
                    upload_date=f"2026-05-{10 + index:02d}",
                ),
            )
        )

    errors: list[BaseException] = []

    def refresh(video_id: str, folder: Path) -> None:
        try:
            refresh_from_folder(
                archive,
                video_id,
                folder,
                title=f"Updated {video_id}",
                status="prepared",
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=refresh, args=item) for item in folders]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    rows = {row["id"]: row for row in list_sermons(archive)}
    assert set(rows) == set(ids)
    for video_id in ids:
        assert rows[video_id]["title"] == f"Updated {video_id}"
        assert rows[video_id]["status"] == "prepared"
