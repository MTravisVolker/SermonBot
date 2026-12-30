from __future__ import annotations

from pathlib import Path

from sermonbot.audio import prepare_archive
from sermonbot.catalog import get_sermon, list_sermons, search_sermons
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


def test_prepare_does_not_downgrade_transcribed_status(archive: Path) -> None:
    add_sermon(archive, with_transcript=True)
    assert get_sermon(archive, "dQw4w9WgXcQ")["status"] == "transcribed"
    prepare_archive(archive, "dQw4w9WgXcQ")
    assert get_sermon(archive, "dQw4w9WgXcQ")["status"] == "transcribed"
