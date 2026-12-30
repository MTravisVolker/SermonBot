"""Command-line interface for the sermon archive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sermonbot import __version__
from sermonbot.audio import FFmpegError, prepare_archive
from sermonbot.catalog import list_sermons, search_sermons
from sermonbot.diff import DiffError, diff_archive, diff_text, load_diff
from sermonbot.doctor import doctor
from sermonbot.download import download_url
from sermonbot.editor_server import serve_editor
from sermonbot.paths import default_archive, find_sermon_folder
from sermonbot.report import ReportError, load_report, render_report_markdown, report_archive
from sermonbot.transcribe import DEFAULT_LANGUAGE, DEFAULT_MODEL, TranscribeError, transcribe_archive
from sermonbot.transcript import load_corrected, load_machine, working_transcript, write_exports


def archive_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--archive",
        type=Path,
        default=default_archive(),
        help="Archive directory (default: ./archive)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sermonbot",
        description="Download, transcribe, and correct sermons locally.",
    )
    parser.add_argument("--version", action="version", version=f"sermonbot {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download audio from a YouTube URL, playlist, or channel")
    download.add_argument("url", help="YouTube video, playlist, channel, or channel tab URL")
    download.add_argument("--cookies", help="Netscape cookies file for yt-dlp, if YouTube asks you to sign in")
    download.add_argument(
        "--cookies-from-browser",
        help="Browser name for yt-dlp cookies, for example chrome or firefox",
    )
    archive_arg(download)

    prepare = commands.add_parser("prepare", help="Write playback and 16 kHz transcription copies")
    prepare.add_argument("sermon_id", nargs="?", help="YouTube id; omit to prepare every sermon")
    prepare.add_argument("--force", action="store_true", help="Rebuild copies even if they exist")
    archive_arg(prepare)

    transcribe = commands.add_parser("transcribe", help="Transcribe with faster-whisper")
    transcribe.add_argument("sermon_id", nargs="?", help="YouTube id; omit to transcribe every prepared sermon")
    transcribe.add_argument("--model", default=DEFAULT_MODEL, help="Whisper model (default: large-v3)")
    transcribe.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code (default: en)")
    transcribe.add_argument("--device", default="auto", help="cuda, cpu, or auto")
    transcribe.add_argument("--compute-type", default=None, help="Override CTranslate2 compute type")
    transcribe.add_argument("--force", action="store_true", help="Replace an existing machine transcript")
    transcribe.add_argument(
        "--second-pass",
        action="store_true",
        help="Run the same model and settings again and save transcript.machine.pass2.json",
    )
    archive_arg(transcribe)

    process = commands.add_parser("process", help="Download, prepare, and transcribe")
    process.add_argument("url", help="YouTube video, playlist, channel, or channel tab URL")
    process.add_argument("--model", default=DEFAULT_MODEL)
    process.add_argument("--language", default=DEFAULT_LANGUAGE)
    process.add_argument("--device", default="auto")
    process.add_argument("--compute-type", default=None)
    process.add_argument("--cookies", help="Netscape cookies file for yt-dlp")
    process.add_argument("--cookies-from-browser", help="Browser name for yt-dlp cookies")
    archive_arg(process)

    channel = commands.add_parser(
        "channel",
        help="Download a channel's videos and live recordings, then prepare and transcribe",
    )
    channel.add_argument("url", help="YouTube channel or channel tab URL")
    channel.add_argument("--model", default=DEFAULT_MODEL)
    channel.add_argument("--language", default=DEFAULT_LANGUAGE)
    channel.add_argument("--device", default="auto")
    channel.add_argument("--compute-type", default=None)
    channel.add_argument("--cookies", help="Netscape cookies file for yt-dlp")
    channel.add_argument("--cookies-from-browser", help="Browser name for yt-dlp cookies")
    archive_arg(channel)

    diff = commands.add_parser("diff", help="Compare the first and second machine transcripts")
    diff.add_argument("sermon_id", nargs="?", help="YouTube id; omit to diff every sermon that has both passes")
    archive_arg(diff)

    report = commands.add_parser("report", help="Write or print a sermon analysis report")
    report.add_argument("sermon_id", nargs="?", help="YouTube id; omit to report every transcribed sermon")
    report.add_argument("--show", action="store_true", help="Print an existing report without calling the API")
    archive_arg(report)

    editor = commands.add_parser("editor", help="Open the local correction editor")
    editor.add_argument("--host", default="127.0.0.1")
    editor.add_argument("--port", type=int, default=8765)
    archive_arg(editor)

    search = commands.add_parser("search", help="Search titles, dates, channels, and transcript text")
    search.add_argument("query", nargs="?", default="", help="Search text; omit to list every sermon")
    archive_arg(search)

    listing = commands.add_parser("list", help="List sermons in the catalog")
    archive_arg(listing)

    export = commands.add_parser("export", help="Regenerate plain text and SRT from the working transcript")
    export.add_argument("sermon_id")
    archive_arg(export)

    commands.add_parser("doctor", help="Check Python, ffmpeg, JavaScript runtime, PyAV, and CUDA")

    return parser


def _print_json(payload) -> None:
    json.dump(payload, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")


def cmd_download(args: argparse.Namespace) -> int:
    results = download_url(
        args.url,
        args.archive,
        cookies=getattr(args, "cookies", None),
        cookies_from_browser=getattr(args, "cookies_from_browser", None),
    )
    skipped = sum(1 for item in results if item["status"] == "skipped")
    downloaded = sum(1 for item in results if item["status"] == "downloaded")
    print(f"Downloaded {downloaded}, skipped {skipped}.")
    for item in results:
        print(f"  {item['status']:11} {item.get('id') or '-'}  {item.get('title') or ''}")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    results = prepare_archive(args.archive, args.sermon_id, force=args.force)
    if not results:
        print("No sermons to prepare.")
        return 1
    for item in results:
        print(f"Prepared {item['id']}: {item['play']} and {item['asr']}")
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    device = None if args.device == "auto" else args.device
    results = transcribe_archive(
        args.archive,
        args.sermon_id,
        model_name=args.model,
        language=args.language,
        device=device,
        compute_type=args.compute_type,
        force=args.force,
        pass_number=2 if getattr(args, "second_pass", False) else 1,
    )
    if not results:
        print("No sermons to transcribe.")
        return 1
    label = "Second-pass transcribed" if getattr(args, "second_pass", False) else "Transcribed"
    for item in results:
        print(f"{label} {item['id']} with {item['model']} ({item['segments']} segments)")
    if getattr(args, "second_pass", False):
        diffs = diff_archive(args.archive, args.sermon_id)
        for item in diffs:
            print(f"Wrote {item['difference_count']} difference(s) for {item['id']}")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    download_ns = argparse.Namespace(
        url=args.url,
        archive=args.archive,
        cookies=args.cookies,
        cookies_from_browser=args.cookies_from_browser,
    )
    cmd_download(download_ns)
    prepare_archive(args.archive)
    device = None if args.device == "auto" else args.device
    transcribe_archive(
        args.archive,
        model_name=args.model,
        language=args.language,
        device=device,
        compute_type=args.compute_type,
    )
    print("Process complete. Start the editor with: sermonbot editor")
    return 0


def cmd_channel(args: argparse.Namespace) -> int:
    return cmd_process(args)


def cmd_diff(args: argparse.Namespace) -> int:
    results = diff_archive(args.archive, args.sermon_id)
    if not results:
        print("No sermons with both transcription passes.")
        return 1
    for item in results:
        folder = Path(item["folder"])
        payload = load_diff(folder)
        print(f"{item['id']}: {item['difference_count']} difference(s)")
        if payload is not None:
            print(diff_text(payload), end="")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    if args.show:
        if not args.sermon_id:
            print("Pass a sermon id to show an existing report.", file=sys.stderr)
            return 1
        folder = find_sermon_folder(args.archive, args.sermon_id)
        if folder is None:
            print(f"No sermon folder for {args.sermon_id}", file=sys.stderr)
            return 1
        payload = load_report(folder)
        if payload is None:
            print(f"No analysis report for {args.sermon_id}. Run sermonbot report {args.sermon_id}", file=sys.stderr)
            return 1
        print(render_report_markdown(payload), end="")
        return 0
    results = report_archive(args.archive, args.sermon_id)
    if not results:
        print("No transcribed sermons to report.")
        return 1
    for item in results:
        folder = Path(item["folder"])
        payload = load_report(folder)
        print(
            f"Wrote report for {item['id']}: "
            f"{item['men_language']} men-language note(s), "
            f"{item['doctrine_claims']} doctrine note(s), "
            f"{item['rebukes']} rebuke(s)"
        )
        if payload is not None and args.sermon_id:
            print(render_report_markdown(payload), end="")
    return 0


def cmd_editor(args: argparse.Namespace) -> int:
    serve_editor(args.archive, host=args.host, port=args.port)
    return 0


def _print_rows(rows: list[dict]) -> None:
    if not rows:
        print("No matching sermons.")
        return
    for row in rows:
        date = row.get("upload_date") or "unknown-date"
        title = row.get("title") or row["id"]
        channel = row.get("channel") or ""
        print(f"{date}  {row['status']:12}  {row['id']}  {title}  {channel}")


def cmd_search(args: argparse.Namespace) -> int:
    _print_rows(search_sermons(args.archive, args.query))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    _print_rows(list_sermons(args.archive))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    return doctor()


def cmd_export(args: argparse.Namespace) -> int:
    folder = find_sermon_folder(args.archive, args.sermon_id)
    if folder is None:
        print(f"No sermon folder for {args.sermon_id}", file=sys.stderr)
        return 1
    transcript = working_transcript(folder)
    if transcript is None:
        print(f"No transcript for {args.sermon_id}", file=sys.stderr)
        return 1
    write_exports(folder, transcript)
    source = "corrected" if load_corrected(folder) else "machine"
    print(f"Wrote transcript.txt and transcript.srt from the {source} transcript.")
    if load_machine(folder) is None:
        print("Machine transcript is missing.", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "download": cmd_download,
        "prepare": cmd_prepare,
        "transcribe": cmd_transcribe,
        "process": cmd_process,
        "channel": cmd_channel,
        "diff": cmd_diff,
        "report": cmd_report,
        "editor": cmd_editor,
        "search": cmd_search,
        "list": cmd_list,
        "export": cmd_export,
        "doctor": cmd_doctor,
    }
    try:
        return handlers[args.command](args)
    except (FFmpegError, TranscribeError, DiffError, ReportError, FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        message = str(exc)
        if "yt_dlp" in type(exc).__module__ or "Sign in to confirm" in message:
            print(message, file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
