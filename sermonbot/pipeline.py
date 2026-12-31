"""Inspect sermon pipeline state and run remaining machine steps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from sermonbot.audio import prepare_folder
from sermonbot.catalog import read_source_info, refresh_from_folder
from sermonbot.diff import diff_folder, load_diff
from sermonbot.download import already_downloaded, download_url
from sermonbot.paths import (
    AUDIO_ASR,
    AUDIO_PLAY,
    AUDIO_SERMON,
    MACHINE_PASS2_TRANSCRIPT,
    MACHINE_TRANSCRIPT,
    PREPARE_INPUT,
    TRANSCRIPT_DIFF_JSON,
    find_sermon_folder,
    has_complete_download,
    source_audio_path,
)
from sermonbot.selection import videos_from_selection
from sermonbot.transcribe import TRANSCRIBE_MAX_ATTEMPTS, transcribe_folder_with_retries
from sermonbot.transcript import load_corrected, load_machine, load_pass2
from sermonbot.trim import load_trim, trim_is_active

ProgressFn = Callable[[dict[str, Any]], None]

MACHINE_STEPS = (
    ("download", "Download audio"),
    ("prepare", "Prepare audio"),
    ("transcribe", "First transcription"),
    ("second_pass", "Second transcription"),
    ("diff", "Difference list"),
)

STEP_JOB_NAMES = {
    "download": "downloading",
    "prepare": "preparing",
    "transcribe": "first transcription",
    "second_pass": "second transcription",
    "diff": "writing differences",
}

NEXT_ACTIONS = {
    "download": "Select this video, set trim times if needed, then run remaining steps.",
    "prepare": "Prepare audio.",
    "transcribe": "Transcribe.",
    "second_pass": "Run second transcription.",
    "diff": "Write difference list.",
    "review": "Review pass differences, then correct the transcript.",
    "complete": "Review complete.",
}

TRIM_DEFAULT_HINT = (
    "Empty start uses the beginning of the recording. "
    "Empty end uses the end of the recording."
)


def _notify(callback: ProgressFn | None, message: str, **extra: Any) -> None:
    if callback is None:
        return
    callback({"message": message, **extra})


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _prepare_input_record(folder: Path) -> dict[str, Any]:
    path = folder / PREPARE_INPUT
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def trim_inputs(folder: Path | None) -> dict[str, str]:
    if folder is None:
        return {"start": "", "end": ""}
    trim = load_trim(folder)
    if not trim:
        return {"start": "", "end": ""}
    start = str(trim.get("start_input") or "")
    end = str(trim.get("end_input") or "")
    if not start and trim.get("start") is not None:
        start = str(trim["start"])
    if not end and trim.get("end") is not None:
        end = str(trim["end"])
    return {"start": start, "end": end}


def trim_display(start: Any = "", end: Any = "") -> str:
    start_text = str(start or "").strip() or "beginning of recording"
    end_text = str(end or "").strip() or "end of recording"
    return f"{start_text} to {end_text}"


def expected_prepare_input_name(folder: Path) -> str | None:
    trim = load_trim(folder)
    if trim_is_active(trim):
        return AUDIO_SERMON
    source = source_audio_path(folder)
    return source.name if source is not None else None


def prepare_is_current(folder: Path) -> bool:
    play = folder / AUDIO_PLAY
    asr = folder / AUDIO_ASR
    if not play.is_file() or not asr.is_file():
        return False
    expected = expected_prepare_input_name(folder)
    record = _prepare_input_record(folder)
    if expected and record.get("file") and record.get("file") != expected:
        return False
    trim = load_trim(folder) or {"start": None, "end": None}
    if record:
        if "start" in record or "end" in record:
            if record.get("start") != trim.get("start") or record.get("end") != trim.get("end"):
                return False
        elif trim_is_active(trim):
            # Older prepare records did not store the trim range.
            trim_mtime = _mtime_ns(folder / "trim.json")
            play_mtime = _mtime_ns(play)
            asr_mtime = _mtime_ns(asr)
            if trim_mtime is not None and (
                (play_mtime is not None and play_mtime < trim_mtime)
                or (asr_mtime is not None and asr_mtime < trim_mtime)
            ):
                return False
    if expected == AUDIO_SERMON and not (folder / AUDIO_SERMON).is_file():
        return False
    return True


def _output_matches_audio(folder: Path, path: Path) -> bool:
    if not path.is_file():
        return False
    asr = folder / AUDIO_ASR
    asr_mtime = _mtime_ns(asr)
    output_mtime = _mtime_ns(path)
    if asr_mtime is None or output_mtime is None:
        return False
    return output_mtime >= asr_mtime


def machine_is_current(folder: Path) -> bool:
    return load_machine(folder) is not None and _output_matches_audio(folder, folder / MACHINE_TRANSCRIPT)


def pass2_is_current(folder: Path) -> bool:
    if load_pass2(folder) is None or not machine_is_current(folder):
        return False
    return _output_matches_audio(folder, folder / MACHINE_PASS2_TRANSCRIPT)


def diff_is_current(folder: Path) -> bool:
    if load_diff(folder) is None or not pass2_is_current(folder):
        return False
    diff_mtime = _mtime_ns(folder / TRANSCRIPT_DIFF_JSON)
    machine_mtime = _mtime_ns(folder / MACHINE_TRANSCRIPT)
    pass2_mtime = _mtime_ns(folder / MACHINE_PASS2_TRANSCRIPT)
    if diff_mtime is None or machine_mtime is None or pass2_mtime is None:
        return False
    return diff_mtime >= machine_mtime and diff_mtime >= pass2_mtime


def next_machine_step(folder: Path | None) -> str | None:
    if folder is None or not has_complete_download(folder):
        return "download"
    if not prepare_is_current(folder):
        return "prepare"
    if not machine_is_current(folder):
        return "transcribe"
    if not pass2_is_current(folder):
        return "second_pass"
    if not diff_is_current(folder):
        return "diff"
    return None


def completed_steps(folder: Path | None) -> list[str]:
    done: list[str] = []
    if folder is None or not has_complete_download(folder):
        return done
    done.append("Download audio")
    if prepare_is_current(folder):
        done.append("Prepare audio")
    if machine_is_current(folder):
        done.append("First transcription")
    if pass2_is_current(folder):
        done.append("Second transcription")
    if diff_is_current(folder):
        done.append("Difference list")
    if load_corrected(folder) is not None:
        done.append("Corrections saved")
    return done


def next_action_for(folder: Path | None) -> str:
    step = next_machine_step(folder)
    if step is not None:
        return NEXT_ACTIONS[step]
    if folder is not None and load_corrected(folder) is not None:
        return NEXT_ACTIONS["complete"]
    return NEXT_ACTIONS["review"]


def inspect_pipeline(
    archive: Path,
    video_id: str,
    *,
    title: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    folder = find_sermon_folder(archive, video_id)
    downloaded = bool(folder is not None and has_complete_download(folder))
    trim = trim_inputs(folder)
    if start is not None:
        trim["start"] = str(start or "")
    if end is not None:
        trim["end"] = str(end or "")
    step = next_machine_step(folder if downloaded else None)
    has_corrected = bool(folder is not None and load_corrected(folder) is not None)
    info = read_source_info(folder) if folder is not None else {}
    display_title = title or info.get("title") or video_id
    return {
        "id": video_id,
        "title": display_title,
        "downloaded": downloaded,
        "prepared": bool(folder is not None and prepare_is_current(folder)),
        "has_machine": bool(folder is not None and machine_is_current(folder)),
        "has_pass2": bool(folder is not None and pass2_is_current(folder)),
        "has_diff": bool(folder is not None and diff_is_current(folder)),
        "has_corrected": has_corrected,
        "completed_steps": completed_steps(folder if downloaded else None),
        "next_machine_step": step,
        "next_action": next_action_for(folder if downloaded else None),
        "needs_remaining": step is not None,
        "start": trim["start"],
        "end": trim["end"],
        "trim_display": trim_display(trim["start"], trim["end"]),
        "trim_hint": TRIM_DEFAULT_HINT,
        "review_ready": step is None,
    }


def _refresh_catalog(archive: Path, video_id: str, folder: Path, **fields: Any) -> None:
    info = read_source_info(folder)
    refresh_from_folder(
        archive,
        video_id,
        folder,
        title=info.get("title") or fields.get("title"),
        channel=info.get("channel"),
        url=info.get("url"),
        upload_date=info.get("upload_date"),
        duration=fields.get("duration") or info.get("duration"),
        **{key: value for key, value in fields.items() if key not in {"title", "duration"}},
    )


def _download_one(
    archive: Path,
    video_id: str,
    *,
    url: str,
    title: str | None,
    selection: dict[str, Any] | None,
    runner: Any,
    cookies: str | None,
    cookies_from_browser: str | None,
    progress: ProgressFn | None,
) -> Path:
    item_url = f"https://www.youtube.com/watch?v={video_id}"
    one_selection = None
    download_target = item_url
    if selection is not None:
        videos = []
        for item in selection.get("videos") or []:
            if not isinstance(item, dict):
                continue
            cloned = dict(item)
            cloned["selected"] = str(cloned.get("id") or "") == video_id
            videos.append(cloned)
        if not any(str(item.get("id") or "") == video_id for item in videos):
            videos.append(
                {
                    "id": video_id,
                    "title": title,
                    "url": item_url,
                    "selected": True,
                    "start": "",
                    "end": "",
                }
            )
        one_selection = {"url": url or selection.get("url") or item_url, "videos": videos}
        download_target = str(one_selection["url"] or item_url)
    results = download_url(
        download_target,
        archive,
        runner=runner,
        cookies=cookies,
        cookies_from_browser=cookies_from_browser,
        selection=one_selection,
        progress=progress,
    )
    folder = find_sermon_folder(archive, video_id)
    if folder is None or not has_complete_download(folder):
        detail = ""
        for item in results:
            if item.get("id") == video_id:
                detail = str(item.get("status") or "")
                break
        raise RuntimeError(f"Download did not save audio for {title or video_id}. {detail}".strip())
    return folder


def run_machine_steps_for_folder(
    archive: Path,
    folder: Path,
    video_id: str,
    *,
    title: str | None = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    device: str | None = None,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    display = title or read_source_info(folder).get("title") or video_id

    def announce(step: str) -> None:
        label = STEP_JOB_NAMES[step]
        _notify(
            progress,
            f"{label}: {display}",
            step=label,
            title=display,
            video_id=video_id,
        )

    if not prepare_is_current(folder):
        announce("prepare")
        outputs = prepare_folder(folder, force=True)
        _refresh_catalog(archive, video_id, folder, duration=outputs.get("duration"))
        _notify(progress, f"Prepared {display}.", step="preparing", title=display, video_id=video_id)

    def transcribe_pass(pass_number: int, step: str) -> dict[str, Any]:
        announce(step)
        label = STEP_JOB_NAMES[step]

        def log_attempt(message: str) -> None:
            _notify(
                progress,
                message,
                step=label,
                title=display,
                video_id=video_id,
            )

        return transcribe_folder_with_retries(
            folder,
            title=display,
            video_id=video_id,
            device=device,
            force=True,
            transcribe_fn=transcribe_fn,
            pass_number=pass_number,
            max_attempts=TRANSCRIBE_MAX_ATTEMPTS,
            log=log_attempt,
        )

    if not machine_is_current(folder):
        transcript = transcribe_pass(1, "transcribe")
        _refresh_catalog(
            archive,
            video_id,
            folder,
            duration=transcript.get("duration"),
            language=transcript.get("language"),
            model=transcript.get("model"),
        )
        _notify(
            progress,
            f"Wrote first transcript for {display}.",
            step="first transcription",
            title=display,
            video_id=video_id,
        )

    if not pass2_is_current(folder):
        transcript = transcribe_pass(2, "second_pass")
        _refresh_catalog(
            archive,
            video_id,
            folder,
            duration=transcript.get("duration"),
            language=transcript.get("language"),
            model=transcript.get("model"),
        )
        _notify(
            progress,
            f"Wrote second transcript for {display}.",
            step="second transcription",
            title=display,
            video_id=video_id,
        )

    if not diff_is_current(folder):
        announce("diff")
        payload = diff_folder(folder)
        _refresh_catalog(archive, video_id, folder)
        _notify(
            progress,
            f"Wrote difference list for {display} ({payload.get('difference_count') or 0} difference(s)).",
            step="writing differences",
            title=display,
            video_id=video_id,
        )

    return inspect_pipeline(archive, video_id, title=display)


def selected_videos(selection: dict[str, Any] | None) -> list[dict[str, Any]]:
    choices = videos_from_selection(selection)
    selected = []
    for video_id, choice in choices.items():
        if choice.get("selected"):
            selected.append(choice)
    return selected


def run_remaining_steps(
    archive: Path,
    *,
    video_ids: list[str] | None = None,
    url: str = "",
    selection: dict[str, Any] | None = None,
    runner: Any = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    transcribe_fn: Callable[..., dict[str, Any]] | None = None,
    device: str | None = None,
    progress: ProgressFn | None = None,
) -> dict[str, Any]:
    if selection is not None:
        work = selected_videos(selection)
        url = url or str(selection.get("url") or "")
    else:
        work = []
        for video_id in video_ids or []:
            folder = find_sermon_folder(archive, video_id)
            info = read_source_info(folder) if folder is not None else {}
            work.append(
                {
                    "id": video_id,
                    "title": info.get("title") or video_id,
                    "url": info.get("url") or "",
                }
            )
    total = len(work)
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    if total:
        _notify(
            progress,
            f"{total} selected video{'' if total == 1 else 's'} to process.",
            progress={"done": 0, "total": total},
        )
    else:
        _notify(progress, "No videos are checked.", progress={"done": 0, "total": 0})

    for index, item in enumerate(work, start=1):
        video_id = str(item.get("id") or "")
        title = str(item.get("title") or video_id)
        _notify(
            progress,
            f"{index} of {total}: {title}",
            progress={"done": index - 1, "total": total},
            title=title,
            video_id=video_id,
        )
        try:
            folder = find_sermon_folder(archive, video_id)
            if folder is None or not already_downloaded(archive, video_id):
                _notify(
                    progress,
                    f"downloading: {title}",
                    step="downloading",
                    title=title,
                    video_id=video_id,
                    progress={"done": index - 1, "total": total},
                )
                folder = _download_one(
                    archive,
                    video_id,
                    url=url or str(item.get("url") or ""),
                    title=title,
                    selection=selection,
                    runner=runner,
                    cookies=cookies,
                    cookies_from_browser=cookies_from_browser,
                    progress=progress,
                )
            pipeline = run_machine_steps_for_folder(
                archive,
                folder,
                video_id,
                title=title,
                transcribe_fn=transcribe_fn,
                device=device,
                progress=progress,
            )
            results.append(
                {
                    "id": video_id,
                    "title": title,
                    "status": "done",
                    "folder": str(folder),
                    "pipeline": pipeline,
                }
            )
        except Exception as exc:
            message = f"{title}: {exc}"
            errors.append(message)
            folder = find_sermon_folder(archive, video_id)
            results.append(
                {
                    "id": video_id,
                    "title": title,
                    "status": "error",
                    "folder": str(folder) if folder else None,
                    "error": str(exc),
                    "pipeline": inspect_pipeline(archive, video_id, title=title),
                }
            )
            _notify(
                progress,
                message,
                step="error",
                title=title,
                video_id=video_id,
                progress={"done": index, "total": total},
            )
            continue
        _notify(
            progress,
            f"{index} of {total} selected video{'' if total == 1 else 's'} finished.",
            progress={"done": index, "total": total},
            title=title,
            video_id=video_id,
        )

    finished = sum(1 for item in results if item.get("status") == "done")
    if errors:
        summary = (
            f"Finished {finished} of {total} selected video{'' if total == 1 else 's'}. "
            + " ".join(errors)
        )
        status = "error"
    elif total:
        summary = (
            f"Finished remaining steps for {finished} of {total} selected "
            f"video{'' if total == 1 else 's'}."
        )
        status = "done"
    else:
        summary = "No videos are checked."
        status = "done"
    return {
        "status": status,
        "message": summary,
        "results": results,
        "errors": errors,
        "progress": {"done": total, "total": total} if total else {"done": 0, "total": 0},
    }
