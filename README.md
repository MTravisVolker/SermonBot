# SermonBot

SermonBot is a local sermon archive. It downloads audio from YouTube, prepares a listening copy and a transcription copy, transcribes with faster-whisper, and lets you correct the text in a browser editor synced to the audio. Files stay on disk in ordinary folders. There is no paid transcription API and no hosted app.

YouTube’s Terms of Service restrict downloading except as YouTube itself allows. Use this for a private archive of sermons you have the right to keep.

## What you need

- Python 3.11 or newer
- [ffmpeg](https://ffmpeg.org/) and `ffprobe` on your `PATH`
- [Deno](https://deno.com/) 2.3+ or [Node.js](https://nodejs.org/) 22+ on your `PATH`, so yt-dlp can solve YouTube’s JavaScript challenges
- For transcription: an NVIDIA GPU is the intended machine. faster-whisper `large-v3` also runs on CPU, more slowly
- Network access for the first model download and for yt-dlp

## Install

On Windows, in PowerShell:

```powershell
cd SermonBot
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Use the Python that is actually installed. `py -3` selects the newest 3.x runtime. After installing ffmpeg or Node.js, open a new terminal so `PATH` updates are visible. If Cursor was already running, restart it or refresh `PATH` in that session.

On macOS or Linux:

```bash
cd SermonBot
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Ubuntu or Debian, install ffmpeg with `sudo apt install ffmpeg`. Current faster-whisper builds expect CUDA 12 and cuDNN 9 when you transcribe on an NVIDIA GPU. `pip install -e ".[dev]"` also installs the CUDA 12 runtime wheels. On Windows, SermonBot adds those DLL folders to `PATH` before loading the model. The NVIDIA driver still has to be installed separately.

Check the install:

```bash
sermonbot --help
sermonbot doctor
ffmpeg -version
```

`sermonbot doctor` checks Python, ffmpeg, the JavaScript runtime, yt-dlp, PyAV, faster-whisper, and CUDA. Fix any failed line before the first download.

## First sermon

The default archive folder is `./archive` in the directory where you run the command. Pass `--archive` to put it somewhere else.

Download one video, a playlist, or a channel. A channel URL or a Videos/Live tab URL collects regular uploads and live or past-live recordings. Shorts, playlists, and community posts are left out. Items already in the archive are skipped, including a single video that is already saved, without contacting YouTube again:

```bash
sermonbot download "https://www.youtube.com/watch?v=VIDEO_ID"
sermonbot download "https://www.youtube.com/playlist?list=PLAYLIST_ID"
sermonbot download "https://www.youtube.com/@CHANNEL"
sermonbot download "https://www.youtube.com/@CHANNEL/videos"
sermonbot download "https://www.youtube.com/@CHANNEL/streams"
```

Channel listing and downloads use yt-dlp’s normal retries and a short pause between requests. A stream that is still live, or not started yet, is left for a later run.

If YouTube asks you to sign in or confirm you are not a bot, pass browser cookies:

```bash
sermonbot download "https://www.youtube.com/watch?v=VIDEO_ID" --cookies-from-browser chrome
sermonbot download "https://www.youtube.com/@CHANNEL" --cookies-from-browser chrome
```

## Choose videos and trim the sermon

A channel or playlist download can include every listed video. To keep only some of them, and to drop worship at the beginning or announcements at the end, open the local video list.

Start the local app and open the video list. The editor command prints both addresses, usually [http://127.0.0.1:8765/](http://127.0.0.1:8765/) and [http://127.0.0.1:8765/videos](http://127.0.0.1:8765/videos):

```bash
sermonbot editor
sermonbot editor --cookies-from-browser chrome
```

On the video list:

1. Paste a channel, playlist, or video URL and choose **List videos**. Listing uses the same channel and playlist discovery as download, including regular videos and live or past-live recordings. It does not download audio. While listing or downloading, the page shows the current step and recent messages that used to appear only in the terminal. A progress bar appears only while downloading, and it counts selected videos finished out of selected videos. Listing does not know the full total in advance, so it does not show a percent bar.
2. Every video starts checked. Uncheck any video you do not want. The list shows 10 videos per page. Use **Per page** to show 25, 50, 100, or all videos. Checks and trim times stay in place when you change pages.
3. Filter the listed videos by title, channel, date range, live recording versus regular video, duration in minutes, or whether the sermon is already in the archive. Filters hide rows. They do not clear checks or trim times on hidden videos.
4. The bulk-selection bar above the list shows how many videos are checked in the whole listing, plus how many match the current filters. **Select matching videos** checks or unchecks every video that matches the filters, including other pages. It is mixed when some matching videos are checked. **Check this page** and **Uncheck this page** change only the current page. **Check all matching** and **Uncheck all matching** change every matching video across pages. **Uncheck all videos** clears the whole listing, including videos hidden by filters. **Uncheck already in archive** unchecks only videos already saved.
5. For each video, set a start time and an end time if the recording has extra audio around the sermon. Times can be seconds, `mm:ss`, or `hh:mm:ss`. Leave start empty to keep the beginning. Leave end empty to keep the end of the recording.
6. Choose **Save selection** to keep the checks and trim times for a later run, or **Download selected** to download only the checked videos.

Date filters use the date shown on each row. Listing dates are approximate. Downloaded videos use the archive date from `source.info.json`. Videos with no date are hidden while a date range is set.

The original downloaded audio stays in `audio.source.*`. Prepare writes a separate `audio.sermon.wav` for the trim range, then builds the playback copy and the transcription copy from that range. Transcription uses the prepared transcription copy, so it follows the same trim.

The checks and trim times are saved in `archive/selection.json`. Each downloaded sermon also keeps `trim.json`. Listing the same videos later restores those choices.

You can list videos and reuse a selection from the command line:

```bash
sermonbot videos "https://www.youtube.com/@CHANNEL"
sermonbot download "https://www.youtube.com/@CHANNEL" --list
sermonbot videos "https://www.youtube.com/@CHANNEL" --write selection.json
```

Edit `selection.json` so unwanted videos have `"selected": false`, and fill `start` and `end` where you want a trim. Then download only the checked videos:

```bash
sermonbot download "https://www.youtube.com/@CHANNEL" --selection selection.json
sermonbot process "https://www.youtube.com/@CHANNEL" --selection selection.json
```

Write the playback copy and the 16 kHz mono transcription copy:

```bash
sermonbot prepare
```

Transcribe with Whisper `large-v3`, English, word timestamps, word probability, and voice-activity filtering:

```bash
sermonbot transcribe --device cuda
```

On a machine without a usable GPU, use `--device cpu`. CPU transcription uses 12 Whisper threads by default. Pass `--cpu-threads` to change that, for example `sermonbot transcribe --device cpu --cpu-threads 16`. A CUDA run ignores `--cpu-threads`. The first transcription downloads the model, which is a few gigabytes.

You can also run the three steps together. `process` and `channel` both download, prepare, and run the first transcription. Sermons already in the archive are skipped at download time; prepare and the first transcription still run for archive items that need them, and skip work that is already done:

```bash
sermonbot process "https://www.youtube.com/watch?v=VIDEO_ID"
sermonbot channel "https://www.youtube.com/@CHANNEL"
sermonbot process "https://www.youtube.com/@CHANNEL/streams" --cookies-from-browser chrome
```

## Second transcription and differences

Run the same model and the same settings a second time. The first machine transcript stays in `transcript.machine.json`. The second pass is saved separately:

```bash
sermonbot transcribe --second-pass --device cuda
sermonbot transcribe VIDEO_ID --second-pass
```

To keep the CPU on first passes while the GPU runs second passes, start these in two terminals, CPU first:

```bash
sermonbot transcribe --device cpu
sermonbot transcribe --second-pass --device cuda
```

The CPU command transcribes every prepared sermon that does not already have a first machine transcript. The CUDA second-pass command transcribes every sermon that already has a first transcript and still needs a second pass. Start the CPU command first. While that first-pass command is still running, the second-pass command waits and keeps checking for sermons that just received a first transcript.

To stop a running transcription after the current sermon finishes, press Ctrl+C once in that terminal, or from another terminal:

```bash
sermonbot transcribe --stop
sermonbot transcribe --stop --second-pass
```

The current sermon is saved, then the job exits before the next sermon starts. Press Ctrl+C a second time to abort immediately. `--stop` applies only to the named pass, so a first-pass stop leaves a second-pass job running.

The second pass reuses the model, language, VAD, and word-timestamp settings stored on the first transcript. With `--device auto` (the default), it also reuses the first transcript's device and compute type. With an explicit device, for example `sermonbot transcribe --second-pass --device cuda`, the second pass runs on that device even when the first transcript was made on the CPU. If you pass `--compute-type` as well, SermonBot uses that; otherwise CUDA second passes default to `float16`. After the second pass, SermonBot writes a difference list so you can review only the spans that disagree:

```bash
sermonbot diff VIDEO_ID
sermonbot editor
```

Open the sermon in the editor and choose **View pass differences**, or open the difference page at `/sermon/VIDEO_ID/diff`. The compare page shows both machine transcripts side by side, plus the corrected transcript (or the working transcript deletions will save). Click a word to hear it. Click a highlighted disagreement, then choose **Use first**, **Use second**, or **Type correction**. The chosen wording is saved in `transcript.corrected.json`. You can also select and delete words in the corrected transcript on that page. The two machine transcripts stay unchanged. Settled choices are recorded in `transcript.resolutions.json`. Timestamps appear when the word timings allow it. Space still plays the selected disagreement span.

## Analysis reports

Reports call the Grok API with a key you already have. The default base URL is `https://api.grok.com/v1`, the request uses `Authorization: Bearer`, and the default model is `grok-4.7`. Set the key in the environment. Prefer `XAI_API_KEY`. `SERMONBOT_LLM_API_KEY` is also accepted if it is already set. The base URL and model name have defaults; the key does not.

On Windows, in PowerShell:

```powershell
$env:XAI_API_KEY = "your-key"
$env:SERMONBOT_LLM_BASE_URL = "https://api.grok.com/v1"   # optional
$env:SERMONBOT_LLM_MODEL = "grok-4.7"                     # optional
sermonbot report VIDEO_ID
sermonbot report VIDEO_ID --show
```

On macOS or Linux:

```bash
export XAI_API_KEY="your-key"
export SERMONBOT_LLM_BASE_URL="https://api.grok.com/v1"   # optional
export SERMONBOT_LLM_MODEL="grok-4.7"                     # optional
sermonbot report VIDEO_ID
sermonbot report VIDEO_ID --show
```

If neither `XAI_API_KEY` nor `SERMONBOT_LLM_API_KEY` is set, the report command stops and names `XAI_API_KEY`. The report gathers evidence for three questions, using only the transcript:

- how the sermon speaks about men, and which statements are hostile, belittling, or one-sided against men
- which claims appear not to align with the Bible, each with the Bible passage and the Bible wording the model named
- every rebuke or admonishment: who is addressed, whether that is men, women, both, or unspecified, and whether it is a rebuke or an admonishment

A rebuke is a correction, warning, charge of sin, or call to repent. Ordinary teaching, reading Scripture, prayer, and encouragement are not rebukes unless the speaker is correcting the hearers. A neutral mention of men is not hostile. The speaker’s quotation of the Bible or of someone else is not the speaker’s own claim unless the speaker adopts it. The addressee group is men or women only when the transcript names or clearly addresses that group. Doctrine notes use the Bible as the standard, not a creed, confession, or church tradition.

The request is still chunked, and each sermon is still reviewed as a whole:

1. The transcript is split into overlapping chunks. The overlap is large enough to keep surrounding sentences, on the order of a few paragraphs, so a rebuke or claim that crosses a boundary is not lost.
2. The first pass reviews each chunk and collects candidate quotes.
3. The final pass applies the same review instructions to the sermon as one document. If the full transcript fits the request, that pass receives the full transcript. If it does not fit, the pass receives a whole-sermon packet: the ordered chunk notes, every verified quote with its timestamp, and surrounding transcript text to judge context. The final pass removes duplicates, drops items that only made sense out of context, and writes the summary for the whole sermon.

The saved report is the final-pass result, not a raw merge of chunk results. Quotes that are not in the transcript are dropped. Counts in the report come from those verified items. The model's summary note is kept as a suggestion. The notes are labeled as model suggestions with quotes.

Files are written in the sermon folder as `report.analysis.json` and `report.analysis.md`.

## Search and export

Search the catalog by title, date, channel, or transcript text:

```bash
sermonbot search "Melchizedek"
sermonbot list
```

Regenerate plain text and SRT from the corrected transcript when it exists, otherwise from the machine transcript:

```bash
sermonbot export VIDEO_ID
```

## Editor

Start the local editor and open the address it prints, usually [http://127.0.0.1:8765/](http://127.0.0.1:8765/). The same app also serves the video list at [http://127.0.0.1:8765/videos](http://127.0.0.1:8765/videos):

```bash
sermonbot editor
```

The editor binds to localhost only. The archive page lists each downloaded sermon by its YouTube video title, with the channel and date underneath. Type part of that title in the search box to find a sermon, then open it. The player heading and the browser tab use the same title. If the catalog is missing a title, SermonBot fills it from `source.info.json`, and only then falls back to the video id.

- Click a word to play from that time. The word under the playhead highlights as the audio plays.
- Shift-click another word, or drag across a run of words, to select them. Delete or Backspace removes the selected words from the corrected transcript. A Delete button appears while a selection is active. Escape clears the selection. Ctrl+Z or Cmd+Z undoes the last deletion. Remaining words keep their timestamps. Double-click to edit one word still works, and deletion keys do nothing while that edit is open.
- Confidence highlighting shades words the model was less sure about. Low confidence is a hint to listen, not proof the word is wrong. Tune the threshold on a few of your own sermons.
- Double-click a word to correct it in place.
- Find and replace is on the bar above the transcript. Bible names and places are the usual repeats.
- Playback speed is on the player bar.
- Space pauses or resumes. Left arrow skips back 3 seconds. `N` jumps to the next flagged word.
- Edits autosave. The machine transcript stays in `transcript.machine.json`. Your corrections go to `transcript.corrected.json`. After you change a word, its old probability is no longer treated as a score for the new text.

## Where files live

```text
archive/
  catalog.sqlite
  .download-archive
  selection.json
  sermons/
    2026-03-15_VIDEOID/
      source.info.json
      trim.json
      audio.source.webm
      audio.sermon.wav
      audio.play.m4a
      audio.asr.flac
      transcript.machine.json
      transcript.machine.pass2.json
      transcript.diff.json
      transcript.diff.txt
      transcript.corrected.json
      transcript.resolutions.json
      transcript.txt
      transcript.srt
      report.analysis.json
      report.analysis.md
```

- `selection.json` keeps the last video checks and trim times so a later list or download can reuse them.
- `source.info.json` keeps the title, channel, URL, date, duration, and chapters.
- `trim.json` keeps that sermon’s start and end times. Empty start means the beginning. Empty end means the end of the recording.
- `audio.source.*` is the audio YouTube served, kept without a re-encode.
- `audio.sermon.wav` is the trimmed sermon range. It is written when a start or end time is set. The original download is left unchanged.
- `audio.play.m4a` is the copy the editor plays. Prepare builds it from `audio.sermon.wav` when a trim is set, otherwise from the original download.
- `audio.asr.flac` is 16 kHz mono, with a mild 80 Hz high-pass and loudness normalization toward -16 LUFS. Whisper uses this file, including the trimmed range.
- `transcript.machine.json` is what the model heard on the first pass, including each word’s start, end, and probability.
- `transcript.machine.pass2.json` is the second transcription of the same audio with the same model and settings.
- `transcript.diff.json` and `transcript.diff.txt` list only the spans where those two passes disagree.
- `transcript.corrected.json` appears after you save in the editor or settle a compare-page disagreement. Plain text and SRT are regenerated from this file when it exists.
- `transcript.resolutions.json` records each settled compare-page span: the operation, word indexes, chosen text, and whether the wording came from the first pass, the second pass, or a typed correction.
- `report.analysis.json` and `report.analysis.md` hold the model-suggested analysis notes.

Keep the source audio and the corrected transcript. The 16 kHz FLAC can be rebuilt with `sermonbot prepare --force`. After you change trim times, run `sermonbot prepare --force` and then transcribe again if a transcript already exists.

## Tests

```bash
pytest
```

The tests cover download skipping, channel listing parse from fixtures, listing videos without downloading, skipping unchecked videos, listing and download status messages, ffmpeg prep, trimming a local audio fixture, catalog search, filling a missing catalog title from `source.info.json`, editor save behavior, the video-list page, the doctor checks, second-pass file layout, transcript diffs, overlapping report chunks, the final whole-sermon report pass with a fake client, quote rejection, and report writing with a fake API response. They do not download from YouTube, run `large-v3`, or call a live analysis API.

## Not in this build

Speaker labels, a custom dictionary, DOCX export, and a hosted app are later work. This build treats each sermon as one speaker.
