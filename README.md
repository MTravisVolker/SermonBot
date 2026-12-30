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

Download one video or a playlist. Items already in the archive are skipped, including a single video that is already saved, without contacting YouTube again:

```bash
sermonbot download "https://www.youtube.com/watch?v=VIDEO_ID"
sermonbot download "https://www.youtube.com/playlist?list=PLAYLIST_ID"
```

If YouTube asks you to sign in or confirm you are not a bot, pass browser cookies:

```bash
sermonbot download "https://www.youtube.com/watch?v=VIDEO_ID" --cookies-from-browser chrome
```

Write the playback copy and the 16 kHz mono transcription copy:

```bash
sermonbot prepare
```

Transcribe with Whisper `large-v3`, English, word timestamps, word probability, and voice-activity filtering:

```bash
sermonbot transcribe --device cuda
```

On a machine without a usable GPU, use `--device cpu`. The first transcription downloads the model, which is a few gigabytes.

You can also run the three steps together:

```bash
sermonbot process "https://www.youtube.com/watch?v=VIDEO_ID"
```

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

Start the local editor and open the address it prints, usually [http://127.0.0.1:8765/](http://127.0.0.1:8765/):

```bash
sermonbot editor
```

The editor binds to localhost only. From the archive list, open a sermon.

- Click a word to play from that time. The word under the playhead highlights as the audio plays.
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
  sermons/
    2026-03-15_VIDEOID/
      source.info.json
      audio.source.webm
      audio.play.m4a
      audio.asr.flac
      transcript.machine.json
      transcript.corrected.json
      transcript.txt
      transcript.srt
```

- `source.info.json` keeps the title, channel, URL, date, duration, and chapters.
- `audio.source.*` is the audio YouTube served, kept without a re-encode.
- `audio.play.m4a` is the copy the editor plays.
- `audio.asr.flac` is 16 kHz mono, with a mild 80 Hz high-pass and loudness normalization toward -16 LUFS. Whisper uses this file.
- `transcript.machine.json` is what the model heard, including each word’s start, end, and probability.
- `transcript.corrected.json` appears after you save in the editor. Plain text and SRT are regenerated from this file when it exists.

Keep the source audio and the corrected transcript. The 16 kHz FLAC can be rebuilt from the source with `sermonbot prepare --force`.

## Tests

```bash
pytest
```

The tests cover download skipping, ffmpeg prep, catalog search, editor save behavior, and the doctor checks. They do not download from YouTube or run `large-v3`.

## Not in this first build

Speaker labels, channel sync, a custom dictionary, DOCX export, and a hosted app are later work. This build treats each sermon as one speaker.
