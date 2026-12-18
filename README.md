# AutoComper Enhanced

> Original [wz-bff/AutoComper](https://github.com/wz-bff/AutoComper) — the foundation.

This enhanced version adds **clip review, re-verification, editing, batch processing**, and a **native FFmpeg GPU pipeline** — improving both speed and usability.

---

## 🚀 What's New (vs. Original)

### New Features

| Feature | Description |
|---------|-------------|
| **Skip Detection** | Load an existing timestamps file to skip AI detection entirely. Auto-use mode suppresses the confirmation dialog. When several timestamp files exist for the same output (`timestamps.txt`, `timestamps_reverified.txt`, `timestamps_selected.txt`), AutoComper asks which one to load and shows each file's clip count, its `[new]` clip count when it has any, and the file's last-modified time. |
| **Review Dialog** | After detection, preview and check/uncheck every clip before compiling. Right-click for audio/video preview. |
| **Edit Times** | Double-click any row in the review dialog to manually adjust start/end times (HH:MM:SS.mmm or seconds). |
| **Re-verify Clips** | DRC scan near each clip to find missed sounds. Threshold syncs to main detection. New/original clips shown separately. High-score DRC hits skip P3 confirmation. |
| **Add Folder** | Recursively scan a folder for video/audio files — no need to pick files one by one. |
| **Save Selected** | Review dialog exports the checked clips back to a fixed `timestamps_selected.txt` (overwritten each run) for future re-use. |
| **Audio Mode** | Full audio-only pipeline with native FFmpeg concat. |
| **CPU/GPU Toggle** | One-click switch between CUDA and CPU inference — keeps your GPU quiet during overnight runs. Saved in presets. |
| **Output Frame Rate** | Choose **Auto (60/30)**, **30 fps**, or **60 fps** next to the Process Videos button. Auto follows the batch: mostly-60fps material (typical for YouTube/Twitch) is delivered at 60fps with every frame kept, anything else stays at 30fps. 30fps output (what earlier versions always did) drops half the frames of a 60fps source; 60fps output costs ~30% more encode time but does not enlarge the file. Saved in settings. |
| **Pause / Resume** | A **Pause** button next to **Process Videos** (the icon turns into a play button) stops a run without cancelling it, then continues it from the same place when you press it again. It pauses between steps, and in **Full Download** it also stops a transfer that is already running: generic sites and audio mode keep their `.part` and resume it, the Bilibili/YouTube parallel transfer restarts that one file. The final merge cannot be interrupted (it is one FFmpeg pass over the whole film), so a pause asked for during it takes effect when that pass ends. While paused the app keeps its memory and its temporary files, and closing it still loses the compile work, exactly like Cancel. See [Pausing a Run](#pausing-a-run). |
| **Resumable Detection** | Audio Cache and Full Download write a per-block checkpoint and a cached detection result for the downloaded local file, keyed by source, mode and detection settings, with the file's size/mtime as validation. Exit, crash or power loss during detection and the next Process continues at the next block; a finished detection is reused. See [Resuming an Interrupted Detection](#resuming-an-interrupted-detection). |
| **Remote VOD Processing** | Process Bilibili, YouTube, and Twitch VODs from remote audio; fetch only selected video segments. |
| **Remote Network Modes** | Choose Remote Stream, Audio Cache, or Full Download for slow or unstable networks. |
| **Any yt-dlp Site (Experimental)** | **Add Media → Add Any URL (yt-dlp)** downloads a video from any site the bundled yt-dlp supports, then runs detection and compile on the downloaded file. Full Download only; single videos work best, playlists are best-effort (first 300 entries). See [Any yt-dlp Site](#any-yt-dlp-site-experimental-full-download-only). |
| **Compile Progress Monitoring** | Live remote clip preparation, FFmpeg encoding progress, merge progress, speed, and ETA. |
| **Max Download Concurrency** | Control how many remote clips are fetched at once while preparing a compilation (default 5). |
| **Fixed Timestamps Files** | Timestamps are always saved as fixed names — `timestamps.txt` (detection), with re-verify writing `timestamps_reverified.txt` and review writing `timestamps_selected.txt`. Each is overwritten per run, so nothing piles up across videos. |
| **Merge Batch Size** | Adjust how many clips each FFmpeg merge batch combines before the final concat. Lower it for laptops/weak CPUs; higher is faster on strong machines. Default 6, range 2-50. |
| **Parallelism Controls** | Three independent knobs for the compile: **Parallel Clip Writes** (how many clips are cut at once), **Parallel Verification** (how many clips the integrity pass re-reads at once) and **Parallel Merge Tasks** (how many merge batches *within one layer* run at once). All three default to 1, which reproduces the old serial behaviour. Each one is a request: AutoComper lowers it automatically when free memory is tight and prints the number it actually used. See [Parallelism and Memory](#parallelism-and-memory). |
| **Verify Clips (optional)** | The quality/integrity pass that decodes every finished clip and compares it with its source window can be switched off with **Verify clips (quality + freeze)**. It is the slowest step of a very large compile (2,000+ clips can take half an hour or more) and mostly confirms what the fetch stage already checked. Short deliveries, the skipped-clips report and the audio placement check are recorded while clips are fetched and are unaffected. Default: on; saved in settings and presets. |
| **Merge Scratch Folder** | Chooses the drive used for a merge's intermediate files (default: the system temp folder). Point it at the same fast drive as your output when the system drive is small or slow. The folder is only used while a compilation runs, and each layer's files are deleted as soon as the next layer has been written. |
| **Merge Disk Headroom** | Before every merge layer, AutoComper checks the free space the remaining layers still need and stops with a clear message instead of filling the drive. Releasing each layer's inputs keeps peak usage at two layers instead of every intermediate at once, which is what makes compilations of several thousand clips fit on a normal drive. |
| **Import URLs from Timestamps .txt** | The **Add Media** menu can queue every URL listed in an existing timestamps file. Each section title in that file is the source of one video, so a batch can be rebuilt without pasting URLs again. Titles that are neither a URL nor a media file path, files that no longer exist, and entries already in the list are skipped (and counted in the log). A section this program itself marked `# no timestamps` (a source that was detected but had no events) is left out as well, with a count, so loading a results file cannot drag those silent sources back into the list. |
| **Export Queued Sources to .txt** | **Add Media → Export Queued Sources to .txt** writes the current media list (URLs, or full paths for local files, in list order) so a long selection survives closing the program. Picking hundreds of VODs out of a channel takes a long time, and this file can be queued again with the entry above — the exported file uses exactly the format that importer reads. |
| **Automatic Retry of Failed Sources** | Sources that failed detection in an earlier run are re-detected automatically on the next run, and the log names them. Nothing asks you to confirm, so a batch can run unattended. |
| **Rate-Limit Pause and Retry** | If the platform rate-limits source resolving (YouTube bot check, HTTP 429, Bilibili 412), AutoComper offers to wait 5/15/30 minutes and then retries **only** the sources that failed. The countdown is shown in the progress panel and can be cancelled with Stop. |
| **Shorter-Clip Warnings** | Clips that end up shorter than requested are no longer silent: a remote segment that arrives short is fetched again under the normal retry policy, and a remaining shortfall (or padding clipped by a clip next to it) is reported in a summary line. |
| **Media List Sorting** | The **Sort** button orders the list the way a batch is normally watched: it recognises more date formats in file names and titles, falls back to the stream date inside the title when the name has none, and keeps the parts of one stream together and in order. |
| **Improved UI** | Scrollable settings panel, stable Settings layout, clearer remote clip progress, and repositioned tooltips. |

### Technical Improvements vs. the Original

The following are improvements in this Enhanced version compared with the original project:

| Area | Original | Enhanced |
|------|----------|----------|
| **Video pipeline** | MoviePy (`libx264` CPU) | Native FFmpeg subprocess (`h264_nvenc` GPU) |
| **Inference** | `onnxruntime` (CPU) | `onnxruntime-gpu` (CUDA) — falls back to CPU automatically; **CPU/GPU toggle** for quiet overnight runs |
| **Audio loading** | `list()` full memory load | Streaming generator + LRU cache |
| **Frame rate** | Inherit from source | **Auto (60/30 fps)**, or fixed **30 / 60 fps** — the output grid is always explicit: Auto picks 60 only when most clips really run above 48 fps, and everything else (23.976, 25, 29.97, and mixed batches) stays at 30 |
| **Audio sample rate** | Variable | Fixed **44100 Hz** output |
| **Concat method** | Concat demuxer (timestamp bugs) | Concat **filter** (frame-level, no drift) |
| **Mixed resolutions** | Not handled | Auto-detect → scale/pad all to mode resolution |
| **Clip overlap** | Possible audio bleed | Keep longer clip, discard shorter; compile never bridges gaps containing removed clips |
| **Stereo input** | Left channel only | **50/50 L+R mix** |
| **Re-verify** | None | DRC **+8dB**, scans ±5s around each clip, min confidence **0.40**, >0.75 direct accept, argmax gate + margin + energy floor on mid-score hits |
| **False positives** | None | Optional **Strict FP filter** (drop clips where burp isn't the top class); suspect clips pre-deselected in Review |
| **Memory** | Unbounded | `-threads 2`, batched concat (6 files/batch by default, 2-50), segment-by-segment encoding, and every parallel stage sized from the free memory at the moment it starts: a merge task reserves `max(900, 600 + 120 × batch)` MB, at most 3 run at once, and only half of the free RAM is ever spent |

---

## 📋 System Requirements

- **Windows** (primary target)
- **NVIDIA GPU** with updated drivers (for `h264_nvenc` + `onnxruntime-gpu`)
- **Python 3.10+** (for building from source)
- FFmpeg binary placed at `ffmpeg/windows/ffmpeg.exe`
- Deno runtime placed at `deno/deno.exe` for YouTube format extraction (release packages bundle it)

---

## 🔧 Installation

### Pre-built (Recommended)

1. Download the latest release from [Releases](../../releases)
2. Extract the zip — `autocomper.exe` is ready to run
3. Place your model (`.onnx`) in the `models/` folder next to the exe
4. FFmpeg and Deno are bundled — no extra setup needed

### Build from Source

```powershell
# Windows PowerShell
python -m venv .env
.\.env\Scripts\Activate.ps1
pip install -r requirements.txt
python setup.py build
```

The executable is at `build/exe.win-*/autocomper.exe`. Copy `ffmpeg/`, `deno/`, `img/`, and `models/` into the build directory.

For a release-style build (frozen exe with `ffmpeg/`, `deno/`, `img/` and `models/` bundled, then a validated target folder) use the packaging entry point instead:

```powershell
python package_windows.py --target .\dist
```

It refuses to overwrite a package that is currently running, and `--no-kill` / `--preserve-user` exist for local testing.

---

## 🎮 NVIDIA GPU Acceleration (Optional)

The app works fine on CPU, but NVIDIA GPU users can speed up inference by installing:

1. **[CUDA Toolkit 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive)** (~3 GB)
   - Uncheck "Nsight VSE" and "Visual Studio Integration" — not needed.
2. **[cuDNN 8.9.7 for CUDA 11.x](https://developer.nvidia.com/rdp/cudnn-archive)** (requires free NVIDIA account)
   - Download `cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip`
   - Extract and copy files:
     - `bin\*.dll` → `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\`
     - `include\*.h` → `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\include\`
     - `lib\x64\*.lib` → `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\lib\x64\`

If CUDA isn't installed, the app falls back to CPU automatically.

**Prefer silence over speed?** Uncheck **"Use GPU (CUDA)"** (next to the Process button) to run detection purely on CPU — slower, but your GPU stays quiet for overnight runs.

---

## 📖 Usage

1. **Add Videos** — pick files, use **Add Folder**, or add a Bilibili, YouTube, or Twitch VOD URL/playlist. To build a batch from any other yt-dlp-supported site, use **Add Media → Add Any URL (yt-dlp)** (it downloads the complete file and works with **Full Download** only). To rebuild a batch you have processed before, use **Add Media → Import URLs from Timestamps .txt** and pick one of its timestamps files: every URL in that file is queued again. If you are only partway through a long selection, **Add Media → Export Queued Sources to .txt** saves the current list so you can close the program and queue it again later.
2. **Configure** — set Precision / Block Size / Threshold. Use tooltips for guidance.
3. **Choose Remote Processing** for URL inputs:
   - **Remote Stream** reads remote audio directly and fetches video only for previews/selected clips.
   - **Audio Cache** downloads only compressed audio, then detects locally; useful on unstable networks.
   - **Full Download** uses the existing complete-download workflow.
4. **Optional: Add Padding** — extend each clip by N seconds before/after detection.
5. **Optional: Re-verify** — rescan near detected clips to catch missed sounds.
6. **Optional: Review** — preview and check/uncheck every clip before compiling. Remote video previews are fetched on demand.
7. **Select Output File** — choose where to save the compiled video(s).
8. **Process Videos** — compile! The **Pause** button next to it can stop the run without cancelling it (see below).

### Pausing a Run

The **Pause** button sits between **Process Videos** and the stop button. Press it and the run stops taking on new work instead of being cancelled, so nothing you have already waited for is thrown away. The button turns into a play icon, and pressing it again resumes from the same place. The app's status line reports `Pausing...` while the current step finishes and `Paused.` once the run has actually stopped.

A pause takes effect at a **step boundary**, so whatever is already in flight is allowed to finish first:

- one clip download, or one clip cut (seconds);
- one integrity check (seconds);
- one merge batch (tens of seconds);
- one detection block (one block of audio, 600 s by default).

Two things it deliberately cannot do, because killing a child process mid-write is how files get corrupted and how a healthy FFmpeg gets mistaken for a stalled one:

- it cannot interrupt the **final merge**, which is a single FFmpeg pass over the whole film, so a pause asked for during it takes effect when that pass ends;
- it cannot interrupt a segment being fetched in Remote Stream. It does stop the *next* one from starting.

**Full Download is the exception on purpose**: a download can be twenty gigabytes, so Pause now aborts the transfer in flight instead of waiting for it. The entry stays in the list and Resume continues it:

- generic sites and audio mode use yt-dlp's own downloader, so the `.part` file is kept and the transfer resumes where it stopped;
- the Bilibili/YouTube parallel transfer cannot keep its temporary file across a pause, so that one file restarts from zero on Resume (the log says so). Already finished sources are not downloaded again.

**Cancelling** is cooperative in the same way. It sets the cancel flag, kills the tracked FFmpeg processes and waits for the worker to leave, but a long audio block, a network read or the final merge can take a while to return. After 20 seconds the log names the stage it is still waiting for (for example `Detection`) and points out that **Add Media > Export Queued Sources** still works, so switching versions does not cost you the current list. After 120 seconds a dialog offers to close the program if the call is truly stuck. Export is the only Add Media action available while a job is running; adding or reordering media is disabled until it ends.

While paused, AutoComper keeps its memory (the detection model and the caches stay loaded) and its temporary merge files on disk, so a pause is not the same as freeing the machine. Closing the app while paused loses the compile work, exactly like Cancel, but a pending Full Download `.part` and a detection checkpoint survive. **Cancel** stays usable at all times and always wins: pressing it while paused stops the run immediately.

### Parallelism and Memory

Three settings decide how much of the compile runs at once. They are independent, they all default to 1 (the original serial behaviour), and each one is only a *request*: AutoComper looks at the free memory when a stage starts and quietly uses fewer workers when the machine cannot afford them, printing the number it chose in the log.

| Setting | What it parallelises | Cap | Memory per task |
|---------|----------------------|-----|-----------------|
| **Parallel Clip Writes** | cutting the selected clips into clip files | 4 | about 400 MB |
| **Parallel Verification** | the integrity pass that re-reads every clip | 4 | about 300 MB |
| **Parallel Merge Tasks** | merge batches *within one layer* of the final merge | 3 | `max(900, 600 + 120 × Merge Batch Size)` MB, and only half of the free memory is ever spent |

Only the merge is expensive, because each task is one FFmpeg process that decodes a whole batch into a single filter graph. Measured on a real 1080p30 project, one such process commits about 1.1 GB at batch 6, 1.4 GB at batch 10 and 2.3 GB at batch 20. That is also why **Merge Batch Size** and **Parallel Merge Tasks** multiply: batch 10 with 3 tasks asks for about 5.4 GB before the app lowers it.

Rules of thumb:

- **8 GB of RAM:** keep **Merge Batch Size 10** and **Parallel Merge Tasks 1**. Raising the batch size past roughly 12, or the merge tasks past 1, is where memory pressure starts to be felt on such a machine.
- **32 GB and up:** **Parallel Merge Tasks 2-3** is where a long merge gets noticeably faster.
- Want more speed on a small machine without touching the merge? Raise **Parallel Clip Writes** and **Parallel Verification** first; together they cost a few hundred MB per task.

### Remote VOD Notes

Remote processing lets AutoComper analyze a VOD without first downloading the complete video. It still has to read the compressed audio for the full VOD, because the detector must search the entire timeline.

#### Which Remote Processing Mode Should I Use?

| Mode | What it does | Best for | Trade-offs |
|------|--------------|----------|------------|
| **Remote Stream** | Reads remote audio directly while ONNX analyzes it in blocks. Video is fetched only for previews and selected clips. | A first pass when disk space is limited | Sensitive to CDN interruptions and network speed; a failed block is retried before the VOD is skipped. |
| **Audio Cache** | Downloads only compressed audio into the persistent cache, then runs detection locally from that file. | Repeated runs, reverify, or unstable networks | The first run still depends on the remote CDN; later runs reuse the cached audio. |
| **Full Download** | Resolves the URL with yt-dlp, then downloads the complete video (and audio) with parallel range requests, saves it under the remote cache's `video` folder (or your own Download Location), and processes that local file. | Sources that do not work reliably with streaming, or users who want to keep a local copy | Requires the most disk space and the longest initial download. |

Remote Stream reports the current detection block, for example `Block: 6 / 13`. Audio Cache reports the configured chunk size (default 8 MiB) and the current transfer speed. A slow transfer does not necessarily mean that AutoComper is frozen: Bilibili, YouTube, and Twitch can change CDN throughput during a long request.

#### Resuming an Interrupted Detection

Detection keeps a per-block checkpoint, so a source that was interrupted (cancel, crash, closed window, or a network failure) continues at the block it stopped at instead of starting over, and its finished timestamps are kept.

Bilibili can go one step further: its audio is fetched one block at a time, so a resumed run **starts reading at the resumed block** and never re-downloads the finished ones. On YouTube, Twitch and local or cached files the audio arrives as one ordered stream, so the finished blocks must be read through again before detection continues. That phase is not a freeze: the log says so (`Note: the audio for those N finished block(s) ... is read again before detection continues`), and the panel shows `Re-scan: re-reading already-detected audio 12 / 34` with an estimate. Bilibili users see `Fast resume: the N finished block(s) are skipped, not re-read` instead.

Sources that failed detection in an earlier run are retried automatically in the next run, and the log names them (`Re-detecting N remote source(s) that failed detection in a previous run: ...`). There is no prompt to answer, so an unattended batch is never blocked. A source whose detection result is already cached costs nothing at this stage: it is skipped without touching the network.

**Audio Cache and Full Download keep the same safety net for the file they already downloaded.** A detection interrupted by a closed window, a crash or a power cut resumes at the next block instead of re-running the model over hours of audio, and a finished detection is reused on the next Process. Their cache entries live in the same `detection` folder but carry an `input_kind` (`audio-cache` or `download`) so the two modes never share a checkpoint, and the checkpoint records the local file's path, size and modification time: re-downloading or replacing the file invalidates it automatically. The cache files are pretty-printed JSON (one field per line) and include a readable `key` block, so you can inspect a paused run without decoding a single line. The log says `Full Download detection resumed: 12/24 blocks ...` or `Audio Cache detection resumed: ...`, with the key it used.

#### Full Download Speed and Source Quality

Bilibili and YouTube hand out whole `https` streams (no HLS/DASH fragments). yt-dlp can only fetch such a stream on **one** connection, and Bilibili throttles a single connection hard - measured on one VOD at the same moment, on the same signed URL: about **1 MB/s on one connection against 20-23 MB/s with four range requests**. Full Download therefore uses the same parallel range transport that Audio Cache already used: one connection pool per stream (`Max Download Concurrency`, default 8) with `Audio Cache Chunk Size` bytes per request (default 8 MiB), then a stream-copy merge of the selected video and audio. It falls back to yt-dlp's own resumable downloader whenever the parallel path does not apply or fails: segmented (HLS/DASH) sources, an unknown or unprobeable stream size, a configured speed limit, or any transfer error - so a download can be slower than it could be, but never broken. Bilibili downloads also re-check their CDN node: if the assigned one measures clearly slow, the known mirror hosts are probed once and the fastest reachable one is used for the whole file.

The log always names the rendition that was chosen, for example `Source renditions: 1080p30 avc1.640028 [137], 494MB + audio mp4a.40.2 [140], 19MB`, and warns when your own settings cap it:

```text
NOTE: Max Download Quality is 720p but this source offers up to 1080p - the download
(and any clip cut from it) will be softer than the source. Set Max Download Quality
to No Limit for maximum detail.
```

That warning is worth acting on: detail that was never downloaded cannot be restored afterwards. A 720p source stays soft even after a compilation upscales it to 1080p, and the compile itself is not the cause (measured on a real 1080p30 clip: the final encode keeps 99-100% of the source's sharpness at SSIM 0.991-0.996, while the same clip re-encoded again and again by the batched merge loses ~0.4% sharpness per generation).

#### Any yt-dlp Site (Experimental, Full Download Only)

**Add Media → Add Any URL (yt-dlp)** accepts a link from any site the bundled yt-dlp can download, not just Bilibili, YouTube and Twitch. The complete file is downloaded first and detection/compile then run on that local file, exactly like a normal Full Download.

- **Full Download only.** Remote Stream and Audio Cache keep their platform-specific audio/CDN handling and only support the three main platforms. If a generic source is in the list while another mode is selected, Process refuses the run and names the URLs instead of silently skipping them.
- **Bring cookies for login-only sites.** Remote Browser Cookies (or a cookies.txt) are used as usual. Live streams are refused, DRM-protected sources fail with yt-dlp's message.
- **Single videos work best.** Generic playlists are best-effort: the first 300 entries are offered, and flat metadata from unknown extractors can be missing titles/durations.
- **Large files are resumable.** The downloader keeps a `.part` file, retries with 5/10/20/30/60/120s backoff, gives up only after 5 attempts in a row without any progress (20 restarts at most), and Cancel stops the transfer while keeping the partial file for the next run. Generic sources always use yt-dlp's resumable downloader rather than the parallel range transport, because only that path can resume a multi-GB file across attempts.
- **Pause works mid-transfer.** Pressing Pause during a multi-GB download aborts the transfer and keeps the `.part`; Resume continues it. See [Pausing a Run](#pausing-a-run) for the one case that restarts a file.
- **Quality is your setting first.** If the site offers no format matching **Max Download Quality**, the download falls back to the best available format and says so in the log; it never lowers the quality on its own.
- **Downloads are verified.** After finishing, the container duration is compared with the parsed source duration (tolerance 5s or 1%, whichever is larger) and an audio track is required. A short or audio-less file is retried once, then skipped instead of entering the compilation.
- **Name collisions are safe.** Two different videos with the same title are saved as `Title` and `Title (2)`; re-running the same source reuses the existing file.
- A failed generic download **stays in the list** marked `[download failed]`, is skipped for that run, and is retried (from its partial file) the next time you press Process.

This is an experimental convenience: it relies on the bundled yt-dlp's extractor, so a site can break at any time. The tested matrix covers direct files, HLS/DASH, audio-only sites, playlists, login-required pages, live refusal, DRM refusal and very large resumable downloads.

While a compilation is being prepared, the UI reports `Preparing clips: N / total` together with the current VOD, clip number, time range, and live download speed/ETA. During the FFmpeg compile the same panel shows encoding progress, speed, and ETA, and the log lists each clip as it is written and each concat batch as it is merged. The UI stays responsive even for large compilations.

#### Skipped Clips and the Skipped-Clips Report

Each remote clip is downloaded on its own. If one clip cannot be fetched (expired signed URL, CDN connection failure, disk full, or an unreachable source), AutoComper records the failure, skips that clip, and continues with the next one; the final video is compiled from the clips that did succeed. The log then prints a compact summary grouped by failure cause (URL expired/rate-limited, connection failed, disk full, other) instead of one giant error wall per clip. A `403` from a Bilibili CDN edge is treated as a host problem rather than a dead source: the same signed object is probed on the other Bilibili CDN hosts (206 plus a byte-range check) and the fastest verified one is used before any source refresh, so an edge that refuses one pool no longer costs clips. A healthy dispatched URL is left alone.

For the full detail on every skipped clip, AutoComper writes a `_skipped_clips.txt` file next to your output video (for example `MyVideo_skipped_clips.txt`). It lists each skipped clip's name, full source URL, time range, and the exact failure reason, so you can see exactly what was left out. The file is only created when at least one clip was skipped. If nothing is skipped, no file is produced.

Before downloading any clips, AutoComper checks that the temp drive has enough free space for the selected clips plus the final merge (based on your **Max Download Quality**). If the disk would run out mid-compile, it stops with a clear "insufficient disk space" error instead of filling the drive and failing partway.

#### Clips That Come Out Shorter Than Requested

A compiled video can be shorter than the sum of the clips you selected for two reasons, and both are now reported instead of passing silently:

- **A short remote segment.** If the CDN or a refreshed signed URL delivers less media than the requested time range by more than 0.3s, AutoComper fetches that segment again (up to twice, plus one source refresh, under the same retry policy used for other fetch failures). If it is still short the clip is accepted, and the log prints for example `twitch:42 clip 10-12s was delivered 0.50s short (1.50s of 2.00s); the clip will end earlier than the padding suggests.`, followed by a summary line before compiling. A short delivery is never written to the segment cache, so the next run fetches it again instead of silently reusing it. This check applies to video clips; in **Audio** mode a short segment is neither re-fetched nor reported.
- **Shortened by a neighbouring clip.** Padding never eats into the next clip: with `before`/`after` padding, a clip's effective end is `min(end + after, next_clip_start)` and its effective start is `max(start - before, previous_effective_end)`. Back-to-back clips therefore lose the padding between them by design, and overlapping detections get trimmed to the unpadded times. The log prints `N clip(s) were shortened by a neighbouring clip (padding removed, or an overlapping detection trimmed)`, so the shorter total is expected, not a bug.

The `timestamps.txt` files themselves always keep the detected (unpadded) times, so re-running from a saved file reproduces the same clips.

#### Finding and Fixing Those Short Clips Afterwards

A short delivery used to be a log line only, so after closing the program there was no way to tell which clips ended early. Now the run leaves two records:

- the report next to the output video (`<output>_skipped_clips.txt`) has a second section, `Clips delivered short (they ARE in the film, but they end earlier than requested)`, with the exact interval in milliseconds, the source URL, the source label (`youtube:abc`) and `Delivered: 4.20s of 5.00s (0.80s short)`. The first section still lists the clips that were skipped entirely, and the file is written whenever either section has entries. This covers **fetch** shortfalls only: a clip whose detection window itself was too short is not listed, and **Audio** mode does not report short deliveries at all.
- the same list is written next to the timestamps file as `timestamps_short_deliveries.txt`. **That file is a normal timestamps file** (one URL header per source, then `HH:MM:SS.mmm - HH:MM:SS.mmm, confidence: 0.00` clip lines, each followed by a `# short_delivery <source> <delivered> <expected>` comment), so you can import or load it like any other timestamps and re-download only those clips with your own settings (**Skip Detection** on, Review as you like). Its clip lines hold the **detected** interval, not the padded request window, so your padding applies once, exactly as in the original run. The file is rewritten each run and removed when a run has no short deliveries (a local-only batch leaves it alone), and it is never picked automatically by the "ask"/"newest" timestamp preference.

There are two ways in: **Add Media → Import URLs from Timestamps .txt** queues the sources of the file (then a normal run detects again), while **Add Media → Fix Short Deliveries (…_short_deliveries.txt)…** queues whatever sources are missing and loads that file's clips on the next Process (no detection, Review only if it is enabled, then compile).

In Review those clips show `Short` in the header count, an orange row, and `Delivered` = `actual/requested` seconds. `Select short` selects exactly those rows and turns on `Short only` (a display filter; checked clips still compile). To fix them:

1. adjust the times: double-click a row for an exact edit, or use **Adjust selected** in the toolbar (`End +`, `End −`, `Start −`, `Start +` with an editable amount, applied to the **highlighted rows only**), or the right-click `Adjust ▸` submenu (`End +1s/+2s/+5s`, `End −…`, `Start −…`, `Start +…`). Every direction stops at the neighbouring clip, at the start/end of the source, and at a 1s minimum length; a batch summary says how many were limited by a neighbour;
2. optionally right-click `Open Video Clip` to preview the new window. The preview downloads the new window and bypasses the clip cache, so it is the fixed copy you hear;
3. press Compile. The edited times are saved to `timestamps_selected.txt`, and because a clip's cache entry is keyed by its window, **only the clips you changed are downloaded again**; everything else is reused. The film is still re-encoded from scratch, as always. Edited rows turn blue (`Edited`) so a fixed clip no longer looks short.

#### Clips Whose Content Comes Back Shifted

A clip can have exactly the requested length and still hold the *wrong* moment: the fetched window comes back a fraction of a second to a couple of seconds off, so the start of the moment is missing and the tail runs past it (this reads as "the clip stops too early", and padding cannot fix it). Two causes have been measured on real VODs:

- a video rendition whose seek misplaces a window (seen on Twitch's fMP4 VODs: the same position on the audio-only rendition is exact while the video rendition lands ~0.6s late, and nudging the request inside that zone does not help);
- a cached detection audio that drifted from the live stream (seen on Bilibili in **Audio Cache** mode: the cache and the stream are several seconds apart, so the timestamps are right in the cache and early on the stream).

AutoComper now verifies every fetched clip against the timeline the timestamps were detected on (the cached audio in **Audio Cache** mode, the live audio-only stream in **Remote Stream** mode) by correlating the clip's audio with that reference. Anything off by more than 0.15s is repaired while fetching: the interval is re-requested at the measured offset, and if that does not land it is re-fetched with a pre-roll and cut locally at the measured position. The repair result is verified again before it is kept. Segment cache entries are re-checked too, so clips you cached with an older build are corrected on the next run instead of being reused forever.

The log reports what happened: `N clip(s) came back at the wrong content position (up to X.XXs off the detected moment) and were re-aligned while fetching (remaining offset <= Y.YYs).` If a clip cannot be repaired it is kept as fetched, with a summary line naming the affected sources. Verification is skipped for previews, for sources with no audio to compare against, and for passages that are too quiet or too repetitive to measure reliably, in which case clips are used exactly as fetched (an aggregate line tells you how many).

If your **Audio Cache** audio and the stream disagree, the log also says so once per cached file, with the measured offset: `Cached audio for <source> disagrees with the live stream by up to X.XXs (worst at Ymin, N position(s) checked).` Clips are still re-aligned individually, so this is informational — if your exported timestamps look shifted when you check them against the VOD, delete that cached file so it is downloaded again. The check runs once per cached file (its result is stored in the cache metadata) and costs no requests afterwards unless the file changes.

#### When Resolving Is Rate Limited

Resolving a large list of URLs (a whole channel or playlist) can hit the platform's quota. AutoComper detects this class of failure, spaces out the remaining resolves, and then asks whether to wait:

- **Wait 5 / 15 / 30 minutes** pauses the run, shows a countdown in the progress panel, and after the wait retries **only** the sources that failed. At most two pauses per run.
- **Skip** keeps going with the sources that did resolve.
- **Stop** cancels the wait immediately (within a second); the progress panel says `Stop to cancel` while the countdown runs. The dialog itself is modal, so pick a wait or Skip to close it.

A rate limit is a quota, not a broken link, so the same URLs usually resolve after a short wait. Signing in through **Remote Browser Cookies** or a `cookies.txt` raises the quota substantially and avoids most of these pauses.

#### Remote Settings

The **Remote Settings** panel controls how URL inputs are resolved and cached:

- **Remote Processing** selects `Remote Stream`, `Audio Cache`, or `Full Download`.
- **Remote Browser Cookies** selects how yt-dlp authenticates when a platform requires a browser session:
  - **Auto** starts without cookies and tries browser cookies when the platform reports that they may help.
  - **None** never reads browser cookies. Use this for public videos when you do not want browser access.
  - **Firefox**, **Chrome**, or **Edge** explicitly reads cookies from that browser.
- **Cache Location** shows where persistent remote data is stored. The default Windows location is `%LOCALAPPDATA%\AutoComper\cache`.
- **Choose Cache Folder** changes the cache root. A removable drive is supported when it is mounted and writable.
- **Open Cache Folder** opens the current cache location in File Explorer.
- **Clear Cache** removes AutoComper's detection, audio, and segment cache entries. It does not delete the original videos or ordinary user files, and it does not delete videos downloaded by **Full Download** (they live in the cache's `video` subfolder and are treated as the user's files).
- **Keep Media Downloaded By URL** (Settings) keeps every Full Download complete media file. By default they are saved to `<cache folder>\video`; pick a **Download Location** to save them somewhere else instead. A file already downloaded for the same source is reused as a local input, so its clips are never downloaded again. Reuse is decided by the video's identity (platform + video ID, including the part for multi-part videos), not by the file name: two different videos that happen to share a title are both kept, and the second one is saved as `Title (2).mp4`, `Title (3).mp4`, and so on. A leftover file from an older version (no download record) is only reused when its duration matches the remote video; otherwise AutoComper asks whether to reuse it, download a second copy, or skip the item.

  Downloads also write a small `_autocomper_downloads.json` record next to the media files, which is what makes the identity check possible. Deleting it only costs one redundant download (AutoComper then falls back to the duration check). Titles containing characters that Windows forbids (`\ / : * ? " < > |`) are sanitised to `_` so the file can be written.
- **Max Download Concurrency** sets how many remote video clips are fetched at once while preparing a compilation (default 5). Each worker runs its own FFmpeg process, so higher values finish faster on fast connections but use more CPU/disk; lower this to 1-2 if the PC feels sluggish during "Preparing clips". The control is disabled while a run is in progress.
- **Audio Cache Chunk Size (MiB)** sets how much audio each chunk download requests while an Audio Cache file is being fetched (default 8 MiB). It is also the chunk size for YouTube Remote Stream's prefetch and for Full Download's parallel transfer. Larger chunks mean fewer requests; smaller chunks resume more cheaply on flaky networks. Sources whose metadata lacks a file size are probed automatically (`bytes=0-0`) so they still use the parallel prefetch path instead of the slow single-connection fallback.
- **Audio Cache Download Concurrency** controls how many chunks are fetched in parallel while building an Audio Cache file (default 8, max 32). It is also the prefetch worker count for YouTube Remote Stream detection and the number of parallel connections Full Download opens per stream. More workers finish faster on fast links but raise CDN rate-limit pressure; lower it if you see HTTP 412 / 429 errors from Bilibili on big batches. Known slow Bilibili P2P/edge hosts (`mcdn` / `pcdn` / `szbdyd.com` families) are filtered out of the audio candidate list automatically.

#### Playlist Imports and Platform Rate Limits

Importing a large playlist (for example 100+ entries) can hit the platform's API rate limit and show `Metadata failed` in the entry list, or skip items during import. This is a platform limit, not a file or cache problem, and a short wait (typically 10-30 minutes) clears it.

AutoComper already reduces how often it hits the API:

- the review dialog can jump straight to a page instead of paging through every earlier page;
- an entry whose metadata failed is retried automatically with a backoff instead of being marked failed forever;
- importing reuses metadata already hydrated in the review dialog instead of re-resolving every selected entry.

To keep imports reliable:

- import in smaller batches (20-30 entries at a time);
- wait for each page's entries to show `Ready` before confirming;
- if you still see `Metadata failed`, wait 10-30 minutes for the rate limit to clear, then retry;
- staying logged in (browser cookies) raises the platform quota.

#### Import External Audio



**Import External Audio** is available in the Remote Cache button group. It lets you use audio downloaded outside AutoComper as the Audio Cache for a selected remote VOD.

Use it as follows:

**Single VOD (manual pairing):**

1. Select exactly one YouTube, Twitch, or Bilibili remote URL in the main media list.
2. Click **Import External Audio**.
3. Choose one local media file.
4. Let AutoComper inspect the file, verify its audio stream and duration, and register it for the selected VOD.

**Multiple VODs (auto-pairing with confirmation):**

1. Select two or more remote URLs in the main media list (Ctrl/Shift-click).
2. Click **Import External Audio** and choose multiple local media files.
3. AutoComper resolves each VOD, inspects each file, and pairs them by duration (tolerance `max(5s, 1% of VOD length)`), best match first.
4. A confirmation table lists every pairing with the duration delta. Ambiguous pairs (a close second candidate within the tolerance) are unchecked and shown in red; unmatched files/VODs and failures are also listed. Nothing is converted until you review the table and press **Import**.
5. Confirmed pairs are converted serially; one failing file does not stop the rest. A summary dialog reports successes and failures at the end.

Supported input containers include `.m4s`, `.mp4`, `.m4a`, `.webm`, `.opus`, `.mp3`, `.wav`, and `.flac`. An `.mp4` is accepted only when it contains an audio stream; its video stream is ignored. A fragmented `.m4s` file must contain enough initialization data for FFmpeg to read it.

Auto-pairing is conservative: a pair is only suggested when durations match within the tolerance and no second VOD/file candidate is close enough to be confused with it. Ambiguous or unmatched rows are never guessed — import those with the single-file flow instead. Bilibili multi-part videos must be imported one part at a time, with the matching part selected in the media list.

AutoComper converts non-AAC audio to AAC in an `.m4a` cache file. If the input already contains AAC/MP4A audio, it uses a direct copy/remux path instead of re-encoding, which is substantially faster. The original file is not moved, deleted, or uploaded. The imported audio must cover the same timeline as the selected VOD. In the single-file flow the filename is not used for identification — you make the association manually; in the bulk flow an exact filename-to-title match is the strongest pairing signal and locks a pair, while duration pairing handles the rest.

#### Why Browser Cookies May Be Needed

Browser cookies are not required for every public VOD. They can help when a platform requires a signed-in session for:

- age-restricted, private, members-only, or region-limited videos;
- higher-quality formats that are hidden from anonymous requests;
- Bilibili requests that return HTTP 412 or reject an anonymous CDN request;
- playlist or channel metadata that is incomplete without a session.

Cookies are read locally through yt-dlp and are not written into AutoComper's cache metadata or normal logs. If a browser reports a DPAPI decryption error, AutoComper tries another configured source when using **Auto**, and the user can select a specific browser that is open, installed, and logged in. A browser must already be signed in; AutoComper does not log in for the user.

#### Why Remote Downloads Can Be Slow

Remote speed depends on more than the local internet connection. Common causes include:

- CDN throttling after a connection has transferred for a while;
- the route chosen by the ISP, VPN, proxy, or region;
- an expired or refreshed signed URL;
- a temporary HTTP error or interrupted range request;
- a platform selecting a slower audio CDN or format.

AutoComper mitigates transient failures by retrying remote chunks, committing and reporting progress as the bytes arrive, resuming each range from its own byte offset, rotating to another verified mirror when a host stalls, refreshing signed URLs only when they are actually rejected or near expiry, and retrying Bilibili Remote Stream blocks independently. The Bilibili audio selector measures **sustained** byte throughput over a five-second window and ignores the initial burst, because a dispatched node can serve 2-10 MB/s for a few seconds and then settle at 0.2-0.9 MB/s; Remote Stream also re-probes the audio CDN after two consecutive slow blocks instead of staying on a throttled node for the whole VOD. It never mixes ranges from a mirror that serves different bytes. **A slow source is never skipped:** it is tried on every known mirror and, if the whole CDN is slow at that moment, it keeps downloading at whatever rate is available with live progress and an honest ETA. These measures cannot remove a persistent ISP/CDN speed cap. If a source remains slow, try another network route, disable or change the VPN, use **Audio Cache** so later runs do not redownload audio, or use **Full Download**.

During **Preparing clips**, a clip that makes no progress for 30 seconds prints a heartbeat line plus a short hint explaining that this is normally caused by **Max Download Concurrency** being too high for the connection or by an unstable network path, and that the clip is retried automatically. The hint appears at most once per clip, and a download that keeps making progress never prints it. Each clip's failure timeout is also sized from its own expected size (between 2 and 10 minutes) instead of a flat 10 minutes, so a short clip stuck on a dead connection is abandoned quickly while a long clip on a slow but working line is still allowed to finish.

If the whole phase finishes no clip for 120 seconds, a single line says so (`No remote clip progress for 120s (n/total clips finished). FFmpeg is still working on the clips in flight - the program has not frozen; ...`) and it is repeated at most every 10 minutes while the phase stays stuck - it never appears while clips keep finishing. A clip that is finally abandoned is named exactly once, with its interval and the reason, so one bad clip can no longer fill the log with the same paragraph; the closing summary then groups the skipped clips by cause.

A clip fetch is silent for a while **before** its first progress line: FFmpeg has to open the stream, seek to the clip's position and decode from the previous keyframe up to the clip start (then encode the clip). Measured on a real 1080p60 YouTube VOD: about 12-13 seconds at one download at a time and 28-35 seconds with six at once, because all six share the CPU. A clip is therefore only abandoned when it stays silent for **120 seconds** before its first progress line (30 seconds after that), so a healthy clip is no longer killed as if its URL had expired and refetched; a genuinely hung connection still times out, and because FFmpeg's own read timeout is 60 seconds a dead connection reports an error rather than silence. If a batch still shows clips abandoned this way, the effective lever is lowering **Max Download Concurrency** (3-4 keeps the silent phase near 20 seconds on this hardware) rather than a different network.

When a compilation stops at a batch merge with `FFmpeg produced no output for ... while working on local files`, that is a local stall (page file, disk, antivirus scanning the growing file, or a stuck GPU driver), not an expired URL. AutoComper now waits up to **240 seconds** of silence, retries the stalled merge once (switching to libx264 if NVENC was in use), and retries a layer's stalled batches one at a time before giving up on the compile.

#### Cookies, GPU, and Network Responsibilities

- **Remote Browser Cookies** affect source access and available formats; they do not speed up ONNX inference.
- **Use GPU (CUDA)** controls ONNX inference only. It does not control CDN download speed, remote audio decoding, or FFmpeg encoding.
- **Remote Stream** and **Audio Cache** need the full remote audio timeline for detection, even though they avoid downloading the full video.
- Remote **Re-verify** reuses the audio detection already read around each detected candidate (and falls back to a small window download only for audio it does not hold), applies the same ONNX/DRC logic, and maps new timestamps back to the original VOD timeline.

Active live streams, DRM-protected media, and every private or region-restricted source are not guaranteed to work.

**Live broadcasts are refused on purpose.** A live HLS playlist only keeps the last few minutes of history, so clips detected while a stream is running cannot be fetched afterwards — the run would spend hours detecting and then lose every clip. When a URL resolves to an ongoing broadcast, AutoComper skips that source with `live broadcast (no replay yet)` and tells you to wait for the stream to end and use the replay URL (`twitch.tv/videos/<id>`, `youtube.com/watch?v=…`). If a stream *just* ended, the log adds a note that the replay may still be processing, so clips near the end can fail until it finishes.

**Twitch's newer fMP4 VOD packaging is fetched segment by segment.** Some newly recorded Twitch VODs use fMP4 HLS (`#EXT-X-MAP` init segment, `.mp4` parts) instead of MPEG-TS. FFmpeg cannot seek those playlists over the network (it opens the right segment and then keeps reading without producing a frame), so AutoComper locates the needed segments from the playlist itself, downloads the init segment plus the covering parts, and cuts the clip from a local copy. TS-packaged VODs keep the previous direct path, and when the playlist cannot be read the old command is used unchanged.

### Re-verify Details

Re-verify uses DRC (Dynamic Range Compression) to boost quiet sounds near detected clips. Key behaviors:

- **DRC gain**: up to +8 dB (boosts quiet burps buried in music)
- **Scan window**: ±5 seconds around each clip (catches burps the model missed right next to a hit)
- **Threshold floor**: never scans below **0.40**, even when your main detection threshold is set low (0.2–0.5) — keeps the scan out of the high-false-positive noise band
- **High-score skip**: DRC hits with confidence > 0.75 bypass P3 confirmation
- **Argmax margin**: mid-score hits are accepted only when burp clearly beats the next-best sound class (1.15×), not merely "happens to be top class"
- **Energy floor**: rejects clips whose raw (un-boosted) audio is near-silent — kills "no sound" false positives
- **New/original**: DRC-discovered clips shown separately — no automatic boundary expansion
- **Output**: `Verification: scanned X window(s), confirmed Y new, DRC-skip Z, rejected W.`

Any remote source must download its full audio timeline before detection can run — this is true for both **Remote Stream** and **Audio Cache**, even though neither downloads the video. What happens during **Re-verify** depends on the mode:

- **Remote Stream** keeps no stored audio, but detection keeps the small window of audio it already read around each detected clip (±5 s, in temporary files that are deleted when the scan ends), so the re-verify scan reuses that PCM instead of downloading the windows again. Only a window that was not kept — a detection result loaded from an earlier run, a resumed block, or a window that runs past the end of the stream — is downloaded as before, and the log says which windows were reused.
- **Audio Cache** keeps the stored audio and reuses it directly for the re-verify scan, so nothing extra is downloaded.

### Timestamps Format

Timestamps are stored with **millisecond precision** (`H:MM:SS.mmm`), so a two-pass workflow (run detection, then review in a later run) keeps clip boundaries exactly as detected. Older files with whole-second timestamps are still loaded correctly.

```
/path/to/video.mp4
0:00:05.250 - 0:00:10.750, confidence: 0.95
0:01:15.120 - 0:01:20.000, confidence: 0.88 [new]
0:02:30.000 - 0:02:35.500, confidence: 0.72 [suspect]
```

- Re-verify adds clips marked `[new]`; suspect clips (argmax mismatch) are marked `[suspect]` and get pre-deselected in the review dialog when the file is reloaded.
- Hand-edited lines must use `H:MM:SS` or `H:MM:SS.mmm` (1-3 fractional digits); minute/second values over 59 and inverted ranges are skipped with a warning.
- Every non-empty line that is **not** a clip line is a section title, and that title is the media identity: the source URL for remote inputs, or the file path for local ones (a bare `movie.mp4` next to the timestamps file counts as a local file). **Import URLs from Timestamps .txt** reads exactly those titles, which is why it can rebuild a batch from an old file; titles that are neither a URL nor a media path are counted as skipped.
- If more than one timestamps file exists for the output, AutoComper asks which one to load. Tick "Remember this choice" in that dialog to skip the question later, and change it again under **Add Media → Timestamps File Preference…**.
- Files saved by Notepad (UTF-8 with BOM) and older local encodings (for example GBK) are both read; a non-UTF-8 file prints a warning suggesting you re-save it as UTF-8.

## 🙏 Credits

- Original [wz-bff/AutoComper](https://github.com/wz-bff/AutoComper) — the foundation
- [onnxruntime](https://onnxruntime.ai/) for inference
- [sv-ttk](https://github.com/rdbende/Sun-Valley-ttk-theme) for modern UI theme
- [Boletus Edulis](https://www.youtube.com/@BoletusEdulis79) for extensive testing <-- GOATED Person
