import configparser
import math
import os
import socket
import shutil
import queue
import re
import sys
import subprocess
import tempfile
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit


_DLL_DIRECTORY_HANDLES = []


def runtime_lib_directory(executable=None, meipass=None, source_dir=None, frozen=False):
    """Return the bundled lib directory for frozen or source execution."""
    if meipass:
        return Path(meipass) / "lib"
    if frozen and executable:
        return Path(executable).resolve().parent / "lib"
    return Path(source_dir or Path(__file__).resolve().parent) / "lib"


def _register_dll_directory(path):
    if hasattr(os, "add_dll_directory") and os.path.isdir(path):
        _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(path))


if hasattr(os, "add_dll_directory"):
    _register_dll_directory(runtime_lib_directory(
        executable=sys.executable,
        meipass=getattr(sys, "_MEIPASS", None),
        frozen=bool(getattr(sys, "frozen", False)),
    ))
    # Windows Store Python sandbox fix: add CUDA Toolkit bin to DLL search path
    _cuda_bin = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin'
    _register_dll_directory(_cuda_bin)

import onnxruntime as ort

import threading
import tkinter as tk
import tkinter.font as tkfont
import webbrowser
from tkinter import filedialog, messagebox, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
import proglog

import sv_ttk
from colorama import Fore, Style
from kthread import KThread
from PIL import Image, ImageTk
from proglog import ProgressBarLogger
from progress import (ProgressThrottle, ProgressWidgetAdapter,
                      compose_progress_title, format_compile_progress,
                      format_fetch_progress, format_transfer_progress)

from compile import (_get_video_duration, compile_vid, get_video_codec,
                     _UPSCALE_SHARPEN_DEFAULT, _UPSCALE_SHARPEN_MAX)
from config import VERSION, REPO_URL
from custom_tooltip import CustomHovertip
from sound_reader import (RemoteAudioIncompleteError, RemoteAudioStallError,
                          RetainedAudioBudget, RetainedHitAudio, get_timestamps,
                          _detection_cache_args)
from remote_media import (MediaSource, PCM_SCAN_SAMPLE_RATE, fetch_audio_cache, fetch_segment,
                           PlaylistDescriptor, describe_input,
                           expand_input, resolve_source, select_audio_candidate,
                           stable_source_id, SourceResolveError,
                           LiveBroadcastError,
                           source_is_generic, source_display_platform,
                           is_known_platform, known_platform_video_family,
                           apply_video_quality_limit,
                           resolve_cached_audio,
                           source_from_hydrated_entry,
                           switch_bilibili_streams_to_mainland,
                           selected_video_height,
                           preflight_cookie_source,
                           ProbeCooldown,
                           MAX_PLAYLIST_ENTRIES,
                           classify_resolve_failure,
                           reset_short_delivery_records,
                           short_delivery_records,
                           reset_low_quality_records,
                           low_quality_records,
                           quality_measurement,
                           reset_quality_measurements,
                           reset_placement_records,
                           placement_records,
                           verify_cached_audio_alignment,
                           source_is_still_processing,
                           platform_display_name,
                           _audio_cache_format_identity)
from remote_cache import CacheStore
from remote_rate import (LimitedRefresher, ResolveLimiter, is_throttling_error,
                         throttle_step)
from utils import (AUDIO_SUFFIXES, DOWNLOAD_QUALITY_OPTIONS, FFMPEG_PATH,
                     MediaUpload, VIDEO_SUFFIXES,
                     cancel_clear, cancel_pending, convert_quality_str_to_int,
                     download_audio, download_video, get_bundle_filepath,
                     kill_tracked_procs, request_cancel, run_tracked,
                     PauseRequested,
                     pause_clear, pause_or_cancel, pause_pending, paused_now,
                     request_pause, request_resume, wait_while_paused,
                     run_tracked_progress, check_compile_disk_space,
                     lookup_downloaded_file, media_file_for_stem,
                     register_download, sanitize_download_name,
                     set_current_temp_root,
                     unique_download_stem, yt_dlp_version,
                     reset_heartbeat_hint_memory,
                     is_twitch_platform, is_youtube_platform)

# timestamps .txt 里"看起来像本地媒体文件"的标题判据（视频 + 音频都算）。
_TIMESTAMPS_MEDIA_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES

VIDEO_INPUT = [("Video Files",  "*.mp4 *.avi *.mkv *.m4v *.mov")]
VIDEO_OUTPUT = [("Video Files", "*.mp4"), ("All Files", "*.*")]
AUDIO_INPUT = [("Audio Files",  "*.mp3 *.wav *.flac")]
AUDIO_OUTPUT = [("Audio Files", "*.mp3"), ("All Files", "*.*")]

DEFAULT_SETTINGS = {
    'keep_downloaded_vids': False,
    'download_path': "No location selected!",
    'max_quality': "No Limit",
    'max_download_speed': '0',
    'output_text_path': "No file selected!",
    'remote_cache_path': str(CacheStore().root),
    'merge_scratch_dir': '',
}

REMOTE_MODES = ("Remote Stream", "Audio Cache", "Full Download")
# 输出帧率：Auto 按"多数片段的帧率"在 30/60 之间选（见 compile._resolve_output_fps）。
OUTPUT_FPS_AUTO = "Auto (60/30 fps)"
OUTPUT_FPS_OPTIONS = (OUTPUT_FPS_AUTO, "30 fps", "60 fps")
OUTPUT_FPS_TOOLTIP_TEXT = (
    "Output frame rate for the finished video.\n\n"
    "Auto (60/30 fps): follow the material. If most clips in the batch are 60fps\n"
    "the output is 60fps (every frame is kept); otherwise it is 30fps. This is the\n"
    "setting to use for YouTube/Twitch batches recorded at 60fps.\n"
    "30 fps: what earlier versions always did. Smallest encode time, and 60fps\n"
    "sources lose half their frames (visible as slightly less smooth motion).\n"
    "60 fps: force 60fps output. 30fps clips get their frames duplicated, which\n"
    "looks identical but makes the encode about 30% longer.\n\n"
    "This does NOT fix soft or glitched clips: those come from the source or from\n"
    "the download, not from the frame rate."
)


def output_fps_choice(value):
    """UI 文案 → compile_vid 的 output_fps 取值（'auto' / 30 / 60）。

    下拉框是 readonly，正常情况下只会拿到 OUTPUT_FPS_OPTIONS 里的原文；但老
    preferences.ini / preset 里可能存着手打的 "60"、"60fps"，因此这里额外做一次
    宽松解析。无法识别的一律回落到 30（compile 侧只把 30/60/auto 当合法值，其它
    值会打印原因并退回 30）。
    """
    text = str(value or "").strip().lower()
    if text.startswith("auto"):
        return "auto"
    if "60" in text:
        return 60
    if "30" in text:
        return 30
    return 30


REMOTE_BROWSER_COOKIES = ("Auto", "None", "Firefox", "Chrome", "Edge", "Cookies File…")
PLAYLIST_PAGE_SIZE = 30
# 单一常量源 remote_media.MAX_PLAYLIST_ENTRIES（=5000，见其注释）：
# 提取循环的 break、文本列表切片、这里的分页校验共用同一上限。
REMOTE_MODE_TOOLTIP_TEXT = (
    "Remote Stream: read remote audio directly and fetch video only when needed.\n"
    "Audio Cache: download compressed audio once, then detect from the local cache.\n"
    "Full Download: use the complete remote-video download workflow.\n\n"
    "Remote Stream and Audio Cache support Bilibili, YouTube and Twitch only.\n"
    "Add Media > Add Any URL (yt-dlp) downloads sites outside those three, but only\n"
    "with Full Download selected."
)
REMOTE_BROWSER_COOKIES_TOOLTIP_TEXT = (
    "Auto: try direct access first, then browser cookies when the site requires them.\n"
    "None: never read browser cookies.\n"
    "Firefox, Chrome, or Edge: read cookies from that browser. The browser must be\n"
    "installed and logged in to the account that can access the remote media.\n"
    "On Windows, only Firefox is reliable. Chrome 127+ encrypts its cookies\n"
    "(App-Bound) and Edge locks its database while the browser is open.\n"
    "Cookies File…: read cookies from a cookies.txt file (exported with the\n"
    "'Get cookies.txt LOCALLY' browser extension). Works with any browser.\n"
    "When Cookies File… is selected, a file picker opens to choose the file."
)
REMOTE_CONCURRENCY_TOOLTIP_TEXT = (
    "How many remote video clips to download at once while preparing clips.\n"
    "Each worker runs its own FFmpeg process, so higher values use more CPU/disk\n"
    "and can make the whole PC feel sluggish. On a busy or weaker machine, lower\n"
    "this to 1-2 if you notice lag during 'Preparing clips'.\n"
    "Higher values finish faster on fast connections; lower values save bandwidth.\n"
    "Default: 5. Disabled while a run is in progress."
)
REMOTE_CONCURRENCY_DEFAULT = 5
REMOTE_CONCURRENCY_MIN = 1
REMOTE_CONCURRENCY_MAX = 16
REMOTE_AUDIO_CHUNK_TOOLTIP_TEXT = (
    "Audio Cache download chunk size, in MiB. Also used by Full Download's\n"
    "parallel transfer and by YouTube Remote Stream's audio prefetch\n"
    "(Bilibili/YouTube download one connection otherwise).\n"
    "Smaller chunks recover faster when a single request hangs; larger chunks\n"
    "make fewer requests. This setting depends heavily on your CDN and network:\n"
    "if your connection is unstable, a large chunk can hang forever and stall the\n"
    "whole batch. Default: 8. Sources whose metadata lacks a file size are probed\n"
    "automatically (bytes=0-0) so they still use the parallel prefetch path."
)
REMOTE_AUDIO_CONCURRENCY_TOOLTIP_TEXT = (
    "How many chunks to download in parallel for one Audio Cache file, how many\n"
    "workers YouTube Remote Stream prefetch uses, and how many connections Full\n"
    "Download opens per stream (Bilibili throttles a single connection hard:\n"
    "measured ~1 MB/s on one connection vs ~20 MB/s with four). More workers may\n"
    "finish faster on a good connection, but on an unstable or rate-limited CDN\n"
    "more concurrent requests can trip protection and cause 403s or stalls.\n"
    "Lower to 1-2 if a batch hangs partway. Default: 8 (max 32)."
)
REMOTE_AUDIO_CHUNK_DEFAULT = 8
REMOTE_AUDIO_CHUNK_MIN = 1
REMOTE_AUDIO_CHUNK_MAX = 64
REMOTE_AUDIO_CONCURRENCY_DEFAULT = 8
REMOTE_AUDIO_CONCURRENCY_MIN = 1
REMOTE_AUDIO_CONCURRENCY_MAX = 32
MERGE_BATCH_TOOLTIP_TEXT = (
    "How many clips each FFmpeg merge batch combines before the final concat.\n"
    "Smaller batches (e.g. 6) use less RAM per FFmpeg process and are safer on\n"
    "weak machines or very large 4K clips. Larger batches (e.g. 12-20) produce\n"
    "fewer intermediate files and finish faster on a capable PC. If a merge ever\n"
    "runs out of memory, lower this. Default: 6.\n\n"
    "This multiplies with Parallel Merge Tasks: each parallel batch process decodes\n"
    "this many inputs at once, so a big batch size and several parallel tasks\n"
    "together are what eats memory (measured: one merge process needs about\n"
    "1.1 GB at batch 6 and 1.4 GB at batch 10)."
)
MERGE_BATCH_DEFAULT = 6
# 下限 2：batch_size=1 时 _ffmpeg_concat_batched 每批只剩单文件、递归无法
# 收缩工作集（实测 151 层直到 RecursionError，默认栈深下表现为数小时 IO 空转）。
MERGE_BATCH_MIN = 2
MERGE_BATCH_MAX = 50
MERGE_SCRATCH_TOOLTIP_TEXT = (
    "Where the merge writes its temporary layers. Every merge layer re-encodes the\n"
    "whole film, so a large batch needs several times the size of the finished file\n"
    "while it runs. Leave empty to use the system temp folder; choose a folder on a\n"
    "drive with plenty of room (for example the drive that holds the output) when\n"
    "the system drive is short of space.\n\n"
    "Merge layers are released as soon as they are consumed, so the peak space is\n"
    "about two layers instead of one layer per merge pass for the whole run."
)
MERGE_SCRATCH_DEFAULT = ""
PAUSE_TOOLTIP_TEXT = (
    "Pause the running job instead of cancelling it.\n"
    "The step already in progress finishes first (one clip download, one segment cut,\n"
    "one merge batch, one detection block), then the run waits until you press Resume.\n"
    "Nothing is killed and nothing is written differently, so a pause cannot change\n"
    "what ends up in the finished film.\n\n"
    "What it cannot do: interrupt the final merge, which is a single FFmpeg pass over\n"
    "the whole film. A pause during that pass only takes effect when it ends, which on\n"
    "a long film can be hours.\n\n"
    "While paused, AutoComper keeps its memory and its temporary files, and closing the\n"
    "app still loses the compile work (same as Cancel)."
)
# ── 编译阶段的三个并发旋钮（各自独立，默认 1 = 与旧版逐字节相同的行为）──
# 实测（用户 2292 片段、约 3 小时成片）：切片 1 小时、完整性校验 1 小时、最终合并 2 小时。
# 切片与校验的任务互相独立、内存占用小，是最值得并行的一段；合并那一段受内存限制最大。
MERGE_PARALLEL_TOOLTIP_TEXT = (
    "How many merge batches FFmpeg may work on at the same time, including the final\n"
    "merge. Batches inside one layer are independent, so 2 together shorten a long\n"
    "merge. Each parallel batch decodes its own inputs, so the RAM cost is roughly\n"
    "this number times the cost of one batch, and one batch already scales with Merge\n"
    "Batch Size (measured: about 1.1 GB for batch 6, 1.4 GB for batch 10 per process).\n"
    "AutoComper reserves memory per task, only spends half of what is free, caps this\n"
    "at 3, and quietly drops back to 1 when there is not enough. Low-spec machines\n"
    "should leave this at 1. Default: 1."
)
MERGE_PARALLEL_DEFAULT = 1
MERGE_PARALLEL_MIN = 1
# 和 compile._MERGE_MAX_WORKERS 保持一致：合并是全流程最重的一段，界面上就不该给出
# 一个代码永远不会兑现的选项（选 4 只会跑 3）。测试里有一条断言盯着这两个常量不许漂移。
MERGE_PARALLEL_MAX = 3
CLIP_PARALLEL_TOOLTIP_TEXT = (
    "How many clips may be cut at the same time (writing the clip files).\n"
    "Each clip reads its own window of the source and writes its own temporary file,\n"
    "so 2-3 together is a safe speed-up on most machines (measured about 1.5x with 3).\n"
    "This is CPU work, not GPU; free memory is checked and the count drops back to 1\n"
    "automatically when needed. Low-spec machines should leave this at 1. Default: 1.\n"
    "NOTE: this counts clips across the whole batch, including a remote batch where\n"
    "every clip is already its own file. When 'Merge Nearby Clips' joins adjacent\n"
    "timestamps into one long clip there is only one cut to do, so nothing can run in\n"
    "parallel and you will see a single worker."
)
CLIP_PARALLEL_DEFAULT = 1
CLIP_PARALLEL_MIN = 1
CLIP_PARALLEL_MAX = 4
INTEGRITY_PARALLEL_TOOLTIP_TEXT = (
    "How many clips the quality/integrity check may examine at the same time.\n"
    "The check decodes each finished clip at a small size and compares it against the\n"
    "source; the clips are independent, so 2-3 together is usually safe and shortens a\n"
    "long verification pass (measured about 1.5x with 3). Free memory is checked and\n"
    "the count drops back to 1 automatically when needed. Default: 1."
)
INTEGRITY_PARALLEL_DEFAULT = 1
INTEGRITY_PARALLEL_MIN = 1
INTEGRITY_PARALLEL_MAX = 4
VERIFY_CLIPS_TOOLTIP_TEXT = (
    "Decode every finished clip once more and compare it with the source window it\n"
    "was cut from, looking for two things: a clip delivered below the source's own\n"
    "resolution, and a passage where the picture freezes while the audio keeps going\n"
    "(that one is re-cut automatically).\n\n"
    "This is the slowest step of a large compile: with 2,000+ clips it can take half an\n"
    "hour or more, and it rarely finds anything because the fetch stage already checked\n"
    "the downloaded bytes. Turn it off for very large batches, or when you would rather\n"
    "inspect a problem clip in Review than wait.\n\n"
    "It never affects short deliveries, the skipped-clips report (those are recorded\n"
    "while the clips are fetched), or the audio placement check. Default: on."
)
REMOTE_CACHE_TOOLTIP_TEXT = (
    "Remote Stream, Audio Cache, reverify, and downloaded segment files are stored here.\n"
    "Full Download does not necessarily use this cache. The cache can be cleared, but\n"
    "the next run may need to download or detect the remote media again.\n\n"
    "External audio files are not identified automatically from their contents.\n"
    "To use one safely, it must be associated with the matching VOD source ID and\n"
    "must cover the same VOD timeline. Bulk import proposes pairings by duration\n"
    "(and exact title matches) and shows a confirmation table before converting;\n"
    "ambiguous rows are skipped, never guessed. For Bilibili multi-part videos,\n"
    "each part has its own source ID. Audio files stay local and are never uploaded."
)
EXTERNAL_AUDIO_TOOLTIP_TEXT = (
    "Import audio downloaded separately for the selected Remote VOD(s).\n"
    "Select one URL VOD to import one file manually, or select multiple URL VODs\n"
    "(Ctrl/Shift-click) to import many files: AutoComper pairs them by duration\n"
    "(tolerance max(5s, 1% of VOD length)) and shows a confirmation table before\n"
    "converting anything — ambiguous or unmatched rows are skipped, never guessed.\n"
    "The audio must cover the same VOD timeline; Bilibili multi-part videos are\n"
    "imported one part at a time. Files are converted to m4a and stay local."
)


def paginate_sources(sources, page_size=PLAYLIST_PAGE_SIZE):
    """Split playlist sources into ordered pages, rejecting oversized playlists."""
    if len(sources) > MAX_PLAYLIST_ENTRIES:
        raise ValueError(f"Playlist contains more than {MAX_PLAYLIST_ENTRIES} entries")
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    return [sources[index:index + page_size]
            for index in range(0, len(sources), page_size)]


def playlist_cap_notice(descriptor, cap=MAX_PLAYLIST_ENTRIES):
    """描述符撞上导入上限时的提示串（没撞到返回空串）。

    remote_media 侧的 _descriptor_from_info/_text_descriptor 到 5000 条就静默截断，
    而 total_count 记的是**截断后**的条数，所以"Page X of Y"看起来是完整的：用户
    以为导入了整个频道/合集，尾部却被丢掉了。截断发生时 total_count 必然等于上限，
    这是调用方能读到的唯一信号（恰好 5000 条的正常列表会顺带提示一句，无碍）。
    """
    if not isinstance(descriptor, PlaylistDescriptor):
        return ""
    try:
        total = int(getattr(descriptor, "total_count", 0) or 0)
    except (TypeError, ValueError):
        return ""
    if total < int(cap):
        return ""
    return (f" Note: this list reached the {cap}-entry import limit, so any "
            f"entries beyond {cap} were not imported.")


def selected_sources(sources, selected_ids):
    """Return selected sources in their original order."""
    selected_ids = set(selected_ids)
    return [source for source in sources if stable_source_id(source) in selected_ids]


def selected_playlist_entries(descriptor, selected_ids, selected_order=None):
    """Return confirmed playlist entries in descriptor or explicit order."""
    selected_ids = set(selected_ids)
    entries = {entry.entry_id: entry for entry in descriptor._entries}
    if selected_order is not None:
        return [entries[entry_id] for entry_id in selected_order
                if entry_id in selected_ids and entry_id in entries]
    return [entry for entry in descriptor._entries if entry.entry_id in selected_ids]


def hydration_update_is_current(entry_id, page_index, generation, current_page,
                                 current_generation, visible_entry_ids):
    """Return whether a worker result may update the visible page."""
    return (page_index == current_page and generation == current_generation
            and entry_id in visible_entry_ids)


def playlist_order_map(selected_order):
    """Return one-based visible order numbers for selected playlist entries."""
    return {entry_id: index for index, entry_id in enumerate(selected_order, 1)}


def playlist_entry_display_date(entry):
    """Return the best date label for a playlist entry without network access."""
    upload_date = str(getattr(entry, "upload_date", "") or "")
    if upload_date:
        return upload_date
    platform = str(getattr(entry, "platform", "") or "").casefold()
    if "bilibili" in platform:
        match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", str(getattr(entry, "title", "") or ""))
        if match:
            return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
    return "Unknown"


def playlist_tree_values(entry, selected_ids, selected_order):
    """Build Tk-independent values for one playlist row."""
    metadata = getattr(entry, "metadata", {}) or {}
    part = playlist_entry_part_number(entry)
    part_count = metadata.get("part_count")
    if part is None:
        part_label = "Unknown"
    elif part_count is not None:
        part_label = f"{part}/{part_count}"
    else:
        part_label = part
    failed = bool(metadata.get("hydration_failed"))
    display_date = "Unknown" if failed else playlist_entry_display_date(entry)
    missing_metadata = (
        entry.title == "Unknown"
        or entry.duration is None
        or display_date == "Unknown"
    )
    loading = bool(metadata.get("hydration_pending")) and missing_metadata and not failed
    if failed:
        status = f"Failed: {metadata.get('hydration_error') or 'unknown error'}"
        retries = metadata.get("hydration_retries")
        if retries:
            status += f" (retry {int(retries)}/3)"
    else:
        status = "Loading..." if loading else "Ready"
    return (
        playlist_order_map(selected_order).get(entry.entry_id, "")
        if entry.entry_id in selected_ids else "",
        "[x]" if entry.entry_id in selected_ids else "[ ]",
        "Loading..." if loading else entry.title,
        part_label,
        format_playlist_duration(entry.duration),
        display_date,
        status,
    )


def format_playlist_duration(duration):
    """Format playlist seconds as an unbounded HH:MM:SS label."""
    if duration is None:
        return "Unknown"
    try:
        total = max(0, int(float(duration)))
    except (TypeError, ValueError, OverflowError):
        return "Unknown"
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


_DATE_TIME_PATTERNS = (
    # 中文直播标题：2022年11月4日21点场 / 2022年11月4日 21:30（"点"与分钟都可选）
    (r'(?<!\d)(\d{4})年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日'
     r'(?:[T\s_\-]*(\d{1,2})\s*点?(?:\s*[:：]\s*(\d{2}))?(?:\s*[:：]\s*(\d{2}))?)?'),
    # 2022/03/12 , 2026.10.05 , 2022-07-19 , 2022_07_19（可带 " HH:MM" / " HH点"）
    (r'(?<!\d)(\d{4})[/._\-](\d{1,2})[/._\-](\d{1,2})'
     r'(?:[T\s_]+(\d{1,2})(?::(\d{2}))?\s*点?)?'),
    # 紧凑档名：20251224 / 20211013-234638 / 2026.04.13-234638
    (r'(?<!\d)(\d{4})[/._\-]?(\d{2})[/._\-]?(\d{2})'
     r'(?:[T\s_\-]?(\d{2})(\d{2})(\d{2})?)?(?!\d)'),
)
_YEAR_IN_DIGIT_RUN = re.compile(r'(?<=\d)(?=(?:19|20)\d{2}[/._\-]\d{1,2}[/._\-]\d{1,2})')


def _valid_date_parts(year, month, day):
    return 1900 <= year <= 2999 and 1 <= month <= 12 and 1 <= day <= 31


def parse_datetime_key(text):
    """从文本里解析日期（及可能的时刻），返回可排序的 ``(date_key, time_key)``。

    两个键都是字符串，**字符串比较等同于时间先后**：``date_key`` 为 ``YYYYMMDD``，
    ``time_key`` 为 ``HHMMSS``；解析不到时刻时 ``time_key`` 是空串，因此"只有日期"的条目
    排在"同日带时刻"的条目前面。

    为什么要它：排序原先只用 yt-dlp 的 ``upload_date``（只有年月日）和几条写死的正则，
    所以同一天上传的多个录播在排序键上完全相等、且 ``2026.10.05`` 这类格式根本认不出来
    （认不出就掉进"按文件名字符串排"的兜底分支，跨天乱序）。

    所有规则都跑一遍并**优先取带时刻的那个匹配**：``2026.04.13-234638`` 会先被"日期"规则
    匹配到（无时刻），若一匹配就返回，紧凑规则里的 ``234638`` 就永远拿不到。
    """
    if text is None:
        return "", ""
    # 日期紧跟在别的数字后面时先插入边界：`卡bug天际线22024-08-08` 里的 `2` 是型号的一部分，
    # 但 `(?<!\d)` 会因此拒绝整个日期，让该条目退回上传日、被扔进别的日期组。
    source = _YEAR_IN_DIGIT_RUN.sub(" ", str(text))
    date_only_key = ""
    for pattern in _DATE_TIME_PATTERNS:
        match = re.search(pattern, source)
        if not match:
            continue
        groups = match.groups()
        year, month, day = int(groups[0]), int(groups[1]), int(groups[2])
        if not _valid_date_parts(year, month, day):
            continue
        date_key = f"{year:04d}{month:02d}{day:02d}"
        hour = minute = second = 0
        if len(groups) > 3 and groups[3] is not None:
            raw_hour = str(groups[3])
            has_minute = len(groups) > 4 and groups[4] is not None
            has_second = len(groups) > 5 and groups[5] is not None
            # 单个数字不算小时：`2024-07-25 2` 的 `2` 是"第 2 段"，真实时刻写作
            # `21` / `21:30` / `21点`。秒同理不会写成单数字。
            if (len(raw_hour) == 2 or has_minute or "点" in match.group(0)
                    or (has_second and len(str(groups[5])) == 2)):
                hour = int(groups[3])
                minute = int(groups[4]) if has_minute else 0
                second = int(groups[5]) if has_second else 0
                # 小时必须是小时：24-59 是 `-2` / `[2]` 这类"第几部分"后缀，不是时刻。
                if not (0 <= hour <= 23):
                    hour = minute = second = 0
                elif not (0 <= minute <= 59 and 0 <= second <= 59):
                    minute = second = 0
        if hour == 0:
            date_only_key = date_only_key or date_key
            continue
        return date_key, f"{hour:02d}{minute:02d}{second:02d}"
    return (date_only_key, "") if date_only_key else ("", "")


def extract_part_number(title):
    """Return a one-based part/episode number from a title, when recognizable."""
    text = str(title or "")
    patterns = (
        r"第\s*(\d+)\s*(?:部分|集)",
        r"\b[Pp]\s*0*(\d+)\b",
        r"\bParts?\s+0*(\d+)\b",
        r"\b[Pp]\s*0*(\d+)\s*/\s*\d+\b",
        r"\bParts?\s+0*(\d+)\s*/\s*\d+\b",
        r"第\s*(\d+)\s*/\s*\d+\s*部分",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return _trailing_part_suffix(text)


_PART_SUFFIX_PATTERNS = (
    r'[\s\-]\d{1,2}(?=\s*[\[\(（])',                    # 紧贴日期括号前：工作音杂谈-1[2022/…]
    r'[\s_\-]*\b[Pp](?:arts?)?[\s_\-]*0*\d{1,3}\b',      # Part 2 / Parts 10 / P3
    r'[\s\-]\d{1,2}\s*$',                                # 结尾段号
)


def _trailing_part_suffix(text):
    """Return the ``N`` of a part suffix attached to a title, else None.

    录制工具会把同一场直播切成多段：``工作音杂谈-1`` / ``工作音杂谈-2``，中间没有 ``Part``
    字样，末尾还跟着日期括号。这种后缀原先完全不被识别，于是同一场的多段只能退回原始顺序。

    只在**明确的位置**取数字：``-N`` 后面必须是列表括号、字符串结尾或分隔符，所以
    ``-2022/02/13`` 里的 ``2022``（后面是 ``/``）不会被当成段号。
    """
    match = re.search(r'[\-\s]0*(\d{1,2})(?=\s*(?:[\[\(（【]|$|[\-_]))', str(text or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _segment_part_number(entry):
    """The part number used for *ordering*, preferring the author's own title segment.

    标题里的段号（``工作音杂谈-1`` / ``Part 2``）最可靠，优先使用；标题里没有时才退回
    元数据的 ``part_number``——那对**真正的多P视频**（同一标题、分P）是正确来源，
    但对 B 站 space 投稿它是**整个集合里的分P序号**（实测 40、41、45、46 一路递增），
    不能用来比较同一场的 ``-1``/``-2``（那种标题里一定带段号，会走前一条分支）。
    """
    title = str(getattr(entry, "title", "") or "")
    for pattern in _PART_SUFFIX_PATTERNS:
        if re.search(pattern, title):
            return _trailing_part_suffix(title)
    metadata = getattr(entry, "metadata", {}) or {}
    if metadata.get("part_number") is not None:
        try:
            return int(metadata["part_number"])
        except (TypeError, ValueError):
            pass
    return extract_part_number(title)


def _title_stream_stem(title):
    """Return the part of a title identifying **which stream** it is, or "" when unsure.

    录制工具把同一场切成多段（``工作音杂谈-1`` / ``工作音杂谈-2``）；同一天可能还有**另一场**
    也带段号（``情人节歌杂-1``），两边段号都是 1，只靠段号排序会被原始顺序插开。所以需要
    一层"哪一场"的归组键：去掉 ``【…】`` 频道名前缀与可识别的段号后缀。

    刻意**保留日期括号**：去掉它会让 ``早安歌杂-1[2022/02/14…]`` 与 ``早安歌杂[2022/02/13…]``
    变成同一个词干，而它们是不同的两场。
    """
    text = re.sub(r'【[^】]*】', ' ', str(title or "")).strip()
    for pattern in _PART_SUFFIX_PATTERNS:
        text = re.sub(pattern, ' ', text, count=1)
    stem = " ".join(text.split()).casefold()
    return stem if re.search(r'[^\W\d_]', stem) else ""


def playlist_entry_part_number(entry):
    """Return an entry part number from metadata, then from its title."""
    metadata = getattr(entry, "metadata", {}) or {}
    if metadata.get("part_number") is not None:
        try:
            return int(metadata["part_number"])
        except (TypeError, ValueError):
            pass
    return extract_part_number(getattr(entry, "title", ""))


def sort_playlist_entries(entries):
    """Return entries sorted by group/stream date/time/stream identity/part."""
    def key(entry):
        metadata = getattr(entry, "metadata", {}) or {}
        group = str(metadata.get("group") or metadata.get("series") or "").casefold()
        upload_date = str(getattr(entry, "upload_date", "") or "")
        raw_title = str(getattr(entry, "title", "") or "Unknown")
        # 标题里的**场次日期**才是权威时间，上传日只是后备：补档/重投的标题写着原始场次，
        # 上传日却在很久以后（"…2026.04.13[2]补档" 上传于 04-26），按上传日排会被扔进
        # 04-26 那一堆，而它本该紧跟在 04.13 那场后面。
        title_date, title_time = parse_datetime_key(raw_title)
        # 段号取标题里的"第几段"，**不用**元数据的 part_number（那是投稿集合内的分P序号）；
        # 同一场（词干相同）按段号升序，于是 -1 排在 -2 前面。
        # 词干为空（认不出是哪一场）时**不要**拿整条标题当键：那会让 "2026.04.13" 与
        # "2026.04.13[2]补档" 按字符串比较，补档反而排到原件前面。用空键即可，
        # 后面的 entry.index 会保持原始顺序。
        part = _segment_part_number(entry)
        return (
            group,
            title_date or upload_date,
            title_time,
            part is None,
            _title_stream_stem(raw_title),
            part if part is not None else entry.index,
            entry.index,
        )

    return sorted(entries, key=key)


def resolve_playlist_entries(
    entries,
    selected_ids,
    resolver=None,
    expander=None,
    browser_cookies=None,
    failure_logger=None,
    status_logger=None,
    expansion_stats=None,
):
    """Resolve confirmed entries independently, keeping successful sources."""
    resolver = resolver or resolve_source
    expander = expander or expand_input
    selected_ids = set(selected_ids)
    sources = []
    seen_source_ids = set()
    expansion_stats = expansion_stats if expansion_stats is not None else {}
    expansion_stats.setdefault("expanded_entries", 0)
    expansion_stats.setdefault("expanded_parts", 0)

    def add_source(source):
        source_id = stable_source_id(source) if isinstance(source, MediaSource) else source
        if source_id not in seen_source_ids:
            seen_source_ids.add(source_id)
            sources.append(source)

    def resolve_entry(entry):
        """Reuse already-hydrated metadata when available; otherwise resolve fresh."""
        cached_info = (entry.metadata or {}).get("_resolved_info")
        if isinstance(cached_info, Mapping):
            try:
                return source_from_hydrated_entry(entry)
            except Exception:
                pass
        return resolver(entry.webpage_url, browser_cookies=browser_cookies)

    for entry in entries:
        if entry.entry_id not in selected_ids:
            continue
        try:
            add_source(resolve_entry(entry))
        except Exception as exc:
            is_bilibili_playlist = (
                isinstance(exc, SourceResolveError)
                and "bilibili" in str(getattr(entry, "platform", "")).casefold()
                and "source is a playlist" in str(exc).casefold()
            )
            if is_bilibili_playlist:
                try:
                    expanded = expander(
                        entry.webpage_url, browser_cookies=browser_cookies
                    )
                    expansion_stats["expanded_entries"] += 1
                    message = f"Expanded {entry.webpage_url} into {len(expanded)} parts"
                    (status_logger or print)(message)
                    source_count_before = len(sources)
                    for source in expanded:
                        add_source(source)
                    expansion_stats["expanded_parts"] += len(sources) - source_count_before
                    continue
                except Exception as expansion_error:
                    exc = expansion_error
            message = f"Remote source failed ({entry.webpage_url}): {exc}"
            (failure_logger or print)(message)
    return sources


def media_uploads_for_sources(sources, media_type="video"):
    """Wrap selected remote sources without resolving or downloading media."""
    return [MediaUpload(
        source.display_name or source.source_url,
        media_type,
        True,
        source.source_url,
        source,
    ) for source in sources]


def format_cache_size(size: int) -> str:
    """Format cache bytes for the compact settings display."""
    value = float(max(0, size))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024


def cache_open_command(platform: str, path: str) -> list[str]:
    """Return the non-Windows folder opener command for a platform."""
    if platform == "darwin":
        return ["open", path]
    return ["xdg-open", path]


def normalize_remote_settings(data):
    """Return preset data with safe defaults for remote settings."""
    normalized = dict(data)
    mode = normalized.get("remote_mode", "Remote Stream")
    cookies = normalized.get("remote_browser_cookies", "Auto")
    normalized["remote_mode"] = mode if mode in REMOTE_MODES else "Remote Stream"
    normalized["remote_browser_cookies"] = (
        cookies if _valid_cookie_label(cookies) else "Auto"
    )
    if "remote_download_concurrency" in normalized:
        try:
            concurrency = int(normalized["remote_download_concurrency"])
        except (TypeError, ValueError):
            concurrency = REMOTE_CONCURRENCY_DEFAULT
        if concurrency < REMOTE_CONCURRENCY_MIN:
            concurrency = REMOTE_CONCURRENCY_DEFAULT
        elif concurrency > REMOTE_CONCURRENCY_MAX:
            concurrency = REMOTE_CONCURRENCY_MAX
        normalized["remote_download_concurrency"] = concurrency
    if "remote_audio_chunk_size" in normalized:
        try:
            chunk = int(normalized["remote_audio_chunk_size"])
        except (TypeError, ValueError):
            chunk = REMOTE_AUDIO_CHUNK_DEFAULT
        if chunk < REMOTE_AUDIO_CHUNK_MIN:
            chunk = REMOTE_AUDIO_CHUNK_DEFAULT
        elif chunk > REMOTE_AUDIO_CHUNK_MAX:
            chunk = REMOTE_AUDIO_CHUNK_MAX
        normalized["remote_audio_chunk_size"] = chunk
    if "remote_audio_concurrency" in normalized:
        try:
            audio_concurrency = int(normalized["remote_audio_concurrency"])
        except (TypeError, ValueError):
            audio_concurrency = REMOTE_AUDIO_CONCURRENCY_DEFAULT
        if audio_concurrency < REMOTE_AUDIO_CONCURRENCY_MIN:
            audio_concurrency = REMOTE_AUDIO_CONCURRENCY_DEFAULT
        elif audio_concurrency > REMOTE_AUDIO_CONCURRENCY_MAX:
            audio_concurrency = REMOTE_AUDIO_CONCURRENCY_MAX
        normalized["remote_audio_concurrency"] = audio_concurrency
    if "merge_batch_size" in normalized:
        try:
            merge_batch = int(normalized["merge_batch_size"])
        except (TypeError, ValueError):
            merge_batch = MERGE_BATCH_DEFAULT
        if merge_batch < MERGE_BATCH_MIN:
            merge_batch = MERGE_BATCH_DEFAULT
        elif merge_batch > MERGE_BATCH_MAX:
            merge_batch = MERGE_BATCH_MAX
        normalized["merge_batch_size"] = merge_batch
    # 三个并发旋钮同样按各自的上限收口：手改过的预设（或另一台机器存的预设）不该让界面
    # 显示一个代码永远不会兑现的值（合并最大 3，见 MERGE_PARALLEL_MAX）。
    for key, default, lower, upper in (
        ("clip_parallel", CLIP_PARALLEL_DEFAULT, CLIP_PARALLEL_MIN, CLIP_PARALLEL_MAX),
        ("integrity_parallel", INTEGRITY_PARALLEL_DEFAULT, INTEGRITY_PARALLEL_MIN,
         INTEGRITY_PARALLEL_MAX),
        ("merge_parallel", MERGE_PARALLEL_DEFAULT, MERGE_PARALLEL_MIN, MERGE_PARALLEL_MAX),
    ):
        if key not in normalized:
            continue
        try:
            value = int(normalized[key])
        except (TypeError, ValueError):
            value = default
        if value < lower:
            value = default
        elif value > upper:
            value = upper
        normalized[key] = value
    normalized.pop("remote_cache_size", None)
    return normalized


def _valid_cookie_label(value):
    """Return whether a stored cookie label is a known choice or a file label."""
    if value in REMOTE_BROWSER_COOKIES:
        return True
    return str(value).casefold().startswith("cookies file")


def select_remote_cache_store(current_store: CacheStore, selected_path) -> CacheStore:
    """Return a validated store for a selected path, or the current store on cancel."""
    if not selected_path:
        return current_store
    store = CacheStore(selected_path)
    store.ensure_ready()
    return store


def restore_remote_cache_path(app, selected_path, warning_func=None) -> CacheStore:
    """Apply a preset cache path without replacing the current store on failure."""
    try:
        store = select_remote_cache_store(app.remote_cache_store, selected_path)
    except OSError as exc:
        warning = f"Could not use preset remote cache folder:\n{exc}"
        if warning_func is not None:
            warning_func(warning)
        else:
            print(f"WARNING: {warning}")
        return app.remote_cache_store

    app.remote_cache_store = store
    app.remote_cache_path.set(str(store.root))
    # preset 导入换缓存目录后立即刷新 size 显示，避免显示旧缓存目录的 size
    if hasattr(app, "refresh_remote_cache_size"):
        app.refresh_remote_cache_size()
    return store


def prepare_remote_cache_store(store: CacheStore) -> CacheStore:
    """Validate the selected cache store once for a processing session."""
    store.ensure_ready()
    return store


def _packaged_app_dir() -> Path:
    """The folder the executable lives in (frozen) or the project folder (source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


os.environ['FFMPEG_BINARY'] = FFMPEG_PATH


def get_photo_icon(path: str, width: int = 25, height: int = 25) -> ImageTk.PhotoImage:
    image_path = get_bundle_filepath(path)
    image = Image.open(image_path).convert(mode='RGBA')
    image = image.resize((width, height))
    return ImageTk.PhotoImage(image)


def clean_filename(filename: str, replacement: str = "_") -> str:
    unsafe_characters = r'[<>:"/\\|?*]'
    safe_name = re.sub(unsafe_characters, replacement, filename)
    safe_name = safe_name.strip()  # .replace(" ", replacement)
    return safe_name[:150]


def _elide_middle(text: str, max_pixels: int, measure) -> str:
    """Middle-truncate long names so head (e.g. part number) and tail (e.g. date) stay visible."""
    if measure(text) <= max_pixels:
        return text
    budget = (max_pixels - measure('…')) // 2
    head = ''
    for ch in text:
        if measure(head + ch) > budget:
            break
        head += ch
    tail = ''
    for ch in reversed(text):
        if measure(ch + tail) > budget:
            break
        tail = ch + tail
    return head + '…' + tail


_temp_dir_obj = tempfile.TemporaryDirectory()  # 保持引用防止 GC 立即删除
TEMP_DIR = _temp_dir_obj.name
# 告诉 utils 的"硬杀残留根清扫"哪个目录正在用：入口脚本以 __main__ 运行，
# utils 无法靠模块名找到 TEMP_DIR，必须显式登记，否则守卫失效（round 48 终检）。
set_current_temp_root(TEMP_DIR)

# 超过该秒数（30 分钟）后，处理某个远程源前会重新解析一次，避免开头一次性
# 解析的大量 URL 在排到后面时已经过期。
REMOTE_REFRESH_THRESHOLD = 1800.0
# 预览前，若源已超过该秒数（5 分钟）未刷新则主动重新解析，避免用过期的
# signed URL 拉预览段导致 403。
PREVIEW_REFRESH_THRESHOLD = 300.0
# 预览下载预算：单个 ffmpeg 抓取（timeout）与整个 fetch（max_total_duration，
# 含 refresh/重试）都限定在该秒数内。坏网络/慢 CDN 下预览会在 ~90s 内明确
# 报错，而不是卡满 600s × 多次重试的十几分钟假死。
PREVIEW_FETCH_BUDGET = 90.0
# 预览段抓取的 stall 看门狗：ffmpeg 连续该秒数无任何输出（CDN 半开连接）即杀进程。
PREVIEW_STALL_TIMEOUT = 30.0
# 预览进度标签的刷新间隔（秒），避免每行 out_time_ms 都刷一次 UI。
PREVIEW_PROGRESS_INTERVAL = 2.0
# Reverify 扫描的置信度下限：主检测 threshold 很低（0.2-0.5）时，threshold*0.6
# 会跌进 98% 假阳率的噪声带（实测 <0.5 置信度 98% 是 FP）。加一个独立下限，
# reverify 只补充"清晰可辨的 argmax burp"，不把噪声当新 clip。
REVERIFY_FLOOR = 0.40
# Reverify 候选新 clip 的 argmax 带宽：class 58 必须至少是次高类的 1.15 倍，
# 否则只是"恰好是 argmax"，容易被怪声音（气泡音/deep 笑）的竞争类带偏。
REVERIFY_MARGIN = 1.15
# Reverify 候选新 clip 的原始音频能量下限（未做 DRC 提升前的 float RMS）。
# 低于该值说明 clip 区间内几乎是静音——模型不靠静音也能给 58 分，但该 clip
# 在成片里就是"没有声音"的假阳。直接砍掉。
REVERIFY_ENERGY_FLOOR = 0.01
# Reverify 合并 original vs new 时的两条几何规则阈值（整秒，避免亚秒误差误判）：
# _REVERIFY_NEAR_TIE_EPS：部分重叠时，new 只比 original 长 ≤1s 视为近等长，
#   保留 original（防止 reverify 把边界轻微移位就顶掉已检测好的 clip）；
# _REVERIFY_ADJ_GAP：original 与 new 相邻（间隔 ≤1s）时合并成一个 union clip，
#   而不是二选一（避免相邻片段被丢弃/重复）。
_REVERIFY_NEAR_TIE_EPS = 1.0
_REVERIFY_ADJ_GAP = 1.0


def ensure_temp_dir():
    """Recreate the shared temporary root after a successful run cleans it."""
    os.makedirs(TEMP_DIR, exist_ok=True)
    # 根被清掉再建时重新登记，保证清扫永远避开正在用的目录。
    set_current_temp_root(TEMP_DIR)


TEMP_CHILD_PREFIXES = ("remote-compile-", "reverify-", "preview-")


def cleanup_temp_children(temp_root=None, prefixes=TEMP_CHILD_PREFIXES):
    """Remove only application-owned temporary children below the session root."""
    root = Path(temp_root or TEMP_DIR)
    if not root.is_dir():
        return
    for child in root.iterdir():
        if child.name.startswith(tuple(prefixes)):
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                try:
                    child.unlink()
                except OSError:
                    pass


def processing_uploads_for_batch(uploaded_videos, local_entries, remote_entries):
    """Return resolved local and remote uploads in their original batch order."""
    local_ids = {id(upload) for upload in local_entries}
    remote_ids = {id(upload) for upload, _ in remote_entries}
    return [upload for upload in uploaded_videos
            if id(upload) in local_ids or id(upload) in remote_ids]


def create_inference_session(selected_model, use_gpu=True):
    """Create the one ONNX session shared by a processing batch."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if use_gpu:
        try:
            return ort.InferenceSession(
                selected_model, sess_options,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        except Exception:
            return ort.InferenceSession(
                selected_model, sess_options,
                providers=['CPUExecutionProvider'])
    return ort.InferenceSession(
        selected_model, sess_options,
        providers=['CPUExecutionProvider'])


def log_shared_session_providers(shared_session, log_func=print):
    """Report the providers actually selected by the shared ONNX session."""
    providers = shared_session.get_providers()
    label = "GPU (CUDA)" if "CUDAExecutionProvider" in providers else "CPU"
    log_func(f"ONNX inference provider: {label}")


def detection_block_size(remote_mode, user_block_size, is_remote=True):
    """Return the configured block size for every processing mode."""
    return user_block_size


def get_source_display_name(value):
    if isinstance(value, MediaSource):
        return value.display_name or value.source_url or stable_source_id(value)
    if isinstance(value, MediaUpload):
        source = value.get_source()
        if isinstance(source, MediaSource):
            return source.display_name or source.source_url or stable_source_id(source)
        return os.path.basename(str(value.get_path() or value.get_url() or value))
    return os.path.basename(str(value))


def get_source_persistence_name(value):
    if isinstance(value, MediaSource):
        return value.source_url or get_source_display_name(value)
    return str(value)


def _get_external_audio_codec(path):
    result = run_tracked([
        FFMPEG_PATH, "-hide_banner", "-i", str(path),
    ], timeout=60, text=True)
    output = (getattr(result, "stderr", "") or "") + (getattr(result, "stdout", "") or "")
    match = re.search(r"Audio:\s*([^,\s]+)", output, flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def _external_audio_duration_tolerance(vod_duration):
    """与单文件导入相同的时长容差：max(5s, VOD 时长的 1%)。"""
    return max(5.0, float(vod_duration) * 0.01)


def _normalize_pairing_title(value):
    """配对标题规范化：去扩展名 + strip + casefold。"""
    text = str(value or "").strip()
    return os.path.splitext(text)[0].strip().casefold()


def _title_matches_vod(file_entry, vod_entry):
    """文件名（去扩展名）与 VOD display_name 精确一致 → 配对信号最强。"""
    source = vod_entry.get("source")
    vod_title = getattr(source, "display_name", "") if source else ""
    if not vod_title:
        return False
    normalized = _normalize_pairing_title(vod_title)
    return bool(normalized) and \
        _normalize_pairing_title(file_entry.get("name")) == normalized


def _pair_external_audio(files, vods):
    """按时长把外部音频文件贪心配对到已解析的 VOD。

    files/vods 是 worker 预探测好的 dict 列表（duration/error 字段）；
    纯函数无 IO，配对结果必须经确认表人工确认后才执行导入。
    文件名与 VOD 标题精确一致时优先锁定（跳过歧义判定，Δ=0 也常被
    同系列多场直播误伤）。返回 [{'file_index', 'vod_index', 'delta',
    'ambiguous', 'title_locked', 'had_close_alternative'}]，
    按 (file_index, vod_index) 排序。had_close_alternative=True 表示该文件
    存在另一个容差内的 VOD 候选（已被认领）——这是"被迫的剩余配对"，
    大概率正确但确认表中以独立状态提示用户复核。
    """
    candidates = []
    for fi, f in enumerate(files):
        if f.get("error") or f.get("duration") is None:
            continue
        for vi, v in enumerate(vods):
            if v.get("error") or v.get("duration") is None:
                continue
            delta = abs(f["duration"] - v["duration"])
            if delta <= _external_audio_duration_tolerance(v["duration"]):
                candidates.append((delta, fi, vi))
    candidates.sort(key=lambda c: c[0])
    claimed_files, claimed_vods = set(), set()

    # 第一遍：标题精确匹配直接锁定（可能不在 Δ 升序头部，但要抢先认领）
    pairs = []
    for delta, fi, vi in candidates:
        if fi in claimed_files or vi in claimed_vods:
            continue
        if _title_matches_vod(files[fi], vods[vi]):
            pairs.append({"file_index": fi, "vod_index": vi, "delta": delta,
                          "ambiguous": False, "title_locked": True})
            claimed_files.add(fi)
            claimed_vods.add(vi)

    # 第二遍：其余候选按 Δ 升序贪心认领 + 歧义判定
    for delta, fi, vi in candidates:
        if fi in claimed_files or vi in claimed_vods:
            continue
        # 歧义：另一个仍未认领的 VOD 也在容差内且 Δ 差距小到分不清。
        # 有歧义宁可拒绝配对（确认表中默认不勾选），绝不瞎猜。
        # 已认领的备选单独记录（had_close_alternative）：该文件"被迫"配到
        # 剩余 VOD，大概率正确但不该伪装成普通 Matched。
        ambiguous = False
        had_close_alternative = False
        margin = max(2.0, _external_audio_duration_tolerance(vods[vi]["duration"]) / 2)
        for vj, v in enumerate(vods):
            if vj == vi or v.get("error") or v.get("duration") is None:
                continue
            other_delta = abs(files[fi]["duration"] - v["duration"])
            if other_delta <= _external_audio_duration_tolerance(v["duration"]):
                if vj in claimed_vods:
                    had_close_alternative = True
                elif abs(delta - other_delta) < margin:
                    ambiguous = True
                    break
        pairs.append({"file_index": fi, "vod_index": vi, "delta": delta,
                      "ambiguous": ambiguous, "title_locked": False,
                      "had_close_alternative": had_close_alternative})
        claimed_files.add(fi)
        claimed_vods.add(vi)
    pairs.sort(key=lambda p: (p["file_index"], p["vod_index"]))
    return pairs


def _pairing_rows(files, vods):
    """把配对结果展开成确认表的行 dict（纯函数）。

    行字段：file/vod（dict 或 None）、delta、checked（是否默认勾选）、status。
    未被配对的文件/VOD 也逐条列出（无勾选框），失败原因直接展示。
    """
    rows = []
    used_files, used_vods = set(), set()
    for pair in _pair_external_audio(files, vods):
        fi, vi = pair["file_index"], pair["vod_index"]
        used_files.add(fi)
        used_vods.add(vi)
        rows.append({
            "file": files[fi], "vod": vods[vi], "delta": pair["delta"],
            "checked": not pair["ambiguous"],
            "status": "⚠ Close duration matches — verify manually" if pair["ambiguous"]
                      else ("Matched by title" if pair.get("title_locked")
                            else ("Closest remaining match — verify"
                                  if pair.get("had_close_alternative")
                                  else "Matched")),
        })
    for fi, f in enumerate(files):
        if fi in used_files:
            continue
        rows.append({
            "file": f, "vod": None, "delta": None, "checked": False,
            "status": f"Failed: {f['error']}" if f.get("error") else "No matching VOD",
        })
    for vi, v in enumerate(vods):
        if vi in used_vods:
            continue
        if v.get("error"):
            status = f"Failed: {v['error']}"
        elif v.get("duration") is None:
            status = "Duration unknown — import manually"
        else:
            status = "No matching audio file"
        rows.append({"file": None, "vod": v, "delta": None, "checked": False,
                     "status": status})
    return rows


def _import_external_audio_one(cache_store, source, audio_path, progress_func=None):
    """转换一个外部音频文件并注册进 audio cache（AAC remux 快路径 + 降级重编码）。

    成功返回 cache 路径；失败抛异常（临时文件在 finally 中清理）。
    """
    audio_duration = _get_video_duration(audio_path)
    audio_codec = _get_external_audio_codec(audio_path)
    if not audio_codec:
        raise ValueError("The selected file does not contain a readable audio stream.")
    source_duration = float(source.duration) if source.duration else None
    if source_duration and audio_duration:
        tolerance = _external_audio_duration_tolerance(source_duration)
        if abs(source_duration - audio_duration) > tolerance:
            raise ValueError(
                f"Audio duration ({audio_duration:.1f}s) does not match "
                f"VOD duration ({source_duration:.1f}s)."
            )

    fd, temporary = tempfile.mkstemp(
        prefix="external-audio-", suffix=".m4a", dir=str(TEMP_DIR)
    )
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        codec_args = ["-c:a", "copy"] if audio_codec in {"aac", "mp4a"} else [
            "-c:a", "aac", "-b:a", "192k"
        ]
        result = run_tracked_progress([
            FFMPEG_PATH, "-hide_banner", "-loglevel", "warning", "-y",
            "-i", str(audio_path), "-vn", *codec_args,
            "-movflags", "+faststart", str(temporary_path),
        ], duration=audio_duration, timeout=600, progress_callback=progress_func)
        if result.returncode != 0 and codec_args == ["-c:a", "copy"]:
            temporary_path.unlink(missing_ok=True)
            result = run_tracked_progress([
                FFMPEG_PATH, "-hide_banner", "-loglevel", "warning", "-y",
                "-i", str(audio_path), "-vn", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(temporary_path),
            ], duration=audio_duration, timeout=600, progress_callback=progress_func)
        if result.returncode != 0 or not temporary_path.is_file():
            detail = getattr(result, "stdout", "") or getattr(result, "stderr", "")
            raise RuntimeError(f"Audio conversion failed: {detail}")
        return cache_store.save_audio_cache_file(
            stable_source_id(source), source.audio_url, "m4a", temporary_path,
            metadata=_audio_cache_format_identity(source),
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def source_key(value):
    """Return a stable dictionary key for local paths and remote sources."""
    if isinstance(value, MediaSource):
        return stable_source_id(value)
    return os.path.normcase(os.path.normpath(str(value)))


def remote_mode_actions(mode):
    """Return (resolve_sources, cache_audio, full_download) for a UI mode."""
    return mode != "Full Download", mode == "Audio Cache", mode == "Full Download"


GENERIC_MODE_REJECTION = (
    "Outside the three supported platforms: {urls}. "
    "Remote Stream and Audio Cache only support Bilibili, YouTube and Twitch; "
    "switch Remote Processing to Full Download to process these sources.")
# Generic-site playlists are experimental: flat metadata from a random extractor is often
# incomplete and a huge list would resolve hundreds of pages one by one.
GENERIC_PLAYLIST_LIMIT = 300


def generic_sources_in_unsupported_mode(uploaded_videos, remote_mode):
    """URLs whose platform only Full Download supports, when another mode is selected.

    Generic yt-dlp sites are downloaded as complete files and then detected locally, so
    only Full Download can handle them. Refusing the whole run (instead of silently
    skipping) makes the limitation explicit instead of losing the user's sources.
    """
    if str(remote_mode) == "Full Download":
        return []
    values = []
    for upload in uploaded_videos or ():
        if not upload.get_is_url():
            # Already downloaded: the pipeline works on the local file in any mode.
            continue
        source = upload.get_source()
        if source_is_generic(source):
            values.append(upload.get_url() or upload.get_path() or "")
    return values


def prepare_remote_audio_source(value, limiter, log_func=print):
    """Pick the fastest audio CDN right before detection actually reads audio.

    ``sound_reader.get_timestamps`` calls this only on a detection-cache miss, for
    every input type. Audio Cache and Full Download hand it a **local file path**
    (their detection runs on a cached/downloaded file), and there is nothing to
    choose for those: probing a non-MediaSource used to raise AttributeError
    (logged as "Audio candidate probe skipped" once per source) and cost one
    pointless rate-limiter wait. This guard restores the published 08698a5
    semantics at the one seam all three modes share.
    """
    if not isinstance(value, MediaSource):
        return None
    limiter.wait()
    # A sustained sample is required here: Bilibili's dispatched node may serve a fast
    # burst for a few seconds and then settle at 0.2-0.9 MB/s, which a 1 MiB probe
    # cannot see (measured 2026-10-25).
    return select_audio_candidate(value, log_func=log_func, sustained=True)


def download_identity(source) -> str:
    """Full Download 的去重身份：platform:source_id + 分 P 参数。

    多 P 视频的各分 P 共用同一个 BV id，只按 `stable_source_id` 去重会把 P2 当成
    P1 已下载过。这里把 URL 上的 `p=`/`index=` 一并纳入身份。
    """
    base = stable_source_id(source)
    url = str(getattr(source, "source_url", "") or "")
    try:
        query = urlsplit(url).query
        pairs = parse_qsl(query, keep_blank_values=False)
    except ValueError:
        pairs = []
    for key, value in pairs:
        if key.casefold() in {"p", "index", "part"}:
            return f"{base}|{key.casefold()}={value}"
    return base


def download_matches_source(existing_path, source,
                            tolerance_floor=5.0, tolerance_ratio=0.01):
    """已存在的同名文件与当前 source 是否是同一部影片（True/False/None）。

    标题相同的不同影片在 B 站/YouTube 上很常见，所以"文件名相同"绝不能直接
    当重复。第一判据是下载索引里的 source identity；这个函数是兜底判据（用于
    索引出现之前的旧文件）：比较本地文件时长与远端解析出的时长。

    返回 None = 无法判断（本地探测失败或远端没有 duration）→ 调用方询问用户，
    绝不静默复用/覆盖。
    """
    try:
        local_duration = _get_video_duration(existing_path)
    except Exception:
        local_duration = None
    try:
        remote_duration = float(getattr(source, "duration", None))
    except (TypeError, ValueError):
        remote_duration = None
    if not local_duration or not remote_duration or remote_duration <= 0:
        return None
    tolerance = max(float(tolerance_floor), remote_duration * float(tolerance_ratio))
    return abs(float(local_duration) - remote_duration) <= tolerance


def browser_cookie_setting_value(label, cookies_file=""):
    """Convert the GUI browser-cookie label to the resolver setting."""
    value = str(label or "Auto").strip()
    lowered = value.casefold()
    if lowered == "none":
        return None
    if lowered.startswith("cookies file"):
        cookies_path = str(cookies_file or "").strip()
        if cookies_path:
            return f"cookiesfile:{cookies_path}"
        return None
    return lowered if lowered else None


def remote_detection_input(upload, mode, audio_cache_paths):
    """Select the detection input without changing the source used for compile.

    返回 None = 这个源取不到检测输入（Audio Cache 的缓存条目已被
    ``_handle_corrupt_audio_cache`` 弹出、且重下失败）。取不到时绝不能抛
    KeyError：调用方的 ``input_video_path`` 计算在 per-source try **之外**，
    裸 KeyError 会冒到外层处理把整批杀掉，其余源连失败报告都拿不到。
    """
    if not upload.get_is_url():
        return upload.get_path()
    source = upload.get_source()
    if mode == "Audio Cache":
        return audio_cache_paths.get(stable_source_id(source))
    if mode == "Remote Stream":
        return source
    return upload.get_path()


def report_missing_detection_input(upload, audio_cache, failures):
    """记录并报告一个"没有检测输入"的源（见 remote_detection_input）。

    返回失败文案；同时追加到 ``failures`` 并打日志。调用方随后必须 ``return False``
    跳过该源，而不是拿着 None 继续走检测。
    """
    reason = ("cached audio is missing (an earlier re-download failed)"
              if audio_cache else "no detection input is available")
    failure = f"{get_source_display_name(upload)}: {reason}"
    failures.append(failure)
    print(f"{Fore.YELLOW}Remote VOD skipped: {failure}")
    return failure


def _placement_reference_mode(remote_mode):
    """Which timeline this mode's timestamps live on (see remote_media).

    Audio Cache batches detect on the cached audio file while compile fetches
    from the live stream, so the cached file is the reference; Remote Stream
    batches detect on the live audio-only rendition, which is then the reference.
    """
    return "cache" if str(remote_mode) == "Audio Cache" else "stream"


def _report_cached_audio_alignment(source, cache_path, cache_store, limiter=None):
    """Spot-check a cached detection audio against the stream and report drift."""
    try:
        if limiter is not None:
            # 与 CDN 候选探测共用限流器：抽查要抓两小段线上音频，别把它变成
            # 新一轮请求洪峰（bilibili 限流的代价远高于这几秒）。
            limiter.wait()
        for line in verify_cached_audio_alignment(source, cache_path,
                                                  cache_store=cache_store, logger=print,
                                                  scratch_dir=TEMP_DIR):
            print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")
    except InterruptedError:
        raise
    except Exception as exc:                             # noqa: BLE001
        print(f"{Fore.YELLOW}Audio cache alignment check skipped: "
              f"{type(exc).__name__}: {exc}{Style.RESET_ALL}")


def preserve_remote_result(result, source):
    """Attach original remote identity after detection ran on cached audio."""
    preserved = dict(result)
    preserved["filename"] = source
    preserved["source_url"] = source.source_url
    preserved["source_metadata"] = {
        "platform": source.platform,
        "source_id": source.source_id,
        "display_name": get_source_display_name(source),
    }
    return preserved


def _wait_for_quota(seconds, logger=None, cancel_check=None, slice_seconds=1.0,
                    progress_callback=None):
    """Sleep in short slices so Cancel is honoured during a throttle pause.

    Returns True when the full wait elapsed, False when it was cancelled early.
    """
    total = max(0.0, float(seconds))
    waited = 0.0
    while waited < total:
        if cancel_check is not None and cancel_check():
            return False
        step = min(slice_seconds, total - waited)
        time.sleep(step)
        waited += step
        if progress_callback is not None:
            try:
                progress_callback(waited, total)
            except Exception:
                pass
    if logger is not None and total > 0:
        logger(f"Resuming after a {total / 60:.0f} minute wait.")
    return True


def resolve_remote_uploads(
    uploaded_videos,
    resolver=None,
    logger=None,
    browser_cookies=None,
    max_height=None,
    limiter=None,
    pause_ask=None,
    pause_progress=None,
    max_pauses=2,
    cancel_check=None,
):
    """Resolve URL uploads without changing local uploads.

    Returns local uploads and ``(upload, source)`` pairs. A bad URL is isolated
    so the remaining batch can continue.

    Failure handling: throttling failures (YouTube bot-check / HTTP 429 /
    Bilibili 412) are classified, retried with a longer backoff and make the
    shared limiter slow down for the rest of the batch — otherwise a big batch
    keeps hammering the platform and every later resolve fails ("YouTube sources
    failing to resolve constantly").

    ``pause_ask(failed_count, reasons, attempt)`` may return a number of seconds
    to wait for the quota window to recover; only the still-failing sources are
    then retried (at most ``max_pauses`` times, cancellable through
    ``cancel_check``). ``pause_progress(waited, total)`` is called once per
    second so the GUI can show the countdown.
    """
    resolver = resolver or resolve_source
    local_entries = []
    remote_sources = []
    total_remote = sum(1 for upload in uploaded_videos if upload.get_is_url())
    if total_remote and logger is not None:
        # YouTube "解析一直失败"多数是提取器侧（客户端）问题，日志里先留版本号，
        # 一眼能看出测试者用的是不是最新包（2026 年已因此出过两次事故）。
        logger(f"Remote resolver: yt-dlp {yt_dlp_version()} | "
               f"cookies={browser_cookies or 'none'} | "
               f"max quality={'no limit' if max_height is None else f'{max_height}p'}")
    resolved_count = 0
    failures = {}          # id(upload) -> (url, reason)；等待后重试成功就移除
    pause_candidates = []  # 限流类失败：等配额窗口恢复后单独重试
    throttle_streak = 0

    def resolve_one(upload):
        """Resolve one URL upload (3 attempts) or raise the last error.

        取消检查放在每次尝试之前，退避也用可取消的等待：否则 Stop 之后还会在
        限流平台上继续打几分钟（limiter.wait() 本身最长可睡 120s），
        "上一轮还在关闭"的守卫会因此误报卡死。
        """
        source = upload.get_source()
        was_attached = source is not None
        if source is None:
            source_url = upload.get_url() or upload.get_path()
            # resolve 失败重试 2 次（网络抖动/瞬时 412），仍失败才跳过。
            # 被限流/机器人验证时改为更长的退避（默认 2/4s 对限流毫无意义）。
            last_exc = None
            for attempt in range(3):
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("Operation cancelled by user.")
                if attempt > 0:
                    wait = (throttle_step(attempt - 1)
                            if last_exc is not None and is_throttling_error(last_exc)
                            else 2.0 * attempt)
                    if logger is not None:
                        logger(f"  Retrying resolve in {wait:.0f}s "
                               f"({classify_resolve_failure(last_exc)[0]})")
                    if not _wait_for_quota(wait, cancel_check=cancel_check):
                        raise InterruptedError("Operation cancelled by user.")
                # 真正需要 resolve 才受限流器控制（防平台限流）
                if limiter is not None:
                    limiter.wait()
                try:
                    if browser_cookies is None:
                        if max_height is not None:
                            source = resolver(source_url, max_height=max_height)
                        else:
                            source = resolver(source_url)
                    elif max_height is not None:
                        source = resolver(source_url, browser_cookies=browser_cookies,
                                          max_height=max_height)
                    else:
                        source = resolver(source_url, browser_cookies=browser_cookies)
                    last_exc = None
                    break
                except LiveBroadcastError:
                    # 确定性失败：直播中的地址重试 3 次只会白等 ~6s。直接交给
                    # 上层的失败分类（会打印 "live broadcast (no replay yet)"）。
                    raise
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
        elif max_height is not None and source.max_height != max_height:
            source = apply_video_quality_limit(source, max_height)
        return source, was_attached

    def attach(upload, source):
        upload.set_source(source)
        upload.set_path(source.display_name or source.source_url)
        remote_sources.append((upload, source))
        failures.pop(id(upload), None)
        if limiter is not None:
            limiter.note_success()
        if source_is_still_processing(source) and logger is not None:
            # 刚结束（post_live，回放仍在转码）/ 尚未开播：回放可能还没生成完整
            # 画面，尾部 clip 会取不到。提前告知，别让它看起来像随机故障。
            logger(
                f"{Fore.YELLOW}Note: {get_source_display_name(source)} just ended - "
                f"the replay may still be processing, so clips near the end can "
                f"fail to fetch. Re-run later if that happens.{Style.RESET_ALL}")

    for upload in uploaded_videos:
        # 任务边界（每个源解析之前）：暂停在这里等待，取消优先。解析发生在下一个
        # 源的元数据抓取开始之前，此刻没有子进程在跑。
        if pause_or_cancel(cancel_check):
            raise InterruptedError("Resolve cancelled by user.")
        if not upload.get_is_url():
            local_entries.append(upload)
            continue
        resolved_count += 1
        try:
            source, was_attached = resolve_one(upload)
        except InterruptedError:
            # 取消不是"解析失败"：不要写进失败汇总，交给上层中断整批。
            raise
        except Exception as exc:
            reason, hint = classify_resolve_failure(exc)
            failures[id(upload)] = (upload.get_url() or upload.get_path(), reason)
            if is_throttling_error(exc):
                pause_candidates.append(upload)
                throttle_streak += 1
                if limiter is not None:
                    interval = limiter.penalize()
                    if logger is not None:
                        logger(
                            f"  Platform is throttling resolves; spacing them "
                            f"{interval:.0f}s apart for the rest of the batch.")
            if logger is not None:
                logger(
                    f"Resolving remote source [{resolved_count}/{total_remote}] "
                    f"failed: {reason}"
                )
            message = (f"Remote source failed ({upload.get_url() or upload.get_path()}): "
                       f"{reason}")
            if hint:
                message += f" — {hint}"
            (logger or print)(message)
            continue
        attach(upload, source)
        throttle_streak = 0
        if logger is not None:
            # 已 attach source（import 时 resolve 过）：标注"已解析"而非
            # "Resolving"，避免误导用户以为每次都在重新解析全部 URL。
            verb = "Using resolved source" if was_attached else "Resolving remote source"
            logger(
                f"{verb} [{resolved_count}/{total_remote}]: "
                f"{source.display_name or source.source_id or source.source_url}"
            )

    # 限流是配额问题（等一会儿就恢复）：暂停后只重试失败的那几条，比对着整批
    # 继续硬打有效，也不会把已经解析好的源再解析一遍。
    pauses_used = 0
    while pause_candidates and pause_ask is not None and pauses_used < max_pauses:
        if cancel_check is not None and cancel_check():
            if logger is not None:
                logger("Run cancelled during resolve; skipping the throttle pause.")
            break
        reasons = sorted({failures[id(upload)][1] for upload in pause_candidates
                          if id(upload) in failures})
        try:
            wait = pause_ask(len(pause_candidates), reasons, pauses_used + 1)
        except Exception as exc:
            if logger is not None:
                logger(f"Throttle pause prompt failed ({type(exc).__name__}); "
                       f"continuing without it.")
            break
        try:
            wait = float(wait or 0)
        except (TypeError, ValueError):
            wait = 0.0
        if wait <= 0:
            break
        pauses_used += 1
        if logger is not None:
            logger(f"Waiting {wait / 60:.0f} minute(s) for the platform limit to "
                   f"clear, then retrying {len(pause_candidates)} source(s).")
        if not _wait_for_quota(wait, logger=logger, cancel_check=cancel_check,
                               progress_callback=pause_progress):
            if logger is not None:
                logger("Throttle pause cancelled; the remaining sources stay "
                       "unresolved.")
            break
        still_failing = []
        for upload in pause_candidates:
            if cancel_check is not None and cancel_check():
                still_failing.append(upload)
                continue
            try:
                source, _was_attached = resolve_one(upload)
            except InterruptedError:
                raise
            except Exception as exc:
                reason, _hint = classify_resolve_failure(exc)
                failures[id(upload)] = (upload.get_url() or upload.get_path(), reason)
                still_failing.append(upload)
                if logger is not None:
                    logger(f"Still failing after the wait "
                           f"({upload.get_url() or upload.get_path()}): {reason}")
                continue
            attach(upload, source)
            if logger is not None:
                logger(f"Resolved after the wait: "
                       f"{source.display_name or source.source_id or source.source_url}")
        pause_candidates = still_failing

    # 等待后补解析成功的源要回到列表里的原位置：否则它们会排到整批最后，
    # 界面进度与编译顺序都会跟用户排的顺序对不上。
    order = {id(upload): index for index, upload in enumerate(uploaded_videos)}
    remote_sources.sort(key=lambda pair: order[id(pair[0])])

    failed_sources = list(failures.values())
    if failed_sources and logger is not None:
        counts = {}
        for _url, reason in failed_sources:
            counts[reason] = counts.get(reason, 0) + 1
        summary = ", ".join(f"{count}x {reason}" for reason, count in
                            sorted(counts.items(), key=lambda item: -item[1]))
        logger(f"{len(failed_sources)} of {total_remote} remote source(s) failed to "
               f"resolve: {summary}")
        if throttle_streak:
            logger("Being throttled usually clears by itself: wait 10-30 minutes, "
                   "or configure browser cookies / a cookies.txt (signed-in "
                   "requests get a much higher quota).")
    if total_remote and not remote_sources and not local_entries:
        raise RuntimeError("No remote sources could be resolved; see the preceding errors.")
    return local_entries, remote_sources


def select_remote_stream_audio(remote_entries, selector=None, logger=None):
    """Prefer fast remote audio candidates without blocking detection on probe errors."""
    selector = selector or select_audio_candidate
    log = logger or print
    for _, source in remote_entries:
        try:
            selected = selector(source, log_func=log)
            if selected is not None:
                log(
                    f"Remote Stream audio selected: format_id={selected.get('format_id') or 'unknown'} "
                    f"abr={selected.get('abr') or selected.get('tbr') or 'unknown'}"
                )
        except Exception as exc:
            log(f"Remote Stream audio probe skipped: {type(exc).__name__}")


def _mark_detection_failure(cache_store, source, precision, block_size, threshold,
                            focus_idx, model, reason):
    """Record a detection failure marker for a remote source so a re-run can retry it."""
    if not isinstance(source, MediaSource) or cache_store is None:
        return
    try:
        cache_store.save_detection_failure(
            *_detection_cache_args(source, model, precision, block_size, threshold, focus_idx),
            {"error": str(reason)[:500], "recorded_at": time.time()},
        )
    except Exception:
        pass


def _clear_detection_failure(cache_store, source, precision, block_size, threshold,
                             focus_idx, model):
    """成功路径：清除 ``_mark_detection_failure`` 写下的失败标记。

    键必须与写入者用**同一个身份**。Audio Cache 模式的检测输入是本地缓存 m4a 路径，
    而失败标记（``_handle_corrupt_audio_cache`` → ``_mark_detection_failure``）是按
    MediaSource 写的：以前这里只看 ``input_video_path`` 是不是 MediaSource，本地路径
    一律跳过，于是标记永远留着——之后每次运行都会把这个源当成"上次失败过"而重新检测
    一遍（那时还会弹一个 Retry Failed Sources? 对话框；对话框已按用户要求删除，
    现在只打一行日志）。
    """
    if not isinstance(source, MediaSource) or cache_store is None:
        return
    try:
        cache_store.clear_detection_failure(
            *_detection_cache_args(source, model, precision, block_size, threshold, focus_idx))
    except Exception:
        pass


def _handle_corrupt_audio_cache(cache_store, upload, audio_cache_paths,
                                precision, block_size, threshold, focus_idx,
                                model, reason):
    """Audio Cache 检测失败：删除损坏的本地 m4a 缓存并记录失败标记。

    下次 Audio Cache 循环的 resolve_cached_audio 会因文件缺失而重新下载该源；
    配合 _retry_audio_cache_detection 可在本次运行内立即重下，实现自愈而不
    需要用户手动清缓存或从头重跑。
    """
    source = upload.get_source()
    if source is None or cache_store is None:
        return
    source_id = stable_source_id(source)
    cached_path = audio_cache_paths.pop(source_id, None)
    if cached_path:
        try:
            path = Path(cached_path)
            path.unlink(missing_ok=True)
            path.with_suffix(path.suffix + ".json").unlink(missing_ok=True)
        except Exception:
            pass
    _mark_detection_failure(cache_store, source, precision, block_size,
                            threshold, focus_idx, model, reason)


def _retry_audio_cache_detection(upload, audio_cache_paths, cache_store,
                                 refresh_func, chunk_size_mib, concurrency):
    """Re-download a corrupt Audio Cache file once and return the new local path.

    Returns the new m4a path on success, or None if the source has no usable
    audio URL / the download failed. Raises on hard errors so the caller can
    decide whether to abort the source.
    """
    source = upload.get_source()
    if source is None:
        return None
    source_id = stable_source_id(source)
    # 重新选择 audio candidate，确保用最新解析的候选池和当时的网络状况。
    try:
        select_audio_candidate(source, log_func=print, sustained=True)
    except Exception as exc:
        print(f"{Fore.YELLOW}  Audio candidate probe skipped: {type(exc).__name__}")
    new_cache = fetch_audio_cache(
        source, cache_store, log_func=print, refresh_func=refresh_func,
        prefetch_chunk_size=int(chunk_size_mib) * 1024 * 1024,
        prefetch_concurrency=int(concurrency),
    )
    audio_cache_paths[source_id] = str(new_cache)
    print(
        f"Audio cache re-downloaded for "
        f"{source.platform or 'unknown'}:{source.source_id or 'unknown'}: "
        f"{Path(new_cache).name}"
    )
    return new_cache


def refresh_remote_source(source, browser_cookies=None, probe_candidates=True):
    """Resolve fresh stream URLs without logging signed URL or cookie details.

    ``probe_candidates=False`` 跳过刷新内层的 bilibili 候选探测——供"刷新后
    马上会再做外层探测"的调用方（Audio Cache staleness 刷新）使用，把过期
    尾部源的探测请求数减半（内层探测原本完全静默，还会加剧 CDN 限流）。
    下载中途的 refresh 保留默认探测：那里内层探测是唯一为新 URL 选节点的机会。
    """
    refreshed = resolve_source(source.source_url, browser_cookies=browser_cookies,
                               max_height=source.max_height)
    # 重新解析同样会随机抽到海外池（B 站 playurl 对同一对象给两条 URL，随机决定
    # 哪条是 baseUrl），所以刷新的结果也要过一次"换回国内边缘"。
    try:
        switch_bilibili_streams_to_mainland(refreshed, log_func=print)
    except Exception:
        pass
    if probe_candidates and refreshed.platform in {"bilibili", "bilibiliweb"}:
        try:
            select_audio_candidate(refreshed, probe_duration=1, log_func=None)
        except Exception:
            pass
    return refreshed


def _video_stream_end(source):
    """单个分P/视频的视频流可用终点（yt-dlp 报告的时长）；未知返回 None。

    直播回放常见"视频推流提前结束、音频继续录"：实测缓存 181/181 个源的
    音频轨都长于视频可用范围（最长差 64 分钟）。Audio Cache 模式的检测跑在
    完整音频上，尾部事件会落在无画面的时间段；视频编译取段前用它做边界，
    避免注定失败的下载重试和误导性的跳过原因。

    非/无限值（inf、NaN、非正数、垃圾数据）一律视为未知——JSON 缓存可能
    往返 Infinity 字面量，不能让脏数据杀死整个批次。
    """
    try:
        value = float(getattr(source, "duration", None) or 0)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


# 视频流终点裁剪的共用参数与规则（materialize 和写 timestamps.txt 必须一致，否则
# 文件里的片段数会和实际准备的片段数不一样——测试者报过 "231 lines / 115 prepared"）。
_VIDEO_END_MARGIN = 0.25
_VIDEO_END_MIN_CLIP = 1.0


def _clamp_intervals_to_video(timestamps, source_video_end, padding=None):
    """按 materialize 的规则预裁剪检测区间，返回 ``(保留, 丢弃, 被邻居剪短数)``。

    **必须和 materialize_remote_entries 的循环判定逐条一致**，否则写进
    timestamps.txt 的片段数会和实际准备数对不上（测试者实测：文件 231 行 / 只准备
    115 个）。判定规则来自 materialize：
      1. 邻居钳制：``after`` 最多伸到下一个区间起点、``before`` 受上一个有效区间
         终点约束（重叠检测区间会被裁）；
      2. 视频终点钳制：区间被裁到 ``duration - 0.25``；裁完不足 1 秒、或起点已经
         越界（``eff_start >= 硬终点``）的区间判为"没有对应画面"而丢弃。

    **返回的是"检测边界"（只做视频终点钳制），不是带 padding 的有效区间。**
    padding 由 materialize 在取段时加**一次**；如果这里把 padding 也算进返回值，
    下游会加两次——文件的声明区间、缓存键、编译时长都会与实际交付内容不一致。
    但 padding **要参与"丢不丢"的判定**：加了 padding 之后起点越过视频终点的片段，
    materialize 同样会丢弃（它判的是 eff_start），这里跟上才不会出现"文件里有、
    实际没准备"的偏差。所以 ``padding`` 只影响判定，不影响返回值。
    """
    timestamps = list(timestamps or [])
    if not source_video_end:
        return timestamps, [], 0
    before, after = (float(padding[0]), float(padding[1])) if padding else (0.0, 0.0)
    hard_end = float(source_video_end) - _VIDEO_END_MARGIN
    kept, dropped = [], []
    previous_end = None
    count = len(timestamps)
    for index, ts in enumerate(timestamps):
        start, end = float(ts['start']), float(ts['end'])
        # 先按 materialize 的顺序算出"有效区间"（含 padding 与邻居钳制）：
        #   eff_end   = min(end + after, 下一个区间起点)
        #   eff_start = max(start - before, 上一个**有效**终点)
        # 丢弃判定必须用这套有效值（materialize 就是用它），否则会出现
        # "文件里留着、实际准备时被丢"——正是 231/115 那类偏差：
        #   * 尾部区间 99-100（硬终点 99.75）：有效终点被裁到 99.75，不足 1 秒 → 丢；
        #   * 重叠检测 10-20 / 15-25：前者有效终点被邻居裁到 15；
        #   * 加了 padding 才能凑够 1 秒的短检测：有效值够 1 秒 → 保留。
        next_start = (float(timestamps[index + 1]['start'])
                      if index + 1 < count else None)
        eff_end = (end + after) if next_start is None else min(end + after, next_start)
        eff_start = start - before
        if previous_end is not None:
            eff_start = max(eff_start, previous_end)
        if eff_end > hard_end:
            eff_end = hard_end
        if eff_start >= hard_end or eff_end - eff_start < _VIDEO_END_MIN_CLIP:
            dropped.append(ts)
            continue
        previous_end = eff_end
        # 写进文件的是**检测边界**：起点不带 padding（padding 由 materialize 加一次），
        # 终点取"邻居钳制后、且不超过视频可用终点"的值——否则文件会声称一个
        # materialize 实际不会交付的范围（重叠检测时最明显：文件写 10-20，
        # 实际取的是 10-15）。
        kept.append(dict(ts, start=start,
                         end=min(end, next_start if next_start is not None else end,
                                 hard_end)))
    return kept, dropped, 0


def _drop_intervals_without_footage(dict_list, is_video, padding=None):
    """丢弃"没有对应画面"的检测区间，并改写 dict_list（就地）。

    为什么要在这里做：materialize 本来就会丢弃这些区间（音轨长于视频流时尾部检测
    落在无画面的时间轴上）。但 timestamps.txt 是在 materialize **之前**写的，于是
    文件里留着马上要被丢掉的片段，界面上同时出现两个总数（测试者实测："Found 231
    clips" / 只有 115 个在准备 / 文件里 231 行，其中约 116 个是尾部重复）。

    现在统一在写文件之前裁剪，并用同一套规则（_clamp_intervals_to_video），所以
    文件、"Found N clips" 与实际准备数三者一致；materialize 随后不会再丢任何区间，
    也不会再为它们写 failure 记录（那批记录本来就只是噪音）。

    只对视频批次生效；音频批次没有"画面终点"这个概念，保持原样。
    返回丢弃的区间数。
    """
    if not is_video:
        return 0
    dropped_total = 0
    examples = []
    for entry in dict_list:
        source = entry.get('filename')
        if not isinstance(source, MediaSource):
            continue
        video_end = _video_stream_end(source)
        if not video_end:
            continue
        kept, dropped, _clipped = _clamp_intervals_to_video(
            entry.get('timestamps', []), video_end, padding)
        if not dropped:
            continue
        entry['timestamps'] = kept
        dropped_total += len(dropped)
        for ts in dropped[:2]:
            if len(examples) < 3:
                examples.append(
                    f"{get_source_display_name(source)} "
                    f"{float(ts.get('start', 0)):g}-{float(ts.get('end', 0)):g}s")
    if not dropped_total:
        return 0
    suffix = f" (e.g. {', '.join(examples)})" if examples else ""
    print(f"{Fore.YELLOW}{dropped_total} detected clip(s) were dropped because they lie "
          f"beyond the available video stream, so there is no footage for them"
          f"{suffix}.{Style.RESET_ALL}")
    return dropped_total


def materialize_remote_entries(entries, temp_dir, fetcher=fetch_segment,
                               selected_intervals=None, cache_store=None, padding=None,
                               is_video=True, refresh_func=None, failures=None,
                               progress_callback=None, max_parallel=5,
                               failure_records=None, placement_reference="auto"):
    """Return compile-ready entries with padding normalized exactly once.

    Remote video/audio clips are downloaded concurrently (``max_parallel``
    workers) while preserving input order in the returned list. A failed clip
    is isolated into ``failures`` without blocking the rest of the batch.
    ``failure_records`` (if given) receives structured per-clip failure dicts
    (name / url / start / end / reason) so a detailed skipped-clips report can
    be written without re-parsing log text. ``placement_reference`` tells the
    fetcher which timeline the timestamps live on (``"cache"`` for Audio Cache
    batches, ``"stream"`` for Remote Stream) so a clip that came back shifted is
    re-aligned against the right reference.
    """
    selected_intervals = selected_intervals or {}
    before, after = (padding or (0, 0))
    before, after = float(before), float(after)
    if before < 0 or after < 0:
        raise ValueError("Clip padding cannot be negative!")
    # 每轮 materialize 重置“交付偏短”/“落点偏移”/“源只有低清”记录，结束后统一汇报
    reset_short_delivery_records()
    reset_placement_records()
    reset_low_quality_records()
    reset_quality_measurements()
    # 心跳成因提示是进程级去重的（长批次只打一次）；新批次开始时复位一次，
    # 这样"这一轮又变慢了"仍然能重新看到那行解释。
    reset_heartbeat_hint_memory()
    materialized: list[dict] = []
    remote_video_total = sum(
        1 for entry in entries if isinstance(entry.get('filename'), MediaSource)
    )
    refresh_lock = threading.Lock()
    # 每个源的签名 URL 只在该源的**第一个 clip 即将开始下载时**刷新一次。
    # 以前是 compile 开始前把整批源一次性刷一遍（refresh_stale_remote_sources）：
    # 检测/复查可能跑了几小时，排到后面的源在轮到自己时 URL 又过期了（YouTube
    # 签名只有 6 小时），第一个 clip 必然 403，白跑一轮再补刷新（用户日志里
    # 那个 VRChat 视频就是这样）。解析次数没有变（每个源仍是一次），只是把
    # "提前 6 小时刷"改成"用到之前刷"，并且完全不改变下载顺序。
    refresh_events: dict[str, threading.Event] = {}
    refresh_guard = threading.Lock()
    refresh_stats = {"ok": 0, "failed": 0, "streak": 0, "fresh": 0, "warned": False}
    # 已经尝试过"把海外池换回国内边缘"的源（每个源只做一次；换不成也不重复探）。
    overseas_guarded: set[str] = set()

    def guard_overseas_pool(source):
        gid = stable_source_id(source)
        if gid in overseas_guarded:
            return
        overseas_guarded.add(gid)
        try:
            switch_bilibili_streams_to_mainland(source, log_func=print)
        except Exception:
            # 换源是优化，不是前置条件：任何异常都继续用原 URL（后面每个 clip
            # 的 403 阶梯里还会再试一次换源）。
            pass
    state = {"total": 0, "completed": 0}
    # (entry_index, interval_index) -> 检测区间（未加 padding），供短交付记录写
    # 可导入的 timestamps 片段行用。
    clip_intervals: dict[tuple[int, int], tuple[float, float]] = {}
    completed_lock = threading.Lock()
    in_flight = {}
    in_flight_lock = threading.Lock()

    def emit(event):
        if progress_callback is not None:
            progress_callback(event)

    def source_url_is_stale(source):
        """该源的签名 URL 是否该重新解析（与编译前统一刷新同一阈值）。"""
        resolved_at = getattr(source, "resolved_at", None)
        return (resolved_at is None
                or time.monotonic() - resolved_at > REMOTE_REFRESH_THRESHOLD)

    def ensure_source_fresh(source):
        """在下载这个源的第一个 clip 之前，把它的签名 URL 刷新一次（每源一次）。

        同一个源的其它 clip 会等这一次刷新结束再开始，避免抢在旧 URL 上打出
        必失败的请求；等待有界且响应取消。刷新失败时只警告一次并沿用旧 URL——
        一次瞬时限流不该静默丢掉整支 VOD，后面每个 clip 的失败重试里还有一次
        刷新机会。
        """
        # 海外池（Akamai）在裁剪前就换掉：B 站 playurl 会随机把海外节点当
        # baseUrl 发出来，而那个边缘对国内网络会间歇性 403（见 remote_media 里
        # prefer_mainland_bilibili_url 的实测记录）。每源只做一次，探针只在 host
        # 是海外池/正在冷却时才发，普通源不增加任何请求。
        guard_overseas_pool(source)
        if refresh_func is None:
            return
        gid = stable_source_id(source)
        with refresh_guard:
            event = refresh_events.get(gid)
            owner = event is None
            if owner:
                event = threading.Event()
                refresh_events[gid] = event
        if not owner:
            while not event.wait(0.5):
                if cancel_pending():
                    return
            return
        try:
            if not source_url_is_stale(source):
                with refresh_guard:
                    refresh_stats["fresh"] += 1
                return
            print(f"{Fore.CYAN}Refreshing {get_source_display_name(source)} "
                  f"(its signed URL is older than "
                  f"{REMOTE_REFRESH_THRESHOLD / 60:.0f} min)...")
            with refresh_lock:
                updated = refresh_func(source)
            if isinstance(updated, MediaSource) and updated is not source:
                source.__dict__.update(updated.__dict__)
            with refresh_guard:
                refresh_stats["ok"] += 1
                refresh_stats["streak"] = 0
        except Exception as exc:                                  # noqa: BLE001
            with refresh_guard:
                refresh_stats["failed"] += 1
                refresh_stats["streak"] += 1
                streak = refresh_stats["streak"]
                warn = streak >= 3 and not refresh_stats["warned"]
                if warn:
                    refresh_stats["warned"] = True
            print(f"{Fore.YELLOW}  Source refresh failed for "
                  f"{get_source_display_name(source)} "
                  f"({type(exc).__name__}: {exc}); continuing with the URL resolved "
                  f"earlier - each failed clip gets another refresh attempt."
                  f"{Style.RESET_ALL}")
            if warn:
                print(f"{Fore.YELLOW}  Three sources in a row could not be refreshed. "
                      f"Check Remote Browser Cookies and the network: the batch keeps "
                      f"going with the earlier URLs.{Style.RESET_ALL}")
        finally:
            event.set()

    def fail_task(task, exc):
        (entry_index, interval_index, source, start, end, output,
         clip_index, clips_total, video_index, duration, pred) = task
        in_flight_key = (entry_index, interval_index)
        with in_flight_lock:
            in_flight.pop(in_flight_key, None)
        with completed_lock:
            state["completed"] += 1
            current_completed = state["completed"]
        message = (
            f"Could not fetch {get_source_display_name(source)} "
            f"interval {start:g}-{end:g}: {exc}"
        )
        if failures is None:
            raise RuntimeError(message) from exc
        failures.append(message)
        if not isinstance(exc, InterruptedError):
            # 一个 clip 彻底放弃时立刻打**一次**，不再等 120s 卡顿报告重放最后 10 条
            # （那样同一个失败会被刷几十遍）。取消不是失败，不打印。
            print(f"{Fore.YELLOW}  {message}{Style.RESET_ALL}")
        if failure_records is not None:
            failure_records.append({
                "name": get_source_display_name(source),
                "url": getattr(source, "source_url", None) or str(source),
                "start": start,
                "end": end,
                "reason": str(exc),
            })
        try:
            os.remove(output)
        except OSError:
            pass
        emit({
            "kind": "complete",
            "video": video_index,
            "videos_total": remote_video_total,
            "clip": clip_index,
            "clips_total": clips_total,
            "start": start,
            "end": end,
            "elapsed": 0.0,
            "name": get_source_display_name(source),
            "completed": current_completed,
            "total": state["total"],
            "failed": True,
        })
        return None

    def fetch_task(task):
        (entry_index, interval_index, source, start, end, output,
         clip_index, clips_total, video_index, duration, pred) = task
        in_flight_key = (entry_index, interval_index)
        # 任务边界（每个片段下载之前）：暂停在这里等待，取消优先。
        if pause_or_cancel(cancel_pending):
            # 取消后不要再为排队中的任务启动 ffmpeg：让线程池的队列瞬间排空，
            # 否则每个任务都要"启动进程→被 kill"走一遍，旧线程迟迟不退出。
            return fail_task(task, InterruptedError("Operation cancelled by user."))
        # 这个源的签名 URL 只刷一次，且就刷在它第一个 clip 开始下载之前
        # （见 ensure_source_fresh 上方的说明）。
        ensure_source_fresh(source)

        def fetch_progress(current, total_value, elapsed):
            with in_flight_lock:
                if not in_flight:
                    return
                display_key = min(in_flight, key=lambda key: in_flight[key]["order"])
                meta = in_flight[display_key]
            sample = format_fetch_progress(current, total_value, elapsed)
            done = state["completed"]
            total_count = state["total"]
            sample["title"] = (
                f"Preparing clips: {done}/{total_count} "
                f"({int(done / total_count * 100) if total_count else 0}%)"
            )
            sample["current_line"] = (
                f"Video {meta['video']}/{meta['videos_total']} · "
                f"clip {meta['clip']}/{meta['clips_total']} · "
                f"Range {meta['start']:g}-{meta['end']:g}s"
            )
            emit({"kind": "progress", **sample})

        with in_flight_lock:
            in_flight[in_flight_key] = {
                "video": video_index,
                "videos_total": remote_video_total,
                "clip": clip_index,
                "clips_total": clips_total,
                "start": start,
                "end": end,
                "order": (video_index, clip_index),
            }
        emit({
            "kind": "start",
            "video": video_index,
            "videos_total": remote_video_total,
            "clip": clip_index,
            "clips_total": clips_total,
            "start": start,
            "end": end,
            "elapsed": 0.0,
            "name": get_source_display_name(source),
            "completed": state["completed"],
            "total": state["total"],
        })
        try:
            fetch_kwargs = {}
            # 下载区间已在任务构建时按 padding 及相邻 clip 钳制好，
            # 这里直接以区间本身下载，不再追加 padding。
            # 不设总时长预算：慢速但稳定产出的下载（CDN 限速）应允许完成，
            # 否则会误杀正常 clip 导致"第一次跳过很多"；真卡死的连接由
            # fetch_segment 的 per-attempt stall_timeout 放弃（无数据即弃）。
            # 区间流不可用的 clip 由 retries + refresh 快速失败后跳过。
            # retries=1（= 两次尝试）是必需的，不是保险：超长 VOD 的深位置在
            # ffmpeg 的网络 seek 上会退化（实测 39h/48h VOD 从 26.5h 起，见
            # remote_media 文件头的记录），第一次失败后 fetch_segment 才会改用
            # "按分片索引下载 + 本地裁剪"的窗口路径——只有一次尝试就永远走不到
            # 那条能出帧的路。正常 clip 第一次就成功，不受影响。
            fetch_kwargs["retries"] = 1
            if not is_video:
                fetch_kwargs["audio_only"] = True
            if refresh_func is not None:
                def guarded_refresh(source_arg):
                    with refresh_lock:
                        return refresh_func(source_arg)
                fetch_kwargs["refresh_func"] = guarded_refresh
            fetch_kwargs["progress_callback"] = fetch_progress
            # 这个 clip 的检测区间（未加 padding）：短交付记录用它写可导入的
            # timestamps 片段行（见 _log_short_delivery / clip_intervals）。
            fetch_kwargs["record_interval"] = clip_intervals.get(in_flight_key)
            # 落点校验的参照（见 remote_media 的 placement 说明）：Audio Cache
            # 批次检测跑在缓存音频上、compile 从线上流取，两者错位时会按缓存
            # 对齐；Remote Stream 批次检测读的就是线上 audio-only 轨。
            fetch_kwargs["placement_reference"] = placement_reference
            if cache_store is None:
                fetched = fetcher(source, start, end, output, **fetch_kwargs)
            else:
                fetched = fetcher(source, start, end, output, cache_store=cache_store,
                                  **fetch_kwargs)
        except Exception as exc:
            return fail_task(task, exc)
        with in_flight_lock:
            in_flight.pop(in_flight_key, None)
        with completed_lock:
            state["completed"] += 1
            current_completed = state["completed"]
        emit({
            "kind": "complete",
            "video": video_index,
            "videos_total": remote_video_total,
            "clip": clip_index,
            "clips_total": clips_total,
            "start": start,
            "end": end,
            "elapsed": 0.0,
            "name": get_source_display_name(source),
            "completed": current_completed,
            "total": state["total"],
        })
        measurement = quality_measurement(fetched) or {}
        delivered_video_height = measurement.get("delivered") or 0
        return {
            'filename': str(fetched),
            'timestamps': [{'start': 0.0, 'end': duration, 'pred': pred}],
            'source_url': source.source_url,
            # 本该交付的清晰度（档位量级 = 短边，与平台的 1080p/720p 标注一致；
            # 用户 Quality 上限已生效）。编译阶段拿它和落盘片段的实际档位比对：
            # 片段被降到低档位时，成片里只会表现为"这段偏软"，事后无法从输出看出来，
            # 所以必须在日志里点名。
            'expected_video_height': selected_video_height(source) or None,
            # 取回时实测的落盘清晰度，以及它是不是源里能给的最高档：后者用来区分
            # "被降档"（要报）和"源只有低清"（只说明，不报降级），避免低清源与
            # 竖屏源被误报。取回层已经量过一次，这里直接复用，不再探文件。
            'delivered_video_height': delivered_video_height or None,
            'delivered_is_source_best': bool(measurement.get("is_source_best")),
            'source_metadata': {
                'platform': source.platform,
                'source_id': source.source_id,
                'display_name': source.display_name or source.source_url,
                'materialized_remote_segment': True,
            },
            'duration': duration,
        }

    tasks = []
    result_plan = []
    remote_video_index = 0
    for entry_index, entry in enumerate(entries):
        source = entry.get('filename')
        if not isinstance(source, MediaSource):
            if padding is None:
                local_item = entry
            else:
                local_item = dict(entry)
                # 本地 clip 的 padding 同样按相邻 clip 钳制，避免紧邻 clip 的
                # padding 重叠（与远程 clip 的 eff_start/eff_end 行为一致）。
                ts_list = list(entry.get('timestamps', []))
                clamped = []
                prev_eff_end = None
                for idx, ts in enumerate(ts_list):
                    start = float(ts['start'])
                    end = float(ts['end'])
                    next_start = (
                        float(ts_list[idx + 1]['start'])
                        if idx + 1 < len(ts_list) else None
                    )
                    eff_end = (end + after) if next_start is None else min(end + after, next_start)
                    eff_start = start - before
                    if prev_eff_end is not None:
                        eff_start = max(eff_start, prev_eff_end)
                    # 统计"被邻居剪短"：padding 被吃掉，或重叠的检测区间本身被裁
                    # （after/before 为 0 时也会发生，只看 padding 会漏报）。
                    if ((before > 0 and eff_start > start - before + 1e-6)
                            or (after > 0 and eff_end < end + after - 1e-6)
                            or eff_start > start + 1e-6
                            or eff_end < end - 1e-6):
                        state["padding_clipped"] = state.get("padding_clipped", 0) + 1
                    prev_eff_end = eff_end
                    clamped.append(dict(ts, start=eff_start, end=eff_end))
                local_item['timestamps'] = clamped
            # 本地 entry 直接参与后续 assemble；远程 entry 等下载完成后才放行。
            # 必须在这里按原始顺序记录占位，否则本地全被提前、远程全部殿后，
            # 交错排列（如 [url, local, url]）的列表顺序会被破坏。
            result_plan.append(("local", local_item))
            continue
        remote_video_index += 1
        identity = stable_source_id(source)
        if is_video and source.max_height is not None:
            apply_video_quality_limit(source, source.max_height)
        requested = selected_intervals.get(identity)
        timestamps = entry.get('timestamps', [])
        if requested is not None:
            requested = {(round(start, 3), round(end, 3)) for start, end in requested}
            timestamps = [ts for ts in timestamps
                          if (round(ts['start'], 3), round(ts['end'], 3)) in requested]
        clips_total = len(timestamps)
        n_ts = len(timestamps)
        prev_eff_end = None
        # 视频流可用终点：每个 source 只算一次（duration 不可变）。
        source_video_end = _video_stream_end(source) if is_video else None
        for interval_index, ts in enumerate(timestamps):
            start, end = float(ts['start']), float(ts['end'])
            # 计算带 padding 但不会与相邻 clip 重叠的有效区间：
            # 1) after 最多伸到下一个 clip 的起点；2) before 受上一个
            # 有效区间终点约束。reverify 的 original/new 跨组不桥接，
            # 若不加钳制，gap<before+after 时两段 padding 会重叠，
            # 拼接边界处开头内容会重复播放。
            # 钳制会静默吃掉 padding（密集 clip 时 1s padding 基本失效），
            # 用户会看到"clip 比 padding 预期早结束"，所以计数后统一告知。
            next_start = (
                float(timestamps[interval_index + 1]['start'])
                if interval_index + 1 < n_ts else None
            )
            eff_end = (end + after) if next_start is None else min(end + after, next_start)
            eff_start = start - before
            if prev_eff_end is not None:
                eff_start = max(eff_start, prev_eff_end)
            # 统计"被邻居剪短"：padding 被吃掉，或重叠的检测区间本身被裁（
            # after/before 为 0 时也会发生）。真正丢弃 clip 的情况见下面的视频流
            # 终点分支 —— 那种 clip 不计入，否则会报一个从未交付的片段。
            neighbour_shortened = (
                (before > 0 and eff_start > start - before + 1e-6)
                or (after > 0 and eff_end < end + after - 1e-6)
                or eff_start > start + 1e-6
                or eff_end < end - 1e-6)

            # 视频编译：把区间钳到视频流可用终点内。音频轨比视频长时，
            # 尾部检测到的事件没有对应画面——完全越界的直接跳过（省掉
            # 必然失败的 90s 重试），跨界的保留可观看前缀。
            # 规则与 _clamp_intervals_to_video 共用，只是这里必须作用在带 padding 的
            # eff_start/eff_end 上（padding 同样不能越过视频终点）。
            if source_video_end is not None:
                hard_end = source_video_end - _VIDEO_END_MARGIN
                dropped_beyond = False
                if eff_start >= hard_end:
                    dropped_beyond = True
                else:
                    if eff_end > hard_end:
                        eff_end = hard_end
                    if eff_end - eff_start < _VIDEO_END_MIN_CLIP:
                        dropped_beyond = True
                if dropped_beyond:
                    # 原因文案惰性构造：只有真正丢弃时才格式化时间戳
                    beyond_reason = (
                        "Detection lies beyond the available video stream "
                        f"(video track ends around "
                        f"{convert_seconds_to_timestamp(source_video_end)} while the "
                        "recording's audio ran longer); there is no footage for "
                        "this interval."
                    )
                    message = (
                        f"Could not fetch {get_source_display_name(source)} "
                        f"interval {eff_start:g}-{eff_end:g}: {beyond_reason}"
                    )
                    if failures is not None:
                        failures.append(message)
                    if failure_records is not None:
                        failure_records.append({
                            "name": get_source_display_name(source),
                            "url": getattr(source, "source_url", None) or str(source),
                            "start": eff_start,
                            "end": eff_end,
                            "reason": beyond_reason,
                        })
                    continue

            prev_eff_end = eff_end
            if neighbour_shortened:
                state["padding_clipped"] = state.get("padding_clipped", 0) + 1
            duration = eff_end - eff_start
            extension = "mp4" if is_video else "m4a"
            output = os.path.join(
                str(temp_dir), f"remote_{entry_index}_{interval_index}_"
                f"{stable_source_id(source).replace(':', '_')}.{extension}")
            state["total"] += 1
            # 这段是检测区间（未加 padding）：短交付记录要用它写"可导入的 timestamps"
            # 片段行，否则导入后 padding 会被再叠一次。
            clip_intervals[(entry_index, interval_index)] = (
                float(ts['start']), float(ts['end']))
            tasks.append((entry_index, interval_index, source, eff_start, eff_end,
                          output, interval_index + 1, clips_total,
                          remote_video_index, duration, ts.get('pred', 0)))
            result_plan.append(("task", (entry_index, interval_index)))

    clipped = state.get("padding_clipped", 0)
    if clipped:
        print(f"{Fore.YELLOW}{clipped} clip(s) were shortened by a neighbouring clip "
              f"(padding removed, or an overlapping detection trimmed), so they stop "
              f"where the next clip starts and the configured padding no longer "
              f"applies there.{Style.RESET_ALL}")
    if not tasks:
        # 纯本地批次（或所有远程 clip 都被视频流终点丢弃）也会走到这里：摘要必须
        # 在提前返回之前打印，否则这些情况永远看不到提示。
        return [item for kind, item in result_plan]

    # 任务按列表顺序提交：下载顺序仍然是"一个源接一个源"，刷新发生在
    # fetch_task 里该源的第一个 clip 之前（ensure_source_fresh），所以顺序、
    # 日志里的 video N/clip M 编号都没有变化。
    submit_tasks = list(tasks)

    results_by_task = {}
    if submit_tasks:
        with ThreadPoolExecutor(max_workers=min(len(submit_tasks), max(max_parallel, 1))) as executor:
            futures = {
                executor.submit(fetch_task, task): (task[0], task[1])
                for task in submit_tasks
            }
            # 停滞提示：completed 长时间不增长时打**一行**，让用户知道 FFmpeg 还活着、
            # 不是程序卡死。策略集中在 _StallNotice 里（那里有为什么改的说明）。
            # 单个 clip 的失败信息由 fail_task 立即打一次，不再在这里重放。
            # 必须用带 timeout 的 wait 轮询，而不是无 timeout 的 as_completed：
            # 所有 worker 同时卡住时 as_completed 永远不返回，Cancel 和这条
            # 提示都永远不会执行（用户实测 Preparing clips 卡一小时）。
            stall_notice = _StallNotice()

            def report_stall(now):
                with completed_lock:
                    current = state["completed"]
                line = stall_notice.update(now, current, state["total"])
                if line:
                    print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")

            pending = set(futures)
            while pending:
                if cancel_pending():
                    # 取消：丢弃排队中的任务并立刻退出循环（with 退出的
                    # shutdown(wait=True) 只需等当前在跑的 attempt 收尾——
                    # fetch_task 的入口检查会让队列瞬间排空）。
                    for item in pending:
                        item.cancel()
                    raise InterruptedError("Operation cancelled by user.")
                done, pending = wait(pending, timeout=1.0,
                                     return_when=FIRST_COMPLETED)
                for future in done:
                    key = futures[future]
                    try:
                        result = future.result()
                    except Exception:
                        result = None
                    if result is not None:
                        results_by_task[key] = result
                report_stall(time.monotonic())

    materialized = []
    for kind, payload in result_plan:
        if kind == "local":
            materialized.append(payload)
        else:
            result = results_by_task.get(payload)
            if result is not None:
                materialized.append(result)
    # 刷新现在按源发生（见 ensure_source_fresh），所以旧版那两行
    # "Refreshing N source(s) / Source refresh complete" 的汇总改到这里：
    # 一行说清楚"用了多少新 URL、多少源没刷成功"。
    refreshed = refresh_stats["ok"]
    failed = refresh_stats["failed"]
    if refreshed or failed:
        print(f"{Fore.GREEN}Refreshed {refreshed} source URL(s) right before their "
              f"clips"
              + (f"; {failed} source(s) could not be refreshed and kept the earlier "
                 f"URL" if failed else "")
              + f".{Style.RESET_ALL}")
    return materialized


class _StallNotice:
    """One line when no remote clip has finished for a while (and nothing else).

    Two bugs in the old report are fixed here:

    * **It announced "no progress" while progress was happening.** The old code
      compared the finished-clip counter on a fixed 120 s grid, and only updated
      its "last seen" value between grid boundaries, so at each boundary it
      really asked "did a clip finish in the last second?". In the tester's log
      the counter climbed 201 -> 511 while one "No remote clip progress for 120s"
      block was printed every 120 s.
    * **It flooded the log.** Every block reprinted the five slowest clips, a
      hint line and the last ten failures, so a single failed clip appeared dozens
      of times (250 log lines were almost one repeated paragraph).

    Now it reports on the time since the last *finished* clip: one line at
    ``threshold``, at most one more per ``repeat`` while the run stays stuck, and
    nothing at all while clips keep finishing. The wording tells the user that
    FFmpeg is still working, not the program frozen.
    """

    def __init__(self, threshold=120.0, repeat=600.0):
        self._threshold = float(threshold)
        self._repeat = float(repeat)
        self._last_completed = None
        self._last_completed_at = None
        self._notice_at = None

    def update(self, now, completed, total):
        """Return the line to print for this sample, or ``None``."""
        if self._last_completed is None:
            self._last_completed = completed
            self._last_completed_at = now
            return None
        if completed != self._last_completed:
            self._last_completed = completed
            self._last_completed_at = now
            self._notice_at = None
            return None
        stalled_for = now - self._last_completed_at
        if stalled_for < self._threshold:
            return None
        if self._notice_at is not None and now - self._notice_at < self._repeat:
            return None
        self._notice_at = now
        return (f"No remote clip progress for {stalled_for:.0f}s "
                f"({completed}/{total} clips finished). FFmpeg is still working on "
                f"the clips in flight - the program has not frozen; a clip that "
                f"really hangs is abandoned by its watchdog and retried.")


def _summarize_remote_failures(failures, max_examples=3):
    """Aggregate materialize failures by source + cause into a few compact lines.

    Individual clip failures used to print one huge line each (full ffmpeg
    progress dump plus a signed URL), which flooded the log widget and froze
    the UI on large batches. Grouping by cause keeps the log readable, bounded,
    and still names the affected sources.
    """
    if not failures:
        return []
    counts = {}
    names = {}
    for failure in failures:
        text = str(failure)
        m = re.match(r"^Could not fetch (.+?) interval .*?: (.*)$", text)
        name = m.group(1) if m else "unknown source"
        reason = m.group(2) if m else text
        lowered = reason.lower()
        if "403" in reason or "forbidden" in lowered:
            cause = "URL expired / rate-limited (403)"
        elif "no space left" in lowered or "errno 28" in lowered:
            cause = "disk full (Errno 28)"
        elif "-138" in reason or "error number -138" in lowered:
            cause = "connection failed (-138)"
        elif ("beyond the available video stream" in lowered
              or "no footage" in lowered):
            cause = "detection beyond video end (recording's video track ended early)"
        elif any(marker in lowered for marker in (
                "no data from ffmpeg", "kept failing for", "made no progress",
                "timed out", "unreadable segment", "truncated segment",
                "could not download hls segment", "could not assemble the hls window",
                "empty hls segment")):
            # 这一类以前全落进 "other error"：测试者只能看到一句无从下手的
            # "other error"（实例：fMP4 HLS 的网络 seek 退化 = 一直吐不出帧）。
            cause = "clip fetch stalled / no usable data delivered"
        else:
            cause = "other error"
        counts[cause] = counts.get(cause, 0) + 1
        seen = names.setdefault(cause, [])
        if name not in seen:
            seen.append(name)
    lines = []
    for cause, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        vod_names = names[cause]
        line = (f"  {cause}: {count} clip(s) skipped across "
                f"{len(vod_names)} VOD(s)")
        examples = vod_names[:max_examples]
        if examples:
            line += " - e.g. " + ", ".join(examples)
            if len(vod_names) > max_examples:
                line += f" (+{len(vod_names) - max_examples} more)"
        lines.append(line)
    if "disk full (Errno 28)" in counts:
        lines.append("  Tip: free disk space or relocate the cache/temp directory before retrying.")
    return lines


def _summarize_placement(records, max_examples=3):
    """Compact report for the per-clip content-placement check.

    Clips come back with the right duration but the wrong content position when a
    rendition's seek misplaces a window (Twitch fMP4) or when the cached detection
    audio drifted from the live stream (Bilibili Audio Cache): the fetched clip
    then starts a fraction of a second late/early, which reads as "the clip stops
    too early". Those clips are measured against the detection timeline and
    re-aligned while fetching; this prints what happened so a remaining problem
    is never silent.
    """
    if not records:
        return []
    measured = [r for r in records if r.get("delta") is not None]
    corrected = [r for r in measured if r.get("corrected")]
    unstable = [r for r in records
                if r.get("action") in ("unstable", "reference-unstable")]
    remaining = [r for r in measured
                 if r.get("mislocated") and not r.get("corrected")
                 and r.get("action") == "unfixed"]
    unchecked = [r for r in records if r.get("delta") is None]
    lines = []
    if corrected:
        before = max(abs(float(r.get("delta_before", 0.0))) for r in corrected)
        after = max(abs(float(r["delta"])) for r in corrected)
        lines.append(
            f"  {len(corrected)} clip(s) came back at the wrong content position "
            f"(up to {before:.2f}s off the detected moment) and were re-aligned "
            f"while fetching (remaining offset <= {after:.2f}s).")
    if remaining:
        worst = max(abs(float(r["delta"])) for r in remaining)
        names = []
        for record in remaining:
            if record["name"] not in names:
                names.append(record["name"])
        examples = ", ".join(names[:max_examples])
        if len(names) > max_examples:
            examples += f" (+{len(names) - max_examples} more)"
        lines.append(
            f"  {len(remaining)} clip(s) could not be re-aligned (up to {worst:.2f}s off "
            f"the detected moment) - e.g. {examples}. They are kept as fetched; "
            f"re-running the batch usually fetches them from a different CDN edge.")
    if unstable:
        lines.append(
            f"  {len(unstable)} clip(s) came back internally misaligned (the content "
            f"moved by a different amount at the start and the end, or the reference "
            f"itself was unstable); left untouched because no single offset can "
            f"repair them.")
    if len(unchecked) >= max(3, len(records) // 4):
        no_reference = sum(1 for r in unchecked if r.get("reason") == "no-reference")
        detail = (f" ({no_reference} had no reference audio to compare against)"
                  if no_reference else "")
        lines.append(
            f"  {len(unchecked)} of {len(records)} clip(s) could not be "
            f"placement-checked{detail}; they are used exactly as fetched.")
    return lines


def _total_clip_seconds(dict_list, padding=None):
    """Sum every clip duration (including padding) across all compile entries."""
    before, after = padding or (0, 0)
    before, after = float(before), float(after)
    total = 0.0
    for entry in dict_list:
        for ts in entry.get('timestamps', []):
            total += max(0.0, float(ts.get('end', 0)) - float(ts.get('start', 0)))
            total += before + after
    return total


def _write_skipped_report(records, output_video_path, short_records=None):
    """Write a per-clip report next to the output video.

    The file has two sections so one place answers both "what is missing?" and
    "what ends early?":

    * **skipped clips**: failed to fetch, NOT in the film (the original report);
    * **delivered short**: they ARE in the film, but the CDN delivered less than
      the requested window and the clip was accepted after the re-fetch ladder.
      These used to exist only as a log line, so there was no way to act on them
      later (the log is long gone by the time the user watches the film).

    It is written when *either* section has entries, so a run whose only problem
    is short deliveries still produces it.
    """
    records = list(records or [])
    short_records = list(short_records or [])
    if not records and not short_records:
        return None
    report_path = os.path.splitext(str(output_video_path))[0] + "_skipped_clips.txt"
    lines = [
        f"Skipped clips (failed to fetch, NOT in the film): {len(records)}",
        "",
    ]
    for record in records:
        name = record.get("name") or "unknown"
        url = record.get("url") or "unknown URL"
        start = record.get("start")
        end = record.get("end")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            # 与 timestamps.txt 一致的 H:MM:SS，方便对照查找原片位置。
            interval = (f"({convert_seconds_to_timestamp(start)} - "
                        f"{convert_seconds_to_timestamp(end)})")
        else:
            interval = "?"
        lines.append(f"{interval} {name}")
        lines.append(f"  URL: {url}")
        lines.append(f"  Reason: {record.get('reason')}")
        lines.append("")
    if short_records:
        lines.append(
            f"Clips delivered short (they ARE in the film, but they end earlier than "
            f"requested): {len(short_records)}")
        lines.append("")
        for record in short_records:
            name = record.get("name") or "unknown"
            url = record.get("url") or "unknown URL"
            start = record.get("start")
            end = record.get("end")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                # 这里用毫秒精度：用户要拿着这几个数去 Review/改时间戳。
                interval = (f"({convert_seconds_to_timestamp_ms(start)} - "
                            f"{convert_seconds_to_timestamp_ms(end)})")
            else:
                interval = "?"
            try:
                actual = float(record.get("actual"))
                expected = float(record.get("expected"))
                detail = (f"{actual:.2f}s of {expected:.2f}s "
                          f"({max(0.0, expected - actual):.2f}s short)")
            except (TypeError, ValueError):
                detail = "shorter than the requested window"
            lines.append(f"{interval} {name}")
            lines.append(f"  URL: {url}")
            lines.append(f"  Delivered: {detail}")
            lines.append("")
    try:
        with open(report_path, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(lines))
    except OSError:
        return None
    return report_path


def _parse_time_token(token):
    """Parse ``H:MM:SS.mmm`` or plain seconds; ``None`` when unusable."""
    text = str(token or "").strip()
    match = re.match(r"^(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?$", text)
    if match:
        value = (int(match.group(1)) * 3600 + int(match.group(2)) * 60
                 + int(match.group(3)))
        if match.group(4):
            value += int(match.group(4)) / (10 ** len(match.group(4)))
        return float(value)
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _clock_seconds(hours, minutes, seconds, frac=None):
    """``H:MM:SS[.mmm]`` field groups (strings) → float seconds."""
    value = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    if frac:
        value += int(frac) / (10 ** len(frac))
    return float(value)


def _short_deliveries_path(txt_path):
    """短交付清单的路径：``<timestamps>_short_deliveries.txt``。

    如果传进来的本身就是这个文件（用户直接加载/导入它），原样返回，避免拼成
    ``..._short_deliveries_short_deliveries.txt``。
    """
    if not txt_path or txt_path == "No file selected!":
        return None
    name = os.path.basename(str(txt_path)).lower()
    if name.endswith("_short_deliveries.txt"):
        return str(txt_path)
    return _txt_suffixed_path(txt_path, "_short_deliveries")


def _write_short_deliveries_txt(short_records, base_txt, remove_when_empty=False):
    """Write the short-delivery list next to the timestamps file.

    The file **is** a normal timestamps file (one URL header per source, then
    ``H:MM:SS.mmm - H:MM:SS.mmm, confidence: 0.00`` clip lines), so the user can
    import or load it like any other timestamps and re-download exactly those
    clips. The clip lines carry the **detected** interval (not the padded request
    window) so re-running applies the current padding settings once, as the
    original run did. Each clip is followed by a ``# short_delivery`` comment with
    the source key and the delivered/expected seconds, which is what Review reads
    to mark the rows (both parsers ignore ``#`` lines).
    """
    path = _short_deliveries_path(base_txt)
    if path is None:
        return None
    records = list(short_records or [])
    if not records:
        # 一轮完全没有短交付：把上一轮的旧清单删掉，否则 Review 会继续按旧数据标记。
        if remove_when_empty and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                return None
        return None
    groups = {}                      # url -> [record, ...]，保持首次出现顺序
    order = []
    for record in records:
        name = str(record.get("name") or "unknown").strip()
        url = str(record.get("url") or "").strip() or f"unknown:{name}"
        if url not in groups:
            groups[url] = []
            order.append(url)
        groups[url].append(record)
    lines = [
        f"# AutoComper short deliveries, written "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "# These clips are in the film but ended earlier than requested. This file",
        "# is a normal timestamps file: import or load it to re-fetch only these",
        "# clips (the times are the detected intervals, so your padding applies).",
    ]
    for url in order:
        lines.append(url)
        for record in groups[url]:
            try:
                start = float(record.get("detect_start", record.get("start")))
                end = float(record.get("detect_end", record.get("end")))
                actual = float(record.get("actual"))
                expected = float(record.get("expected"))
            except (TypeError, ValueError):
                continue
            if not (0 <= start < end):
                continue
            name = str(record.get("name") or "unknown").strip()
            lines.append(f"{convert_seconds_to_timestamp_ms(start)} - "
                         f"{convert_seconds_to_timestamp_ms(end)}, confidence: 0.00")
            lines.append(f"# short_delivery {name} {actual:.2f} {expected:.2f}")
        lines.append("")
    try:
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write("\n".join(lines) + "\n")
    except OSError:
        return None
    return path


def _load_short_deliveries(txt_path):
    """Read the short-delivery list that belongs to ``txt_path`` (may be absent).

    Understands the current format (timestamps + ``# short_delivery`` comments)
    and the first release's five-column lines, so a file written by the previous
    build still marks its clips in Review.
    """
    path = _short_deliveries_path(txt_path)
    if path is None:
        return []
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            raw_lines = fh.readlines()
    except OSError:
        return []
    records = []
    current_url = None
    pending = None                       # 上一行 clip 的 (start, end)
    comment_re = re.compile(
        r'^#\s*short_delivery\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s*$')
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            pending = None
            continue
        if line.startswith("#"):
            match = comment_re.match(line)
            if match and pending is not None:
                name, actual_text, expected_text = match.groups()
                try:
                    actual = float(actual_text)
                    expected = float(expected_text)
                except ValueError:
                    continue
                records.append({
                    "name": name, "start": pending[0], "end": pending[1],
                    "actual": actual, "expected": expected,
                    "shortfall": max(0.0, expected - actual), "accepted": True,
                    "url": current_url or "",
                })
                pending = None
            continue
        clip = _TIMESTAMPS_CLIP_LINE_RE.match(line)
        if clip:
            h1, m1, s1, frac1, h2, m2, s2, frac2, _conf = clip.groups()
            pending = (_clock_seconds(h1, m1, s1, frac1),
                       _clock_seconds(h2, m2, s2, frac2))
            continue
        current_url = line
        pending = None
    if records:
        return records
    # 旧格式（第一个版本写的 5 列）：只能用于标记，没有 URL 不能导入。
    legacy = []
    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 4)
        if len(parts) != 5:
            continue
        name, start_text, end_text, actual_text, expected_text = parts
        start = _parse_time_token(start_text)
        end = _parse_time_token(end_text)
        try:
            actual = float(actual_text)
            expected = float(expected_text)
        except (TypeError, ValueError):
            continue
        if start is None or end is None or end <= start:
            continue
        legacy.append({
            "name": name, "start": start, "end": end,
            "actual": actual, "expected": expected,
            "shortfall": max(0.0, expected - actual), "accepted": True,
        })
    return legacy


def _short_delivery_match(short_records, source_key, start, end,
                          before=0.0, after=0.0, tolerance=0.3):
    """Return the short-delivery record that belongs to this clip, or ``None``.

    The recorded interval is the window that was actually requested (padding
    applied, clamped by its neighbours), while Review shows the detection
    interval, so the two are matched by overlap inside the clip's padded span and
    for the same source. Clips of one source no longer overlap after
    materialize's clamping, so the best overlap is unambiguous.
    """
    if not short_records or not source_key:
        return None
    span_start = max(0.0, float(start) - float(before)) - float(tolerance)
    span_end = float(end) + float(after) + float(tolerance)
    best = None
    best_overlap = 0.0
    for record in short_records:
        if str(record.get("name") or "") != str(source_key):
            continue
        try:
            record_start = float(record["start"])
            record_end = float(record["end"])
        except (KeyError, TypeError, ValueError):
            continue
        overlap = min(record_end, span_end) - max(record_start, span_start)
        if overlap > best_overlap:
            best = record
            best_overlap = overlap
    return best

def convert_seconds_to_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = int(round((seconds % 3600) % 60))
    if remaining_seconds == 60:
        minutes += 1
        remaining_seconds = 0
    if minutes == 60:
        hours += 1
        minutes = 0
    return f"{hours}:{minutes:02d}:{remaining_seconds:02d}"


def convert_seconds_to_timestamp_ms(seconds: float) -> str:
    """亚秒精度版（毫秒，四舍五入）：专供 timestamps txt 写入。

    整秒版会把 83.47s 写成 0:01:23，读回来漂移最多 1s——两遍工作流
    （跑检测 → 二遍 review）的 clip 边界因此对不上。
    """
    ms = int(round(float(seconds) * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _read_preferences_into(parser: configparser.ConfigParser, path: str) -> None:
    """读 preferences.ini：UTF-8 优先；旧版 GBK 文件回退本地编码并原地转存 UTF-8。

    老版本用 open() 默认编码（中文 Windows = GBK）写入；设置里存过非 ASCII
    路径的存量文件升级后用 UTF-8 读会抛 UnicodeDecodeError（注意它不是
    configparser.Error，不接住会让 app 启动即崩）。
    """
    try:
        parser.read(path, encoding="utf-8")
        return
    except UnicodeDecodeError:
        pass
    # 注意不能用 locale.getpreferredencoding——Python 开 UTF-8 模式时它返回
    # utf-8，等于没回退。旧文件是 ANSI 代码页写的，Windows 上显式用 mbcs。
    import locale
    import sys
    fallback_encoding = "mbcs" if sys.platform == "win32" \
        else locale.getpreferredencoding(False)
    parser.read(path, encoding=fallback_encoding)
    with open(path, "w", encoding="utf-8") as configfile:
        parser.write(configfile)


def format_detection_eta(done, total, recent_elapsed, window=10):
    """检测阶段逐 VOD 完成行里的进度估算后缀；无法估算时返回空串。

    recent_elapsed 取最近 window 个成功 VOD 的耗时（秒）——自适应
    缓存命中/未命中的阶段变化；失败的 VOD（快速失败）不计时也不计入，
    避免污染均值。done >= total（批已完成）或没有成功样本时不显示。
    """
    if total <= 0 or done <= 0 or done >= total or not recent_elapsed:
        return ""
    recent = list(recent_elapsed)[-window:]
    avg = sum(recent) / len(recent)
    remaining = int((total - done) * avg)
    h, rem = divmod(remaining, 3600)
    m, s = divmod(rem, 60)
    eta = f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"
    return f"(avg {int(avg // 60)}m{int(avg % 60):02d}s/VOD · estimated remaining ~{eta})"


# 网络中断耐心循环：测试者实测"断网一小会儿 → 整批 VOD 瞬间跳过"。
# 网络类失败（RST/超时/DNS）是立即返回的，没有任何等待，断网几十秒就会
# 烧穿整个批次。耐心循环按阶梯等待（总计 ~8.7 分钟）并在网络恢复后重试
# 失败集；永久性失败（VOD 已删等）照旧跳过。
_OUTAGE_WAIT_STEPS = (10, 30, 60, 120, 300)
_PROBE_HOSTS = {
    "twitch": ("twitch.tv", "www.twitch.tv"),
    "youtube": ("www.youtube.com", "youtube.com"),
    "bilibili": ("api.bilibili.com", "www.bilibili.com"),
}
_PROBE_HOSTS_DEFAULT = ("www.youtube.com", "twitch.tv", "www.bilibili.com")


def _probe_hosts_for(uploads):
    """从失败 upload 集合推断探测用的平台域名（用于网络连通性探针）。"""
    hosts = []
    for upload in uploads:
        try:
            if not upload.get_is_url():
                continue
            source = upload.get_source()
            platform = str(getattr(source, "platform", "") or "").lower()
            url = str(getattr(source, "source_url", "") or getattr(upload, "get_path", lambda: "")())
        except Exception:
            continue
        blob = f"{platform} {url}".lower()
        matched = False
        for key, candidates in _PROBE_HOSTS.items():
            if key in blob or any(h.split(".", 1)[0] in blob for h in candidates):
                hosts.extend(candidates)
                matched = True
                break
        if not matched:
            hosts.extend(_PROBE_HOSTS_DEFAULT)
    return list(dict.fromkeys(hosts)) or list(_PROBE_HOSTS_DEFAULT)


def network_probe_ok(hosts, dial=None, timeout=5.0):
    """任一 host 的 TCP:443 能建立连接即视为网络可达。dial 可注入以便测试。"""
    if dial is None:
        def dial(host, timeout):
            sock = socket.create_connection((host, 443), timeout=timeout)
            sock.close()
    for host in hosts:
        try:
            dial(host, timeout)
            return True
        except OSError:
            continue
    return False


def _cancellable_wait(seconds):
    """等待 seconds 秒；每 0.5s 检查一次取消。返回 False 表示被取消。"""
    end = time.monotonic() + max(0.0, float(seconds))
    while True:
        if cancel_pending():
            return False
        remaining = end - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(0.5, remaining))


def _outage_retry_cycles(failed_uploads, run_detection, probe_ok, wait_fn,
                         steps=None, index_base=0):
    """网络中断耐心循环：阶梯等待 + 探测通过后重试失败集。

    返回 (仍失败的 uploads, 恢复的数量)。wait_fn(seconds) 返回 False 表示
    用户取消，循环立即中止（剩余失败原样返回）。
    """
    steps = steps or _OUTAGE_WAIT_STEPS
    still = list(failed_uploads)
    recovered = 0
    for wait_s in steps:
        if not still:
            break
        if not wait_fn(wait_s):
            break
        if not probe_ok():
            print(f"{Fore.YELLOW}  Network probe still failing; "
                  f"waiting for the next cycle...")
            continue
        keep = []
        for retry_index, upload in enumerate(still):
            if run_detection(upload, index_base + retry_index):
                recovered += 1
            else:
                keep.append(upload)
        still = keep
    return still, recovered


def _resolve_txt_paths(output_video_path, configured_txt):
    """Resolve the base timestamps path for a processing session.

    Priority: 设置里自定义的 txt 名 > 默认 <输出目录>/timestamps.txt。
    检测写入 base 文件；reverify/review 写入派生的固定文件名
    （timestamps_reverified.txt / timestamps_selected.txt），每次覆盖，
    不按影片名命名，避免文件在输出目录里越积越多。
    """
    if configured_txt and configured_txt != "No file selected!":
        return configured_txt
    output_video_path = output_video_path or "."
    folder = (output_video_path if os.path.isdir(output_video_path)
              else os.path.dirname(output_video_path))
    return os.path.join(folder, "timestamps.txt")


def _compile_failure_label(compile_entries) -> str:
    """编译失败包装文案：本地批次不再顶着 "Remote segment" 的名字误导排查。"""
    has_remote = any(isinstance(entry.get("filename"), MediaSource)
                     for entry in compile_entries or [])
    return ("Remote segment materialization/compile failed" if has_remote
            else "Clip compilation failed")


def _txt_suffixed_path(txt_path, suffix):
    """Derive a fixed-suffix timestamps path (e.g. timestamps_reverified.txt)."""
    root, _ext = os.path.splitext(str(txt_path) or "")
    return root + suffix + ".txt"


# 固定名 timestamps 文件的语义（读取侧）：base 是纯检测结果，
# _reverified 含 reverify 追加的 [new] 片段，_selected 是上次 Review 后
# 真正参与编译的集合。检测分支只写；load 分支以前只读 base，
# 导致"跳过检测重跑"会丢掉 reverify 扩展（成片变短、切点生硬）。
# _reverified_selected 是"以 _reverified 为 base 再跑一遍 Review"的产物——
# 用户走两遍流程（先 reverify 找真打嗝片段，再 review 编译）时真正要读的就是它。
_TIMESTAMPS_FILE_KINDS = (
    ("", "detection only",
     "raw AI detection, no re-verify extras and no Review filtering"),
    ("_reverified", "detection + re-verify",
     "includes the extra [new] clips re-verify found (usually longer)"),
    ("_selected", "last compiled selection",
     "detection + re-verify after your Review selection"),
    ("_reverified_selected", "re-verify + last selection",
     "re-verify extras AND your Review selection (the two-pass workflow file)"),
    # 短交付清单本身就是一个合法 timestamps 文件（检测区间 + URL 头），所以
    # 它在这里等价于"只处理这些片段"。注意它**不参与 ask/newest 的自动选择**
    # （见 pick_timestamps_candidate）：否则每次跑完它都是最新文件、会被自动
    # 选中，普通一轮就只会处理短交付片段了。
    ("_short_deliveries", "short deliveries only",
     "just the clips whose last delivery was short (from the short-delivery report)"),
)
_TIMESTAMPS_PREFERENCE_VALUES = ("ask", "newest", "detection only",
                                 "detection + re-verify", "last compiled selection",
                                 "re-verify + last selection", "short deliveries only")
_TIMESTAMPS_KIND_INFO = {suffix: (suffix, label, description)
                         for suffix, label, description in _TIMESTAMPS_FILE_KINDS}
# 不参与 "newest"/"ask" 自动选择的 kind（必须由用户显式挑选）
_TIMESTAMPS_NO_AUTO_PICK_KINDS = ("_short_deliveries",)

# 同文件夹扫描的限制：只认 timestamps 家族的名字，且只在给定文件夹里找
# （不做全盘/递归搜索——多项目共用目录时那必然串味）。
_TIMESTAMPS_MAX_FOLDERS = 12
_TIMESTAMPS_MAX_PER_FOLDER = 20
_TIMESTAMPS_MAX_CANDIDATES = 40
_TIMESTAMPS_NAME_RE = re.compile(
    r'^(?P<stem>timestamps?|timestamp)'
    r'(?P<reverified>_reverified)?'
    r'(?P<selected>_selected)?$', re.IGNORECASE)


def timestamps_name_kind(stem, configured_stem=""):
    """Classify a file name stem as a timestamps file, or None when it isn't one.

    Accepts the ``timestamps`` family (singular/plural, optional
    ``_reverified`` / ``_selected`` suffixes, in the combinations the app itself
    writes) and the same suffixes on the configured file's stem, so a renamed or
    custom-named file is still recognised.
    """
    text = str(stem or "").strip()
    if not text:
        return None
    match = _TIMESTAMPS_NAME_RE.match(text)
    configured = str(configured_stem or "").strip()
    if match is None:
        # A custom "Timestamp Output File" name (e.g. MyProject.txt) has its own
        # family: MyProject_reverified.txt / MyProject_selected.txt.
        if not configured or not text.casefold().startswith(configured.casefold()):
            return None
        rest = text[len(configured):]
        suffix_match = re.fullmatch(r'(_reverified)?(_selected)?', rest, re.IGNORECASE)
        if suffix_match is None:
            return None
        suffix = (rest or "").lower()
    else:
        suffix = f"{match.group('reverified') or ''}{match.group('selected') or ''}".lower()
    return _TIMESTAMPS_KIND_INFO.get(suffix)


def timestamps_search_folders(output_path, base_txt, media_paths=()):
    """Folders to look in for existing timestamps files (same-folder scope only).

    The output folder and the configured timestamps folder always qualify; every
    folder that actually holds one of this batch's local media files qualifies
    too, which is where a two-pass workflow keeps its
    ``timestamps_reverified_selected.txt``. Nothing else is searched, so a shared
    download folder cannot pull in another project's file by accident (and every
    hit is still shown in the chooser with its folder).
    """
    folders = []

    def add(path):
        if not path:
            return
        try:
            candidate = os.path.abspath(str(path))
        except (OSError, ValueError):
            return
        if not os.path.isdir(candidate):
            return
        if any(os.path.normcase(candidate) == os.path.normcase(existing)
               for existing in folders):
            return
        if len(folders) >= _TIMESTAMPS_MAX_FOLDERS:
            return
        folders.append(candidate)

    if output_path:
        add(output_path if os.path.isdir(output_path)
            else os.path.dirname(output_path))
    if base_txt:
        add(os.path.dirname(base_txt))
    for path in media_paths or ():
        try:
            if path and os.path.isfile(path):
                add(os.path.dirname(path))
        except (OSError, ValueError):
            continue
    return folders


def timestamps_folder_candidates(folders, configured_txt=""):
    """Timestamps files found in ``folders``, newest name first per folder.

    Only names from the timestamps family are accepted (see
    ``timestamps_name_kind``); a random ``.txt`` next to the media is ignored.
    """
    configured_stem = ""
    if configured_txt and configured_txt != "No file selected!":
        configured_stem = os.path.splitext(os.path.basename(str(configured_txt)))[0]
    found = []
    seen = set()
    for folder in folders or ():
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        added_here = 0
        for name in names:
            if added_here >= _TIMESTAMPS_MAX_PER_FOLDER:
                break
            if len(found) >= _TIMESTAMPS_MAX_CANDIDATES:
                break
            if not name.lower().endswith(".txt"):
                continue
            stem = os.path.splitext(name)[0]
            info = timestamps_name_kind(stem, configured_stem)
            if info is None:
                continue
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            try:
                key = os.path.normcase(os.path.abspath(path))
            except (OSError, ValueError):
                continue
            if key in seen:
                continue
            seen.add(key)
            suffix, label, description = info
            found.append({
                "path": path, "kind": suffix, "label": label,
                "description": f"{description} (found in {os.path.basename(folder) or folder})",
                "folder": folder,
            })
            added_here += 1
    return found


def timestamps_load_candidates(base_txt, configured_txt="", legacy_paths=(), folders=()):
    """Existing timestamps files for this session, as pickable dicts.

    The fixed-name files are listed (base / ``_reverified`` / ``_selected`` /
    ``_reverified_selected``), plus any legacy ``timestamps.txt`` location for
    backward compatibility. With an explicit "Timestamp Output File" in Settings
    the same suffixes are derived from *that* name instead: the configured path is
    written to, so its derived files have to be readable too, and if the
    configured file itself is missing the remaining candidates still keep
    skip-detection usable.

    ``folders`` additionally scans those folders (the output folder, the
    configured folder and the folders that hold this batch's local media) for
    timestamps-family ``.txt`` files, so a two-pass workflow that keeps
    ``timestamps_reverified_selected.txt`` next to the videos no longer needs it
    to sit at the one configured path. Read-only: the caller decides what to load.
    """
    seen = set()
    candidates = []

    def add(path, kind, label, description, folder=None):
        if not path:
            return
        try:
            key = os.path.normcase(os.path.abspath(str(path)))
        except (OSError, ValueError):
            return
        if key in seen or not os.path.isfile(path):
            return
        seen.add(key)
        entry = {"path": str(path), "kind": kind, "label": label,
                 "description": description}
        if folder:
            entry["folder"] = str(folder)
        candidates.append(entry)

    configured = (configured_txt
                  if configured_txt and configured_txt != "No file selected!"
                  else "")
    root = configured or base_txt
    for suffix, label, description in _TIMESTAMPS_FILE_KINDS:
        path = _txt_suffixed_path(root, suffix) if suffix else root
        if configured and not suffix:
            add(path, "custom", "configured file", "the path set in Settings")
            continue
        add(path, suffix, label, description)
    for path in legacy_paths:
        add(path, "", "detection only",
            "raw AI detection, no re-verify extras and no Review filtering")
    for candidate in timestamps_folder_candidates(folders, configured_txt):
        add(candidate["path"], candidate["kind"], candidate["label"],
            candidate["description"], folder=candidate.get("folder"))
    return candidates


def timestamps_file_summary(path):
    """Clip counts + mtime for the chooser (best effort, never raises)."""
    try:
        with_videos, _without = _parse_timestamps_txt(path)
    except Exception:
        return None
    clips = 0
    new_clips = 0
    suspect_clips = 0
    for entry in with_videos:
        for ts in entry.get("timestamps", []):
            clips += 1
            if ts.get("source") == "new":
                new_clips += 1
            if ts.get("suspect"):
                suspect_clips += 1
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    return {"clips": clips, "new": new_clips, "suspect": suspect_clips,
            "mtime": mtime,
            "mtime_text": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))
            if mtime else "unknown"}


def _timestamps_kind_priority(kind):
    """Tie-break when mtimes are equal: most-processed file first."""
    return {"_reverified_selected": 4, "_selected": 3, "_reverified": 2,
            "custom": 1, "": 0}.get(kind, 0)


def pick_timestamps_candidate(candidates, preference="ask", summaries=None):
    """Choose which candidate to load. Returns the dict or None.

    ``preference`` is either "ask"/"newest" (newest mtime wins) or a file kind
    label from the chooser ("detection only" / "detection + re-verify" /
    "last compiled selection" / "short deliveries only").

    A short-delivery list is rewritten on every run, so it is always the newest
    file: it is therefore **excluded from the automatic (ask/newest) choice** and
    only loads when the user picks it explicitly. Otherwise an ordinary run would
    silently process only the clips that were short last time.
    """
    if not candidates:
        return None
    summaries = summaries or {}
    if preference not in (None, "", "ask", "newest"):
        for candidate in candidates:
            if candidate.get("label") == preference:
                return candidate
    auto = [candidate for candidate in candidates
            if candidate.get("kind") not in _TIMESTAMPS_NO_AUTO_PICK_KINDS]
    if not auto:
        return None

    def sort_key(candidate):
        info = summaries.get(candidate["path"]) or {}
        return (info.get("mtime") or 0.0,
                _timestamps_kind_priority(candidate.get("kind", "")))
    return max(auto, key=sort_key)


def _save_selected_txt(dict_list, txt_path):
    """保存审核后勾选的片段到固定的 timestamps_selected.txt（派生自 base 文件，
    仅含用户勾选的片段）。"""
    if not txt_path or txt_path == "No file selected!" or not dict_list:
        return
    try:
        selected_path = _txt_suffixed_path(txt_path, "_selected")
        with open(selected_path, 'w', encoding='utf-8') as f:
            for entry in dict_list:
                f.write(f"{get_source_persistence_name(entry['filename'])}\n")
                for ts in entry['timestamps']:
                    s = convert_seconds_to_timestamp_ms(ts['start'])
                    e = convert_seconds_to_timestamp_ms(ts['end'])
                    marker = " [new]" if ts.get('source') == 'new' else ""
                    if ts.get('suspect'):
                        marker += " [suspect]"
                    f.write(f"{s} - {e}, confidence: {ts['pred']}{marker}\n")
                f.write("\n")
        print(f"{Fore.GREEN}Saved selected clips to {selected_path}")
    except Exception as e:
        print(f"{Fore.YELLOW}Could not save selected timestamps: {e}")


def _read_text_lines(path):
    """Read a timestamps txt as UTF-8 (BOM tolerant) with a legacy fallback.

    ``open()`` 只创建解码器、不读数据，所以旧编码文件在旧实现里会在迭代到一半时
    抛 UnicodeDecodeError（回退分支永远轮不到）。这里先整体读入再返回 StringIO。
    """
    import io
    import locale
    with open(path, 'rb') as handle:
        raw = handle.read()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        fallback = locale.getpreferredencoding(False) or 'utf-8'
        print(f"WARNING: {path} is not UTF-8; retrying as {fallback}. "
              f"Please re-save it as UTF-8.")
        text = raw.decode(fallback, errors='replace')
    return io.StringIO(text)


# timestamps txt 的 clip 行；section 头是"任何不是 clip 行的非空行"。
_TIMESTAMPS_CLIP_LINE_RE = re.compile(
    r'(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?\s*-'
    r'\s*(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?,'
    r'\s*confidence:\s*([\d.]+)(?:\s*\[new\])?')


def media_identity_key(value, base_dir=None):
    """Stable comparison key for a media identity (URL or path).

    URLs compare case-insensitively; paths compare Windows-style (case + slash
    direction) after resolving relative names against ``base_dir``, so
    ``movie.mp4`` next to the timestamps file and the absolute path of the same
    file are recognised as one entry.
    """
    text = str(value).strip()
    if text.lower().startswith(("http://", "https://")):
        return text.casefold()
    if base_dir and not os.path.isabs(text):
        text = os.path.join(str(base_dir), text)
    return os.path.normcase(os.path.normpath(text))


def dedupe_new_media_paths(paths, uploaded_videos):
    """Split ``paths`` into the ones not already in ``uploaded_videos``.

    返回 (fresh, skipped)。同一个本地文件可以加两次（两次 Add Video Files、对同一
    个文件夹跑两遍 Add Folder、先加文件夹再单独加里面的文件），而下游没有任何
    按 filename 去重：该源会被完整检测两次（长 VOD 是几个小时），Combine 打开时
    它的片段还会在成片里出现两次。add_video_url 早有 stable_source_id 去重，
    import_urls_from_timestamps 用 media_identity_key，本地路径这条路径没有。

    身份规则与 import_urls_from_timestamps 一致（url 和 path 都比），所以
    Full Download 之后"URL 条目已经指向这个本地文件"也算重复。
    """
    existing = set()
    for upload in uploaded_videos:
        getter = getattr(upload, "get_url", None)
        for value in (getter() if callable(getter) else None,
                      upload.get_path() if hasattr(upload, "get_path") else upload):
            if value:
                existing.add(media_identity_key(value))
    fresh = []
    skipped = 0
    for path in paths:
        key = media_identity_key(path)
        if key in existing:
            skipped += 1
            continue
        existing.add(key)
        fresh.append(path)
    return fresh, skipped


_TIMESTAMPS_EMPTY_MARKER = "# no timestamps"
_QUEUE_TXT_HEADER = "# AutoComper media list"


def timestamps_txt_headers(txt_path):
    """Section headers of a timestamps txt: the media identity of each block.

    Remote sections are written as their source URL and local ones as a file
    path (``get_source_persistence_name``), so this is what makes "queue every
    URL from an old timestamps file" possible without re-adding them by hand.
    Returns [{"kind": "url"|"local"|"other", "value": str, "has_timestamps": bool,
    "marked_empty": bool}], deduplicated in file order.

    ``marked_empty`` is True only for a section this program wrote with
    ``_TIMESTAMPS_EMPTY_MARKER`` - i.e. a source that was detected and produced no
    events, which the import must leave out (adding it back would only buy another
    resolve/probe pass next run). A section with neither clips nor the marker stays
    importable: that is a hand-written or older listing whose whole point is to queue
    those URLs again.
    """
    headers = []
    by_key = {}
    current = None
    with _read_text_lines(txt_path) as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                current = None
                continue
            if line == _TIMESTAMPS_EMPTY_MARKER:
                if current is not None:
                    current["marked_empty"] = True
                continue
            if line.startswith("#"):
                # 注释行：导出队列文件写的头部，以及手写备注。既不是媒体身份，也不结束
                # 当前 section（"# no timestamps" 已在上面处理）。
                continue
            if _TIMESTAMPS_CLIP_LINE_RE.match(line):
                if current is not None:
                    current["has_timestamps"] = True
                continue
            if line.lower().startswith(("http://", "https://")):
                kind = "url"
            elif _looks_like_media_path(line):
                kind = "local"
            else:
                kind = "other"
            key = (kind, media_identity_key(line))
            existing = by_key.get(key)
            if existing is not None:
                # 同一个标题出现第二次：后续 clip / 标记仍属于它，指回原字典以免漏标。
                current = existing
                continue
            current = {"kind": kind, "value": line, "has_timestamps": False,
                       "marked_empty": False}
            by_key[key] = current
            headers.append(current)
    return headers


def _looks_like_media_path(value):
    """True for absolute/relative paths and bare media file names.

    手编或早期版本写出的本地条目可能只有文件名（没有目录），不能因为"没有路径
    分隔符"就当成无法识别的标题丢掉。
    """
    if os.path.isabs(value) or os.path.sep in value or "/" in value:
        return True
    return os.path.splitext(value)[1].lower() in _TIMESTAMPS_MEDIA_SUFFIXES


def uploads_from_timestamps_headers(headers, media_type="video", exists=os.path.isfile,
                                    base_dir=None):
    """Turn parsed headers into MediaUpload entries, keeping the file order.

    Returns ``(uploads, stats)``. Local headers are only added when the file
    still exists (relative names resolve against ``base_dir``, normally the
    folder of the timestamps file); anything else is counted as skipped so the
    caller can say so instead of silently dropping entries.
    """
    uploads = []
    stats = {"url": 0, "local": 0, "skipped": 0, "empty": 0}
    seen = set()
    for header in headers:
        kind = header.get("kind")
        value = str(header.get("value") or "").strip()
        if not value:
            continue
        if header.get("marked_empty") is True:
            # 本程序写入的"检测过但没有任何片段"的条目（_TIMESTAMPS_EMPTY_MARKER）：
            # 加回列表只会让下次运行为它再走一遍解析/探测，所以不导入，只计数告知。
            # 注意：没有标记、也没有片段的条目仍然导入 —— 那种文件（手写/旧版导出的
            # URL 清单）的全部意义就是把 URL 重新排进列表。
            stats["empty"] += 1
            continue
        key = (kind, media_identity_key(value, base_dir))
        if key in seen:
            continue
        seen.add(key)
        if kind == "url":
            uploads.append(MediaUpload(value, media_type, True, value))
            stats["url"] += 1
        elif kind == "local":
            candidate = value
            if base_dir and not os.path.isabs(candidate):
                candidate = os.path.join(base_dir, candidate)
            if exists(candidate):
                uploads.append(MediaUpload(candidate, media_type))
                stats["local"] += 1
            else:
                stats["skipped"] += 1
        else:
            stats["skipped"] += 1
    return uploads, stats


def _write_timestamps_txt(dict_list, txt_path):
    """Write the current dict_list timestamps to txt_path (UTF-8).

    Reverify 会更新 dict_list（合并 source='new' 的 clips + auto-deselect），
    因此 .txt 需要在 reverify 之后再写一次，才能反映最终编译用的片段。
    新增的 reverify clips 用 "[new]" 后缀标记，方便下次 review 区分。
    """
    if not txt_path or txt_path == "No file selected!":
        return False
    timestamps_text = ""
    found_timestamps = False
    for entry in dict_list:
        timestamps_text += f"{get_source_persistence_name(entry['filename'])}\n"
        if not entry.get('timestamps'):
            # 空条目（这个源检不出任何声音）照样写名字——它对用户有信息量，但加一行标记，
            # 解析器和导入侧才知道"这不是一个有片段的条目"，不会把它当成源拖回列表
            # （见 timestamps_txt_headers / uploads_from_timestamps_headers）。
            timestamps_text += f"{_TIMESTAMPS_EMPTY_MARKER}\n"
        for ts in entry.get('timestamps', []):
            marker = " [new]" if ts.get('source') == 'new' else ""
            if ts.get('suspect'):
                marker += " [suspect]"
            timestamps_text += (
                f"{convert_seconds_to_timestamp_ms(ts['start'])} - "
                f"{convert_seconds_to_timestamp_ms(ts['end'])}, "
                f"confidence: {ts['pred']}{marker}\n"
            )
            found_timestamps = True
        timestamps_text += "\n"
    if not found_timestamps:
        return False
    try:
        with open(txt_path, 'w', encoding="utf-8") as file:
            file.write(timestamps_text)
        return True
    except OSError as exc:
        # 以前静默返回 False：目录不存在（换机/删目录的配置）时用户完全看不出
        # 时间戳没保存，下一轮还会奇怪"为什么成片变短了"。
        print(f"{Fore.YELLOW}Could not save timestamps to {txt_path}: "
              f"{exc}{Style.RESET_ALL}")
        return False


def queue_source_lines(uploaded_videos):
    """The queued sources as txt lines, in list order and without duplicates.

    A remote entry is exported as its **URL** - that is what the user picked, and what a
    later run should resolve again (an entry downloaded by Full Download still carries its
    URL). A local file is exported as its full path. Picking VODs out of a long channel or
    playlist takes a long time, so the list must survive closing the program.
    """
    lines = []
    seen = set()
    for upload in uploaded_videos or ():
        getter = getattr(upload, "get_url", None)
        url = getter() if callable(getter) else None
        if url:
            value = str(url).strip()
        else:
            getter = getattr(upload, "get_path", None)
            value = str(getter() if callable(getter) else upload or "").strip()
        if not value:
            continue
        key = media_identity_key(value)
        if key in seen:
            continue
        seen.add(key)
        lines.append(value)
    return lines


def write_queue_txt(lines, txt_path):
    """Write queued sources so they can be queued again after a restart.

    The format is exactly what **Import URLs from Timestamps .txt** already reads: one
    media identity per line. The comment header is for the human reader, and both
    importers skip comment lines.
    Returns ``(ok, error_message)``.
    """
    try:
        with open(txt_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_QUEUE_TXT_HEADER + "\n")
            handle.write("# Re-add these sources with Add Media > "
                         "Import URLs from Timestamps .txt\n")
            handle.write("\n")
            for line in lines:
                handle.write(str(line) + "\n")
        return True, None
    except OSError as exc:
        return False, str(exc)


def _index_uploads_for_timestamp_match(uploaded_videos):
    """Index the current list so a loaded timestamps file can be matched back to it.

    Entries that are still URLs are matched by their source URL (that is the title the
    detection result records for Remote Stream / Audio Cache). Everything else is matched by
    the basename of its path, which includes an entry that carries a resolved source but has
    already been downloaded by Full Download: `handle_url_downloads` calls
    `set_path(...)`/`set_is_url(False)` and keeps the source attached, and the result is then
    written with the **local path** as its title, so without the basename entry every one of
    those titles prints "Not in list" and the film is compiled without them (round 47 audit
    P1-2).
    """
    remote_name_map = {}
    basename_map = {}
    for video in uploaded_videos:
        source = video.get_source()
        if source is not None and video.get_is_url():
            remote_name_map[source.source_url] = source
            continue
        base = os.path.basename(video.get_path())
        basename_map.setdefault(base, []).append(video.get_path())
    return remote_name_map, basename_map


def _parse_timestamps_txt(txt_path):
    """Parse timestamps.txt -> (with videos, without videos)"""
    with_videos = []
    without_videos = []
    current_file = None
    current_ts = []
    # utf-8-sig 兼容记事本保存出的 BOM；GBK 等旧编码回退本地编码并提示。
    with _read_text_lines(txt_path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                if current_file:
                    target = with_videos if current_ts else without_videos
                    target.append({'filename': current_file, 'timestamps': current_ts})
                current_file = None
                current_ts = []
                continue
            if line == _TIMESTAMPS_EMPTY_MARKER:
                # 空条目标记（_write_timestamps_txt 写的）：它不是文件名，跳过即可，
                # 该条目随后由空行收尾并进入 without_videos。
                continue
            if line.startswith("#"):
                # 注释行（导出队列文件的头部 / 手写备注）：不是标题，也不结束当前 section。
                continue
            m = _TIMESTAMPS_CLIP_LINE_RE.match(line)
            if m:
                h1, m1, s1, frac1, h2, m2, s2, frac2, conf = m.groups()

                def _seconds(h, mi, s, frac):
                    value = int(h) * 3600 + int(mi) * 60 + int(s)
                    if frac:
                        value += int(frac) / (10 ** len(frac))
                    return value

                # 用户手编文件常见三类脏数据：分钟/秒越界、区间倒置、
                # conf 是 "1.2.3" 这类 float() 会炸的串。全部跳过并告警，
                # 不让一行垃圾中断整个批次加载。
                if int(m1) > 59 or int(s1) > 59 or int(m2) > 59 or int(s2) > 59:
                    print(f"WARNING: skipping line {line_no} (minute/second out of "
                          f"range): {line!r}")
                    continue
                s = _seconds(h1, m1, s1, frac1)
                e = _seconds(h2, m2, s2, frac2)
                if e <= s:
                    print(f"WARNING: skipping line {line_no} (end <= start): {line!r}")
                    continue
                try:
                    pred = float(conf)
                except ValueError:
                    print(f"WARNING: skipping line {line_no} (malformed confidence): "
                          f"{line!r}")
                    continue
                ts = {'start': s, 'end': e, 'pred': pred}
                # 保留 reverify 的 "[new]" 标记：加载同一个 timestamps 基础文件后
                # ReviewDialog 才能正确显示 New/Original 并做 auto-deselect。
                if '[new]' in line:
                    ts['source'] = 'new'
                # 恢复 suspect 软标记：二遍 review 时才能预取消勾选 + 红字 + 计数。
                if '[suspect]' in line:
                    ts['suspect'] = True
                current_ts.append(ts)
            else:
                # 残缺行此前会被静默当作新标题，把前一段的所有 clip 改挂到
                # 这行文字上（整段历史丢失且无任何提示）。现在先落袋前一段，
                # 再接受新标题并显式告警。
                if current_file is not None and current_ts:
                    with_videos.append(
                        {'filename': current_file, 'timestamps': current_ts})
                    print(f"WARNING: line {line_no} does not look like an interval; "
                          f"previous clips were saved under "
                          f"{current_file!r} and a NEW media title starts here: "
                          f"{line!r}")
                    current_ts = []
                elif current_file is not None:
                    print(f"WARNING: replacing empty section header: "
                          f"{current_file!r} -> {line!r}")
                elif current_ts:
                    target = with_videos if current_ts else without_videos
                    target.append({'filename': None, 'timestamps': current_ts})
                    print(f"WARNING: clips appeared before any URL/media title at "
                          f"line {line_no}; they were kept but have no source.")
                    current_ts = []
                current_file = line
    if current_file:
        target = with_videos if current_ts else without_videos
        target.append({'filename': current_file, 'timestamps': current_ts})
    return with_videos, without_videos




def _scan_reverify_audio(raw, scan_windows, precision, focus_idx, threshold,
                         ort_session, verify_block_size, direct_accept,
                         logger=None, timestamp_offset=0):
    """Scan PCM samples and return accepted new timestamps."""
    import numpy as _np
    from sound_reader import compute_timestamps as _compute_ts

    # 与写入侧（remote_media.PCM_SCAN_SAMPLE_RATE）共用一个常量：两边不一致会把
    # 片段位置整体缩放（round 47 审计 P1-1）。
    sample_rate = PCM_SCAN_SAMPLE_RATE
    checked = dskip = confirmed = rejected = 0
    if logger:
        windows_iter = proglog.default_bar_logger(logger).iter_bar(block=scan_windows)
    else:
        windows_iter = scan_windows
    found = []
    for ws, we in windows_iter:
        checked += 1
        si = max(0, int(ws * sample_rate))
        ei = min(len(raw), int(we * sample_rate))
        if ei - si < sample_rate:
            continue
        slice_audio = raw[si:ei].astype(_np.float32) / 32767.0
        frame_count = sample_rate * verify_block_size
        if len(slice_audio) < frame_count:
            continue
        num_blocks = len(slice_audio) // frame_count
        blocks = slice_audio[:num_blocks * frame_count].reshape(num_blocks, frame_count)
        for b_idx in range(num_blocks):
            block = blocks[b_idx]
            raw_block = block
            rms = _np.sqrt(_np.mean(block ** 2))
            if rms > 0.005:
                block = block.copy() * min(2.5, 0.25 / rms)
            preds = ort_session.run(["output"], {
                "input": block.reshape(1, -1).astype(_np.float32)
            })[0]
            block_offset = b_idx * verify_block_size + timestamp_offset
            for ts in _compute_ts(preds[0], precision, threshold, focus_idx, block_offset):
                # 用未做 DRC 的原始 block 量 clip 区间的真实能量：DRC 会把安静
                # 片段抬 2.5x 骗过模型，但成片播放的是未提升的原始音频，几乎
                # 听不见 = "no sound" 假阳。能量不足直接拒绝。
                rel_s = max(0, int((ts['start'] - block_offset) * sample_rate))
                rel_e = min(len(raw_block), int((ts['end'] - block_offset) * sample_rate))
                if rel_e - rel_s < sample_rate:
                    rejected += 1
                    continue
                clip_energy = _np.sqrt(_np.mean(raw_block[rel_s:rel_e] ** 2))
                if clip_energy < REVERIFY_ENERGY_FLOOR:
                    rejected += 1
                    continue
                if ts['pred'] > direct_accept:
                    ts['source'] = 'new'
                    found.append(ts)
                    dskip += 1
                elif not ts['suspect'] and (
                        ts.get('top1_score', 1.0) >= ts.get('runner_up', 0.0) * REVERIFY_MARGIN):
                    ts['source'] = 'new'
                    found.append(ts)
                    confirmed += 1
                else:
                    rejected += 1
    return found, checked, dskip, confirmed, rejected


def _merge_reverify_timestamps(timestamps):
    def merge_group(group):
        if not group:
            return []
        group.sort(key=lambda item: item['start'])
        merged = [group[0]]
        for ts in group[1:]:
            if ts['start'] <= merged[-1]['end'] + 2.0:
                merged[-1]['end'] = max(merged[-1]['end'], ts['end'])
                merged[-1]['pred'] = max(merged[-1]['pred'], ts['pred'])
            else:
                merged.append(ts)
        return merged

    def resolve_pair(a, b):
        """Resolve two connected clips where a.start <= b.start.

        Cross-source (original vs new) uses coverage/adjacency rules so a
        reverify re-detection can never shift a good original's boundary worse:
        - new fully covers original -> keep new (superset refinement)
        - adjacent (new.start >= orig.end, within gap) -> merge into one union
        - partial overlap -> keep the longer; near-tie (<=1s) -> keep original
        Same-source pairs keep the legacy "longer wins" behaviour.
        Returns the clip to keep (a, b, or a merged dict).
        """
        a_orig = a.get('source') == 'original'
        b_orig = b.get('source') == 'original'
        if a_orig != b_orig:
            orig, new = (a, b) if a_orig else (b, a)
            if new['start'] <= orig['start'] and new['end'] >= orig['end']:
                return new
            if new['start'] >= orig['end']:
                merged = dict(new)
                merged['start'] = min(orig['start'], new['start'])
                merged['end'] = max(orig['end'], new['end'])
                merged['pred'] = max(orig.get('pred', 0), new.get('pred', 0))
                merged['source'] = 'new'
                return merged
            d_orig = orig['end'] - orig['start']
            d_new = new['end'] - new['start']
            if d_new > d_orig + _REVERIFY_NEAR_TIE_EPS:
                return new
            return orig
        d_a = a['end'] - a['start']
        d_b = b['end'] - b['start']
        return a if d_a >= d_b else b

    originals = merge_group([t for t in timestamps if t.get('source') == 'original'])
    news = merge_group([t for t in timestamps if t.get('source') == 'new'])
    result = originals + news
    result.sort(key=lambda item: item['start'])
    i = 0
    while i < len(result) - 1:
        a, b = result[i], result[i + 1]
        if b['start'] > a['end'] + _REVERIFY_ADJ_GAP:
            i += 1
            continue
        kept = resolve_pair(a, b)
        if kept is a:
            result.pop(i + 1)
        elif kept is b:
            result.pop(i)
        else:
            result[i] = kept
            result.pop(i + 1)
    return [t for t in result if t['end'] - t['start'] > 0.5]


def _read_wav_pcm(path, target_rate=None):
    """Read a 16-bit WAV as mono int16 samples at the scanner's rate.

    The scanner (`_scan_reverify_audio`) maps frame indices to seconds at
    ``PCM_SCAN_SAMPLE_RATE``, so a file recorded at another rate must be converted here
    instead of being read as if it were already at that rate: a 48 kHz window read as
    32 kHz used to place every [new] clip 1.5x too late and scan only the first 6.67 s of
    each window (round 47 audit P1-1).
    """
    import wave
    import numpy as _np

    if target_rate is None:
        target_rate = PCM_SCAN_SAMPLE_RATE
    target_rate = int(target_rate)
    with wave.open(str(path), 'rb') as audio:
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        rate = int(audio.getframerate() or target_rate)
        if width != 2:
            raise ValueError(f"remote reverify requires 16-bit WAV, got {width * 8}-bit")
        samples = _np.frombuffer(audio.readframes(audio.getnframes()), dtype=_np.int16)
    if channels > 1:
        samples = samples[:len(samples) - (len(samples) % channels)]
        samples = samples.reshape(-1, channels).mean(axis=1).astype(_np.int16)
    if rate != target_rate and len(samples) > 1:
        # 线性重采样足够：调用方只做互相关/模型推理，但**必须**让"第 n 个采样 =
        # n / target_rate 秒"这句话成立，位置映射才不会整体缩放。
        count = max(1, int(round(len(samples) * target_rate / float(rate))))
        source_positions = _np.arange(len(samples), dtype=_np.float64)
        target_positions = _np.linspace(0.0, float(len(samples) - 1), count)
        samples = _np.interp(target_positions, source_positions, samples).astype(_np.int16)
    return samples


def _dispose_retained_audio(retainer):
    """Drop one source's retained detection audio (None-safe and repeat-safe)."""
    if retainer is None:
        return
    try:
        retainer.close()
    except Exception:                                    # noqa: BLE001
        pass


def _verify_and_expand(dict_list, selected_model, window=5.0,
                       precision=100, block_size=600, logger=None,
                       focus_idx=58, threshold=0.30, ort_session=None,
                       verify_block_size=10, direct_accept=0.75,
                       use_gpu=True, cache_store=None, refresh_func=None,
                       audio_cache_paths=None, progress_callback=None,
                       retained_audio=None):
    """Reverify local files and remote sources without downloading remote video.

    ``retained_audio`` maps a source id to the ``sound_reader.RetainedHitAudio`` that
    detection filled while it was already reading that source's audio. A scan window that
    is fully covered by it is scanned from that PCM instead of being downloaded again;
    anything not covered (cached detection result from an earlier run, a resumed block, a
    window that runs past the end of the stream) falls back to the normal fetch.
    """
    retained_audio = retained_audio or {}
    try:
        return _verify_and_expand_impl(
            dict_list, selected_model, window=window, precision=precision,
            block_size=block_size, logger=logger, focus_idx=focus_idx,
            threshold=threshold, ort_session=ort_session,
            verify_block_size=verify_block_size, direct_accept=direct_accept,
            use_gpu=use_gpu, cache_store=cache_store, refresh_func=refresh_func,
            audio_cache_paths=audio_cache_paths, progress_callback=progress_callback,
            retained_audio=retained_audio,
        )
    finally:
        # 检测音频只在本次 re-verify 期间有用：扫描一结束就删，别把几小时的临时音频留在盘上。
        for retainer in list(retained_audio.values()):
            _dispose_retained_audio(retainer)
        retained_audio.clear()


def _verify_and_expand_impl(dict_list, selected_model, window=5.0,
                            precision=100, block_size=600, logger=None,
                            focus_idx=58, threshold=0.30, ort_session=None,
                            verify_block_size=10, direct_accept=0.75,
                            use_gpu=True, cache_store=None, refresh_func=None,
                            audio_cache_paths=None, progress_callback=None,
                            retained_audio=None):
    if not dict_list:
        return dict_list
    ensure_temp_dir()

    # 主检测 threshold 很低时（0.2-0.5），threshold*0.6 会跌进 98% 假阳噪声带。
    # reverify 只在主阈值的基础上降一点，且绝不低于独立下限 REVERIFY_FLOOR。
    scan_threshold = max(float(threshold) * 0.6, REVERIFY_FLOOR)

    if ort_session is None:
        import onnxruntime as ort
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if use_gpu else ['CPUExecutionProvider']
        try:
            ort_session = ort.InferenceSession(selected_model, sess_options, providers=providers)
        except Exception:
            ort_session = ort.InferenceSession(selected_model, sess_options, providers=['CPUExecutionProvider'])

    sample_rate = PCM_SCAN_SAMPLE_RATE
    checked = dskip = confirmed = rejected = 0
    reused_windows = 0
    for entry in dict_list:
        filename = entry['filename']
        cached_audio = None
        if isinstance(filename, MediaSource) and audio_cache_paths:
            cached_audio = audio_cache_paths.get(stable_source_id(filename))
            if cached_audio is not None and not Path(cached_audio).is_file():
                cached_audio = None
        scan_filename = cached_audio or filename
        original_ts = entry.get('timestamps', [])
        if not original_ts:
            continue
        for ts in original_ts:
            ts.setdefault('source', 'original')

        try:
            if isinstance(filename, MediaSource) and cached_audio is None:
                if not filename.audio_url:
                    raise ValueError("MediaSource has no audio_url")
                scan_windows = []
                for ts in original_ts:
                    ws = max(0.0, float(ts['start']) - window)
                    we = float(ts['end']) + window
                    if filename.duration is not None:
                        we = min(we, float(filename.duration))
                    if we <= ws:
                        continue
                    if scan_windows and ws <= scan_windows[-1][1] + 1:
                        scan_windows[-1] = (scan_windows[-1][0], max(scan_windows[-1][1], we))
                    else:
                        scan_windows.append((ws, we))

                new_timestamps = []
                window_total = len(scan_windows)
                retained = retained_audio.get(stable_source_id(filename))
                if retained is not None and retained.window_count:
                    print(
                        f"{Fore.CYAN}Verification: {retained.describe()} of this source's "
                        f"audio are already kept from detection and will not be downloaded "
                        f"again.{Style.RESET_ALL}")
                for window_index, (ws, we) in enumerate(scan_windows):
                    # 任务边界（每个校验窗口取音频之前）：暂停在这里等待，取消优先。
                    if pause_or_cancel(cancel_pending):
                        raise InterruptedError("Verify cancelled by user.")
                    # 检测刚读过这段音频（RetainedHitAudio）：能整窗覆盖就用它扫描，
                    # 省掉一次小窗口下载。覆盖不全时（旧缓存结果/边界/流提前结束）
                    # 照旧走下载，绝不用拼接出来的音频冒充原时间轴。
                    retained_pcm = (retained.read(ws, we)
                                    if retained is not None else None)
                    if retained_pcm is not None:
                        duration = len(retained_pcm) / sample_rate
                        found, scans, skipped, accepted, refused = _scan_reverify_audio(
                            retained_pcm, [(0.0, duration)], precision, focus_idx,
                            scan_threshold, ort_session, verify_block_size,
                            direct_accept, logger, timestamp_offset=ws)
                        new_timestamps.extend(found)
                        checked += scans
                        dskip += skipped
                        confirmed += accepted
                        rejected += refused
                        reused_windows += 1
                        print(
                            f"{Fore.CYAN}Verification: reusing detected audio "
                            f"[{window_index + 1}/{window_total}] ({ws:g}-{we:g}s) for "
                            f"{get_source_display_name(filename)} "
                            f"(no download){Style.RESET_ALL}")
                        if progress_callback is not None:
                            progress_callback({
                                "title": "Verification",
                                "current_line": (
                                    f"Scanning audio already read "
                                    f"[{window_index + 1}/{window_total}]"
                                ),
                                "percent_line": (
                                    f"Progress: "
                                    f"{int((window_index + 1) / window_total * 100)}%"
                                ),
                                "speed_line": "Speed: --",
                                "eta_line": "ETA: --",
                            })
                        continue
                    print(
                        f"{Fore.CYAN}Verification: fetching audio "
                        f"[{window_index + 1}/{window_total}] "
                        f"({ws:g}-{we:g}s) for "
                        f"{get_source_display_name(filename)}")
                    if progress_callback is not None:
                        progress_callback({
                            "title": "Verification",
                            "current_line": (
                                f"Fetching verification audio "
                                f"[{window_index + 1}/{window_total}]"
                            ),
                            "percent_line": (
                                f"Progress: "
                                f"{int((window_index + 1) / window_total * 100)}%"
                            ),
                            "speed_line": "Speed: --",
                            "eta_line": "ETA: --",
                        })

                    def fetch_progress(current, total, elapsed):
                        if progress_callback is not None:
                            sample = format_fetch_progress(current, total, elapsed)
                            sample["title"] = (
                                f"Verification: audio "
                                f"[{window_index + 1}/{window_total}]"
                            )
                            progress_callback(sample)

                    temporary = tempfile.NamedTemporaryFile(
                        suffix='.wav', prefix='reverify-', dir=TEMP_DIR, delete=False)
                    temporary.close()
                    try:
                        audio_path = fetch_segment(
                            filename, ws, we, temporary.name,
                            cache_store=cache_store, audio_only=True, codec='pcm_s16le',
                            refresh_func=refresh_func, logger=print,
                            progress_callback=fetch_progress,
                            # 落点校验的参照与检测一致：检测跑在缓存音频上就用缓存
                            # （reverify 才是在同一条时间轴上复核）。
                            placement_reference=("cache" if cached_audio
                                                 else "stream"))
                        raw = _read_wav_pcm(audio_path)
                        duration = len(raw) / sample_rate
                        expected_window = we - ws
                        if (expected_window > 1.0 and duration > 0
                                and duration < expected_window * 0.5):
                            print(
                                f"{Fore.YELLOW}  Verify window fetch too short for "
                                f"{get_source_display_name(filename)} "
                                f"({duration:g}s vs expected ~{expected_window:g}s); "
                                f"skipping this window.")
                            continue
                        found, scans, skipped, accepted, refused = _scan_reverify_audio(
                            raw, [(0.0, duration)], precision, focus_idx, scan_threshold,
                            ort_session, verify_block_size, direct_accept, logger)
                        for ts in found:
                            ts['start'] += ws
                            ts['end'] += ws
                        new_timestamps.extend(found)
                        checked += scans
                        dskip += skipped
                        confirmed += accepted
                        rejected += refused
                    finally:
                        try:
                            os.remove(temporary.name)
                        except OSError:
                            pass
                entry['timestamps'] = _merge_reverify_timestamps(original_ts + new_timestamps)
                continue

            source_label = (
                get_source_display_name(filename)
                if isinstance(filename, MediaSource) else os.path.basename(str(filename))
            )
            # 只扫描 clips 周围的窗口，绝不整片解码：几小时直播音频转成 PCM
            # 写入临时文件要数十分钟（Audio Cache 全量 reverify 卡顿的根因）。
            # 对每个合并窗口用 ffmpeg -ss/-to 精确提取小段，扫描后再丢弃。
            max_dur = getattr(filename, "duration", None)
            if max_dur is None:
                try:
                    max_dur = _get_video_duration(scan_filename)
                except Exception:
                    max_dur = None
            scan_windows = []
            for ts in original_ts:
                ws = max(0.0, float(ts['start']) - window)
                we = float(ts['end']) + window
                if max_dur is not None:
                    we = min(we, float(max_dur))
                if we <= ws:
                    continue
                if scan_windows and ws <= scan_windows[-1][1] + 1:
                    scan_windows[-1] = (scan_windows[-1][0], max(scan_windows[-1][1], we))
                else:
                    scan_windows.append((ws, we))
            if not scan_windows:
                print(f"{Fore.YELLOW}Verification: no scan windows for {source_label}.")
                continue
            new_timestamps = []
            window_total = len(scan_windows)
            for window_index, (ws, we) in enumerate(scan_windows):
                if cancel_pending():
                    raise InterruptedError("Verify cancelled by user.")
                print(
                    f"{Fore.CYAN}Verification: extracting audio "
                    f"[{window_index + 1}/{window_total}] "
                    f"({ws:g}-{we:g}s) for {source_label}...")
                if progress_callback is not None:
                    progress_callback({
                        "title": "Verification",
                        "current_line": (
                            f"Extracting audio [{window_index + 1}/{window_total}] "
                            f"({ws:g}-{we:g}s) for {source_label}..."
                        ),
                        "percent_line": "Progress: --",
                        "speed_line": "Speed: --",
                        "eta_line": "ETA: --",
                    })
                window_audio = tempfile.NamedTemporaryFile(
                    suffix='.pcm', prefix='reverify-', dir=TEMP_DIR, delete=False)
                window_audio.close()
                try:
                    # 本地 m4a（cached_audio）窗口提取：run_tracked 无 timeout
                    # 走快速路径（主线程阻塞 read，FFmpeg 退出即 EOF），避免
                    # reader 线程路径每窗口卡满 timeout 的变慢。
                    # -rw_timeout 兜底远程 URL 场景（加载分支 filename 未映射
                    # 为 MediaSource 时）：FFmpeg 网络读 30s 超时，防止半开
                    # 连接永久卡住。
                    extract_cmd = [
                        os.environ.get('FFMPEG_BINARY', 'ffmpeg'), '-y',
                        '-hide_banner', '-loglevel', 'error',
                        '-rw_timeout', '30000000',
                        '-ss', str(ws), '-to', str(we),
                        '-i', str(scan_filename), '-vn',
                        '-f', 's16le', '-acodec', 'pcm_s16le',
                        '-ar', str(sample_rate), '-ac', '1', window_audio.name]
                    # timeout=30：走 reader-thread 路径。Addendum 21 的 0.1s
                    # 短轮询已消除当年"每窗固定等满 30s"的代价（实测快速退出
                    # ~0.1-0.3s 返回），换回子进程孙进程持有管道句柄时的死锁
                    # 免疫（Addendum 15 类事故；审计实测无超时快路径会被
                    # 孤儿句柄阻塞 6s+，无限大的场景即永久挂起）。
                    run_tracked(extract_cmd, timeout=30)
                    if os.path.getsize(window_audio.name) == 0:
                        continue
                    raw = __import__('numpy').memmap(
                        window_audio.name, dtype='int16', mode='r')
                    if len(raw) == 0:
                        continue
                    window_dur = len(raw) / sample_rate
                    found, scans, skipped, accepted, refused = _scan_reverify_audio(
                        raw, [(0.0, window_dur)], precision, focus_idx,
                        scan_threshold, ort_session, verify_block_size,
                        direct_accept, logger, timestamp_offset=ws)
                    new_timestamps.extend(found)
                    checked += scans
                    dskip += skipped
                    confirmed += accepted
                    rejected += refused
                finally:
                    try:
                        del raw
                    except (NameError, UnboundLocalError):
                        pass
                    try:
                        os.remove(window_audio.name)
                    except OSError:
                        pass
            entry['timestamps'] = _merge_reverify_timestamps(original_ts + new_timestamps)
            if cached_audio is not None:
                preserved = preserve_remote_result(entry, filename)
                entry.clear()
                entry.update(preserved)
            # 用完即删：reverify 处理完该源后释放临时音频。只删 Remote Stream
            # 的 reverify-stream-*.wav，绝不删 Audio Cache 模式的持久 m4a 缓存。
            if cached_audio is not None:
                cached_name = os.path.basename(cached_audio)
                if cached_name.startswith("reverify-stream-"):
                    try:
                        os.remove(cached_audio)
                    except OSError:
                        pass
                    if audio_cache_paths is not None:
                        audio_cache_paths.pop(stable_source_id(filename), None)
        except Exception as exc:
            if isinstance(filename, MediaSource):
                print(f"{Fore.YELLOW}  Verify scan failed for remote source "
                      f"{get_source_display_name(filename)}: {exc}")
            else:
                print(f"{Fore.YELLOW}  Verify scan failed for {os.path.basename(filename)}: {exc}")

    if checked > 0:
        reused_note = (f" ({reused_windows} scanned from the audio detection already read, "
                       f"not downloaded again)" if reused_windows else "")
        print(f"{Fore.CYAN}Verification: scanned {checked} window(s){reused_note}, "
              f"confirmed {confirmed} new, DRC-skip {dskip}, rejected {rejected}.")
    return dict_list


def _smart_sort_key(filepath):
    """Sort by: folder → date/title → part → natural."""
    name = os.path.basename(filepath)
    folder = os.path.basename(os.path.dirname(filepath)).lower()
    name_no_ext = os.path.splitext(name)[0]

    # --- folder key: date 优先；日期格式统一交给 parse_datetime_key
    # 旧版只认 `2022年11月4日` / `2022-07-19` / `2022_07_19`，于是一批用 `2026.10.05`、
    # `20251224`、`20211013-234638` 命名的素材认不出日期，掉进"按文件名字符串排"的兜底
    # 分支，跨天乱序（用户实测：29 日排进 19/23 日之间）。
    _src = folder if re.search(r'\d{4}年', folder) else name
    folder_date, folder_time = parse_datetime_key(_src)
    if folder_date:
        fkey = (0, folder_date, folder_time)
    else:
        fp = re.split(r'(\d+)', folder)
        fkey = (1, tuple(int(p) if p.isdigit() else p.lower() for p in fp), folder)

    # --- file key
    _of = lambda n: 1 if re.search(r'\bOriginal\b', n) else 0
    _pp = lambda n: int(re.search(r'^p?(\d{1,2})[\s_\-]', n).group(1)) if re.search(r'^p?(\d{1,2})[\s_\-]', n) else (int(re.search(r'parts?\s*(\d+)', n, re.I).group(1)) if re.search(r'parts?\s*(\d+)', n, re.I) else 0)
    # 1. 档名里的日期（含时刻）：2022年11月4日21点场 / 2022/03/12 / 2026.10.05 /
    #    20251224 / 20211013-234638，时刻一起参与排序。
    date, time_of_day = parse_datetime_key(name)
    if date:
        return (fkey, 0, date, time_of_day, _of(name), _pp(name))
    # 2. Part FIRST: "p0-title" or "0-title" (Bilibili)
    m = re.search(r'^p?(\d{1,2})[\s_\-]+(.+)$', name_no_ext, re.IGNORECASE)
    if m:
        return (fkey, 1, m[2].strip().lower(), int(m[1]), _of(name))
    # 3. Part LAST: "video_p1", "video part 2", "video Parts 3", "movie (3)"
    m = re.search(r'^(.*?)[\s_\-]+p(?:arts?[\s_]*)?(\d+)$', name_no_ext, re.IGNORECASE)
    if not m:
        m = re.search(r'^(.*?)\s*\((\d+)\)\s*$', name_no_ext)
    if m:
        base = re.sub(r'[\s_\-]+$', '', m[1].strip().lower())
        return (fkey, 1, base, int(m[2]), _of(name))
    # 4. Natural sort fallback（- Original 后缀同样排在本体之后，与日期分支一致）
    parts = re.split(r'(\d+)', name)
    return (fkey, 2, _of(name), tuple(int(p) if p.isdigit() else p.lower() for p in parts))


def preview_playable_path(fetch_result, fallback_path):
    """Return the fetched preview path, or the generated fallback path."""
    if fetch_result is None:
        return str(fallback_path)
    if os.fspath(fetch_result) == os.fspath(fallback_path):
        return str(fallback_path)
    return str(fetch_result)


def _release_grab(window):
    """Safely release a Tk grab, tolerating already-destroyed windows."""
    try:
        if window is not None and window.winfo_exists():
            window.grab_release()
    except tk.TclError:
        pass


def _grab_holder(window):
    """Return the widget holding the application grab, or None.

    Tkinter's ``window.grab_current()`` asks Tk for the holder's path name and then
    converts it with ``nametowidget``, which walks ``children`` step by step. A
    Combobox popdown that has been closed or destroyed is no longer in ``children``
    while Tk can still report its path, so the conversion raises ``KeyError`` - and
    that is not a ``tk.TclError``, so it escapes and Tk prints a callback traceback
    (reported: pressing a preset while a URL import was running, once per watchdog
    tick). Read the raw Tcl answer instead: only whether someone holds the grab
    matters here, not which widget it is.
    """
    try:
        name = window.tk.call("grab", "current", window._w)
    except tk.TclError:
        return None
    if not name:
        return None
    name = str(name)
    if name == "none":
        return None
    try:
        return window.nametowidget(name)
    except (KeyError, tk.TclError):
        return name


def _focused_widget(window):
    """Return the widget that currently has focus, or None.

    ``window.focus_displayof()`` converts Tk's answer through the same
    ``nametowidget`` walk as ``grab_current()``, so it fails exactly the same way when
    the focused widget is destroyed just before the call: ``KeyError``, not
    ``tk.TclError``, which the surrounding guards do not catch. Here the widget itself
    is what the caller needs (to tell "focus is inside this dialog" from "focus is in a
    child dialog"), so a path name that cannot be resolved is reported as None - the
    caller then takes the same branch as "no focus in this dialog".
    """
    try:
        name = window.tk.call("focus", "-displayof", window._w)
    except tk.TclError:
        return None
    if not name:
        return None
    name = str(name)
    if name == "none":
        return None
    try:
        return window.nametowidget(name)
    except (KeyError, tk.TclError):
        return None


def _focus_is_inside(window, focused) -> bool:
    """Whether focus sits on the dialog itself or on one of its own widgets.

    ``focus_displayof()`` returns the focused **widget**, so an ``is window`` test is
    False as soon as any child widget has focus (measured: ``.!toplevel`` vs
    ``.!toplevel.!entry``), which left the grab watchdog unable to ever take the grab
    back while the user was typing in the dialog.

    ``winfo_children()`` lists **direct** children only, which is what keeps a nested
    dialog out of this: a child dialog's entry point is e.g.
    ``.!toplevel.!toplevel.!entry``, not a direct child of the outer window, so the
    outer watchdog still leaves that grab to the child dialog's own handling.
    """
    if focused is None:
        return False
    if focused is window:
        return True
    try:
        return focused in window.winfo_children()
    except tk.TclError:
        return False


# 应用级模态框的抓取登记：grab 属于整个应用，但 Tk 的 grab 和 Windows 的焦点
# 恢复会互相打架。测试者实测：打开 Import External Audio 的配对窗口后按 Alt+Tab
# 切走，就再也切不回程序（任务栏点不动、Alt+Tab 回不来）。原因是那个窗口只做了
# `grab_set()`：它有 grab，Windows 却不把它当活动窗口，于是"点任务栏"这一下被
# 焦点抢占保护吞掉，窗口停在"有 grab、没焦点"的死角。
#
# 处理办法（对所有模态框统一）：
#   * transient + lift + focus_force，让窗口真的成为前台窗口；
#   * 失去焦点时主动 grab_release，重新获得焦点时再加回来——这样 Alt+Tab 切换、
#     点任务栏、多显示器都不再被 grab 挡住，同时窗口在前台时仍然是模态的。
class _ModalGrab:
    """Hold an application-wide grab, releasing it while the app is not focused."""

    # 重新夺回 grab 的看门狗间隔（毫秒）。嵌套对话框（播放列表选择、限流询问…）
    # 关闭时 Tk **不会**把 grab 还给外层窗口，所以外层窗口会静默变成非模态；
    # 低频轮询是修复它最省事的办法（只有在前台且没人持有 grab 时才动手）。
    WATCHDOG_MS = 400

    def __init__(self, window):
        self.window = window
        self._focus_out_id = None
        self._focus_in_id = None
        self._destroy_id = None
        self._map_id = None
        self._watchdog_id = None
        self.active = False

    def install(self):
        window = self.window
        try:
            window.transient(window.master)
            # lift/focus_force 在窗口还没 mapped 时会被丢弃（实测 Windows 上
            # focus_force 落在别的窗口），所以映射之后再补一次。
            window.lift()
            window.focus_force()
            window.grab_set()
        except tk.TclError:
            return self
        self.active = True
        try:
            self._focus_out_id = window.bind("<FocusOut>", self._on_focus_out, add="+")
            self._focus_in_id = window.bind("<FocusIn>", self._on_focus_in, add="+")
            self._destroy_id = window.bind("<Destroy>", self._on_destroy, add="+")
            # 输入焦点落到窗口本身（而不是某个子控件）时的 FocusOut 才是"焦点离开
            # 对话框"；绑定在 Toplevel 上的 <FocusOut> 也会收到子控件的事件，靠
            # event.widget 区分（见 _on_focus_out）。
            self._map_id = window.bind("<Map>", self._on_map, add="+")
        except tk.TclError:
            pass
        self._start_watchdog()
        return self

    def _start_watchdog(self):
        window = self.window
        try:
            self._watchdog_id = window.after(self.WATCHDOG_MS, self._watchdog)
        except tk.TclError:
            self._watchdog_id = None

    def _watchdog(self):
        """前台窗口没有 grab 时把它夺回来（嵌套对话框关闭后 Tk 不会自动还）。"""
        window = self.window
        try:
            if not window.winfo_exists():
                return
            if (_grab_holder(window) is None
                    and _focus_is_inside(window, _focused_widget(window))):
                window.grab_set()
        except tk.TclError:
            pass
        finally:
            self._start_watchdog()

    def _on_map(self, _event=None):
        try:
            self.window.lift()
            self.window.focus_force()
        except tk.TclError:
            pass

    def _on_focus_out(self, event=None):
        # 只处理"焦点离开这个对话框"：绑定在 Toplevel 上的 <FocusOut> 也会被子控件
        # 的事件触发，所以要求 event.widget 就是窗口本身。
        # 另外这里**不能**用 focus_displayof() 判断——抓着 grab 时焦点根本移不出去，
        # 它会一直返回自己，"释放 grab"永远不会执行，窗口就永久卡在"有 grab、没焦点"
        # 的状态（测试者遇到的 Alt+Tab 切不回来）。焦点走了就放手，回来再抓。
        widget = getattr(event, "widget", None)
        if widget is not None and widget is not self.window:
            return
        _release_grab(self.window)

    def _on_focus_in(self, event=None):
        widget = getattr(event, "widget", None)
        if widget is not None and widget is not self.window:
            return
        window = self.window
        try:
            if not window.winfo_exists():
                return
            if _grab_holder(window) is not None:
                return
            window.grab_set()
        except tk.TclError:
            pass

    def _on_destroy(self, event=None):
        # <Destroy> 会为窗口的**每个子控件**触发；不过滤 event.widget 的话，销毁一个
        # 子控件就会把这个 holder 判死并解绑——grab 还在，却再也没有"失焦释放"的路径。
        widget = getattr(event, "widget", None)
        if widget is not None and widget is not self.window:
            return
        self.active = False
        if self._watchdog_id is not None:
            try:
                self.window.after_cancel(self._watchdog_id)
            except tk.TclError:
                pass
            self._watchdog_id = None
        self._unbind()

    def _unbind(self):
        for sequence, identifier in (("<FocusOut>", self._focus_out_id),
                                     ("<FocusIn>", self._focus_in_id),
                                     ("<Map>", self._map_id),
                                     ("<Destroy>", self._destroy_id)):
            if identifier is None:
                continue
            try:
                self.window.unbind(sequence, identifier)
            except tk.TclError:
                pass
        self._focus_out_id = self._focus_in_id = None
        self._map_id = self._destroy_id = None


def install_modal_grab(window):
    """Make a Toplevel behave like a modal dialog that survives Alt+Tab.

    统一替代裸 `window.grab_set()`：见 _ModalGrab 上的说明。返回保持 grab 状态的
    对象（不需要保存，窗口销毁时会自行解绑）。
    """
    return _ModalGrab(window).install()


class ReviewDialog:
    """片段审核对话框 —— Treeview + 音频/视频预览 + 勾选/取消 + 改时长。

    时长编辑一直是双击行（``_edit_times``），这个提示以前没写出来。现在还有：

    * 读取上一轮写在 timestamps 旁边的 ``*_short_deliveries.txt``，把这些"进了成片
      但比请求短"的片段标成 Short（Delivered 列显示 实际/请求 秒数），并可用
      ``Short only`` / ``Select short`` 只看/只选它们；
    * **Adjust selected**：End ± / Start ∓（数值可改），只作用于**手选中的行**，
      不会动其它勾选的片段；右键的 ``Adjust ▸`` 子菜单给单行快捷值；
    * 改完可直接右键预览（预览走 ``allow_covering_cache=False``，会把**新窗口**
      重新下载并写进缓存，下一次 Process 只有这些改过的片段需要下载）。
    """

    # 单行/批量的最小片段长度（与 materialize 丢弃 <1s 的规则一致）
    MIN_CLIP_SECONDS = 1.0
    # 批量调整时给用户的保护上限（超过就要求分批，避免误选整批）
    BULK_SOFT_LIMIT = 200

    def __init__(self, parent, dict_list, padding, output_path,
                 use_verify=False, txt_path=None, cache_store=None):
        self.parent = parent
        self.dict_list = dict_list
        self.padding = padding or (0, 0)
        self.output_path = output_path
        self.txt_path = txt_path
        self.cache_store = cache_store or CacheStore()
        self.result = None
        self.checks = []
        self._preview_paths = []
        # 上一轮落盘的短交付清单（可能不存在，也可能与这次加载的文件不配套）。
        self.short_deliveries = _load_short_deliveries(txt_path)
        self.short_hits = {}
        self._edited = set()
        # Short only 过滤时被 detach 的行（Tk 的 detach 不提供"是否已隐藏"查询）
        self._detached = set()

        self.flat = []
        # 每一行都直接指向 dict_list 里那段 timestamp：批量/单行改时间时按对象
        # 写回，不再用 (start, end) 模糊匹配（同源重复区间会改错行）。
        self.ts_objects = []
        for entry in dict_list:
            fn = entry['filename']
            for ts in entry.get('timestamps', []):
                self.flat.append({
                    'filename': fn,
                    'start': ts['start'], 'end': ts['end'],
                    'pred': ts.get('pred', 0),
                    'source': ts.get('source', 'original'),
                    'suspect': ts.get('suspect', False),
                })
                self.ts_objects.append(ts)

        self.win = tk.Toplevel(parent)
        self.win.title("Review Clips")
        # 窗口加宽到能容纳全部列（sel+time+file+conf+deliv+status），
        # 避免每次打开 status 栏被截断、需要手动拉宽才能看到。
        self.win.geometry("1080x620")
        self.win.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.win.transient(parent)
        self.win.lift()
        self.win.focus_force()

        # 深色主题 Treeview 可读性修复
        style = ttk.Style()
        style.configure('Review.Treeview',
                        background='#2d2d2d',
                        foreground='#e0e0e0',
                        fieldbackground='#2d2d2d')
        style.map('Review.Treeview',
                  background=[('selected', '#444444')],
                  foreground=[('selected', '#ffffff')])

        info_frame = ttk.Frame(self.win)
        info_frame.pack(fill=tk.X, padx=10, pady=(10, 0))
        total = len(self.flat)
        new_count = sum(1 for f in self.flat if f.get('source') == 'new')
        suspect_count = sum(1 for f in self.flat if f.get('suspect'))
        # 先把短交付匹配出来，标题栏才能报数量（行里也要用）。
        for i, f in enumerate(self.flat):
            match = _short_delivery_match(
                self.short_deliveries, self._source_key(f['filename']),
                f['start'], f['end'], self.padding[0], self.padding[1])
            if match is not None:
                self.short_hits[i] = match
        t = f"Total: {total} segments"
        if use_verify and new_count > 0:
            t += f"  |  New: {new_count}"
        if suspect_count > 0:
            t += f"  |  Suspect: {suspect_count}"
        if self.short_hits:
            t += f"  |  Short: {len(self.short_hits)}"
        ttk.Label(info_frame, text=t).pack(side=tk.LEFT)
        self._preview_status = ttk.Label(info_frame, text="", foreground='#4caf50')
        self._preview_status.pack(side=tk.LEFT, padx=12)
        ttk.Label(info_frame,
                  text="Double-click: edit times  |  Right-click: preview / extend  |  "
                       "Click row to toggle",
                  foreground='gray').pack(side=tk.RIGHT)

        tree_frame = ttk.Frame(self.win)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(tree_frame,
                                  columns=('sel', 'time', 'file', 'conf', 'deliv', 'status'),
                                  show='headings', selectmode='extended')
        self.tree.heading('sel', text='\u2611')
        self.tree.heading('time', text='Time')
        self.tree.heading('file', text='Source File')
        self.tree.heading('conf', text='Confidence')
        self.tree.heading('deliv', text='Delivered')
        self.tree.heading('status', text='Status')
        self.tree.column('sel', width=40, anchor='center')
        self.tree.column('time', width=150)
        self.tree.column('file', width=320)
        self.tree.column('conf', width=80)
        self.tree.column('deliv', width=110)
        self.tree.column('status', width=140)

        sb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        for i, f in enumerate(self.flat):
            suspect = f.get('suspect', False)
            cv = tk.BooleanVar(value=not suspect)  # suspect 预取消勾选（软标记，可勾回）
            self.checks.append(cv)
            s_str = self._fmt(f['start'])
            e_str = self._fmt(f['end'])
            bn = get_source_display_name(f['filename'])
            self.tree.insert('', tk.END, iid=str(i),
                             values=('☑' if cv.get() else '☐',
                                     f"{s_str} - {e_str}", bn,
                                     f"{f['pred']:.2f}",
                                     self._delivered_text(i), self._status_text(i)),
                             tags=('checked',))
            self._style(str(i), cv.get())
            if suspect:
                self.tree.set(str(i), 0, '☐')

        # Auto-deselect originals that overlap with new reverify clips
        for i, f in enumerate(self.flat):
            if f.get('source') != 'original':
                continue
            for j, g in enumerate(self.flat):
                if g.get('source') != 'new':
                    continue
                if f['filename'] != g['filename']:
                    continue
                # deselect original only if new fully covers it
                if g['start'] <= f['start'] and g['end'] >= f['end']:
                    self.checks[i].set(False)
                    self.tree.set(str(i), 0, '\u2610')
                    self._style(str(i), False)
                    break

        self.tree.tag_configure('checked', foreground='#4caf50')
        self.tree.tag_configure('unchecked', foreground='#888888')
        # 短交付的行用橙色，和"勾选状态"的绿/灰分开：一眼能看出哪些片段偏短。
        self.tree.tag_configure('short', foreground='#e0a33a')
        self.tree.tag_configure('short_unchecked', foreground='#8a6b3a')
        # 改过的行用蓝色：否则"改完还是橙色"会让人以为没改。
        self.tree.tag_configure('edited', foreground='#5aa9e6')
        self.tree.tag_configure('edited_unchecked', foreground='#3f6f8f')

        self.ctx_menu = tk.Menu(self.win, tearoff=0)
        self.ctx_menu.add_command(label="Play Audio",
                                   command=self._play_audio)
        self.ctx_menu.add_command(label="Open Video Clip",
                                   command=self._play_video)
        self.ctx_menu.add_separator()
        self.ctx_menu.add_command(label="Edit Times...",
                                   command=self._edit_selected_times)
        # 单层的 Adjust 子菜单：12 个快捷值都收在这里，主菜单不再随方向增多而变长。
        # 子菜单必须挂在 ctx_menu 下并保存引用，否则会被 Python GC 掉（Tk 经典坑）。
        self.adjust_menu = tk.Menu(self.ctx_menu, tearoff=0)
        self.ctx_menu.add_cascade(label="Adjust", menu=self.adjust_menu)
        for seconds in (1.0, 2.0, 5.0):
            self.adjust_menu.add_command(
                label=f"End +{seconds:g}s",
                command=lambda s=seconds: self._adjust_single("end+", s))
        for seconds in (1.0, 2.0, 5.0):
            self.adjust_menu.add_command(
                label=f"End \u2212{seconds:g}s",
                command=lambda s=seconds: self._adjust_single("end-", s))
        self.adjust_menu.add_separator()
        # 起点对称为"往前延"：Start −N 把起点提早，Start +N 把起点推后。
        for seconds in (1.0, 2.0, 5.0):
            self.adjust_menu.add_command(
                label=f"Start \u2212{seconds:g}s",
                command=lambda s=seconds: self._adjust_single("start-", s))
        for seconds in (1.0, 2.0, 5.0):
            self.adjust_menu.add_command(
                label=f"Start +{seconds:g}s",
                command=lambda s=seconds: self._adjust_single("start+", s))
        self.tree.bind("<Button-3>", self._on_right_click)
        self.tree.bind("<Button-1>", self._on_click)
        self.tree.bind("<Double-1>", self._on_double_click)
        # 说明 preview 行为：远程源 preview 会先下载对应区间再播放，
        # 因此会有短暂停顿，属正常现象。
        CustomHovertip(
            self.tree,
            "Double-click a row: edit its start/end times.\n"
            "Right-click: Play Audio / Open Video Clip / Edit Times / Adjust.\n"
            "Adjust acts on the row(s) you selected; the toolbar amount applies to "
            "every highlighted row at once.\n"
            "Short rows were delivered shorter than requested last run.\n"
            "After editing, Open Video Clip downloads the NEW window (bypasses the "
            "clip cache), so the next Process reuses it instead of the short copy.\n"
            "Audio Cache: audio preview is instant (reads cached audio).\n"
            "Video preview always downloads from the source.",
        )

        bf = ttk.Frame(self.win)
        bf.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Button(bf, text="Select All", command=self._sel_all).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="Deselect All", command=self._desel_all).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="Invert", command=self._invert).pack(side=tk.LEFT, padx=2)
        self.select_short_button = ttk.Button(
            bf, text="Select short", command=self._select_short)
        self.select_short_button.pack(side=tk.LEFT, padx=(10, 2))
        self.short_only_var = tk.BooleanVar(value=False)
        self.short_only_check = ttk.Checkbutton(
            bf, text="Short only", variable=self.short_only_var,
            command=self._apply_short_filter)
        self.short_only_check.pack(side=tk.LEFT, padx=2)
        if not self.short_hits:
            self.select_short_button.state(["disabled"])
            self.short_only_check.state(["disabled"])

        # 批量调整：数值可改，只作用于树里高亮选中的行（不碰其它勾选片段）。
        self._adjust_amount = tk.StringVar(value="1.0")
        adj = ttk.Frame(self.win)
        adj.pack(fill=tk.X, padx=10, pady=(0, 8))
        ttk.Label(adj, text="Adjust selected:").pack(side=tk.LEFT)
        self.adjust_amount_spin = ttk.Spinbox(
            adj, from_=0.1, to=60.0, increment=0.1, width=6,
            textvariable=self._adjust_amount)
        self.adjust_amount_spin.pack(side=tk.LEFT, padx=(4, 2))
        ttk.Label(adj, text="s").pack(side=tk.LEFT, padx=(0, 8))
        for label, direction, tip in (
                ("End +", "end+", "end: later (longer clip)"),
                ("End \u2212", "end-", "end: earlier (shorter clip)"),
                ("Start \u2212", "start-", "start: earlier (longer clip)"),
                ("Start +", "start+", "start: later (shorter clip)")):
            button = ttk.Button(
                adj, text=label, width=8,
                command=lambda d=direction: self._adjust_highlighted(d))
            button.pack(side=tk.LEFT, padx=2)
            CustomHovertip(button, f"Apply to the highlighted rows: {tip}.")
        self.adjust_hint = ttk.Label(adj, text="", foreground='#4caf50')
        self.adjust_hint.pack(side=tk.LEFT, padx=10)

        ttk.Button(bf, text="Compile", command=self._on_compile).pack(side=tk.RIGHT, padx=2)
        ttk.Button(bf, text="Cancel", command=self._on_cancel).pack(side=tk.RIGHT, padx=2)

        self.win.wait_window()

    def _fmt(self, sec):
        # 与 timestamps txt 一致的毫秒精度：Review 显示/编辑的值 == 文件里的值
        return convert_seconds_to_timestamp_ms(sec)

    @staticmethod
    def _source_key(filename):
        """与短交付清单里的 ``platform:id`` 同一个键；本地文件永远匹配不上。"""
        if isinstance(filename, MediaSource):
            return stable_source_id(filename)
        return None

    def _delivered_text(self, idx):
        """Delivered 列：``4.20/5.00``（实际/请求秒数），非短交付留空。"""
        match = self.short_hits.get(idx)
        if not match:
            return ""
        try:
            return f"{float(match['actual']):.2f}/{float(match['expected']):.2f}"
        except (KeyError, TypeError, ValueError):
            return "short"

    def _status_text(self, idx):
        f = self.flat[idx]
        if idx in self._edited:
            base = "Edited"
        elif f.get('suspect'):
            base = "Suspect"
        else:
            base = "New" if f.get('source') == 'new' else "Original"
        if idx in self.short_hits and idx not in self._edited:
            base += " (short)"
        return base

    def _refresh_row(self, idx):
        self.tree.set(str(idx), 'time',
                      f"{self._fmt(self.flat[idx]['start'])} - "
                      f"{self._fmt(self.flat[idx]['end'])}")
        self.tree.set(str(idx), 'deliv', self._delivered_text(idx))
        self.tree.set(str(idx), 'status', self._status_text(idx))
        self._style(str(idx), self.checks[idx].get())

    def _style(self, iid, checked):
        """行颜色：改过=蓝，短交付=橙，其余按勾选状态绿/灰。"""
        idx = int(iid)
        if idx in self._edited:
            tag = 'edited' if checked else 'edited_unchecked'
        elif idx in self.short_hits:
            tag = 'short' if checked else 'short_unchecked'
        else:
            tag = 'checked' if checked else 'unchecked'
        self.tree.item(iid, tags=(tag,))

    def _on_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid and iid.isdigit():
            col = self.tree.identify_column(event.x)
            if col == '#1':  # 'sel' column
                idx = int(iid)
                cv = self.checks[idx]
                cv.set(not cv.get())
                self._style(iid, cv.get())
                self.tree.set(iid, 'sel', '\u2611' if cv.get() else '\u2610')

    def _on_right_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid and iid.isdigit():
            self.tree.selection_set(iid)
            self.ctx_menu.post(event.x_root, event.y_root)

    def _on_double_click(self, event):
        iid = self.tree.identify_row(event.y)
        if iid and iid.isdigit():
            self._edit_times(int(iid))

    def _edit_selected_times(self):
        idx = self._sel_idx()
        if idx is not None:
            self._edit_times(idx)

    # ── 时长调整（End ± / Start ∓）──────────────────────────────────────
    # direction 的语义（都按"用户直觉"命名，减号=变短/提早）：
    #   end+   结尾往后延（clip 变长）
    #   end-   结尾往前收（clip 变短）
    #   start- 开头往前延（clip 变长）
    #   start+ 开头往后收（clip 变短）

    def _adjust_row(self, idx, direction, seconds):
        """改一行，返回 ``"ok"`` / ``"limited"`` / ``"unchanged"``（不弹窗、不打日志）。

        边界用**当前实时值**重算（批量时先改的行会影响后一行的邻居边界），
        所以"同时 End + 和 Start −"相邻两行也不会改出重叠。
        """
        f = self.flat[idx]
        start = float(f['start'])
        end = float(f['end'])
        amount = float(seconds)
        minimum = float(self.MIN_CLIP_SECONDS)
        epsilon = 1e-6
        if direction == "end+":
            limit = self._extension_limit(idx)
            new_end = end + amount if limit is None else min(end + amount, limit)
            if new_end <= end + epsilon:
                return "unchanged"
            self._apply_times(idx, start, new_end)
            return "ok" if new_end >= end + amount - epsilon else "limited"
        if direction == "end-":
            new_end = max(start + minimum, end - amount)
            if new_end >= end - epsilon:
                return "unchanged"
            self._apply_times(idx, start, new_end)
            return "ok" if new_end <= end - amount + epsilon else "limited"
        if direction == "start-":
            limit = self._start_limit(idx)
            new_start = max(limit, 0.0, start - amount)
            if new_start >= start - epsilon:
                return "unchanged"
            self._apply_times(idx, new_start, end)
            return "ok" if new_start <= start - amount + epsilon else "limited"
        if direction == "start+":
            new_start = min(end - minimum, start + amount)
            if new_start <= start + epsilon:
                return "unchanged"
            self._apply_times(idx, new_start, end)
            return "ok" if new_start >= start + amount - epsilon else "limited"
        raise ValueError(f"unknown adjust direction: {direction!r}")

    @staticmethod
    def _adjust_label(direction):
        return {"end+": "End +", "end-": "End \u2212",
                "start-": "Start \u2212", "start+": "Start +"}[direction]

    def _adjust_seconds(self):
        """工具条数值框 → 秒；非法值弹一次提示并返回 None。"""
        raw = (self._adjust_amount.get() or "").strip().replace(",", ".")
        try:
            seconds = float(raw)
        except ValueError:
            seconds = None
        if seconds is None or not (0.0 < seconds <= 60.0):
            messagebox.showerror(
                "Adjust value",
                "Enter a number of seconds between 0.1 and 60 (for example 1.0).")
            return None
        return seconds

    def _no_room_message(self, direction):
        if direction == "end+":
            return ("There is no room to move this clip's end later (the next clip "
                    "starts right after it, or the source ends here). Edit the times "
                    "manually if the neighbouring clip also has to move.")
        if direction == "end-":
            return ("This clip is already at the minimum length "
                    f"({self.MIN_CLIP_SECONDS:g}s); move its start instead.")
        if direction == "start-":
            return ("There is no room to move this clip's start earlier (the previous "
                    "clip ends right before it, or the source starts here). Edit the "
                    "times manually if the neighbouring clip also has to move.")
        return ("This clip is already at the minimum length "
                f"({self.MIN_CLIP_SECONDS:g}s); move its end instead.")

    def _adjust_single(self, direction, seconds):
        """右键子菜单：只改当前（右键点中的）那一行；无空间时明确告知。"""
        idx = self._sel_idx()
        if idx is None:
            return
        before = (float(self.flat[idx]['start']), float(self.flat[idx]['end']))
        outcome = self._adjust_row(idx, direction, seconds)
        if outcome == "unchanged":
            messagebox.showwarning("Cannot adjust", self._no_room_message(direction))
            return
        after = (float(self.flat[idx]['start']), float(self.flat[idx]['end']))
        if outcome == "limited":
            print(f"{Fore.YELLOW}Clip at {self._fmt(before[0])} adjusted to "
                  f"{self._fmt(after[0])} - {self._fmt(after[1])} only "
                  f"(neighbour/source limit).{Style.RESET_ALL}")
        self._set_adjust_hint(
            f"{self._adjust_label(direction)} {float(seconds):g}s: "
            f"{self._fmt(before[0])} - {self._fmt(before[1])}  \u2192  "
            f"{self._fmt(after[0])} - {self._fmt(after[1])}")

    def _adjust_highlighted(self, direction):
        """工具条：只作用于**高亮选中的行**，不碰其它勾选片段。"""
        seconds = self._adjust_seconds()
        if seconds is None:
            return
        selection = [int(iid) for iid in self.tree.selection() if iid.isdigit()]
        if not selection:
            messagebox.showinfo(
                "Adjust selected",
                "Select the rows to adjust first (click a row, or drag/Ctrl-click for "
                "several). Nothing was changed.")
            return
        if len(selection) > self.BULK_SOFT_LIMIT:
            if not messagebox.askyesno(
                    "Adjust many clips",
                    f"Adjust {len(selection)} clip(s) by "
                    f"{self._adjust_label(direction)} {seconds:g}s?\n\n"
                    "This edits every highlighted row and can take a few seconds."):
                return
        counts = {"ok": 0, "limited": 0, "unchanged": 0}
        for idx in selection:
            counts[self._adjust_row(idx, direction, seconds)] += 1
        changed = counts["ok"] + counts["limited"]
        parts = [f"{changed} clip(s) adjusted ({self._adjust_label(direction)} "
                 f"{seconds:g}s)"]
        if counts["limited"]:
            parts.append(f"{counts['limited']} limited by a neighbour/source")
        if counts["unchanged"]:
            parts.append(f"{counts['unchanged']} unchanged (no room)")
        text = ", ".join(parts)
        self._set_adjust_hint(text)
        print(f"{Fore.GREEN}{text}{Style.RESET_ALL}")

    def _set_adjust_hint(self, text):
        hint = getattr(self, "adjust_hint", None)
        if hint is None:
            return
        try:
            hint.config(text=text)
            self.win.update_idletasks()
        except Exception:
            pass

    def _extend_selected_end(self, seconds):
        """兼容旧入口：右键/测试用的"结尾延长"→ ``_adjust_single``。"""
        self._adjust_single("end+", seconds)

    def _extend_selected_start(self, seconds):
        """兼容旧入口：右键/测试用的"起点提早"→ ``_adjust_single``。"""
        self._adjust_single("start-", seconds)

    def _extension_limit(self, idx):
        """延长该片段时不能越过的终点：下一个片段起点 / 源时长 - 0.25s。"""
        f = self.flat[idx]
        limit = None
        for other in self.flat:
            if other is f or other['filename'] != f['filename']:
                continue
            if other['start'] >= f['end'] - 1e-6:
                limit = other['start'] if limit is None else min(limit, other['start'])
        duration = getattr(f['filename'], 'duration', None)
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            duration = None
        if duration and duration > 0:
            source_end = duration - 0.25
            limit = source_end if limit is None else min(limit, source_end)
        return limit

    def _start_limit(self, idx):
        """把起点往前延时的下界：上一个片段的终点，最早到 0。"""
        f = self.flat[idx]
        limit = 0.0
        for other in self.flat:
            if other is f or other['filename'] != f['filename']:
                continue
            if other['end'] <= f['start'] + 1e-6:
                limit = max(limit, float(other['end']))
        return limit

    def _apply_times(self, idx, new_start, new_end):
        """把新的 start/end 同时写回列表和 dict_list 的那段 timestamp。

        按**对象**写回（``self.ts_objects[idx]``），不再用 (start, end) 模糊匹配：
        同一源里两条完全相同的区间时，模糊匹配会改到第一条（批量调整尤其危险）。
        """
        f = self.flat[idx]
        f['start'] = float(new_start)
        f['end'] = float(new_end)
        ts = self.ts_objects[idx] if 0 <= idx < len(self.ts_objects) else None
        if ts is not None:
            ts['start'] = float(new_start)
            ts['end'] = float(new_end)
        else:                                         # 兜底（理论上不会发生）
            for entry in self.dict_list:
                if entry['filename'] != f['filename']:
                    continue
                for candidate in entry.get('timestamps', []):
                    if (abs(candidate['start'] - f['start']) < 0.01
                            and abs(candidate['end'] - f['end']) < 0.01):
                        candidate['start'] = float(new_start)
                        candidate['end'] = float(new_end)
                        break
        self._edited.add(idx)
        self._refresh_row(idx)

    def _edit_times(self, idx):
        f = self.flat[idx]
        dlg = tk.Toplevel(self.win)
        dlg.title("Edit Times")
        dlg.transient(self.win)
        dlg.geometry("420x180")
        dlg.resizable(True, True)
        dlg.minsize(350, 160)

        ttk.Label(dlg, text="Start (HH:MM:SS.mmm or seconds):").pack(padx=10, pady=(10, 0))
        start_var = tk.StringVar(value=self._fmt(f['start']))
        ttk.Entry(dlg, textvariable=start_var, width=25).pack(padx=10, pady=2)

        ttk.Label(dlg, text="End (HH:MM:SS or seconds):").pack(padx=10, pady=(5, 0))
        end_var = tk.StringVar(value=self._fmt(f['end']))
        ttk.Entry(dlg, textvariable=end_var, width=25).pack(padx=10, pady=2)

        def _parse(s):
            s = s.strip()
            m = re.match(r'^(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?$', s)
            if m:
                value = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                if m.group(4):
                    value += int(m.group(4)) / (10 ** len(m.group(4)))
                return value
            try:
                return float(s)
            except ValueError:
                return None

        def _apply_real():
            ns = _parse(start_var.get())
            ne = _parse(end_var.get())
            if ns is None or ne is None or ns < 0 or ne < 0 or ns >= ne:
                messagebox.showwarning("Invalid", "Invalid time values (start must be < end).")
                return
            self._apply_times(idx, ns, ne)
            dlg.destroy()

        bf = ttk.Frame(dlg)
        bf.pack(pady=10, fill=tk.X, padx=20)
        apply_btn = ttk.Button(bf, text="Apply", command=_apply_real, style='Accent.TButton')
        apply_btn.pack(side=tk.LEFT, padx=10, ipadx=20, ipady=4)
        cancel_btn = ttk.Button(bf, text="Cancel", command=dlg.destroy)
        cancel_btn.pack(side=tk.RIGHT, padx=10, ipadx=20, ipady=4)

    def _sel_idx(self):
        sel = self.tree.selection()
        if sel and sel[0].isdigit():
            return int(sel[0])
        return None

    def _play_audio(self):
        idx = self._sel_idx()
        if idx is not None:
            self._preview(idx, video=False)

    def _play_video(self):
        idx = self._sel_idx()
        if idx is not None:
            self._preview(idx, video=True)

    def _set_preview_status(self, text):
        status = getattr(self, '_preview_status', None)
        if status is None:
            return
        try:
            status.config(text=text)
            self.win.update_idletasks()
        except Exception:
            pass

    def _preview_progress_cb(self):
        last = [0.0]

        def cb(current, total, elapsed):
            now = time.monotonic()
            if now - last[0] < PREVIEW_PROGRESS_INTERVAL:
                return
            last[0] = now
            if total:
                self._set_preview_status(
                    f"Downloading preview... {current:.1f}s / {total:.1f}s")
            else:
                self._set_preview_status(
                    f"Downloading preview... {current:.1f}s")

        return cb

    def _extract_and_open(self, src_path, ss, dur, video, tmp_path):
        """从本地文件/缓存音频切出预览窗口并打开播放器。"""
        ff = os.environ.get('FFMPEG_BINARY', 'ffmpeg')
        if video:
            cmd = ([ff, '-y', '-hide_banner', '-loglevel', 'error',
                    '-ss', str(ss), '-t', str(dur), '-i', str(src_path)]
                   + get_video_codec() +
                   ['-c:a', 'aac', '-b:a', '128k', tmp_path])
        else:
            cmd = [ff, '-y', '-hide_banner', '-loglevel', 'error',
                   '-ss', str(ss), '-t', str(dur), '-i', str(src_path),
                   '-vn', '-acodec', 'pcm_s16le', '-ar', '32000', '-ac', '1',
                   tmp_path]
        run_tracked(cmd, timeout=30)
        if sys.platform == 'win32':
            os.startfile(tmp_path)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', tmp_path])
        else:
            subprocess.Popen(['xdg-open', tmp_path])
        getattr(self, '_preview_paths', []).append(tmp_path)

    def _preview(self, idx, video):
        f = self.flat[idx]
        bf, af = self.padding
        ss = max(0, f['start'] - bf)
        dur = (f['end'] + af) - ss
        self._preview_paths = getattr(self, '_preview_paths', [])
        # cookies 配置属于主窗口（VideoProcessor），ReviewDialog 通过 parent
        # 访问；无 parent（如测试单独构造）时回退为默认 "Auto"。
        _preview_parent = getattr(self, 'parent', None)
        _bc_var = getattr(_preview_parent, 'remote_browser_cookies', None)
        _cf_var = getattr(_preview_parent, 'remote_cookies_file', None)
        _bc_label = _bc_var.get() if _bc_var is not None else 'Auto'
        _cf_path = _cf_var.get() if _cf_var is not None else ''
        tmp_path = None
        try:
            suf = '.mp4' if video else '.wav'
            tmp = tempfile.NamedTemporaryFile(
                suffix=suf, prefix='preview-', dir=TEMP_DIR, delete=False)
            tmp.close()
            tmp_path = tmp.name
            if isinstance(f['filename'], MediaSource):
                cache_store = getattr(self, 'cache_store', None) or CacheStore()
                source = f['filename']
                source_resolved_at = getattr(source, "resolved_at", None)
                if (source_resolved_at is not None
                        and time.monotonic() - source_resolved_at > PREVIEW_REFRESH_THRESHOLD):
                    try:
                        updated = refresh_remote_source(
                            source,
                            browser_cookies=browser_cookie_setting_value(
                                _bc_label,
                                cookies_file=_cf_path,
                            ),
                        )
                        if updated is not None and updated is not source:
                            source.__dict__.update(updated.__dict__)
                        print(f"Preview source refreshed ({source.display_name})")
                    except Exception as exc:
                        print(f"{Fore.YELLOW}Preview source refresh failed: {exc}")
                # 音频预览优先读本地整段音频（Audio Cache 模式）：零 CDN、零限流，
                # 改时间也从本地缓存直接切窗口。未命中（Remote Stream / 无缓存）
                # 才回退 fetch_segment 打 CDN。
                if not video:
                    local_audio = None
                    try:
                        local_audio = resolve_cached_audio(source, cache_store)
                    except Exception:
                        local_audio = None
                    if local_audio is not None and Path(local_audio).is_file():
                        self._extract_and_open(local_audio, ss, dur, False, tmp.name)
                        return
                self._set_preview_status("Downloading preview...")
                try:
                    fetch_result = fetch_segment(
                        f['filename'], ss, ss + dur, tmp.name,
                        cache_store=cache_store, allow_covering_cache=False,
                        audio_only=not video,
                        codec='pcm_s16le' if not video else None,
                        refresh_func=lambda source: refresh_remote_source(
                            source,
                            browser_cookies=browser_cookie_setting_value(
                                _bc_label,
                                cookies_file=_cf_path,
                            ),
                        ),
                        logger=print,
                        timeout=PREVIEW_FETCH_BUDGET,
                        max_total_duration=PREVIEW_FETCH_BUDGET,
                        stall_timeout=PREVIEW_STALL_TIMEOUT,
                        progress_callback=self._preview_progress_cb())
                finally:
                    self._set_preview_status("")
                playable = preview_playable_path(fetch_result, tmp.name)
                if sys.platform == 'win32':
                    os.startfile(playable)
                elif sys.platform == 'darwin':
                    subprocess.Popen(['open', playable])
                else:
                    subprocess.Popen(['xdg-open', playable])
                if playable == tmp.name:
                    getattr(self, '_preview_paths', []).append(tmp.name)
                else:
                    Path(tmp.name).unlink(missing_ok=True)
                return
            self._extract_and_open(f['filename'], ss, dur, video, tmp.name)
        except Exception as e:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)
            print(f"{Fore.YELLOW}Preview failed: {e}")

    def cleanup_preview_files(self):
        for path in getattr(self, '_preview_paths', []):
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
        self._preview_paths = []

    def _visible_ids(self):
        return [iid for iid in self.tree.get_children() if iid.isdigit()]

    def _select_short(self):
        """选中所有短交付行，并自动打开 Short only（避免顺手改到别的行）。"""
        if not self.short_hits:
            return
        self.short_only_var.set(True)
        self._apply_short_filter()
        ids = [str(idx) for idx in sorted(self.short_hits)]
        if ids:
            self.tree.selection_set(ids)
            self.tree.see(ids[0])
        self._set_adjust_hint(f"{len(ids)} short clip(s) selected")

    def _apply_short_filter(self):
        """Short only：只影响**显示**，勾选状态和编译内容都不变。"""
        only = bool(self.short_only_var.get())
        if only:
            for idx in range(len(self.flat)):
                iid = str(idx)
                if idx in self.short_hits or iid in self._detached:
                    continue
                self.tree.detach(iid)
                self._detached.add(iid)
            return
        for idx in range(len(self.flat)):
            iid = str(idx)
            self.tree.move(iid, '', idx)
            self._detached.discard(iid)

    def _sel_all(self):
        # 只勾当前可见的行（Short only 打开时不要顺手勾上被隐藏的片段）
        for iid in self._visible_ids():
            idx = int(iid)
            self.checks[idx].set(True)
            self._style(iid, True)
            self.tree.set(iid, 'sel', '\u2611')

    def _desel_all(self):
        for i, cv in enumerate(self.checks):
            cv.set(False)
            self._style(str(i), False)
            self.tree.set(str(i), 'sel', '\u2610')

    def _invert(self):
        for iid in self._visible_ids():
            idx = int(iid)
            cv = self.checks[idx]
            nv = not cv.get()
            cv.set(nv)
            self._style(iid, nv)
            self.tree.set(iid, 'sel', '\u2611' if nv else '\u2610')

    def _on_compile(self):
        result = []
        for entry in self.dict_list:
            fn = entry['filename']
            kept = []
            for ts in entry.get('timestamps', []):
                for i, f in enumerate(self.flat):
                    if (f['filename'] == fn and
                        abs(f['start'] - ts['start']) < 0.01 and
                        abs(f['end'] - ts['end']) < 0.01 and
                        self.checks[i].get()):
                        kept.append({'start': ts['start'], 'end': ts['end'],
                                     'pred': ts.get('pred', 0),
                                     # 保留 [new] 来源标记：_selected 文件里
                                     # 才能区分 New/Original（与 reverify 写回
                                     # 行为一致），否则手编往返时来源信息丢失。
                                     'source': ts.get('source'),
                                     'suspect': ts.get('suspect')})
                        break
            if kept:
                result.append({'filename': fn, 'timestamps': kept})
                if isinstance(fn, MediaSource):
                    result[-1]['source_url'] = fn.source_url
                    result[-1]['source_metadata'] = {
                        'platform': fn.platform,
                        'source_id': fn.source_id,
                        'display_name': get_source_display_name(fn),
                    }
        self.result = result

        # 保存勾选的 timestamps 到固定的 timestamps_selected.txt（派生自 base）
        if self.txt_path and self.txt_path != "No file selected!":
            selected_path = _txt_suffixed_path(self.txt_path, "_selected")
            lines = []
            for entry in result:
                lines.append(get_source_persistence_name(entry['filename']))
                for ts in entry['timestamps']:
                    s = ts['start']
                    e = ts['end']
                    start_str = convert_seconds_to_timestamp_ms(s)
                    end_str = convert_seconds_to_timestamp_ms(e)
                    marker = " [new]" if ts.get('source') == 'new' else ""
                    if ts.get('suspect'):
                        marker += " [suspect]"
                    lines.append(f"{start_str} - {end_str}, confidence: {ts.get('pred', 0):.2f}{marker}")
                lines.append('')
            if lines:
                try:
                    with open(selected_path, 'w', encoding='utf-8') as f:
                        f.write('\n'.join(lines))
                    print(f"{Fore.GREEN}Saved selected timestamps to {selected_path}")
                except OSError as exc:
                    # 这里以前是裸写：盘符不可写/目录被删时异常在 Tk 回调里抛出，
                    # 窗口不会 destroy，worker 永远卡在 wait_window（要用户手动取消）。
                    # 写不进去只该是一条警告——选择本身仍然生效。
                    print(f"{Fore.YELLOW}Could not save {selected_path}: {exc}"
                          f"{Style.RESET_ALL}")
            else:
                # 一个都没勾：把旧的 _selected 清掉。留着它的话，"上次编译的选择"
                # 这个偏好下一次会把用户刚删掉的片段又装回来。
                try:
                    if os.path.exists(selected_path):
                        os.remove(selected_path)
                        print(f"{Fore.YELLOW}Removed {selected_path} "
                              f"(no clips selected){Style.RESET_ALL}")
                except OSError as exc:
                    print(f"{Fore.YELLOW}Could not remove {selected_path}: {exc}"
                          f"{Style.RESET_ALL}")

        self.cleanup_preview_files()
        self.win.destroy()

    def _on_cancel(self):
        self.result = None
        self.cleanup_preview_files()
        self.win.destroy()


class ExternalAudioPairingDialog:
    """批量导入外部音频前的自动配对确认表。

    已配对行默认勾选（歧义行默认不勾选且红字），未配对文件/VOD 只展示不勾选。
    result 为 [(MediaSource, audio_path), ...]；取消时为 None。
    """

    def __init__(self, app, rows):
        self.app = app
        self.rows = rows
        self.result = None
        self.win = tk.Toplevel(app.root)
        self.win.title("Import External Audio — Pairing Review")
        self.win.geometry("1000x440")
        self.win.transient(app.root)
        self.win.protocol("WM_DELETE_WINDOW", self._cancel)

        ttk.Label(self.win, text=(
            "Paired automatically by duration (tolerance max(5s, 1% of VOD length)). "
            "Only checked rows are imported.\n"
            "Red or unchecked rows are skipped — import them with the single-file "
            "flow if the pairing looks wrong."
        ), justify=tk.LEFT).pack(anchor="w", padx=10, pady=(8, 4))

        tree_frame = ttk.Frame(self.win)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.tree = ttk.Treeview(
            tree_frame, columns=('sel', 'vod', 'file', 'delta', 'status'),
            show='headings', selectmode='none')
        for col, text, width, anchor in (
            ('sel', '\u2611', 40, 'center'),
            ('vod', 'Remote VOD (duration)', 340, 'w'),
            ('file', 'Audio File (duration)', 270, 'w'),
            ('delta', '\u0394', 60, 'center'),
            ('status', 'Status', 230, 'w'),
        ):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=width, anchor=anchor)
        sb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.tag_configure('warn', foreground='#c62828')

        self._iid_to_entry = {}
        for row in rows:
            pairable = row["file"] is not None and row["vod"] is not None
            checked = pairable and row["checked"]
            values = (
                "\u2611" if checked else ("\u2610" if pairable else ""),
                self._vod_label(row["vod"]),
                self._file_label(row["file"]),
                f"{row['delta']:.1f}s" if row["delta"] is not None else "—",
                row["status"],
            )
            tags = ('warn',) if row["status"].startswith(("⚠", "Failed")) else ()
            iid = self.tree.insert("", tk.END, values=values, tags=tags)
            self._iid_to_entry[iid] = {"row": row, "checked": checked}
        self.tree.bind("<Button-1>", self._on_click)

        buttons = ttk.Frame(self.win)
        buttons.pack(pady=8)
        self.import_button = ttk.Button(
            buttons, text="Import", command=self._confirm, state=tk.DISABLED)
        self.import_button.pack(side=tk.LEFT, padx=6)
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(side=tk.LEFT, padx=6)
        self._update_import_state()

        install_modal_grab(self.win)

    @staticmethod
    def _fmt_duration(seconds):
        if seconds is None:
            return "?"
        h, rem = divmod(int(round(seconds)), 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

    @classmethod
    def _vod_label(cls, vod):
        if vod is None:
            return ""
        source = vod.get("source")
        name = (source.display_name if source else None) \
            or (vod["upload"].get_url() if vod.get("upload") else "VOD")
        duration = vod.get("duration")
        return f"{name} ({cls._fmt_duration(duration)})"

    @classmethod
    def _file_label(cls, file_entry):
        if file_entry is None:
            return ""
        return f"{file_entry.get('name', '?')} ({cls._fmt_duration(file_entry.get('duration'))})"

    def _on_click(self, event):
        iid = self.tree.identify_row(event.y)
        entry = self._iid_to_entry.get(iid)
        if entry is None:
            return
        row = entry["row"]
        if row["file"] is None or row["vod"] is None:
            return  # 未配对行没有勾选框
        entry["checked"] = not entry["checked"]
        self.tree.set(iid, 'sel', "\u2611" if entry["checked"] else "\u2610")
        self._update_import_state()

    def _update_import_state(self):
        if any(e["checked"] for e in self._iid_to_entry.values()):
            self.import_button.configure(state=tk.NORMAL)
        else:
            self.import_button.configure(state=tk.DISABLED)

    def _confirm(self):
        self.result = [
            (entry["row"]["vod"]["source"], entry["row"]["file"]["path"])
            for entry in self._iid_to_entry.values() if entry["checked"]
        ]
        self._close()

    def _cancel(self):
        self._close()

    def _close(self):
        try:
            self.win.grab_release()
        except Exception:
            pass
        self.win.destroy()


class VideoProcessorApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Autocomper')

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # 线程安全 UI 更新通道：后台线程只往队列投递，主线程单点轮询执行，
        # 避免并发 root.after 直接调用干扰 Tcl 事件循环导致窗口未响应。
        self._ui_queue = queue.Queue()
        self.root.after(50, self._poll_ui)

        # Set initial window size
        self.root.geometry('1150x800')

        # Enforce minimum window size
        self.root.resizable(True, True)
        
        self.root.wm_minsize(1050, 760)

        # Create a grid layout
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=3)
        self.root.grid_columnconfigure(1, weight=0)
        self.root.grid_columnconfigure(2, weight=0, minsize=400)

        # Left Column Widgets
        self.left_frame = ttk.Frame(root)
        self.left_frame.grid(row=0, column=0, padx=10, pady=30, sticky="nsew")

        # Create a vertical separator
        separator = ttk.Separator(root, orient='vertical')
        separator.grid(row=0, column=1, sticky='ns')

        self.models_dir = get_bundle_filepath("models")
        self.preferences_file = 'preferences.ini'

        self.preferences = configparser.ConfigParser()
        try:
            # 显式 UTF-8：中文 Windows 默认 GBK，非 GBK 字符（韩文路径等）会炸；
            # 旧版 GBK 存量文件由 _read_preferences_into 回退读取并原地转存。
            _read_preferences_into(self.preferences, self.preferences_file)
        except configparser.Error:
            messagebox.showwarning("Error", "Failed to load preferences.")

        if 'Settings' not in self.preferences:
            self.preferences['Settings'] = DEFAULT_SETTINGS
            with open(self.preferences_file, 'w', encoding="utf-8") as configfile:
                self.preferences.write(configfile)
        else:
            for key, value in DEFAULT_SETTINGS.items():
                if key not in self.preferences['Settings']:
                    self.preferences.set('Settings', key, value)
                    with open(self.preferences_file, 'w', encoding="utf-8") as configfile:
                        self.preferences.write(configfile)

        self.precision = tk.IntVar(value=100)
        self.block_size = tk.IntVar(value=600)
        self.threshold = tk.DoubleVar(value=0.90)
        self.focus_idx = tk.IntVar(value=58)
        self.model = tk.StringVar(value="bdetectionmodel_05_01_23.onnx")
        self.merge_clips = tk.BooleanVar(value=True)
        self.combine_vids = tk.BooleanVar(value=True)
        self.normalize_audio = tk.BooleanVar()
        self.remote_mode = tk.StringVar(value="Remote Stream")
        self.remote_browser_cookies = tk.StringVar(value="Auto")
        self.remote_cookies_file = tk.StringVar()
        configured_cache_path = self.preferences.get(
            "Settings", "remote_cache_path", fallback=str(CacheStore().root))
        self.remote_cache_store = CacheStore(configured_cache_path)
        try:
            self.remote_cache_store.ensure_ready()
        except OSError as exc:
            messagebox.showwarning(
                "Remote Cache",
                f"Saved remote cache location is unavailable:\n{exc}\n\n"
                f"Using the default cache location.")
            self.remote_cache_store = CacheStore()
            try:
                self.remote_cache_store.ensure_ready()
            except OSError as fallback_exc:
                print(f"{Fore.YELLOW}Default remote cache location is unavailable "
                      f"({fallback_exc}); the window opens anyway - set a folder under "
                      f"Remote Settings.{Style.RESET_ALL}")
        self.remote_cache_path = tk.StringVar(value=str(self.remote_cache_store.root))
        self.remote_cache_size = tk.StringVar()

        self.keep_downloaded_vids = tk.BooleanVar(value=False)
        self.download_video_path = tk.StringVar()
        # 合并暂存目录（空 = 系统临时目录）。合并的每一层≈一整支成片，放系统盘容易写满。
        self.merge_scratch_dir = tk.StringVar(
            value=self.preferences.get("Settings", "merge_scratch_dir",
                                       fallback=MERGE_SCRATCH_DEFAULT))
        # 跳过检测时优先读哪个 timestamps 文件（ask = 每次让用户选）。
        # 存在多个（base / _reverified / _selected）时才用得上。
        self.timestamps_load_preference = tk.StringVar(value="ask")
        # "Fix Short Deliveries…" 选定的清单（只作用于下一轮，消费后清空）
        self._forced_short_timestamps = None
        # 输出帧率（见 OUTPUT_FPS_OPTIONS）；老配置里没有这个键 → Auto。
        self.output_frame_rate = tk.StringVar(value=OUTPUT_FPS_AUTO)
        # disable_objects() 时记录控件原 state，reenable 时原样恢复（见那里）。
        self._disabled_state_memory = {}
        self.max_quality = tk.StringVar()
        self.max_download_speed = tk.IntVar()
        
        self.output_text_path = tk.StringVar()

        try:
            _kdv = self.preferences.getboolean("Settings", "keep_downloaded_vids")
        except (configparser.Error, ValueError):
            _kdv = False
        self.keep_downloaded_vids.set(_kdv)

        try:
            _tlp = self.preferences.get("Settings", "timestamps_load_preference")
        except (configparser.Error, ValueError):
            _tlp = "ask"
        self.timestamps_load_preference.set(_tlp or "ask")

        self.download_video_path.set(
            self.preferences.get("Settings", "download_path"))

        self.max_quality.set(
            self.preferences.get("Settings", "max_quality"))
        
        try:
            self.max_download_speed.set(int(
                self.preferences.get("Settings", "max_download_speed")))
        except (configparser.Error, ValueError, tk.TclError):
            self.max_download_speed.set(0)

        self.output_text_path.set(
            self.preferences.get("Settings", "output_text_path"))

        try:
            _ofr = self.preferences.get("Settings", "output_frame_rate")
        except (configparser.Error, ValueError):
            _ofr = OUTPUT_FPS_AUTO
        self.output_frame_rate.set(
            _ofr if _ofr in OUTPUT_FPS_OPTIONS else OUTPUT_FPS_AUTO)

        # Create a list to store uploaded video file paths
        self.uploaded_videos = []
        # Full Download failures keyed by source identity: the entry stays in the list
        # (a .part file can be resumed), detection skips it this run, and the next run
        # retries it instead of forcing the user to re-add the URL.
        self._download_failures = {}
        # Human-readable stage used while a cancel is in flight. Cancellation is
        # cooperative, so this tells the user which call is still finishing instead of
        # a generic "still shutting down".
        self._processing_stage = ""
        self.sort_ascending = False  # first click → ascending

        self.filelist_frame = ttk.Frame(self.left_frame)

        self.media_toggle_frame = ttk.Frame(self.filelist_frame)

        self.is_video = True

        def check_number(char):
            return char.isdigit() or char == ""
        
        def check_decimal(char):
            if char == "":
                return True
            try:
                float(char)
                return True
            except ValueError:
                return False
        
        self.num_check = (self.root.register(check_number), '%P')
        self.decimal_check = (self.root.register(check_decimal), '%P')

        def toggle_media():
            if self.is_video:
                self.toggle_button.config(text='Audio')
            else:
                self.toggle_button.config(text='Video')
            self.is_video = not self.is_video
            self.uploaded_videos.clear()
            self.update_listbox()
            self.clear_output()
            self.populate_add_button()

        # Settings Button
        settings_photo = get_photo_icon(os.path.join("img", "settings.png"))

        self.settings_button = ttk.Button(
            self.media_toggle_frame, image=settings_photo, width=5, padding=0, command=self.open_settings_modal)
        self.settings_button.image = settings_photo

        self.settings_button.pack(side=tk.LEFT, anchor=tk.NW)

        ttk.Label(self.media_toggle_frame, text="Input Media Type:",
                  font=(None, 12, "bold")).pack()

        self.toggle_button = ttk.Button(
            self.media_toggle_frame, text="Video", width=20, command=toggle_media)
        self.toggle_button.pack(pady=10)

        self.media_toggle_frame.pack(fill=tk.BOTH)

        self.video_listbox = ttk.Treeview(
            self.filelist_frame, selectmode=tk.EXTENDED, columns="#1", show='')
        self.video_listbox.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._listbox_font = tkfont.nametofont("TkDefaultFont")
        self._listbox_resize_after = None
        self.video_listbox.bind('<Configure>', self._on_listbox_resize)

        scrollbar = ttk.Scrollbar(self.filelist_frame, orient="vertical")
        scrollbar.config(command=self.video_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.video_listbox.config(yscrollcommand=scrollbar.set)

        self.filelist_frame.pack(fill=tk.BOTH)

        self.filelist_buttons_frame = ttk.Frame(self.left_frame)

        # Create buttons for adding and removing videos
        # self.add_button = ttk.Button(
        #     self.filelist_buttons_frame, text="Add Media", command=self.add_video)

        self.add_button = ttk.Button(
            self.filelist_buttons_frame, text="Add Media", style="TButton")

        self.media_menu = tk.Menu(
            root, tearoff=0, font=(None, 11, "bold"),
            bg="#333333", fg="#ffffff", activebackground="#555555", activeforeground="#ffffff"
        )
        # While a run is active the full Add Media menu is unsafe (adding/reordering
        # entries shifts the indexes the download loop writes back to), but exporting the
        # current list is read-only and was exactly what a tester needed while a cancel was
        # still finishing. This menu keeps that one action reachable.
        self.running_media_menu = tk.Menu(
            root, tearoff=0, font=(None, 11, "bold"),
            bg="#333333", fg="#ffffff", activebackground="#555555", activeforeground="#ffffff"
        )
        self.running_media_menu.add_command(
            label=" Export Queued Sources to .txt ", command=self.export_queue_to_txt)
        self.running_media_menu.add_separator()
        self.running_media_menu.add_command(
            label=" Add media after the job finishes ", state="disabled")
        self.populate_add_button()
        # 提示只挂一次：populate_add_button 在 Video/Audio 切换时会重跑，
        # 每次新建 CustomHovertip 会在同一控件上叠加多份 <Enter> 绑定。
        self.import_urls_tooltip = CustomHovertip(
            self.add_button,
            "Import URLs from Timestamps .txt queues every URL listed in an\n"
            "existing timestamps file: each section title in that file is the\n"
            "source of one video, so a batch can be rebuilt without pasting\n"
            "URLs again. Files that no longer exist are skipped.\n\n"
            "Export Queued Sources to .txt writes the current list in the same\n"
            "format, so a long selection survives closing the program.")

        def show_menu(event):
            # widget 级 <Button-1> 绑定在 ttk 的 disabled 判定**之前**触发，所以
            # disable_objects() 给 add_button 设的 -state 拦不住这个菜单。运行时必须
            # 自己拒绝：Add Folder 会整体重排 uploaded_videos，而 Full Download 的
            # 下载循环是**按下标**写回条目的，重排会让下标错位、把某个源的文件写到
            # 另一个条目上（成片静默用错媒体）。这正是拖放守卫防的同一件事，round 46
            # 漏了菜单这条路径（round 47 审计 P1-3）。
            x = self.add_button.winfo_rootx()
            y = self.add_button.winfo_rooty() + self.add_button.winfo_height()
            if self.is_thread_active():
                print(f"{Fore.YELLOW}A job is running. Export Queued Sources is available; "
                      f"adding media is disabled until it finishes.{Style.RESET_ALL}")
                self.running_media_menu.post(x, y)
                return
            # menu.post(event.x_root, event.y_root)
            self.media_menu.post(x, y)

        self.add_button.bind("<Button-1>", show_menu)

        self.up_arrow = ttk.Button(
            self.filelist_buttons_frame, text="↑", width=3, command=self.move_selected_up)
        self.down_arrow = ttk.Button(
            self.filelist_buttons_frame, text="↓", width=3, command=self.move_selected_down)
        self.sort_button = ttk.Button(
            self.filelist_buttons_frame, text="⇅", width=3, command=self.sort_filelist)

        self.remove_button = ttk.Button(
            self.filelist_buttons_frame, text="Remove Selected", command=self.remove_selected)
        self.clear_button = ttk.Button(
            self.filelist_buttons_frame, text="Clear All", command=self.clear_list)

        self.add_button.pack(pady=5, padx=1, side=tk.LEFT)
        self.up_arrow.pack(pady=5, padx=3, side=tk.LEFT)
        self.down_arrow.pack(pady=5, padx=3, side=tk.LEFT)
        self.sort_button.pack(pady=5, padx=3, side=tk.LEFT)

        # Drag and drop
        root.drop_target_register(DND_FILES)
        root.dnd_bind('<<Drop>>', self._on_drop)

        self.clear_button.pack(pady=5, side=tk.RIGHT)
        self.remove_button.pack(pady=5, padx=5, side=tk.RIGHT)

        self.filelist_buttons_frame.pack(after=self.filelist_frame, fill=tk.X)

        ttk.Separator(self.left_frame, orient="horizontal").pack(
            fill=tk.X, pady=15)

        self.options_viewport = ttk.Frame(self.left_frame)
        self.options_viewport.pack(fill=tk.BOTH, expand=True)
        self.options_canvas = tk.Canvas(
            self.options_viewport, highlightthickness=0, borderwidth=0)
        self.options_scrollbar = ttk.Scrollbar(
            self.options_viewport, orient=tk.VERTICAL,
            command=self.options_canvas.yview)
        self.options_canvas.configure(
            yscrollcommand=self.options_scrollbar.set)
        self.options_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.options_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.options_row = ttk.Frame(self.options_canvas)
        self.options_canvas_window = self.options_canvas.create_window(
            (0, 0), window=self.options_row, anchor="nw")

        def update_options_scrollregion(event=None):
            self.options_canvas.configure(
                scrollregion=self.options_canvas.bbox("all"))

        def resize_options_window(event):
            self.options_canvas.itemconfigure(
                self.options_canvas_window, width=event.width)
            update_options_scrollregion()

        self.options_row.bind("<Configure>", update_options_scrollregion)
        self.options_canvas.bind("<Configure>", resize_options_window)
        self.options_row.grid_columnconfigure(0, weight=1)
        self.options_row.grid_columnconfigure(1, weight=1)
        self.options_row.grid_columnconfigure(2, weight=1)
        self.options_row.grid_rowconfigure(0, weight=1)

        self.remote_settings_frame = ttk.LabelFrame(self.options_row, text="Remote Settings")
        self.remote_settings_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4), pady=(10, 8))

        ttk.Label(self.remote_settings_frame, text="Remote Processing:").pack()
        self.remote_mode_dropdown = ttk.Combobox(
            self.remote_settings_frame, textvariable=self.remote_mode,
            values=["Remote Stream", "Audio Cache", "Full Download"],
            state="readonly", width=27)
        self.remote_mode_dropdown.pack(pady=(0, 8))

        ttk.Label(self.remote_settings_frame, text="Remote Browser Cookies:").pack()
        self.remote_browser_cookies_dropdown = ttk.Combobox(
            self.remote_settings_frame,
            textvariable=self.remote_browser_cookies,
            values=list(REMOTE_BROWSER_COOKIES),
            state="readonly",
            width=27,
        )
        self.remote_browser_cookies_dropdown.pack(pady=(0, 8))
        self.remote_browser_cookies_dropdown.bind(
            "<<ComboboxSelected>>", self._on_cookie_selection
        )
        self.remote_mode_tooltip = CustomHovertip(
            self.remote_mode_dropdown, REMOTE_MODE_TOOLTIP_TEXT
        )
        self.remote_browser_cookies_tooltip = CustomHovertip(
            self.remote_browser_cookies_dropdown, REMOTE_BROWSER_COOKIES_TOOLTIP_TEXT
        )

        ttk.Label(self.remote_settings_frame, text="Max Download Concurrency:").pack()
        self.remote_download_concurrency = tk.IntVar(value=REMOTE_CONCURRENCY_DEFAULT)
        self.remote_concurrency_spinbox = ttk.Spinbox(
            self.remote_settings_frame,
            from_=REMOTE_CONCURRENCY_MIN, to=REMOTE_CONCURRENCY_MAX, width=5,
            textvariable=self.remote_download_concurrency,
        )
        self.remote_concurrency_spinbox.pack(pady=(0, 8))
        self.remote_concurrency_tooltip = CustomHovertip(
            self.remote_concurrency_spinbox, REMOTE_CONCURRENCY_TOOLTIP_TEXT
        )

        ttk.Label(self.remote_settings_frame, text="Audio Cache Chunk Size (MiB):").pack()
        self.remote_audio_chunk_size = tk.IntVar(value=REMOTE_AUDIO_CHUNK_DEFAULT)
        self.remote_audio_chunk_spinbox = ttk.Spinbox(
            self.remote_settings_frame,
            from_=REMOTE_AUDIO_CHUNK_MIN, to=REMOTE_AUDIO_CHUNK_MAX, width=5,
            textvariable=self.remote_audio_chunk_size,
        )
        self.remote_audio_chunk_spinbox.pack(pady=(0, 8))
        self.remote_audio_chunk_tooltip = CustomHovertip(
            self.remote_audio_chunk_spinbox, REMOTE_AUDIO_CHUNK_TOOLTIP_TEXT
        )

        ttk.Label(self.remote_settings_frame, text="Audio Cache Download Concurrency:").pack()
        self.remote_audio_concurrency = tk.IntVar(value=REMOTE_AUDIO_CONCURRENCY_DEFAULT)
        self.remote_audio_concurrency_spinbox = ttk.Spinbox(
            self.remote_settings_frame,
            from_=REMOTE_AUDIO_CONCURRENCY_MIN, to=REMOTE_AUDIO_CONCURRENCY_MAX, width=5,
            textvariable=self.remote_audio_concurrency,
        )
        self.remote_audio_concurrency_spinbox.pack(pady=(0, 8))
        self.remote_audio_concurrency_tooltip = CustomHovertip(
            self.remote_audio_concurrency_spinbox, REMOTE_AUDIO_CONCURRENCY_TOOLTIP_TEXT
        )

        self.remote_cache_frame = ttk.LabelFrame(self.remote_settings_frame, text="Remote Cache")
        self.remote_cache_frame.pack(fill=tk.X, padx=4, pady=(0, 8))
        ttk.Label(self.remote_cache_frame, text="Cache Location:").pack(anchor="w", padx=6, pady=(5, 0))
        self.remote_cache_path_entry = ttk.Entry(
            self.remote_cache_frame, textvariable=self.remote_cache_path,
            state="readonly", width=32)
        self.remote_cache_path_entry.pack(fill=tk.X, padx=6, pady=(0, 4))
        ttk.Label(
            self.remote_cache_frame, textvariable=self.remote_cache_size).pack(
                anchor="w", padx=6, pady=(0, 4))
        remote_cache_buttons = ttk.Frame(self.remote_cache_frame)
        remote_cache_buttons.pack(fill=tk.X, pady=(0, 6))
        remote_cache_first_row = ttk.Frame(remote_cache_buttons)
        remote_cache_first_row.pack()
        self.remote_cache_choose_button = ttk.Button(
            remote_cache_first_row, text="Choose Cache Folder", command=self.choose_remote_cache)
        self.remote_cache_choose_button.pack(side=tk.LEFT, padx=2)
        self.remote_cache_open_button = ttk.Button(
            remote_cache_first_row, text="Open Cache Folder", command=self.open_remote_cache)
        self.remote_cache_open_button.pack(side=tk.LEFT, padx=2)
        remote_cache_import_row = ttk.Frame(remote_cache_buttons)
        remote_cache_import_row.pack()
        self.import_external_audio_button = ttk.Button(
            remote_cache_import_row, text="Import External Audio",
            command=self.import_external_audio)
        self.import_external_audio_button.pack(padx=2)
        self.external_audio_tooltip = CustomHovertip(
            self.import_external_audio_button, EXTERNAL_AUDIO_TOOLTIP_TEXT)
        remote_cache_clear_row = ttk.Frame(remote_cache_buttons)
        remote_cache_clear_row.pack()
        self.remote_cache_clear_button = ttk.Button(
            remote_cache_clear_row, text="Clear Cache", command=self.clear_remote_cache)
        self.remote_cache_clear_button.pack(padx=2)
        self.remote_cache_tooltip = CustomHovertip(
            self.remote_cache_frame, REMOTE_CACHE_TOOLTIP_TEXT)
        self.refresh_remote_cache_size()

        self.text_options_frame = ttk.Frame(self.options_row)
        self.text_options_frame.grid(row=0, column=1, sticky="nsew", padx=4, pady=(10, 8))

        ttk.Label(self.text_options_frame, text="Model Options:",
                  font=(None, 11, "bold")).pack(pady=(10, 10))

        # Model Dropdown
        # First, get list of available models
        models = os.listdir(self.models_dir)

        # Filter out directories, keep only onnx files
        models = [item for item in models if os.path.isfile(
            os.path.join(self.models_dir, item))]

        models = [item for item in models if item.endswith('.onnx')]

        if len(models) == 0:
            raise Exception(f"No models found in directory {self.models_dir}")

        ttk.Label(self.text_options_frame, text="Model:", font=(
            None, 10, "bold")).pack(pady=(0, 1))

        self.model_dropdown = ttk.Combobox(
            self.text_options_frame, values=models, textvariable=self.model, state="readonly", width=30)

        self.model_dropdown.current(0)  # default dropdown option

        self.model_dropdown.pack()

        # Focus Index
        ttk.Label(self.text_options_frame, text="Focus Index:",
                  font=(None, 10, "bold")).pack(pady=(10, 1))
        self.focus_idx_entry = ttk.Entry(self.text_options_frame, textvariable=self.focus_idx, width=5)
        self.focus_idx_entry.pack()
        def _idx_tooltip():
            CustomHovertip(self.focus_idx_entry, "58=burp, 60=fart. Don't change unless custom model!")
        self.focus_idx_entry.after(200, _idx_tooltip)

        # Precision Entry
        ttk.Label(self.text_options_frame, text="Precision:",
                  font=(None, 10, "bold")).pack(pady=(10, 1))
        self.precision_entry = ttk.Entry(
            self.text_options_frame, textvariable=self.precision, validate='key', validatecommand=self.num_check)
        self.precision_entry.pack()

        # Block Size Entry
        ttk.Label(self.text_options_frame, text="Block Size (CAUTION):", font=(
            None, 10, "bold")).pack(pady=(10, 1))
        self.block_size_entry = ttk.Entry(
            self.text_options_frame, textvariable=self.block_size, validate='key', validatecommand=self.num_check)
        self.block_size_entry.pack()

        # Threshold Entry
        ttk.Label(self.text_options_frame, text="Threshold:",
                  font=(None, 10, "bold")).pack(pady=(10, 1))
        self.threshold_entry = ttk.Entry(
            self.text_options_frame, textvariable=self.threshold, validate='key', validatecommand=self.decimal_check)
        self.threshold_entry.pack()

        # preset save/load
        self.preset_frame = ttk.Frame(self.text_options_frame)
        self.preset_frame.pack(pady=(10, 0))
        self.save_preset_btn = ttk.Button(self.preset_frame, text="Save Preset",
                                           command=self.save_preset)
        self.save_preset_btn.pack(side=tk.LEFT, padx=(0, 5))
        self.preset_combo_var = tk.StringVar(value="Load Preset")
        self.preset_combo = ttk.Combobox(self.preset_frame, textvariable=self.preset_combo_var,
                                          values=[], state="readonly", width=12)
        self.preset_combo.pack(side=tk.LEFT)
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        self.video_options_frame = ttk.Frame(self.options_row)
        self.video_options_frame.grid(row=0, column=2, sticky="nsew", padx=(4, 0), pady=(10, 8))

        self.checkbox_frame = ttk.Frame(self.video_options_frame)
        self.checkbox_frame.pack(anchor=tk.W)

        ttk.Label(self.checkbox_frame, text="Video/Audio Options:",
                  font=(None, 11, "bold")).pack(pady=(10, 10), padx=0)

        # Merge Clips Checkbox
        self.merge_clips_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Merge Nearby Clips", variable=self.merge_clips)
        self.merge_clips_checkbox.pack(anchor=tk.W)

        # Merge Clips Checkbox
        self.combine_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Combine Input Media", variable=self.combine_vids, command=self.clear_output)
        self.combine_checkbox.pack(anchor=tk.W)

        # Merge batch size (files per FFmpeg concat batch)
        merge_batch_row = ttk.Frame(self.checkbox_frame)
        merge_batch_row.pack(anchor=tk.W, pady=(4, 0))
        ttk.Label(merge_batch_row, text="Merge Batch Size:").pack(side=tk.LEFT)
        self.merge_batch_size = tk.IntVar(value=MERGE_BATCH_DEFAULT)
        self.merge_batch_spinbox = ttk.Spinbox(
            merge_batch_row, from_=MERGE_BATCH_MIN, to=MERGE_BATCH_MAX, width=5,
            textvariable=self.merge_batch_size,
        )
        self.merge_batch_spinbox.pack(side=tk.LEFT, padx=(6, 0))
        self.merge_batch_tooltip = CustomHovertip(
            self.merge_batch_spinbox, MERGE_BATCH_TOOLTIP_TEXT
        )

        # Merge scratch folder (empty = system temp folder)
        merge_scratch_row = ttk.Frame(self.checkbox_frame)
        merge_scratch_row.pack(anchor=tk.W, pady=(6, 0))
        ttk.Label(merge_scratch_row, text="Merge Scratch Folder:").pack(anchor=tk.W)
        self.merge_scratch_entry = ttk.Entry(
            merge_scratch_row, textvariable=self.merge_scratch_dir, width=24)
        self.merge_scratch_entry.pack(anchor=tk.W, pady=(2, 2))
        self.merge_scratch_hint = tk.StringVar()
        self.merge_scratch_hint_label = ttk.Label(
            merge_scratch_row, textvariable=self.merge_scratch_hint,
            wraplength=280, justify=tk.LEFT)
        self.merge_scratch_hint_label.pack(anchor=tk.W)
        merge_scratch_buttons = ttk.Frame(merge_scratch_row)
        merge_scratch_buttons.pack(anchor=tk.W, pady=(3, 0))
        self.merge_scratch_choose_button = ttk.Button(
            merge_scratch_buttons, text="Choose Folder", command=self.choose_merge_scratch_dir)
        self.merge_scratch_choose_button.pack(side=tk.LEFT)
        self.merge_scratch_reset_button = ttk.Button(
            merge_scratch_buttons, text="Use System Temp",
            command=self.reset_merge_scratch_dir)
        self.merge_scratch_reset_button.pack(side=tk.LEFT, padx=(4, 0))
        self.merge_scratch_tooltip = CustomHovertip(
            merge_scratch_row, MERGE_SCRATCH_TOOLTIP_TEXT
        )
        self.merge_scratch_dir.trace_add(
            "write", lambda *_args: self.refresh_merge_scratch_hint())
        self.refresh_merge_scratch_hint()

        # 编译并发：切片 / 完整性校验 / 合并（都用同一套"请求值、任务数、可用内存取最小"）
        self.clip_parallel = tk.IntVar(value=CLIP_PARALLEL_DEFAULT)
        self.integrity_parallel = tk.IntVar(value=INTEGRITY_PARALLEL_DEFAULT)
        self.merge_parallel = tk.IntVar(value=MERGE_PARALLEL_DEFAULT)
        for attribute, label, hint, lower, upper in (
            ("clip_parallel_spinbox", "Parallel Clip Writes:", CLIP_PARALLEL_TOOLTIP_TEXT,
             CLIP_PARALLEL_MIN, CLIP_PARALLEL_MAX),
            ("integrity_parallel_spinbox", "Parallel Verification:",
             INTEGRITY_PARALLEL_TOOLTIP_TEXT, INTEGRITY_PARALLEL_MIN, INTEGRITY_PARALLEL_MAX),
            ("merge_parallel_spinbox", "Parallel Merge Tasks:", MERGE_PARALLEL_TOOLTIP_TEXT,
             MERGE_PARALLEL_MIN, MERGE_PARALLEL_MAX),
        ):
            row = ttk.Frame(self.checkbox_frame)
            row.pack(anchor=tk.W, pady=(4, 0))
            ttk.Label(row, text=label).pack(side=tk.LEFT)
            variable = {"clip_parallel_spinbox": self.clip_parallel,
                        "integrity_parallel_spinbox": self.integrity_parallel,
                        "merge_parallel_spinbox": self.merge_parallel}[attribute]
            # 每个旋钮用自己的上下限：合并是 1-3（见 MERGE_PARALLEL_MAX 的注释），
            # 切分与校验每任务只预留 400/300 MB，4 个是有意义的。
            spinbox = ttk.Spinbox(row, from_=lower, to=upper, width=5,
                                  textvariable=variable)
            spinbox.pack(side=tk.LEFT, padx=(6, 0))
            setattr(self, attribute, spinbox)
            setattr(self, attribute.replace("_spinbox", "_tooltip"),
                    CustomHovertip(spinbox, hint))

        # 片段校验开关（见 VERIFY_CLIPS_TOOLTIP_TEXT）：大批次（2000+ clip）里这一步
        # 可能占半小时以上，而它主要抓"编译自己产生的冻结帧"——取回阶段已经对下载的
        # 字节做过一遍灰块/冻结自检。默认开着，关掉只影响这一步，不影响短交付记录。
        self.verify_clips = tk.BooleanVar(value=True)
        try:
            self.verify_clips.set(
                self.preferences.getboolean("Settings", "verify_clips"))
        except (configparser.Error, ValueError, tk.TclError):
            self.verify_clips.set(True)
        self.verify_clips_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Verify clips (quality + freeze)",
            variable=self.verify_clips)
        self.verify_clips_checkbox.pack(anchor=tk.W, pady=(4, 0))
        self.verify_clips_tooltip = CustomHovertip(
            self.verify_clips_checkbox, VERIFY_CLIPS_TOOLTIP_TEXT)

        # Normalize audio checkbox
        self.normalize_audio_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Normalize Audio", variable=self.normalize_audio)
        self.normalize_audio_checkbox.pack(anchor=tk.W)

        # Save timestamps to file checkbox
        self.save_txt = tk.BooleanVar()

        self.txt_output_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Save Timestamps to File", variable=self.save_txt)
        self.txt_output_checkbox.pack(anchor=tk.W)

        self.skip_detection_auto = tk.BooleanVar(value=True)
        self.skip_auto_checkbox = ttk.Checkbutton(
            self.checkbox_frame, text="Auto-use existing timestamps (skip prompt)",
            variable=self.skip_detection_auto)
        self.skip_auto_checkbox.pack(anchor=tk.W)

        # Create a Checkbutton for custom resolution
        self.use_custom_resolution = tk.BooleanVar()

        self.use_custom_padding = tk.BooleanVar()

        self.custom_resolution_width_var = tk.IntVar()
        self.custom_resolution_width_var.set(1920)

        self.custom_resolution_height_var = tk.IntVar()
        self.custom_resolution_height_var.set(1080)

        # DoubleVar：输入框 decimal_check 允许小数 padding（如 0.5s），
        # IntVar 会把 "0.5" 静默截断成 0
        self.custom_padding_before = tk.DoubleVar()
        self.custom_padding_before.set(0)

        self.custom_padding_after = tk.DoubleVar()
        self.custom_padding_after.set(0)

        self.checkbox_frame_three = ttk.Frame(self.video_options_frame)
        self.checkbox_frame_three.pack(anchor=tk.W)
        self.custom_resolution_checkbox = ttk.Checkbutton(
            self.checkbox_frame_three, text="Use Custom Output Resolution", variable=self.use_custom_resolution, command=self.toggle_text_boxes)
        self.custom_resolution_checkbox.pack(anchor=tk.W)

        self.container_frame = ttk.Frame(self.checkbox_frame_three)

        # Create text input boxes (initially hidden)
        self.res_width_label = ttk.Label(self.container_frame, text="Width:")
        self.res_width_entry = ttk.Entry(
            self.container_frame, textvariable=self.custom_resolution_width_var, width=5, validate='key', validatecommand=self.num_check)

        self.res_height_label = ttk.Label(self.container_frame, text="Height:")
        self.res_height_entry = ttk.Entry(
            self.container_frame, textvariable=self.custom_resolution_height_var, width=5, validate='key', validatecommand=self.num_check)

        self.res_width_label.pack(side=tk.LEFT)
        self.res_width_entry.pack(side=tk.LEFT, padx=(0, 5))
        self.res_height_label.pack(side=tk.LEFT)
        self.res_height_entry.pack(side=tk.LEFT)

        # 混合分辨率：被放大的片段加 lanczos + 轻度锐化（0 = 关闭）。
        # 放大本身补不回细节，但高频可以补一点：实测同一段 480p 源放大到 1080p
        # 的 VMAF 从 66.9 提到 76.0、720p 段 86.6 → 96.2，而原生尺寸的片段
        # 一个像素都不动（所以不会碰本来正常的素材）。
        self.upscale_sharpen = tk.DoubleVar(value=_UPSCALE_SHARPEN_DEFAULT)
        self.upscale_sharpen_frame = ttk.Frame(self.video_options_frame)
        self.upscale_sharpen_frame.pack(anchor=tk.W, pady=(2, 0))
        ttk.Label(self.upscale_sharpen_frame,
                  text="Upscale sharpening:").pack(side=tk.LEFT)
        self.upscale_sharpen_spinbox = ttk.Spinbox(
            self.upscale_sharpen_frame, from_=0.0, to=_UPSCALE_SHARPEN_MAX,
            increment=0.1, width=5, textvariable=self.upscale_sharpen)
        self.upscale_sharpen_spinbox.pack(side=tk.LEFT, padx=(4, 0))

        self.checkbox_frame_four = ttk.Frame(self.video_options_frame)
        self.checkbox_frame_four.pack(anchor=tk.W)
        self.use_clip_padding_checkbox = ttk.Checkbutton(
            self.checkbox_frame_four, text="Add Padding Time (Seconds)", variable=self.use_custom_padding, command=self.toggle_padding_text_boxes)
        self.use_clip_padding_checkbox.pack(anchor=tk.W)

        self.padding_container_frame = ttk.Frame(self.checkbox_frame_four)

        # Create text input boxes (initially hidden)
        self.padding_before_label = ttk.Label(
            self.padding_container_frame, text="Before:")
        self.padding_before_entry = ttk.Entry(
            self.padding_container_frame, textvariable=self.custom_padding_before, width=5, validate='key', validatecommand=self.decimal_check)

        self.padding_after_label = ttk.Label(
            self.padding_container_frame, text="After:")
        self.padding_after_entry = ttk.Entry(
            self.padding_container_frame, textvariable=self.custom_padding_after, width=5, validate='key', validatecommand=self.decimal_check)

        self.padding_before_label.pack(side=tk.LEFT)
        self.padding_before_entry.pack(side=tk.LEFT, padx=(0, 5))
        self.padding_after_label.pack(side=tk.LEFT)
        self.padding_after_entry.pack(side=tk.LEFT)

        # 二次验证 checkbox
        self.checkbox_frame_five = ttk.Frame(self.video_options_frame)
        self.checkbox_frame_five.pack(anchor=tk.W)
        self.use_verify = tk.BooleanVar()
        self.verify_window_var = tk.DoubleVar(value=5.0)
        self.verify_checkbox = ttk.Checkbutton(
            self.checkbox_frame_five, text="Re-verify clips (scan near segments for missed clips)",
            variable=self.use_verify)
        self.verify_checkbox.pack(anchor=tk.W)

        # 审核 checkbox
        self.checkbox_frame_six = ttk.Frame(self.video_options_frame)
        self.checkbox_frame_six.pack(anchor=tk.W)
        self.use_review = tk.BooleanVar()
        self.review_checkbox = ttk.Checkbutton(
            self.checkbox_frame_six, text="Review clips before compile",
            variable=self.use_review)
        self.review_checkbox.pack(anchor=tk.W)

        # 严格假阳过滤 checkbox（argmax 门，默认关）
        self.checkbox_frame_seven = ttk.Frame(self.video_options_frame)
        self.checkbox_frame_seven.pack(anchor=tk.W)
        self.use_strict_fp = tk.BooleanVar()
        self.strict_fp_checkbox = ttk.Checkbutton(
            self.checkbox_frame_seven,
            text="Strict FP filter (drop clips where burp is not the top class)",
            variable=self.use_strict_fp)
        self.strict_fp_checkbox.pack(anchor=tk.W)

        # Right Column Widgets
        right_frame = ttk.Frame(root, width=400)
        right_frame.grid(row=0, column=2, padx=10, pady=30, sticky="nsew")
        right_frame.grid_propagate(False)
        right_frame.pack_propagate(False)

        self.output_video_path = tk.StringVar()
        self.output_video_path.set("No location selected!")

        # Output Location Selector
        ttk.Label(right_frame, text="Output Location:",
                  font=(None, 12, "bold")).pack()
        self.output_location_label = ttk.Label(
            right_frame, textvariable=self.output_video_path)
        self.output_location_label.pack(pady=10)
        self.output_location_button = ttk.Button(
            right_frame, text="Select Output File", width=34, command=self.select_output_location)
        self.output_location_button.pack(pady=(15, 2.5))

        # CPU/GPU toggle (prominent placement for testers)
        self.use_gpu = tk.BooleanVar(value=True)
        self.use_gpu_checkbox = ttk.Checkbutton(
            right_frame, text="Use GPU (CUDA)",
            variable=self.use_gpu)
        self.use_gpu_checkbox.pack()

        # 输出帧率（放在 GPU 勾选下面、Process Videos 上面）：默认 Auto，按多数
        # 片段的帧率在 30/60 之间选；见 OUTPUT_FPS_TOOLTIP_TEXT 与 compile 的
        # _resolve_output_fps（那里记录了"为什么不能简单去掉 30fps 上限"的实测）。
        self.output_fps_frame = ttk.Frame(right_frame)
        self.output_fps_frame.pack(pady=(6, 0))
        ttk.Label(self.output_fps_frame, text="Output frame rate:").pack(side=tk.LEFT)
        self.output_fps_dropdown = ttk.Combobox(
            self.output_fps_frame, textvariable=self.output_frame_rate,
            values=list(OUTPUT_FPS_OPTIONS), state="readonly", width=17)
        self.output_fps_dropdown.pack(side=tk.LEFT, padx=(6, 0))

        self.process_cancel_frame = ttk.Frame(right_frame)
        self.process_cancel_frame.pack()

        # Process Video Button
        # 宽度从 30 收到 22，给旁边的 Pause 图标键腾出位置（右列固定 400px，
        # 三颗键加起来仍远小于它）。
        self.process_button = ttk.Button(
            self.process_cancel_frame, text='Process Videos', width=22, padding=4.5, command=self.process_videos_multi)
        self.process_button.grid(row=0, column=0, pady=(5, 20), padx=(0, 2.5))

        # Pause / Resume Button (icon only, same style as the stop button)
        self.pause_photo = get_photo_icon(os.path.join("img", "pause.png"))
        self.resume_photo = get_photo_icon(os.path.join("img", "resume.png"))
        self.pause_button = ttk.Button(
            self.process_cancel_frame, image=self.pause_photo, width=5, padding=0,
            command=self.toggle_pause_run)
        self.pause_button.image = self.pause_photo
        self.pause_button.grid(row=0, column=1, pady=(5, 20), padx=(2.5, 2.5))
        self.pause_button["state"] = tk.DISABLED
        self.pause_tooltip = CustomHovertip(self.pause_button, PAUSE_TOOLTIP_TEXT)

        # Cancel Button
        stop_photo = get_photo_icon(os.path.join("img", "stop.png"))

        self.cancel_button = ttk.Button(
            self.process_cancel_frame, image=stop_photo, width=5, padding=0, command=self.confirm_stop_process)
        self.cancel_button.image = stop_photo

        self.cancel_button.grid(row=0, column=2, pady=(5, 20), padx=(2.5, 0))

        self.cancel_button["state"] = tk.DISABLED

        # Progress bar for final render and remote transfers
        self.ui_bar = ttk.Progressbar(right_frame, orient='horizontal')
        self.ui_bar.pack(fill=tk.X, padx=10, pady=(4, 4))

        self.remote_progress_frame = ttk.Frame(right_frame, height=120)
        self.remote_progress_frame.pack(fill=tk.X, padx=10, pady=(0, 4))
        self.remote_progress_frame.pack_propagate(False)
        self.remote_progress_text = tk.StringVar(value="")
        self.remote_progress_label = ttk.Label(
            self.remote_progress_frame, textvariable=self.remote_progress_text,
            anchor="nw", justify="left")
        self.remote_progress_label.pack(fill=tk.BOTH, expand=True)
        self.transfer_progress = ProgressWidgetAdapter(
            self.root, self.ui_bar, self.remote_progress_text,
            ui_queue=self._ui_queue)

        self.final_bar = FinalRenderBar(
            ui=self.ui_bar, progress_callback=self._queue_transfer_progress)

        self.stdout_frame = ttk.Frame(right_frame, width=200, height=100)

        # Text widget to display stdout
        self.stdout_text = tk.Text(
            self.stdout_frame, wrap="word", relief=tk.FLAT, fg="white")
        self.stdout_text.grid(row=0, column=0, sticky="nsew")

        text_scrollbar = ttk.Scrollbar(self.stdout_frame, orient="vertical")
        text_scrollbar.config(command=self.stdout_text.yview)
        text_scrollbar.grid(row=0, column=1, sticky="ns")

        self.stdout_text.config(yscrollcommand=text_scrollbar.set)

        # Configure grid weights to make the text widget expand
        self.stdout_frame.grid_rowconfigure(0, weight=1)
        self.stdout_frame.grid_columnconfigure(0, weight=1)

        self.stdout_frame.pack(fill=tk.BOTH, expand=True)
        self.stdout_frame.pack_propagate(False)

        # Redirect stdout to the Text widget
        sys.stdout = StdoutRedirector(self.stdout_text, self.root)

        self.active_thread = None
        # Import External Audio 自己禁用了按钮（区别于 batch run 的 disable_objects）
        self._external_audio_import_disables_button = False
        # 防止两个 import 流程重叠跑（结束后 run 收尾可能提前解锁按钮）
        self._external_audio_import_active = False

        self.dont_show_again_var = tk.BooleanVar(value=False)

        # Tooltips galore
        prec_tooltip = CustomHovertip(
            self.precision_entry, 'Precision (in ms) of the timestamp selection process (higher is less precise)')
        block_tooltip = CustomHovertip(
            self.block_size_entry, 'Amount of seconds (of samples) to process at once.\nLarger sizes offer better performance, but will consume significantly more memory.\nWARNING: Setting this too high for very long videos will use up a LOT of memory; only turn this up if you know your computer can handle it.')
        thres_tooltip = CustomHovertip(
            self.threshold_entry, 'The confidence threshold for a sound to be reported from 0-1.')
        merge_tooltip = CustomHovertip(
            self.merge_clips_checkbox, 'If timestamps are close together, combine them into one longer clip')
        comb_tooltip = CustomHovertip(
            self.combine_checkbox, 'Combine everything into one output video.\nIf unchecked, you will instead select a directory, and output\nvideos will be saved as (original_title)_comped inside the directory.')
        res_tooltip = CustomHovertip(self.custom_resolution_checkbox,
                                     '(BUGGY) Sets the resolution of the output video(s).\nMost useful when combining videos\nof different resolutions. Only applicable if the input media is video.')
        upscale_sharpen_tooltip = CustomHovertip(
            self.upscale_sharpen_spinbox,
            'Applies only to clips that have to be ENLARGED because your batch mixes\n'
            'resolutions: they get a lanczos upscale plus a mild sharpening pass, so a\n'
            'low-resolution clip does not look soft next to the ones that are already\n'
            'at the output resolution. Clips at or above the output resolution are\n'
            'never touched.\n\n'
            '0 turns the sharpening pass off (those clips keep the lanczos upscale and\n'
            'stay a little softer).\n'
            'Default: 0.6 (max 1.5). Higher values sharpen more, but they also amplify\n'
            'the compression noise of low-bitrate sources, which shows up as shimmer\n'
            'on moving detail; 0.6 was picked as the point where that stays below\n'
            'visibility on 720p-class sources.')
        norm_tooltip = CustomHovertip(
            self.normalize_audio_checkbox, 'Normalizes the audio of each clip to 0 dB. Use this if your clips have wildly different volumes.')
        output_tooltip = CustomHovertip(
            self.output_location_label, f"{self.output_video_path.get()}")
        cancel_tooltip = CustomHovertip(
            self.cancel_button, 'Cancel the current compilation process.')
        gpu_tooltip = CustomHovertip(
            self.use_gpu_checkbox, 'Run AI detection on your NVIDIA GPU (much faster).\nUncheck to run on CPU instead — slower, but keeps your GPU quiet and cool.\nHas no effect if you don\'t have CUDA set up.')
        output_fps_tooltip = CustomHovertip(
            self.output_fps_dropdown, OUTPUT_FPS_TOOLTIP_TEXT)
        timestamps_tooltip = CustomHovertip(
            self.txt_output_checkbox, 'Save the timestamps to a txt file (by default `timestamps.txt` in the output directory).\nYou can change the file name in settings.')
        padding_tooltip = CustomHovertip(
            self.use_clip_padding_checkbox, 'Add extra time before and after each individual clip. Values are in seconds.\nIf using this option, Iit\'s recommended to enable \'Merge Nearby Clips\' to avoid duplicate clips.'
        )
        verify_tooltip = CustomHovertip(
            self.verify_checkbox,
            'After AI detection, scan near each clip with a lower threshold to find clips the AI may have missed.\n\n'
            'Note: any remote source is detected by downloading its full audio first.\n'
            'With Re-verify enabled, Remote Stream mode keeps the small window of audio it already read around each clip and scans that (temporary, deleted after the scan) instead of downloading it again.\n'
            'Audio Cache mode keeps the stored audio and reuses it for the scan, so nothing extra is downloaded.')
        review_tooltip = CustomHovertip(
            self.review_checkbox,
            'Before compiling, open a dialog to preview, check/uncheck, and edit each clip individually.\n\n'
            'Audio preview: Audio Cache mode reads the cached audio instantly (no download).\n'
            'Remote Stream mode re-downloads the window each time. Video preview always downloads.')
        strict_fp_tooltip = CustomHovertip(
            self.strict_fp_checkbox, 'Drop clips where another sound class (speech/scream/etc.) scores higher than burp.\nReduces false positives for noisy streamers, but may rarely miss real burps mixed with loud talking.\nSuspect clips are also shown pre-deselected in Review regardless of this option.')
        skip_auto_tooltip = CustomHovertip(
            self.skip_auto_checkbox, 'When a timestamps.txt file already exists, automatically use it without showing the confirmation dialog. If more than one timestamps file exists for the output, you are still asked which one to load (remember that choice once, or set it under Add Media > Timestamps File Preference).')
        settings_tooltip = CustomHovertip(self.settings_button, "Settings")

        self.disable_while_processing = [
            self.add_button,
            self.remove_button,
            self.up_arrow,
            self.down_arrow,
            self.sort_button,
            self.clear_button,
            self.process_button,
            self.model_dropdown,
            self.precision_entry,
            self.block_size_entry,
            self.threshold_entry,
            self.merge_clips_checkbox,
            self.combine_checkbox,
            self.custom_resolution_checkbox,
            self.res_height_entry,
            self.res_width_entry,
            self.upscale_sharpen_spinbox,
            self.clip_parallel_spinbox,
            self.integrity_parallel_spinbox,
            self.verify_clips_checkbox,
            self.merge_parallel_spinbox,
            self.merge_scratch_entry,
            self.merge_scratch_choose_button,
            self.merge_scratch_reset_button,
            self.output_location_button,
            self.normalize_audio_checkbox,
            self.toggle_button,
            self.txt_output_checkbox,
            self.settings_button,
            self.use_clip_padding_checkbox,
            self.padding_before_entry,
            self.padding_after_entry,
            self.verify_checkbox,
            self.review_checkbox,
            self.strict_fp_checkbox,
            self.skip_auto_checkbox,
            self.focus_idx_entry,
            self.preset_combo,
            self.save_preset_btn,
            self.use_gpu_checkbox,
            self.output_fps_dropdown,
            self.remote_mode_dropdown,
            self.remote_browser_cookies_dropdown,
            self.remote_concurrency_spinbox,
            self.remote_audio_chunk_spinbox,
            self.remote_audio_concurrency_spinbox,
            self.merge_batch_spinbox,
            self.remote_cache_open_button,
            self.remote_cache_clear_button,
            self.remote_cache_choose_button,
            self.import_external_audio_button,
        ]
        
        self.enable_while_processing = [
            self.cancel_button,
            self.pause_button
        ]

        self._refresh_preset_combo()

    def _queue_transfer_progress(self, sample, label_prefix=""):
        if not hasattr(self, "transfer_progress"):
            return
        display = dict(sample)
        title = compose_progress_title(display, label_prefix)
        if title:
            display["text"] = f"{title}: {display.get('text', '')}"
            display["title"] = title
        text = display.get("text", "").lower()
        is_compile = title.lower() == "compile"
        self.transfer_progress.submit(
            display, force=is_compile or ("completed" in text or "failed" in text or "cancelled" in text)
        )

    def _poll_ui(self):
        # 先重新排队再排空：排空过程中如果有回调阻塞（例如限流暂停/时间戳选择的
        # 模态框会 wait_window），排在后面的 UI 更新（比如 Stop 后的
        # "Cancelling..."）就永远轮不到，界面看起来像卡死。
        self.root.after(50, self._poll_ui)
        # 暂停按钮的两态（暂停/继续）只需在状态变化时重画，所以放在轮询里最省。
        self._refresh_pause_controls()
        # 单轮最多处理有限条 UI 更新，避免一次性排空大量积压事件
        # 阻塞主线程事件循环导致窗口假死（与 StdoutRedirector 的渲染上限对齐）。
        processed = 0
        try:
            while processed < 100:
                func, args = self._ui_queue.get_nowait()
                try:
                    func(*args)
                except Exception:
                    pass
                processed += 1
        except queue.Empty:
            pass

    def _schedule_ui(self, func, *args):
        """Run func(*args) on the main thread via the thread-safe UI queue."""
        if hasattr(self, "_ui_queue"):
            self._ui_queue.put((func, args))
        else:
            func(*args)

    def clear_transfer_progress(self, text=""):
        # 合并写：多次调用只保留最新 text，且同一时刻至多入队 1 条待执行更新，
        # 防止高频进度事件把 _ui_queue 灌爆。
        if not hasattr(self, "_progress_pending"):
            self._progress_pending = None
        self._progress_pending = text
        if getattr(self, "_progress_flush_queued", False):
            return
        self._progress_flush_queued = True

        def flush():
            self._progress_flush_queued = False
            text = self._progress_pending
            self._progress_pending = None
            if hasattr(self, "remote_progress_text"):
                self.remote_progress_text.set(text)
            if hasattr(self, "ui_bar"):
                self.ui_bar.__setitem__("value", 0)

        self._schedule_ui(flush)

    def _show_remote_clip_progress(self, event):
        # 材料化期间 FFmpeg 进度事件高频到达，progress 事件节流刷新，
        # start/complete/failed 等状态事件强制立即展示。
        if not hasattr(self, "_clip_progress_throttle"):
            self._clip_progress_throttle = ProgressThrottle(
                self._render_remote_clip_progress, interval=0.75)
        forced = event.get("kind", "") != "progress"
        self._clip_progress_throttle.update(event, force=forced)

    def _render_remote_clip_progress(self, event):
        kind = event.get("kind", "")
        completed = int(event.get("completed", 0) or 0)
        total = int(event.get("total", 0) or 0)
        percent = int(completed / total * 100) if total else 0
        if kind == "progress":
            lines = [
                event.get("title", ""),
                event.get("current_line", ""),
                event.get("speed_line", ""),
                event.get("eta_line", ""),
            ]
        else:
            state = str(kind).capitalize()
            lines = [
                f"Preparing clips: {completed}/{total} ({percent}%)",
                f"Video {event.get('video')}/{event.get('videos_total')} · "
                f"clip {event.get('clip')}/{event.get('clips_total')} · "
                f"Range: {event.get('start', 0):g}-{event.get('end', 0):g}s",
                f"Status: {state}",
            ]
        self.clear_transfer_progress("\n".join(line for line in lines if line))

    def disable_objects(self):
        # 记住每个控件被禁用前的 state：readonly 的下拉框重新启用时必须回到
        # readonly，否则会变成可以手打的普通输入框（手打进去的 "60" 不是合法选项，
        # 会被当成 unknown 静默回落到 30fps）。
        #
        # 只记**第一次**：嵌套流程（如 External Audio 导入自己禁用按钮）里后一次的
        # "disabled" 会被当成基线记下来，运行结束后按钮就永久变灰了。
        for elt in self.disable_while_processing:
            if elt in self._disabled_state_memory:
                elt["state"] = tk.DISABLED
                continue
            try:
                self._disabled_state_memory[elt] = str(elt.cget("state"))
            except Exception:
                self._disabled_state_memory.pop(elt, None)
            elt["state"] = tk.DISABLED
        
        for elt in self.enable_while_processing:
            elt["state"] = tk.NORMAL

    def reenable_disabled_objects(self):
        for elt in self.disable_while_processing:
            previous = self._disabled_state_memory.pop(elt, None)
            if previous is None:
                # 没记录到（例如禁用时控件还没建好）：保持老行为，但下拉框永远
                # 不能回到可手打状态。model_dropdown 的 readonly 是历史特例。
                previous = "readonly" if elt == self.model_dropdown else tk.NORMAL
            elt["state"] = previous
        
        for elt in self.enable_while_processing:
            elt["state"] = tk.DISABLED

    def populate_add_button(self):
        self.media_menu.delete(0, 'end')
        if self.is_video:
            self.media_menu.add_command(
                label=" Add Video Files ", command=self.add_video)
            self.media_menu.add_command(
                label=" Add URL ", command=self.add_video_url)
            self.media_menu.add_command(
                label=" Add Folder ", command=self.add_video_folder)
        else:
            self.media_menu.add_command(
                label=" Add Audio Files ", command=self.add_video)
            self.media_menu.add_command(
                label=" Add URL ", command=self.add_video_url)
            self.media_menu.add_command(
                label=" Add Folder ", command=self.add_video_folder)
        self.media_menu.add_command(
            label=" Add Any URL (yt-dlp)… ", command=self.add_any_url)
        self.media_menu.add_separator()
        self.media_menu.add_command(
            label=" Import URLs from Timestamps .txt ",
            command=self.import_urls_from_timestamps)
        self.media_menu.add_command(
            label=" Fix Short Deliveries (…_short_deliveries.txt)… ",
            command=self.fix_short_deliveries)
        self.media_menu.add_command(
            label=" Timestamps File Preference… ",
            command=self.choose_timestamps_preference)
        self.media_menu.add_separator()
        self.media_menu.add_command(
            label=" Export Queued Sources to .txt ",
            command=self.export_queue_to_txt)

    def clear_output(self):
        self.output_video_path.set("No location selected!")
        self.output_tooltip = CustomHovertip(
            self.output_location_label, f"{self.output_video_path.get()}")

    def toggle_text_boxes(self):
        # Toggle the visibility of text boxes based on the checkbox state
        if self.use_custom_resolution.get():  # Checkbox is checked
            self.container_frame.pack(after=self.custom_resolution_checkbox)
        else:  # Checkbox is unchecked
            self.container_frame.pack_forget()

    def toggle_padding_text_boxes(self):
        # Toggle the visibility of text boxes based on the checkbox state
        if self.use_custom_padding.get():  # Checkbox is checked
            self.padding_container_frame.pack(
                after=self.use_clip_padding_checkbox)
        else:  # Checkbox is unchecked
            self.padding_container_frame.pack_forget()

    def custom_warning_dialog(self, parent, title, message):
        dialog = tk.Toplevel(parent)
        dialog.title(title)
        dialog.minsize(width=400, height=200)
        dialog.resizable(False, False)
        x = parent.winfo_x() + 15
        y = parent.winfo_y() + 15
        dialog.geometry(f"+{x}+{y}")
        install_modal_grab(dialog)

        result = {"action": None, "dont_show_again": False}

        message_label = ttk.Label(dialog, text=message, wraplength=280)
        message_label.pack(pady=10, padx=10)

        dont_show_again_check = ttk.Checkbutton(
            dialog, text="Don't show this again", variable=self.dont_show_again_var
        )
        dont_show_again_check.pack(pady=5)

        def on_continue():
            result["action"] = "continue"
            result["dont_show_again"] = self.dont_show_again_var.get()
            dialog.destroy()

        # Function to handle Cancel button click
        def on_cancel():
            result["action"] = "cancel"
            dialog.destroy()

        button_frame = ttk.Frame(dialog)
        button_frame.pack(pady=10)

        continue_button = ttk.Button(
            button_frame, text="Continue", command=on_continue)
        continue_button.pack(side="left", padx=5)

        cancel_button = ttk.Button(
            button_frame, text="Stop", command=on_cancel)
        cancel_button.pack(side="right", padx=5)

        parent.wait_window(dialog)

        return result

    def add_video(self):
        input_formats = VIDEO_INPUT if self.is_video else AUDIO_INPUT

        file_names = filedialog.askopenfilenames(
            filetypes=input_formats)
        if file_names:
            # 同一文件加两次会被完整检测两次；报告跳过的数量，别静默吞掉。
            fresh, skipped = dedupe_new_media_paths(file_names, self.uploaded_videos)
            for file in fresh:
                self.uploaded_videos.append(MediaUpload(
                    file, 'video' if self.is_video else 'audio'))
            if skipped:
                print(f"{Fore.YELLOW}Skipped {skipped} file(s) already in the list."
                      f"{Style.RESET_ALL}")
            self.update_listbox(scroll_to_bottom=True)

    def _on_cookie_selection(self, event=None):
        """Handle a browser-cookie dropdown change; open a picker for Cookies File…."""
        label = str(self.remote_browser_cookies.get() or "").strip()
        if label.casefold() != "cookies file…" and not label.casefold().startswith("cookies file"):
            return
        path = filedialog.askopenfilename(
            title="Select a cookies.txt file",
            filetypes=[("Cookie files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.remote_cookies_file.set(path)
            self.remote_browser_cookies.set(
                f"Cookies File: {os.path.basename(path)}"
            )
        else:
            previous = "Cookies File…" if self.remote_cookies_file.get() else "Auto"
            self.remote_browser_cookies.set(previous)


    def _pick_playlist_sources(self, descriptor):
        """Show a lazy paged playlist review and return confirmed entries."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Review Playlist Entries")
        dialog.transient(self.root)
        # 窗口加宽到能容纳全部列（≈960px），避免 title/status 被截断。
        dialog.geometry("1100x680")
        dialog.minsize(1100, 680)
        dialog.resizable(True, True)

        selected_ids = set()
        selected_order = []
        page_index = [0]
        generation = [0]
        closed = [False]
        sort_status = [""]
        hydration_pending = set()
        hydration_executor = ThreadPoolExecutor(max_workers=4)
        # hydration 无平台轻量 API（YouTube/Twitch 全量提取），4 worker 连环
        # 全量提取正是招来 bot-check/429 的行为——提交间加最小间隔。
        hydration_limiter = ResolveLimiter(min_interval=1.5)
        page_label = ttk.Label(dialog)
        page_label.pack(pady=(10, 4))
        entries_frame = ttk.Frame(dialog)
        entries_frame.pack(fill="both", expand=True, padx=12)
        tree = ttk.Treeview(
            entries_frame,
            columns=("order", "select", "title", "part", "duration", "date", "status"),
            show="headings",
            selectmode="browse",
        )
        tree.heading("order", text="Order")
        tree.heading("select", text="Select")
        tree.heading("title", text="Title")
        tree.heading("part", text="Part")
        tree.heading("duration", text="Duration")
        tree.heading("date", text="Date")
        tree.heading("status", text="Status")
        tree.column("order", width=55, anchor="center", stretch=False)
        tree.column("select", width=70, anchor="center", stretch=False)
        tree.column("title", width=380, anchor="w")
        tree.column("part", width=55, anchor="center", stretch=False)
        tree.column("duration", width=90, anchor="e", stretch=False)
        tree.column("date", width=110, anchor="center", stretch=False)
        tree.column("status", width=240, anchor="w", stretch=False)
        scrollbar = ttk.Scrollbar(entries_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        controls = ttk.Frame(dialog)
        controls.pack(pady=(8, 4))
        actions = ttk.Frame(dialog)
        actions.pack(pady=(2, 10))

        def render_page():
            generation[0] += 1
            render_generation = generation[0]
            for item in tree.get_children():
                tree.delete(item)
            current_page = page_index[0]
            page = descriptor.load_page(current_page, hydrate=False)
            visible_ids = {entry.entry_id for entry in page}
            page_label.config(
                text=(f"{descriptor.title}  |  Page {current_page + 1} of "
                      f"{max(1, (descriptor.total_count + descriptor.page_size - 1) // descriptor.page_size)}"
                      f"  |  Selected: {len(selected_ids)}{sort_status[0]}")
            )
            for entry in page:
                needs_hydration = descriptor.needs_hydration(entry)
                if needs_hydration:
                    entry.metadata["hydration_pending"] = True
                tree.insert("", "end", iid=entry.entry_id,
                            values=playlist_tree_values(entry, selected_ids, selected_order))
                if (needs_hydration and entry.entry_id not in hydration_pending
                        and entry.metadata.get("hydration_retry_token") is None):
                    hydration_pending.add(entry.entry_id)
                    hydration_executor.submit(
                        hydrate_page_entry, entry, current_page, render_generation, visible_ids
                    )
            previous_button.config(state=tk.NORMAL if page_index[0] else tk.DISABLED)
            next_button.config(
                state=(tk.NORMAL if (page_index[0] + 1) * descriptor.page_size < descriptor.total_count
                       else tk.DISABLED)
            )
            refresh_retry_failed_button()

        def hydrate_page_entry(entry, render_page_index, render_generation, visible_ids):
            try:
                # 只节流全量提取平台（YouTube/Twitch 的 bot-check 风险）；
                # Bilibili 走轻量 view API，串行节流会白白拖慢大页。
                # 必须按平台族判断：描述符平台是 "youtube-uploads" /
                # "twitch-vods"，精确比较 {"youtube","twitch"} 会让这两个平台的
                # 播放列表 hydration 完全不节流（正是"翻页→批量提取→被限流"的成因）。
                if (is_youtube_platform(getattr(entry, "platform", ""))
                        or is_twitch_platform(getattr(entry, "platform", ""))):
                    hydration_limiter.wait()
                descriptor.hydrate_entry(entry)
            finally:
                hydration_pending.discard(entry.entry_id)
            if closed[0]:
                return
            if entry.metadata.get("hydration_failed"):
                retry_count = int(entry.metadata.get("hydration_retries", 0) or 0)
                if retry_count < 3:
                    entry.metadata["hydration_retries"] = retry_count + 1
                    # token：手动 Retry Failed 会清计数重置状态；过期的 backoff
                    # 回调凭 token 失配作废，不再抹掉手动重试刚写入的状态
                    entry.metadata["hydration_retry_token"] = retry_count + 1
                    backoff = (5, 15, 45)[retry_count]
                    # 限流/机器人验证的失败要给更长的冷却：固定 5/15/45s 对
                    # YouTube 的配额窗口太短，会一直"重试也失败"。
                    if is_throttling_error(Exception(
                            str(entry.metadata.get("hydration_error") or ""))):
                        backoff = max(backoff, throttle_step(retry_count))
                        hydration_limiter.penalize()
                    # 每次失败都刷新 UI：计数实时走 1/3→2/3→3/3，原因不再被遮
                    try:
                        self.root.after(0, lambda: apply_hydration_update(
                            entry, render_page_index, render_generation, visible_ids))
                    except tk.TclError:
                        pass
                    try:
                        self.root.after(
                            int(backoff * 1000),
                            lambda t=retry_count + 1: schedule_hydration_retry(
                                entry, render_page_index, render_generation, visible_ids,
                                token=t),
                        )
                    except tk.TclError:
                        pass
                else:
                    entry.metadata.pop("hydration_retries", None)
                    entry.metadata.pop("hydration_retry_token", None)
                    try:
                        self.root.after(0, lambda: apply_hydration_update(
                            entry, render_page_index, render_generation, visible_ids))
                    except tk.TclError:
                        pass
                return
            try:
                entry.metadata.pop("hydration_retry_token", None)
                self.root.after(0, lambda: apply_hydration_update(
                    entry, render_page_index, render_generation, visible_ids))
            except tk.TclError:
                pass

        def schedule_hydration_retry(entry, render_page_index, render_generation,
                                     visible_ids, token=None):
            if closed[0]:
                return
            # token 失配 = 状态已被手动 Retry Failed 重置，本回调作废
            if token is not None and \
                    entry.metadata.get("hydration_retry_token") != token:
                return
            entry.metadata["hydration_failed"] = False
            if entry.entry_id not in hydration_pending:
                hydration_pending.add(entry.entry_id)
                hydration_executor.submit(
                    hydrate_page_entry, entry, render_page_index, render_generation, visible_ids
                )

        def retry_failed_entries():
            """手动重试所有 hydration 失败的条目（重置自动重试计数）。"""
            if closed[0]:
                return
            failed = descriptor.failed_hydration_entries()
            if not failed:
                return
            for entry in failed:
                if entry.metadata.get("hydration_retry_token") is not None:
                    continue  # 自动重试已排期（backoff 中），避免双投
                entry.metadata.pop("hydration_retries", None)
                entry.metadata["hydration_failed"] = False
            render_page()  # bump generation + 重绘；当前页条目由 render_page 重提
            current_page = page_index[0]
            visible_ids = {e.entry_id for e in descriptor.load_page(current_page, hydrate=False)}
            for entry in failed:
                if entry.entry_id in hydration_pending:
                    continue  # render_page 已重新提交（当前页）
                if entry.metadata.get("hydration_retry_token") is not None:
                    continue  # 自动重试已排期
                hydration_pending.add(entry.entry_id)
                hydration_executor.submit(
                    hydrate_page_entry, entry, current_page, generation[0], visible_ids
                )

        def refresh_retry_failed_button():
            try:
                retry_failed_button.config(
                    state=tk.NORMAL if descriptor.failed_hydration_entries()
                    else tk.DISABLED
                )
            except tk.TclError:
                pass

        def apply_hydration_update(entry, render_page_index, render_generation, visible_ids):
            entry.metadata["hydration_pending"] = False
            if not closed[0]:
                refresh_retry_failed_button()
            # 失败原因 + 重试计数由 playlist_tree_values 统一生成
            # （不再用 "Retrying (n/3)..." 覆盖——那会遮住原因且计数卡死）。
            if closed[0] or not hydration_update_is_current(
                    entry.entry_id, render_page_index, render_generation,
                    page_index[0], generation[0], visible_ids):
                return
            if tree.exists(entry.entry_id):
                retry_count = int(entry.metadata.get("hydration_retries", 0) or 0)
                values = playlist_tree_values(entry, selected_ids, selected_order)
                if entry.metadata.get("hydration_failed") and retry_count and retry_count < 3:
                    values = list(values)
                    values[6] = f"Retrying ({retry_count}/3)..."
                    values = tuple(values)
                tree.item(entry.entry_id, values=values)

        def select_page(value):
            for entry in descriptor.load_page(page_index[0], hydrate=False):
                if value:
                    selected_ids.add(entry.entry_id)
                    if entry.entry_id not in selected_order:
                        selected_order.append(entry.entry_id)
                else:
                    selected_ids.discard(entry.entry_id)
                    if entry.entry_id in selected_order:
                        selected_order.remove(entry.entry_id)
            render_page()

        def toggle_entry(event):
            row = tree.identify_row(event.y)
            column = tree.identify_column(event.x)
            if not row or column != "#2":
                return
            if row in selected_ids:
                selected_ids.remove(row)
                selected_order.remove(row)
            else:
                selected_ids.add(row)
                selected_order.append(row)
            render_page()

        def confirm():
            selected = selected_playlist_entries(descriptor, selected_ids, selected_order)
            if not selected:
                messagebox.showwarning(
                    "Nothing selected", "Select at least one playlist entry.", parent=dialog
                )
                return
            result["sources"] = selected
            closed[0] = True
            generation[0] += 1
            hydration_executor.shutdown(wait=False, cancel_futures=True)
            _release_grab(dialog)
            dialog.destroy()

        def cancel():
            closed[0] = True
            generation[0] += 1
            hydration_executor.shutdown(wait=False, cancel_futures=True)
            _release_grab(dialog)
            dialog.destroy()

        previous_button = ttk.Button(
            controls, text="Previous", command=lambda: move_page(-1)
        )
        previous_button.pack(side="left", padx=2)
        next_button = ttk.Button(
            controls, text="Next", command=lambda: move_page(1)
        )
        next_button.pack(side="left", padx=2)
        ttk.Button(
            controls, text="Select Page", command=lambda: select_page(True)
        ).pack(side="left", padx=2)
        ttk.Button(
            controls, text="Deselect Page", command=lambda: select_page(False)
        ).pack(side="left", padx=2)
        ttk.Button(
            controls, text="Sort Selected",
            command=lambda: sort_selected(),
        ).pack(side="left", padx=2)
        ttk.Label(controls, text="Jump to page:").pack(side="left", padx=(10, 2))
        _total_pages = max(
            1, (descriptor.total_count + descriptor.page_size - 1) // descriptor.page_size
        )
        _jump_page = tk.IntVar(value=1)

        def go_to_page():
            try:
                target = int(_jump_page.get())
            except (TypeError, ValueError, tk.TclError):
                target = 1
            target = max(1, min(target, _total_pages))
            page_index[0] = target - 1
            render_page()

        jump_spin = ttk.Spinbox(
            controls, from_=1, to=_total_pages, width=4,
            textvariable=_jump_page,
        )
        jump_spin.pack(side="left", padx=(0, 2))
        jump_spin.bind("<Return>", lambda event: go_to_page())
        ttk.Button(controls, text="Go", command=go_to_page).pack(side="left", padx=2)
        retry_failed_button = ttk.Button(
            actions, text="Retry Failed", command=lambda: retry_failed_entries(),
        )
        retry_failed_button.pack(side="left", padx=4)
        ttk.Button(actions, text="Confirm Selected", command=confirm).pack(side="left", padx=4)
        ttk.Button(actions, text="Cancel", command=cancel).pack(side="left", padx=4)

        result = {"sources": None}

        def move_page(delta):
            page_index[0] = max(0, page_index[0] + delta)
            render_page()

        def sort_selected():
            selected_entries = selected_playlist_entries(descriptor, selected_ids, selected_order)
            selected_order[:] = [entry.entry_id for entry in sort_playlist_entries(selected_entries)]
            sort_status[0] = f"  |  Sorted {len(selected_order)} selected entries"
            render_page()

        tree.bind("<Button-1>", toggle_entry)
        render_page()
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        _release_grab(getattr(self, "entry_window", None))
        install_modal_grab(dialog)
        self.root.wait_window(dialog)
        return result["sources"]

    def choose_timestamps_preference(self):
        """Change or clear the remembered timestamps-file choice.

        记忆值一旦写进 ini，就必须有地方改回来（否则用户只能手编配置文件）。
        菜单回调本身就在主线程，所以这里直接建对话框，不走 _run_on_main_thread
        （主线程等 _run_on_main_thread 会死锁：排空队列的 _poll_ui 也在主线程）。
        """
        current = self.timestamps_load_preference.get() or "ask"
        radios = {
            "ask": "Ask every time (recommended)",
            "newest": "Use the newest timestamp file automatically",
            "detection only": "Always use timestamps.txt (raw detection)",
            "detection + re-verify": "Always use timestamps_reverified.txt",
            "last compiled selection": "Always use timestamps_selected.txt",
        }
        dialog = tk.Toplevel(self.root)
        dialog.title("Timestamps File Preference")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        choice = tk.StringVar(value=current if current in radios else "ask")
        result = {"value": None}

        ttk.Label(dialog, justify="left",
                  text=("Which timestamps file should be loaded when skip-detection\n"
                        "finds more than one for this output?")
                  ).pack(anchor="w", padx=14, pady=(12, 6))
        for value in _TIMESTAMPS_PREFERENCE_VALUES:
            ttk.Radiobutton(dialog, value=value, variable=choice,
                            text=radios.get(value, value)).pack(anchor="w", padx=14)

        def confirm():
            result["value"] = choice.get() or "ask"
            dialog.destroy()

        buttons = ttk.Frame(dialog)
        buttons.pack(fill="x", padx=14, pady=(8, 12))
        ttk.Button(buttons, text="Save", command=confirm).pack(side="right")
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        install_modal_grab(dialog)
        self.root.wait_window(dialog)
        if result["value"]:
            self._persist_timestamps_preference(result["value"])

    def _queue_sources_from_txt(self, path):
        """Queue every source listed in a timestamps .txt; returns ``stats``.

        Shared by "Import URLs from Timestamps .txt" and "Fix Short Deliveries…":
        both need the URLs of that file in the list before their clips can be
        loaded (the load path matches timestamps entries to queued uploads).
        """
        try:
            all_headers = timestamps_txt_headers(path)
        except OSError as exc:
            messagebox.showerror("Import URLs", f"Could not read that file:\n{exc}")
            return None
        headers = all_headers

        media_type = "video" if self.is_video else "audio"
        base_dir = os.path.dirname(os.path.abspath(path))
        # 已经在列表里的 URL/路径不再重复加入（重编时通常会先加一部分）。用同一个
        # 归一化规则、并且 url 和 path 都要比对：Full Download 之后 url 仍在、path
        # 已经变成下载好的本地文件，只比 url 会把同一个源再加一遍。
        queued = set()
        for upload in self.uploaded_videos:
            for value in (upload.get_url(), upload.get_path()):
                if value:
                    queued.add(media_identity_key(value, base_dir))
        headers = [
            header for header in headers
            if media_identity_key(header["value"], base_dir) not in queued
        ]

        uploads, stats = uploads_from_timestamps_headers(
            headers, media_type, base_dir=base_dir)
        stats = dict(stats)
        stats["added"] = len(uploads)
        stats["already_queued"] = sum(
            1 for header in all_headers
            if media_identity_key(header["value"], base_dir) in queued)
        if uploads:
            self.uploaded_videos.extend(uploads)
            self.update_listbox_add_video(scroll_to_bottom=True)
        return stats

    def import_urls_from_timestamps(self):
        """Queue every URL listed in a timestamps .txt (one per section header).

        一个频道的 timestamps.txt 里每个 section 头就是那期视频的 URL，所以重编
        一批老素材时不用再一条条手动粘贴 URL。
        """
        path = filedialog.askopenfilename(
            title="Select a timestamps .txt",
            filetypes=[("Timestamps", "*.txt"), ("All Files", "*.*")],
        )
        if not path:
            return
        stats = self._queue_sources_from_txt(path)
        if stats is None:
            return
        empty_note = (f"\nLeft out {stats['empty']} entry(ies) that had no timestamps "
                      f"in that file." if stats["empty"] else "")
        if not stats["added"]:
            messagebox.showinfo(
                "Import URLs",
                f"No new usable entries were found in {os.path.basename(path)}."
                + (f"\nSkipped {stats['skipped']} entry(ies)." if stats["skipped"] else "")
                + empty_note,
            )
            return
        summary = (f"Imported {stats['url']} URL(s) and {stats['local']} local file(s) "
                   f"from {os.path.basename(path)}")
        if stats["skipped"]:
            summary += f" (skipped {stats['skipped']} unusable entry(ies))"
        print(f"{Fore.GREEN}{summary}.{Style.RESET_ALL}")
        if stats["empty"]:
            # 显式说明：这些源在文件里只有名字、没有片段，所以没有导入。想重新检测它们
            # 就把 URL 单独加进来（或删掉 .txt 里对应条目后重跑）。
            print(f"{Fore.CYAN}Left out {stats['empty']} entry(ies) from "
                  f"{os.path.basename(path)} that had no timestamps "
                  f"({_TIMESTAMPS_EMPTY_MARKER}); add them by URL if you want them "
                  f"detected again.{Style.RESET_ALL}")

    def fix_short_deliveries(self):
        """Pick a short-delivery file: queue its sources and load its clips next run.

        The file is a normal timestamps file, so the load path (Skip Detection)
        can re-download exactly those clips; Review stays optional and is honoured
        from its own checkbox.
        """
        base_txt = None
        try:
            candidate_base = _resolve_txt_paths(
                self.output_video_path.get(), self.output_text_path.get())
            candidate = _short_deliveries_path(candidate_base)
            if candidate and os.path.isfile(candidate):
                base_txt = candidate
        except Exception:
            base_txt = None
        path = filedialog.askopenfilename(
            title="Select the short-delivery timestamps (…_short_deliveries.txt)",
            initialdir=os.path.dirname(base_txt) if base_txt else None,
            initialfile=os.path.basename(base_txt) if base_txt else None,
            filetypes=[("Short deliveries", "*_short_deliveries.txt"),
                       ("Timestamps", "*.txt"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            with_videos, _without = _parse_timestamps_txt(path)
            clip_count = sum(len(entry.get("timestamps") or []) for entry in with_videos)
        except Exception as exc:                                     # noqa: BLE001
            messagebox.showerror(
                "Fix Short Deliveries", f"Could not read that file:\n{exc}")
            return
        if clip_count == 0:
            messagebox.showwarning(
                "Fix Short Deliveries",
                f"{os.path.basename(path)} has no clips (no usable intervals found).\n\n"
                "Pick the file this run wrote next to your timestamps "
                "(…_short_deliveries.txt), or the report next to the output video "
                "to see what was short.")
            return
        stats = self._queue_sources_from_txt(path)
        if stats is None:
            return
        self._forced_short_timestamps = path
        print(f"{Fore.GREEN}Short-delivery file selected: {path}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}  {clip_count} clip(s) will be loaded instead of running "
              f"detection; queued {stats['added']} new source(s) "
              f"({stats['already_queued']} already in the list). Press Process when "
              f"ready - Review opens only if it is enabled.{Style.RESET_ALL}")
        messagebox.showinfo(
            "Fix Short Deliveries",
            f"{clip_count} clip(s) from {os.path.basename(path)} will be loaded on the "
            f"next run instead of running detection.\n\n"
            f"Queued {stats['added']} new source(s) "
            f"({stats['already_queued']} already in the list).\n\n"
            "Press Process when ready.")

    def export_queue_to_txt(self):
        """Save the queued sources to a .txt so the list survives closing the program.

        导出内容是"用户挑中的那些源"（URL 优先，本地文件写完整路径），格式与
        Import URLs from Timestamps .txt 读的完全一致 —— 所以同一个文件就能把列表
        原样排回来，不需要第二种导入方式。
        """
        lines = queue_source_lines(self.uploaded_videos)
        if not lines:
            messagebox.showinfo(
                "Export Queued Sources",
                "The media list is empty; there is nothing to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export the queued sources",
            defaultextension=".txt",
            initialfile="queue.txt",
            filetypes=[("Text file", "*.txt"), ("All Files", "*.*")],
        )
        if not path:
            return
        ok, error = write_queue_txt(lines, path)
        if not ok:
            messagebox.showerror(
                "Export Queued Sources",
                f"Could not write that file:\n{error}")
            return
        print(f"{Fore.GREEN}Exported {len(lines)} queued source(s) to {path}."
              f"{Style.RESET_ALL}")
        messagebox.showinfo(
            "Export Queued Sources",
            f"Exported {len(lines)} source(s) to\n{path}\n\n"
            f"Re-add them with Add Media > Import URLs from Timestamps .txt.")

    def add_any_url(self):
        """Generic yt-dlp sites: any URL, but only through Full Download.

        The rest of the pipeline is unchanged (download the whole file, then detect and
        compile locally); the other two modes are platform-specific and refuse these
        sources, so ask for the mode switch here instead of failing later.
        """
        if self.remote_mode.get() != "Full Download":
            switch = messagebox.askyesno(
                "Add Any URL (yt-dlp)",
                "This adds a URL from any site supported by the bundled yt-dlp.\n\n"
                "The whole file is downloaded first, then detection and compile run on "
                "that local file. This only works in Full Download mode: Remote Stream "
                "and Audio Cache support Bilibili, YouTube and Twitch only.\n\n"
                "Switch Remote Processing to Full Download and continue?")
            if not switch:
                return
            self.remote_mode.set("Full Download")
        self.add_video_url(generic=True)

    def add_video_url(self, generic=False):
        # 窗口对象必须固定在局部变量里：以前所有回调都操作 self.entry_window，
        # 而 self.entry_window 会被**下一次**打开覆盖。第二次打开这个对话框时，
        # 第一个窗口的回调会去关闭已经销毁的第二个窗口（no-op），第一个窗口就再也
        # 关不掉、它的 wait_window 永不返回（测试者路径：Alt+Tab 切走 → 主窗口 →
        # Add URL，两次）。同时这里加一道重入保护：已经有一个在开着就直接返回。
        existing = getattr(self, "entry_window", None)
        if existing is not None and existing.winfo_exists():
            try:
                existing.lift()
                existing.focus_force()
            except tk.TclError:
                pass
            return

        win = tk.Toplevel(self.root)
        self.entry_window = win
        x = self.root.winfo_x() + 15
        y = self.root.winfo_y() + 15
        # Size is computed from the packed content below: the generic-site note is longer
        # than the old fixed 470 px window, and clipping its left/right edge made the text
        # unreadable (especially with high-DPI font scaling).
        win.title("Add Any URL (yt-dlp)" if generic else "Enter URL")
        win.resizable(False, False)
        win.transient(self.root)

        entry_label = ttk.Label(
            win, font=(None, 13, "bold"),
            text=("Enter a URL from any yt-dlp-supported site:"
                  if generic else "Enter a URL and Press Enter:"))
        entry_label.pack(pady=10)

        entry_label = ttk.Label(
            win, font=(None, 10), text="Please be patient when submitting playlists")
        entry_label.pack(pady=(5, 0))

        note = None
        if generic:
            note = ttk.Label(
                win, justify="left", font=(None, 10),
                text=("Experimental: Full Download only. The whole file is downloaded, "
                      "then detection and compile run on it.\n"
                      "Single videos work best; playlists are best-effort "
                      f"(first {GENERIC_PLAYLIST_LIMIT} entries).\n"
                      "Login-only sites need Remote Browser Cookies; live streams and "
                      "DRM are not supported."))
            note.pack(pady=(6, 0))

        url_entry = ttk.Entry(win, width=56 if generic else 50)
        url_entry.pack(pady=5)

        self.thread_active = False
        # 取消标记：取消之后到达的解析结果必须丢掉，否则会弹出"Import failed"，
        # 播放列表 URL 还会在取消之后又开一个 Review-Playlist 模态框。
        cancelled = {"value": False}

        def window_alive():
            try:
                return bool(win.winfo_exists())
            except tk.TclError:
                return False

        def check_url():
            url = url_entry.get()
            try:
                described = describe_input(
                    url,
                    browser_cookies=browser_cookie_setting_value(
                        self.remote_browser_cookies.get(),
                        cookies_file=self.remote_cookies_file.get(),
                    ),
                )
            except Exception as exc:
                # exc 在 except 块结束时被 Python 删除；延迟执行的 lambda 必须引用
                # 块内捕获的局部副本，否则回调触发时抛 NameError、错误弹窗永不显示。
                invalid_url_error = f"Invalid URL: {url}\nError: {exc}"
                self.root.after(0, lambda: (
                    None if cancelled["value"] or not window_alive()
                    else messagebox.showerror("Error", invalid_url_error)))
                self.root.after(0, lambda: (
                    None if not window_alive()
                    else url_entry.config(state=tk.NORMAL)))
                self.root.after(0, lambda: setattr(self, "thread_active", False))
                return

            def finish_description():
                if cancelled["value"] or not window_alive():
                    self.thread_active = False
                    return
                if isinstance(described, PlaylistDescriptor):
                    generic_playlist = not is_known_platform(described.platform)
                    if ((generic or generic_playlist)
                            and described.total_count > GENERIC_PLAYLIST_LIMIT):
                        proceed = messagebox.askyesno(
                            "Large Playlist",
                            f"This playlist has {described.total_count} entries. "
                            f"Generic (non-Bilibili/YouTube/Twitch) playlists are "
                            f"experimental and limited to the first "
                            f"{GENERIC_PLAYLIST_LIMIT} entries.\n\n"
                            f"Continue with the first {GENERIC_PLAYLIST_LIMIT}?")
                        if not proceed:
                            close_add_url(force=True)
                            return
                        described.limit_entries(GENERIC_PLAYLIST_LIMIT)
                    selected_entries = self._pick_playlist_sources(described)
                else:
                    selected_entries = [described]
                if selected_entries is None:
                    close_add_url(force=True)
                    return
                if cancelled["value"] or not window_alive():
                    self.thread_active = False
                    return
                failures = []
                expansion_stats = {}
                cookies = browser_cookie_setting_value(
                    self.remote_browser_cookies.get(),
                    cookies_file=self.remote_cookies_file.get(),
                )

                def resolve_selected():
                    sources = resolve_playlist_entries(
                        selected_entries,
                        {entry.entry_id for entry in selected_entries},
                        browser_cookies=cookies,
                        failure_logger=failures.append,
                        status_logger=print,
                        expansion_stats=expansion_stats,
                    )

                    def finish_import():
                        if cancelled["value"] or not window_alive():
                            self.thread_active = False
                            return
                        # 跨添加去重：同一 URL 可能出现在多个 playlist 或被重复添加，
                        # 按 stable_source_id 过滤掉已导入的源，避免 uploaded_videos 累积重复项。
                        existing_ids = {
                            stable_source_id(upload.get_source())
                            for upload in self.uploaded_videos
                            if upload.get_source() is not None
                        }
                        fresh_sources = []
                        duplicates = 0
                        for source in sources:
                            source_id = stable_source_id(source)
                            if source_id in existing_ids:
                                duplicates += 1
                                continue
                            existing_ids.add(source_id)
                            fresh_sources.append(source)
                        generic_sources = [source for source in fresh_sources
                                           if source_is_generic(source)]
                        if generic_sources and self.remote_mode.get() != "Full Download":
                            platforms = ", ".join(sorted({
                                source_display_platform(source)
                                for source in generic_sources}))
                            switch = messagebox.askyesno(
                                "Generic site",
                                f"{len(generic_sources)} source(s) are from sites outside "
                                f"Bilibili/YouTube/Twitch ({platforms}).\n\n"
                                f"Full Download can still process them, but Remote Stream "
                                f"and Audio Cache cannot.\n\n"
                                f"Switch Remote Processing to Full Download and add them?")
                            if switch:
                                self.remote_mode.set("Full Download")
                            else:
                                fresh_sources = [source for source in fresh_sources
                                                 if not source_is_generic(source)]
                        for media_obj in media_uploads_for_sources(
                            fresh_sources, "video" if self.is_video else "audio"
                        ):
                            self.uploaded_videos.append(media_obj)
                        self.update_listbox_add_video(scroll_to_bottom=True)
                        count = len(fresh_sources)
                        message = f"Successfully imported {count} video" + ("." if count == 1 else "s.")
                        if duplicates:
                            message += (f" {duplicates} already in the list"
                                        f" ({'was' if duplicates == 1 else 'were'} skipped).")
                        # 撞上 MAX_PLAYLIST_ENTRIES 时必须说出来：描述符里没有
                        # 截断标志，"Page X of Y" 也是截断后的总数（见 playlist_cap_notice）。
                        message += playlist_cap_notice(described)
                        if expansion_stats.get("expanded_parts"):
                            message += f" Expanded {expansion_stats['expanded_parts']} parts."
                        if failures:
                            messagebox.showwarning(
                                "Import completed",
                                f"{message}\nSkipped {len(failures)} item(s).",
                            )
                        elif count:
                            messagebox.showinfo("Success", message)
                        elif duplicates:
                            # 全部都是重复项：列表本来就是对的，不该报"导入失败"。
                            messagebox.showinfo("Already in the list", message)
                        else:
                            messagebox.showwarning("Import failed", "No selected entries could be resolved.")
                        close_add_url(force=True)

                    self.root.after(0, finish_import)

                threading.Thread(target=resolve_selected).start()

            self.root.after(0, finish_description)

        def close_add_url(event=None, force=False):
            """关闭这个对话框。force=True 用于结果已处理完/内部取消的路径。"""
            if cancelled["value"]:
                return
            if not force and self.thread_active:
                confirm = messagebox.askyesno("Confirm Cancellation",
                                              f"The current job will be cancelled, but any previously parsed URLs will be kept. Would you like to cancel?")
                if not confirm:
                    return
            cancelled["value"] = True
            self.thread_active = False
            _release_grab(win)
            try:
                win.destroy()
            except tk.TclError:
                pass
            if getattr(self, "entry_window", None) is win:
                self.entry_window = None

        def check_url_threaded(event=None):
            self.thread_active = True
            url_entry["state"] = tk.DISABLED
            thread = threading.Thread(target=check_url)
            thread.start()

        win.protocol("WM_DELETE_WINDOW", close_add_url)

        url_entry.bind("<Return>", check_url_threaded)
        url_entry.bind("<Escape>", close_add_url)
        url_entry.focus_set()

        # Let Tk report the size the content actually needs, then center it on screen.
        # Wrapping is only a last-resort fallback for a screen narrower than the note;
        # on a normal display the three sentences keep their original single-line layout.
        win.update_idletasks()
        width = max(win.winfo_reqwidth(), 560 if generic else 400)
        max_width = max(360, win.winfo_screenwidth() - 80)
        if width > max_width:
            width = max_width
            if note is not None:
                note.configure(wraplength=max(320, width - 40))
                win.update_idletasks()
        height = win.winfo_reqheight()
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.minsize(width, height)

        install_modal_grab(win)
        try:
            url_entry.focus_set()
        except tk.TclError:
            pass
        self.root.wait_window(win)
        if getattr(self, "entry_window", None) is win:
            self.entry_window = None

    def _on_listbox_resize(self, event):
        if self._listbox_resize_after is not None:
            self.root.after_cancel(self._listbox_resize_after)
        self._listbox_resize_after = self.root.after(200, self.update_listbox)

    def _display_name(self, video_path: str) -> str:
        """Listbox 显示名：超长文件名中间省略，保住开头序号与结尾日期。"""
        name = str(os.path.basename(video_path))
        w = self.video_listbox.winfo_width()
        if w < 50:  # 尚未渲染，按主窗口左栏常见宽度兜底
            w = 700
        return _elide_middle(name, w - 30, self._listbox_font.measure)

    def update_listbox(self, scroll_to_bottom: bool = False):
        self.video_listbox.delete(*self.video_listbox.get_children())

        for video in self.uploaded_videos:
            video_path = video.get_path()
            item_number = len(self.video_listbox.get_children())
            if video.get_is_url():
                label = str(video_path)
                if self._download_key(video) in getattr(self, "_download_failures", {}):
                    label = f"{label}  [download failed]"
                self.video_listbox.insert("", "end", item_number, values=(
                    label,))
            else:
                self.video_listbox.insert("", "end", item_number, values=(
                    self._display_name(video_path),))

        if scroll_to_bottom:
            self.video_listbox.yview_moveto(1.0)

        self.video_listbox.pack()

    def update_listbox_add_video(self, scroll_to_bottom: bool = False):
        # 全量重建，与 update_listbox 行为一致。旧实现用"快照去重 + 增量插入"，
        # 快照不会随插入更新，导致 uploaded_videos 里同 key（同标题）的重复项被
        # 逐个插入而反复倍增。
        self.update_listbox(scroll_to_bottom=scroll_to_bottom)

    def move_selected_up(self):
        selected_index = self.video_listbox.selection()
        selected_index = tuple(int(x) for x in selected_index)
        if selected_index and len(selected_index) != len(self.uploaded_videos):
            for i in sorted(selected_index):
                if i != 0:
                    self.uploaded_videos[i -
                                         1], self.uploaded_videos[i] = self.uploaded_videos[i], self.uploaded_videos[i - 1]
            self.update_listbox()

        self.video_listbox.selection_clear()
        for i in selected_index:
            if i != 0:
                self.video_listbox.selection_add(str(i - 1))
            else:
                self.video_listbox.selection_add(str(i))

    def move_selected_down(self):
        selected_index = self.video_listbox.selection()
        selected_index = tuple(int(x) for x in selected_index)
        if selected_index and len(selected_index) != len(self.uploaded_videos):
            for i in reversed(sorted(selected_index)):
                if i != len(self.uploaded_videos) - 1:
                    self.uploaded_videos[i], self.uploaded_videos[i +
                                                                  1] = self.uploaded_videos[i + 1], self.uploaded_videos[i]
            self.update_listbox()

        self.video_listbox.selection_clear()
        for i in selected_index:
            if i != len(self.uploaded_videos) - 1:
                self.video_listbox.selection_add(str(i + 1))
            else:
                self.video_listbox.selection_add(str(i))

    def remove_selected(self):
        selected_index = self.video_listbox.selection()
        selected_index = tuple(int(x) for x in selected_index)
        if selected_index:
            for i in reversed(sorted(selected_index)):
                del self.uploaded_videos[i]
            self.update_listbox()

    def clear_list(self):
        self.uploaded_videos = []
        self.update_listbox()

    def sort_filelist(self):
        """Toggle sort: first click ascending (0→1), second descending (1→0)."""
        self.sort_ascending = not self.sort_ascending
        self.uploaded_videos.sort(key=lambda x: _smart_sort_key(x.get_path()),
                                  reverse=not self.sort_ascending)
        self.sort_button.config(text="↑" if self.sort_ascending else "↓")
        self.update_listbox()

    def _on_drop(self, event):
        """Handle drag-and-drop of video files."""
        if self.is_thread_active():
            # 运行中改列表是危险的：下面会按路径重排整个列表，而 Full Download 阶段
            # 是**按下标**改条目的（self.uploaded_videos[i].set_path(...)）。列表若被
            # 手动调过顺序，重排会让下标错位，把下载好的路径写到错误的条目上。
            print(f"{Fore.YELLOW}Ignoring the dropped file(s): a job is running. "
                  f"Add them once it finishes.{Style.RESET_ALL}")
            return
        files = self.root.tk.splitlist(event.data)
        video_exts = ('.mp4', '.mkv', '.mov', '.avi', '.webm', '.flv', '.ts')
        audio_exts = ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac')
        candidates = [f for f in files if f.lower().endswith(video_exts + audio_exts)]
        # 去重规则与 add_video/add_video_folder 一致（原来只比原字符串，路径写法不同
        # 就漏判；同一文件加两次会被检测两次、Combine 时内容翻倍）。
        fresh, skipped = dedupe_new_media_paths(candidates, self.uploaded_videos)
        for f in fresh:
            mtype = 'video' if f.lower().endswith(video_exts) else 'audio'
            self.uploaded_videos.append(MediaUpload(f, mtype))
        if skipped:
            print(f"{Fore.YELLOW}Ignored {skipped} dropped file(s) already in the list."
                  f"{Style.RESET_ALL}")
        self.uploaded_videos.sort(key=lambda x: _smart_sort_key(x.get_path()))
        self.update_listbox()

    def _preset_path(self):
        """Path to autocomper_presets.json — adjacent to the .exe or cwd."""
        import sys, os as _os
        if getattr(sys, 'frozen', False):
            return _os.path.join(_os.path.dirname(sys.executable), 'autocomper_presets.json')
        return _os.path.join(_os.getcwd(), 'autocomper_presets.json')

    def _collect_all_vars(self):
        """Collect all tkinter variable values into a dict."""
        import tkinter as tk
        preset = {}
        for attr in dir(self):
            if attr.startswith('_'):
                continue
            try:
                v = getattr(self, attr)
            except Exception:
                continue
            if isinstance(v, tk.BooleanVar):
                preset[attr] = v.get()
            elif isinstance(v, tk.IntVar):
                preset[attr] = v.get()
            elif isinstance(v, tk.DoubleVar):
                preset[attr] = v.get()
            elif isinstance(v, tk.StringVar):
                preset[attr] = v.get()
        # remove transient/state vars
        for k in ['active_thread', 'thread_active', 'remote_cache_size',
                  'merge_scratch_hint']:
            preset.pop(k, None)
        return preset

    def _apply_all_vars(self, data):
        """Restore tkinter variable values from a dict."""
        import tkinter as tk
        data = normalize_remote_settings(data)
        for attr, val in data.items():
            if attr == "remote_cache_path":
                continue
            try:
                v = getattr(self, attr)
            except Exception:
                continue
            if isinstance(v, (tk.BooleanVar, tk.IntVar, tk.DoubleVar, tk.StringVar)):
                try:
                    v.set(val)
                except Exception:
                    pass
        if "remote_cache_path" in data:
            restore_remote_cache_path(
                self,
                data["remote_cache_path"],
                lambda warning: messagebox.showwarning("Remote Cache", warning),
            )

    def save_preset(self):
        """Save current settings to autocomper_presets.json with a custom name."""
        import json
        from tkinter import simpledialog
        name = simpledialog.askstring("Save Preset", "Preset name:")
        if not name:
            return
        pp = self._preset_path()
        try:
            with open(pp, 'r', encoding="utf-8") as f:
                presets = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            presets = {}
        presets[name] = self._collect_all_vars()
        with open(pp, 'w', encoding="utf-8") as f:
            json.dump(presets, f, indent=2)
        print(f"{Fore.GREEN}Preset '{name}' saved.")
        self._refresh_preset_combo()

    def _refresh_preset_combo(self):
        """Reload preset list into the ComboBox."""
        import json
        try:
            with open(self._preset_path(), 'r', encoding="utf-8") as f:
                presets = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            presets = {}
        names = list(presets.keys())
        self.preset_combo["values"] = names
        if names:
            self.preset_combo_var.set(names[0])
        else:
            self.preset_combo_var.set("Load Preset")

    def _on_preset_selected(self, event=None):
        """ComboBox callback: load the selected preset."""
        import json
        name = self.preset_combo_var.get()
        if not name or name == "Load Preset":
            return
        try:
            with open(self._preset_path(), 'r', encoding="utf-8") as f:
                presets = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return
        data = presets.get(name)
        if not data:
            return
        self._apply_all_vars(data)
        # sync padding UI with loaded values
        self.toggle_padding_text_boxes()
        print(f"{Fore.GREEN}Preset '{name}' loaded.")

    def refresh_remote_cache_size(self):
        self.remote_cache_size.set(
            f"Current size: {format_cache_size(self.remote_cache_store.get_cache_size())}")

    def _maybe_refresh_cache_size(self):
        # 下载新缓存期间实时更新 size，但节流到每 5s 最多一次，避免高频
        # rglob 遍历拖慢后台线程。只能在主线程调用（UI 队列投递）。
        now = time.monotonic()
        if not hasattr(self, "_cache_size_last_refresh"):
            self._cache_size_last_refresh = 0.0
        if now - self._cache_size_last_refresh < 5.0:
            return
        self._cache_size_last_refresh = now
        self.refresh_remote_cache_size()

    def choose_remote_cache(self):
        selected_path = filedialog.askdirectory(title="Choose Cache Folder")
        if not selected_path:
            return
        try:
            store = select_remote_cache_store(self.remote_cache_store, selected_path)
        except OSError as exc:
            messagebox.showerror("Remote Cache", f"Could not use cache folder:\n{exc}")
            return
        self.remote_cache_store = store
        self.remote_cache_path.set(str(store.root))
        self.save_settings()
        self.refresh_remote_cache_size()

    def refresh_merge_scratch_hint(self):
        """告诉用户合并中间产物实际会落在哪里，以及目录被删掉时会发生什么。

        空设置 = 系统临时目录；填了目录就在下次编译时创建并使用它（删掉也一样会被
        重建），只有"创建不出来"时才会退回系统临时目录——所以这里把那两种情况分开写。
        """
        chosen = (self.merge_scratch_dir.get() or "").strip()
        system_temp = tempfile.gettempdir()
        if not chosen:
            note = f"Using the system temp folder: {system_temp}"
        elif os.path.isdir(chosen):
            note = f"Scratch folder in use: {chosen}"
        elif os.path.exists(chosen):
            note = (f"{chosen} is a file, not a folder - the system temp folder "
                    f"({system_temp}) will be used")
        else:
            note = (f"Scratch folder: {chosen} (created on the next compile; the "
                    f"system temp folder is used if it cannot be created)")
        self.merge_scratch_hint.set(note)

    def choose_merge_scratch_dir(self):
        selected_path = filedialog.askdirectory(title="Choose Merge Scratch Folder")
        if not selected_path:
            return
        self.merge_scratch_dir.set(selected_path)
        self.save_settings()
        self.refresh_merge_scratch_hint()

    def reset_merge_scratch_dir(self):
        """清空设置 = 回到系统临时目录。"""
        self.merge_scratch_dir.set("")
        self.save_settings()
        self.refresh_merge_scratch_hint()

    def import_external_audio(self):
        if self._external_audio_import_active:
            messagebox.showwarning(
                "Import External Audio",
                "An external audio import is already running. Wait for it to "
                "finish before starting another one.",
            )
            return
        selected = self.video_listbox.selection()
        if not selected:
            messagebox.showwarning(
                "Import External Audio",
                "Select one or more remote VODs in the main list first.",
            )
            return
        uploads = []
        for item in selected:
            try:
                upload = self.uploaded_videos[int(item)]
            except (ValueError, IndexError):
                continue
            if upload.get_is_url():
                uploads.append(upload)
            else:
                print(f"Import External Audio: skipping local item "
                      f"{get_source_display_name(upload)} (URL VODs only).")
        if not uploads:
            messagebox.showwarning(
                "Import External Audio",
                "The selected item is a local file. Select a YouTube, Twitch, "
                "or Bilibili URL.",
            )
            return

        if len(uploads) == 1:
            # 单文件流程保持原行为：手动一一对应，无自动配对。
            upload = uploads[0]
            audio_path = filedialog.askopenfilename(
                title="Select External Audio or Container",
                filetypes=[
                    ("Audio and Media Files",
                     "*.m4a *.m4s *.mp4 *.webm *.opus *.mp3 *.wav *.flac"),
                    ("All Files", "*.*"),
                ],
            )
            if not audio_path:
                return
            self.import_external_audio_button.configure(state=tk.DISABLED)
            self._external_audio_import_disables_button = True
            self._external_audio_import_active = True
            self.clear_transfer_progress("Inspecting external media...")
            threading.Thread(
                target=self._import_external_audio_worker,
                args=(upload.get_source(), upload.get_url() or upload.get_path(),
                      audio_path, self.remote_browser_cookies.get()),
                daemon=True,
            ).start()
            return

        # 批量流程：多选文件 → 时长自动配对 → 确认表 → 串行导入。
        audio_paths = filedialog.askopenfilenames(
            title="Select External Audio Files (paired automatically)",
            filetypes=[
                ("Audio and Media Files",
                 "*.m4a *.m4s *.mp4 *.webm *.opus *.mp3 *.wav *.flac"),
                ("All Files", "*.*"),
            ],
        )
        if not audio_paths:
            return
        self.import_external_audio_button.configure(state=tk.DISABLED)
        self._external_audio_import_disables_button = True
        self._external_audio_import_active = True
        self.clear_transfer_progress(
            f"Pairing {len(audio_paths)} file(s) with {len(uploads)} VOD(s)...")
        threading.Thread(
            target=self._import_external_audio_pairing_worker,
            args=(uploads, list(audio_paths), self.remote_browser_cookies.get()),
            daemon=True,
        ).start()

    def _resolve_upload_source(self, upload, cookies):
        source = upload.get_source()
        if isinstance(source, MediaSource):
            return source
        return resolve_source(upload.get_url() or upload.get_path(),
                              browser_cookies=cookies)

    def _import_external_audio_worker(self, existing_source, source_url, audio_path,
                                      cookies):
        try:
            source = existing_source if isinstance(existing_source, MediaSource) \
                else resolve_source(source_url, browser_cookies=cookies)
            if not source.audio_url:
                raise ValueError("The selected VOD has no audio stream.")

            def report(current, total, elapsed):
                sample = format_compile_progress(
                    current, total, elapsed, "Converting external audio"
                )
                self._schedule_ui(self._queue_transfer_progress, sample, "Import")

            _import_external_audio_one(self.remote_cache_store, source,
                                       audio_path, report)
            self._schedule_ui(self._finish_external_audio_import,
                              source.display_name or source.source_id)
        except Exception as exc:
            self._schedule_ui(self._fail_external_audio_import, str(exc))

    def _import_external_audio_pairing_worker(self, uploads, audio_paths, cookies):
        """后台解析 VOD + 探测文件时长，然后弹配对确认表。"""
        try:
            vods = []
            for i, upload in enumerate(uploads):
                self._schedule_ui(
                    self.clear_transfer_progress,
                    f"Resolving VOD {i + 1}/{len(uploads)}...")
                try:
                    source = self._resolve_upload_source(upload, cookies)
                    if not source.audio_url:
                        raise ValueError("VOD has no audio stream")
                    vods.append({
                        "upload": upload, "source": source,
                        "duration": float(source.duration) if source.duration else None,
                        "error": None,
                    })
                except Exception as exc:
                    vods.append({"upload": upload, "source": None,
                                 "duration": None, "error": str(exc)})
            files = []
            for i, path in enumerate(audio_paths):
                self._schedule_ui(
                    self.clear_transfer_progress,
                    f"Inspecting file {i + 1}/{len(audio_paths)}...")
                try:
                    duration = _get_video_duration(path)
                    codec = _get_external_audio_codec(path)
                    if not codec:
                        raise ValueError("no readable audio stream")
                    files.append({"path": path, "name": os.path.basename(path),
                                  "duration": duration, "error": None})
                except Exception as exc:
                    files.append({"path": path, "name": os.path.basename(path),
                                  "duration": None, "error": str(exc)})
            rows = _pairing_rows(files, vods)
            self._schedule_ui(self._open_pairing_dialog, rows)
        except Exception as exc:
            self._schedule_ui(self._fail_external_audio_import, str(exc))

    def _open_pairing_dialog(self, rows):
        dialog = ExternalAudioPairingDialog(self, rows)
        self.root.wait_window(dialog.win)
        selections = dialog.result
        if not selections:
            self._restore_external_audio_button_state()
            self.clear_transfer_progress("External audio import cancelled.")
            return
        self.clear_transfer_progress(
            f"Importing {len(selections)} external audio file(s)...")
        threading.Thread(
            target=self._import_external_audio_batch_worker,
            args=(selections,),
            daemon=True,
        ).start()

    def _import_external_audio_batch_worker(self, selections):
        """串行导入确认过的配对；单文件失败互不影响，结束统一汇总。"""
        total = len(selections)
        imported, failures = 0, []
        for i, (source, audio_path) in enumerate(selections):
            label = source.display_name or source.source_id

            def report(current, stream_total, elapsed, i=i, label=label):
                sample = format_compile_progress(
                    current, stream_total, elapsed,
                    f"Importing {i + 1}/{total}: {label}")
                self._schedule_ui(self._queue_transfer_progress, sample, "Import")

            try:
                _import_external_audio_one(self.remote_cache_store, source,
                                           audio_path, report)
                imported += 1
            except Exception as exc:
                failures.append(f"{os.path.basename(audio_path)} → {label}: {exc}")
        self._schedule_ui(self._finish_external_audio_batch_import, imported, failures)

    def _finish_external_audio_import(self, display_name):
        self._restore_external_audio_button_state()
        self.refresh_remote_cache_size()
        self.clear_transfer_progress("External audio imported.")
        messagebox.showinfo(
            "Import External Audio",
            f"External audio registered for:\n{display_name}",
        )

    def _fail_external_audio_import(self, error):
        self._restore_external_audio_button_state()
        self.clear_transfer_progress("External audio import failed.")
        messagebox.showerror("Import External Audio", error)

    def _finish_external_audio_batch_import(self, imported, failures):
        self._restore_external_audio_button_state()
        self.refresh_remote_cache_size()
        if failures:
            shown = "\n".join(failures[:20])
            extra = f"\n... and {len(failures) - 20} more" if len(failures) > 20 else ""
            messagebox.showwarning(
                "Import External Audio",
                f"Imported {imported} file(s); {len(failures)} failed:\n\n"
                f"{shown}{extra}",
            )
        else:
            messagebox.showinfo(
                "Import External Audio",
                f"Imported {imported} external audio file(s).",
            )
        self.clear_transfer_progress("External audio import finished.")

    def _restore_external_audio_button_state(self):
        # import 完成后恢复按钮；但若按钮的禁用来自 batch 运行（disable_objects），
        # 保持禁用，等运行结束时 reenable_disabled_objects 再恢复。
        # 两种禁用在 Tk 里都是 DISABLED，无法从 state 区分 → 用 import 侧标志；
        # import 期间用户又启动了 run 时（线程存活），同样交还给 run 收尾。
        try:
            if (self._external_audio_import_disables_button
                    and not self.is_thread_active()):
                self.import_external_audio_button.configure(state=tk.NORMAL)
        except tk.TclError:
            self.import_external_audio_button.configure(state=tk.NORMAL)
        finally:
            self._external_audio_import_disables_button = False
            self._external_audio_import_active = False

    def open_remote_cache(self):
        path = str(self.remote_cache_store.root)
        if not os.path.isdir(path):
            messagebox.showerror(
                "Open Cache Folder",
                f"The cache folder does not exist yet:\n{path}\n\n"
                f"It is created when the cache is first used, or pick another "
                f"folder under Remote Settings.")
            return
        threading.Thread(target=self._open_folder_worker, args=(path,), daemon=True).start()

    def _open_folder_worker(self, path):
        failures = []
        for label, opener in self._folder_openers(path):
            try:
                opener()
                return
            except Exception as exc:                             # noqa: BLE001
                failures.append(f"{label}: {exc}")
        self._schedule_ui(
            lambda: messagebox.showerror(
                "Open Cache Folder",
                f"Could not open this folder:\n{path}\n\n" + "\n".join(failures)))

    @staticmethod
    def _folder_openers(path):
        """Folder-opening strategies, best first: normal call, then a direct launch."""
        yield "startfile", lambda: os.startfile(path)
        if sys.platform == "win32":
            yield "explorer", lambda: subprocess.Popen(["explorer", os.path.normpath(path)])
        else:
            yield "xdg-open", lambda: subprocess.Popen(cache_open_command(sys.platform, path))

    def clear_remote_cache(self):
        if not messagebox.askyesno(
                "Clear Remote Cache",
                "Clear detection, audio and segment cache files? The next run may "
                "need to download or detect media again.\n\n"
                "Videos downloaded by Full Download are NOT deleted (they live in "
                "the cache's 'video' folder and still count toward the size shown)."):
            return
        try:
            self.remote_cache_store.clear()
            self.refresh_remote_cache_size()
        except OSError as exc:
            messagebox.showerror("Clear Remote Cache", f"Could not clear cache: {exc}")

    def remove_urls_from_list(self):
        self.uploaded_videos = [
            x for x in self.uploaded_videos if os.path.dirname(x.get_path()) != TEMP_DIR]
        self.update_listbox()

    def select_output_location(self):
        if self.combine_vids.get():
            output_formats = VIDEO_OUTPUT if self.is_video else AUDIO_OUTPUT
            file_name = filedialog.asksaveasfilename(
                defaultextension=".mp4", filetypes=output_formats)
            if file_name:
                self.output_video_path.set(file_name)
                self.output_tooltip = CustomHovertip(
                    self.output_location_label, f"{self.output_video_path.get()}")
        else:
            folder_path = filedialog.askdirectory()
            if folder_path:
                self.output_video_path.set(folder_path)
                self.output_tooltip = CustomHovertip(
                    self.output_location_label, f"{self.output_video_path.get()}")


    def add_video_folder(self):
        """Recursively add all video/audio files from a folder"""
        folder = filedialog.askdirectory(title="Select Folder")
        if not folder:
            return
        extensions = ('.mp4', '.avi', '.mkv', '.m4v', '.mov') if self.is_video else ('.mp3', '.wav', '.flac')
        candidates = []
        for root, _, files in os.walk(folder):
            for f in files:
                if any(f.lower().endswith(ext) for ext in extensions):
                    candidates.append(os.path.join(root, f))
        # 对同一个文件夹跑两遍（或先加文件夹、再单独加里面的文件）以前会加出重复项。
        fresh, skipped = dedupe_new_media_paths(candidates, self.uploaded_videos)
        for full_path in fresh:
            self.uploaded_videos.append(MediaUpload(full_path, 'video' if self.is_video else 'audio'))
        found = len(fresh)
        self.uploaded_videos.sort(key=lambda x: _smart_sort_key(x.get_path()))
        self.update_listbox(scroll_to_bottom=True)
        print(f"{Fore.GREEN}Added {found} files from {folder}")
        if skipped:
            print(f"{Fore.YELLOW}Skipped {skipped} file(s) already in the list."
                  f"{Style.RESET_ALL}")


    def process_videos_multi(self):
        # Run video processing in new thread so the app doesn't hang
        # 旧线程可能仍在收尾（取消后线程池要把已提交任务排空）。此时绝不能清掉
        # 取消标志再起一条新流水线：旧 worker 会立刻恢复下载（旧 N 路 + 新 N 路
        # = 2× 并发），并且两条流水线同时写同一个输出文件/同一个日志。
        if self.is_thread_active():
            messagebox.showwarning(
                "Still stopping",
                "The previous run is still shutting down. Please wait a few "
                "seconds and press Process again.")
            return
        # 新一轮必须同时清掉暂停：留着一个旧暂停标志会让它卡在第一个任务边界。
        cancel_clear()          # 内部也会清暂停并恢复 resume 事件
        pause_clear()
        self._pause_ui_state = None
        self.active_thread = KThread(target=self.process_videos)
        # daemon：用户取消/关闭后线程即使卡在 C 层阻塞（如 communicate），
        # 主进程也能退出，不再留下僵尸 autocomper.exe + ffmpeg。
        self.active_thread.daemon = True
        self.active_thread.start()

    def is_thread_active(self):
        return type(self.active_thread) is KThread and self.active_thread.is_alive()

    def toggle_pause_run(self):
        """Pause the running job, or resume it. The button's icon shows which one it does."""
        if not self.is_thread_active():
            return
        if pause_pending():
            request_resume()
            print(f"{Fore.CYAN}Resuming...{Style.RESET_ALL}")
        else:
            request_pause()
            print(f"{Fore.CYAN}Pausing: the step in progress finishes first, then the "
                  f"run waits. Press Resume to continue.{Style.RESET_ALL}")
        self._pause_ui_state = None            # force the poll to repaint the button
        self._refresh_pause_controls()

    def _refresh_pause_controls(self):
        """Keep the Pause/Resume button in step with the run (cheap; called by the poll)."""
        if not hasattr(self, "pause_button"):
            return
        if not self.is_thread_active():
            state = "idle"
        elif paused_now():
            state = "paused"
        elif pause_pending():
            state = "pausing"
        else:
            state = "running"
        if state == getattr(self, "_pause_ui_state", None):
            return                             # only touch Tk when something changed
        self._pause_ui_state = state
        try:
            if state in ("paused", "pausing"):
                self.pause_button.configure(image=self.resume_photo)
            else:
                self.pause_button.configure(image=self.pause_photo)
        except tk.TclError:
            return
        if state == "paused":
            print(f"{Fore.CYAN}Paused. Press Resume (or Cancel) to continue."
                  f"{Style.RESET_ALL}")
        elif state == "running" and getattr(self, "_pause_ui_state_was_paused", False):
            print(f"{Fore.CYAN}Run resumed.{Style.RESET_ALL}")
        self._pause_ui_state_was_paused = state in ("paused", "pausing")

    def confirm_stop_process(self):
        # Check if there is a thread running
        if not self.is_thread_active():
            messagebox.showerror("Error", "No process is currently running!")
            return False
        else:
            confirm = messagebox.askyesno(
                "Confirm Cancellation",
                "The paused job will be cancelled, losing all progress. Would you like "
                "to cancel?" if paused_now() else
                "The current job will be cancelled, losing all progress. Would you like "
                "to cancel?")
            if confirm:
                try:
                    # 先置合作式取消标志：run_tracked/run_tracked_progress 与
                    # compile 的 executor 会在下一个循环立即 kill/停止排队，
                    # 不再依赖 KThread.terminate（它对 C 层阻塞的线程无效）。
                    request_cancel()
                    # 再放掉暂停：卡在暂停等待里的 worker 立刻醒来，看到取消标志后
                    # 退出（取消优先），不用等一个轮询周期。
                    request_resume()
                    kill_tracked_procs()
                    self.active_thread.terminate()
                finally:
                    print(
                        f"\n{Fore.RED}FAILURE: Operation cancelled by user.")
                    cleanup_temp_children()
                    self.clear_transfer_progress("Cancelling...")
                    # 不立刻解锁：等旧线程（含线程池 worker）真的结束再恢复按钮。
                    # 提前解锁 = 用户可以马上再点 Process，而旧 worker 仍在跑，
                    # 于是出现 2× 下载并发 + clips 重复生成（测试者反馈）。
                    self._await_run_shutdown()
                    return True
            return False

    def _await_run_shutdown(self, grace_seconds=120.0, poll_ms=200):
        """轮询等待活动线程退出后再解锁 UI（不阻塞 Tk 主线程）。

        取消是合作式的：发出标志后线程池要把已提交的任务排空、被 kill 的
        ffmpeg 要收尾。`terminate()` 只是异步注入 SystemExit，对阻塞在 C 层
        或线程池里的线程无效，所以必须等 `is_alive()` 真的变 False。

        轮询链用 token 单飞：取消按钮在等待期间仍可点，第二次取消若再起一条
        轮询链，旧链会在新一轮已经启动后误判"旧线程还活着"→ request_cancel()
        把新运行悄悄取消掉。token 变化 + 目标线程同一性双重校验可避免。
        超时（默认 120s）后仍然解锁，但会明确告诉用户卡住并给出退出选项。
        """
        started = time.monotonic()
        self._shutdown_poll_token = getattr(self, "_shutdown_poll_token", 0) + 1
        token = self._shutdown_poll_token
        target_thread = self.active_thread
        slow_notice_printed = False

        def poll():
            nonlocal slow_notice_printed
            if token != getattr(self, "_shutdown_poll_token", 0):
                return                      # 已被更新的取消链取代
            if self.active_thread is not target_thread:
                return                      # 新一轮已开始：别再碰它
            if not self.is_thread_active():
                # 旧线程（含 compile 线程池：它退出前会 shutdown(wait=True)）真的结束
                # 了，取消标志也就完成了使命。留着它，之后所有不在批次里的 ffmpeg
                # 操作（External Audio 导入、Review 预览）都会立刻报
                # "Operation cancelled by user"：utils.run_tracked 看见标志就 kill
                # 子进程并抛 InterruptedError。这里清最安全：token 与线程同一性都已
                # 校验过（没有新一轮接管），而线程退出意味着它依赖的标志不再需要。
                cancel_clear()
                cleanup_temp_children()
                self.clear_transfer_progress("Cancelled")
                self.reenable_disabled_objects()
                self._finish_pending_close()
                return
            request_cancel()
            elapsed = time.monotonic() - started
            stage = getattr(self, "_processing_stage", "") or "the current step"
            if not slow_notice_printed and elapsed >= 20.0:
                slow_notice_printed = True
                hint = (" The audio block currently being read has to finish or reach "
                        "its stall timeout." if stage == "Detection" else "")
                print(f"{Fore.YELLOW}Cancelling: still waiting for {stage} "
                      f"({elapsed:.0f}s).{hint} You can export the queued sources "
                      f"from Add Media > Export Queued Sources while this finishes."
                      f"{Style.RESET_ALL}")
            if elapsed > grace_seconds:
                print(
                    f"{Fore.YELLOW}Cancellation is taking longer than expected: still "
                    f"waiting for {stage} after {elapsed:.0f}s. The current call cannot "
                    f"be interrupted. Export the queued sources if you need them, or "
                    f"close the program to stop now.{Style.RESET_ALL}")
                cleanup_temp_children()
                self.clear_transfer_progress("Cancelled")
                self.reenable_disabled_objects()
                if getattr(self, "_closing_after_shutdown", False):
                    # 用户已经要求关窗（on_closing）：不再弹第二个确认框，
                    # 直接走逃生口销毁，进程带着卡住的调用退出即可。
                    self._finish_pending_close()
                    return
                # 不留下死胡同：线程卡在原生调用里时，Process 会一直被守卫拦住，
                # 唯一出路是重启程序，这里直接问用户。
                if messagebox.askyesno(
                        "Cancellation is taking longer than expected",
                        f"The previous run is still finishing {stage} after "
                        f"{elapsed:.0f}s and cannot be interrupted.\n\n"
                        "You can export the queued sources from Add Media > "
                        "Export Queued Sources once this dialog closes.\n\n"
                        "Close AutoComper now? Unsaved progress of the running job "
                        "is lost either way."):
                    self.root.destroy()
                return
            self.root.after(poll_ms, poll)

        self.root.after(poll_ms, poll)

    def _finish_pending_close(self):
        """收尾轮询替 on_closing 销毁 root（见那里的注释）。"""
        if not getattr(self, "_closing_after_shutdown", False):
            return
        self._closing_after_shutdown = False
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _run_on_main_thread(self, func, timeout=600.0):
        """Run ``func`` on the Tk main thread and return its value.

        worker 线程不能直接建/操作 Tk 控件（会和主线程轮询抢 Tcl 锁）。
        窗口已销毁或超时返回 None。
        """
        box = {"done": threading.Event(), "value": None}

        def wrapper():
            try:
                box["value"] = func()
            except tk.TclError:
                box["value"] = None
            except Exception as exc:
                # 静默降级会让"选择文件/等待限流"这类交互悄悄退回默认行为，
                # 正好是这轮要消灭的"什么都没发生"。至少把原因打到日志里。
                box["value"] = None
                print(f"{Fore.YELLOW}UI action failed "
                      f"({type(exc).__name__}): {exc}{Style.RESET_ALL}")
            finally:
                box["done"].set()

        self._schedule_ui(wrapper)
        if not box["done"].wait(timeout):
            print(f"{Fore.YELLOW}UI action timed out after {timeout:.0f}s; "
                  f"continuing without it.{Style.RESET_ALL}")
        return box["value"]

    def _ask_choice_blocking(self, title, message, timeout=600.0):
        """在主线程弹 askyesnocancel 并等结果（worker 线程不能直接碰 Tk）。

        返回 True/False/None；窗口已销毁或超时按 None（跳过）处理。
        """
        return self._run_on_main_thread(
            lambda: messagebox.askyesnocancel(title, message), timeout=timeout)

    _THROTTLE_PAUSE_OPTIONS = (("Wait 5 minutes", 300),
                               ("Wait 15 minutes", 900),
                               ("Wait 30 minutes", 1800))
    _THROTTLE_PAUSE_MAX = 2

    def _ask_throttle_pause(self, failed_count, reasons, attempt):
        """限流导致的 resolve 失败：问用户要不要等配额窗口恢复后重试。

        只影响失败的那几条源；返回要等待的秒数，用户选择跳过（或按了 Stop）时返回
        None。对话框是模态的（主窗口的 Stop 点不到），所以文案不能让人以为等待期间
        还能按 Stop：真正的取消发生在倒计时阶段，那时这个框已经关了。
        """
        if cancel_pending():
            return None
        reason_text = ", ".join(reasons) if reasons else "rate limited"
        detail = (f"{failed_count} source(s) failed to resolve because the platform "
                  f"is rate limiting us ({reason_text}).\n\n"
                  f"This is a quota, not a broken link: it usually clears by itself "
                  f"after a few minutes. Only the failed source(s) will be retried "
                  f"after the wait.\n\n"
                  f"Pick a wait to start the countdown (Stop cancels it), or Skip to "
                  f"continue with the sources that did resolve.\n\n"
                  f"Tip: browser cookies / a cookies.txt (signed-in requests) get a "
                  f"much higher quota.\n\n"
                  f"Attempt {attempt} of {self._THROTTLE_PAUSE_MAX}.")

        def build():
            dialog = tk.Toplevel(self.root)
            dialog.title("Rate limited")
            dialog.transient(self.root)
            dialog.resizable(False, False)
            result = {"wait": None}

            ttk.Label(dialog, text=detail, justify="left",
                      wraplength=520).pack(anchor="w", padx=16, pady=(14, 8))

            buttons = ttk.Frame(dialog)
            buttons.pack(fill="x", padx=16, pady=(6, 14))

            def choose(seconds):
                result["wait"] = seconds
                dialog.destroy()

            ttk.Button(buttons, text="Skip",
                       command=lambda: choose(None)).pack(side="right", padx=(6, 0))
            for label, seconds in reversed(self._THROTTLE_PAUSE_OPTIONS):
                ttk.Button(buttons, text=label,
                           command=lambda s=seconds: choose(s)).pack(side="right",
                                                                    padx=(6, 0))

            def watch_cancel():
                # 用户按 Stop 时不要把一个没人回答的模态框留在屏幕上。
                if cancel_pending():
                    choose(None)
                    return
                dialog.after(500, watch_cancel)

            dialog.protocol("WM_DELETE_WINDOW", lambda: choose(None))
            install_modal_grab(dialog)
            dialog.after(500, watch_cancel)
            self.root.wait_window(dialog)
            return result["wait"]

        return self._run_on_main_thread(build, timeout=1800.0)

    def _throttle_pause_progress(self, waited, total):
        """等待限流恢复期间的状态栏倒计时（worker 线程调用）。"""
        remaining = max(0, int(round(total - waited)))
        if remaining <= 0:
            # 不清掉的话这句会一直挂着，直到下一次传输进度事件才被覆盖。
            self.clear_transfer_progress("Rate limit wait finished; retrying the "
                                         "failed sources...")
            return
        self.clear_transfer_progress(
            f"Rate limited: waiting {remaining // 60:02d}:{remaining % 60:02d} "
            f"before retrying the failed sources (Stop to cancel)")

    def _choose_timestamps_source(self, candidates, summaries):
        """Modal chooser for which timestamps file to load.

        Returns the chosen path (or the default when the user cancels), and
        stores the label in ``timestamps_load_preference`` when "Remember" is
        ticked. Runs on the main thread; the caller waits for the answer.
        """
        default = pick_timestamps_candidate(candidates, "newest", summaries)

        def build():
            dialog = tk.Toplevel(self.root)
            dialog.title("Select Timestamps File")
            dialog.transient(self.root)
            dialog.resizable(False, False)
            choice = tk.StringVar(value=default["path"] if default else "")
            remember = tk.BooleanVar(value=False)
            result = {"path": default["path"] if default else None,
                      "remember": False}

            ttk.Label(
                dialog,
                text=("More than one timestamps file exists for this output.\n"
                      "Pick the one to load (details below each name):"),
                justify="left").pack(anchor="w", padx=14, pady=(12, 6))
            for candidate in candidates:
                info = summaries.get(candidate["path"]) or {}
                row = ttk.Frame(dialog)
                row.pack(fill="x", padx=14, pady=3)
                ttk.Radiobutton(row, value=candidate["path"], variable=choice,
                                text=os.path.basename(candidate["path"])).pack(anchor="w")
                detail = (f"      {candidate['label']} · {info.get('clips', '?')} clips"
                          + (f" ({info.get('new')} [new])" if info.get("new") else "")
                          + f" · {info.get('mtime_text', '?')}")
                ttk.Label(row, text=detail, font=(None, 9)).pack(anchor="w")
                # 同名文件可能来自不同文件夹（影片目录 / 输出目录 / 配置目录），
                # 不显示来源的话用户无法分辨该选哪个。
                folder = candidate.get("folder") or os.path.dirname(candidate["path"])
                if folder:
                    ttk.Label(row, text=f"      in {folder}", font=(None, 9),
                              foreground="#888888").pack(anchor="w")
                ttk.Label(row, text=f"      {candidate['description']}",
                          font=(None, 9)).pack(anchor="w")

            ttk.Checkbutton(dialog, text="Remember this choice (change it later under "
                                         "Add Media > Timestamps File Preference)",
                            variable=remember).pack(anchor="w", padx=14, pady=(10, 4))

            def confirm():
                result["path"] = choice.get() or result["path"]
                result["remember"] = bool(remember.get())
                dialog.destroy()
                # 主线程里落盘：worker 线程直接 set tk 变量会跟主线程抢 Tcl 锁。
                if result["remember"] and result["path"]:
                    label = next((c["label"] for c in candidates
                                  if c["path"] == result["path"]), None)
                    if label:
                        self._persist_timestamps_preference(label)

            buttons = ttk.Frame(dialog)
            buttons.pack(fill="x", padx=14, pady=(4, 12))
            ttk.Button(buttons, text="Load", command=confirm).pack(side="right")
            dialog.protocol("WM_DELETE_WINDOW", confirm)

            def watch_cancel():
                # 跑批被取消时不要留一个没人回答的模态框。
                if cancel_pending():
                    confirm()
                    return
                dialog.after(500, watch_cancel)

            install_modal_grab(dialog)
            dialog.after(500, watch_cancel)
            self.root.wait_window(dialog)
            return result

        result = self._run_on_main_thread(build) or {}
        return result.get("path")

    def _persist_timestamps_preference(self, label):
        """Remember the chooser's answer in preferences.ini (main thread only).

        以前只写 tk 变量：process_videos 每轮开头都会用 ini 里的旧值把它覆盖回去，
        所以"记住这个选择"从来没生效，用户还得每轮点一次。
        """
        try:
            self.timestamps_load_preference.set(label)
            self.preferences.set("Settings", "timestamps_load_preference", label)
            with open(self.preferences_file, 'w', encoding="utf-8") as configfile:
                self.preferences.write(configfile)
            print(f"Remembered timestamps choice: {label}")
        except Exception as exc:
            print(f"Could not save the timestamps choice ({type(exc).__name__}): {exc}")

    def on_closing(self):
        if self.is_thread_active():
            if self.confirm_stop_process():
                # 不能在这里立刻 destroy：destroy() 连 Tcl 解释器一起删掉，
                # _await_run_shutdown 用 root.after 挂的收尾轮询随之消失——
                # cleanup_temp_children/reenable_disabled_objects 全部跳过，进程还会
                # 带着非 daemon 的线程池 worker 无窗口地留在任务管理器里。
                # 交给收尾轮询在旧线程真的退出后销毁窗口（保留原有 120s 逃生口）。
                self._closing_after_shutdown = True
                try:
                    self.root.withdraw()        # 窗口立刻消失，观感与关闭一致
                except tk.TclError:
                    pass
        else:
            self.root.destroy()

    def save_settings(self):
        self.preferences.set(
            "Settings", "keep_downloaded_vids", str(self.keep_downloaded_vids.get()))
        self.preferences.set(
            "Settings", "download_path", self.download_video_path.get())
        self.preferences.set(
            "Settings", "max_quality", self.max_quality.get())
        self.preferences.set(
            "Settings", "max_download_speed", str(self.max_download_speed.get()))
        self.preferences.set(
            "Settings", "output_text_path", self.output_text_path.get())
        self.preferences.set(
            "Settings", "remote_cache_path", str(self.remote_cache_store.root))
        self.preferences.set(
            "Settings", "merge_scratch_dir", self.merge_scratch_dir.get())
        self.preferences.set(
            "Settings", "timestamps_load_preference",
            self.timestamps_load_preference.get() or "ask")
        self.preferences.set(
            "Settings", "output_frame_rate",
            self.output_frame_rate.get() or OUTPUT_FPS_AUTO)
        self.preferences.set(
            "Settings", "verify_clips", str(self.verify_clips.get()))

        with open(self.preferences_file, 'w', encoding="utf-8") as configfile:
            self.preferences.write(configfile)

    # Settings 弹窗实际拥有的字段：打开时用磁盘值刷新它们，取消时把用户这次的编辑
    # 回滚。其余设置（帧率、远程模式、reverify、strict FP …）在这弹窗里根本没有控件，
    # 以前却被一起重读，于是"打开设置就丢掉主界面未保存的选择"。
    _SETTINGS_FIELD_SPECS = (
        ("download_video_path", "download_path", str),
        ("keep_downloaded_vids", "keep_downloaded_vids", bool),
        ("max_quality", "max_quality", str),
        ("max_download_speed", "max_download_speed", int),
        ("output_text_path", "output_text_path", str),
        ("timestamps_load_preference", "timestamps_load_preference", str),
    )

    def _settings_field_snapshot(self):
        """这六个字段当前的控件值，用于取消时回滚。"""
        return {attr: self._settings_field_value(attr)
                for attr, _key, _kind in self._SETTINGS_FIELD_SPECS}

    def _settings_field_value(self, attr):
        var = getattr(self, attr, None)
        if var is None:
            return None
        return var.get()

    def _load_settings_fields_from_file(self):
        """只把弹窗拥有的字段刷成 preferences.ini 里的值。"""
        for attr, key, kind in self._SETTINGS_FIELD_SPECS:
            var = getattr(self, attr, None)
            if var is None:
                continue
            try:
                if kind is bool:
                    value = self.preferences.getboolean("Settings", key)
                elif kind is int:
                    value = int(self.preferences.get("Settings", key))
                else:
                    value = self.preferences.get("Settings", key)
            except (configparser.Error, ValueError, TypeError):
                continue
            if kind is not bool and not value:
                # 空字符串/空值保留控件当前值：以前这里会 set("")，把设置项清空
                continue
            try:
                var.set(value)
            except (tk.TclError, ValueError):
                continue

    def _restore_settings_fields(self, snapshot):
        """取消时把弹窗字段恢复成打开弹窗那一刻的值。"""
        for attr, value in (snapshot or {}).items():
            if value is None:
                continue
            var = getattr(self, attr, None)
            if var is None:
                continue
            try:
                var.set(value)
            except (tk.TclError, ValueError):
                continue

    def open_settings_modal(self):
        modal = tk.Toplevel(self.root)
        modal.title("Settings")
        modal.geometry("640x480")
        modal.resizable(False, False)

        x = self.root.winfo_x() + 15
        y = self.root.winfo_y() + 15

        # Set the modal's position relative to the parent window
        modal.geometry(f"640x480+{x}+{y}")

        # 打开弹窗那一刻的字段值：取消时回滚到这里，而不是回滚到 preferences.ini
        # （磁盘上没有本次未保存的改动，用它回滚会连主界面上的选择一起丢掉）。
        _before_edit = self._settings_field_snapshot()

        def on_close_save(event=None):
            # 磁盘不可写（U 盘拔了、目录被删）时以前是静默失败：Tk 回调里抛异常、
            # 窗口不关，用户看到"保存没反应"。现在明确报错并照常关闭。
            try:
                self.save_settings()
            except OSError as exc:
                messagebox.showerror(
                    "Settings",
                    f"Could not save settings to {self.preferences_file}:\n{exc}")
            on_close()

        def on_close_no_save(event=None):
            self._restore_settings_fields(_before_edit)
            on_close()

        def on_close(event=None):
            modal.grab_release()
            modal.destroy()

        modal.protocol("WM_DELETE_WINDOW", on_close_no_save)

        # 打开时只刷新这弹窗自己拥有的字段；帧率等主界面设置在别处，不在这里动。
        self._load_settings_fields_from_file()

        # DOWNLOAD SETTINGS

        ttk.Label(modal, text="Download Settings",
                  font=(None, 14, "bold")).pack(pady=(20, 5))

        def toggle_download_button():
            if self.keep_downloaded_vids.get():
                self.download_location_button.config(state="normal")
                self.download_location_text.config(state="readonly")
                self.clear_download_location_button.config(state="normal")
            else:
                self.download_location_button.config(state="disabled")
                self.download_location_text.config(state="disabled")
                self.clear_download_location_button.config(state="disabled")

        self.keep_saved_vids_checkbox = ttk.Checkbutton(
            modal, text="Keep Media Downloaded By URL", variable=self.keep_downloaded_vids,
            command=toggle_download_button)
        self.keep_saved_vids_checkbox.pack()
        CustomHovertip(
            self.keep_saved_vids_checkbox,
            "Full Download always keeps the complete media: it is saved to the "
            "remote cache's 'video' folder. Tick this and choose a Download "
            "Location to store them somewhere else instead (the folder fields "
            "below are only used while this is ticked). The file is then "
            "processed as a local file, so its clips are never downloaded again. "
            "Clear Cache does not delete downloaded videos.")

        download_settings_frame = ttk.Frame(modal)

        def get_download_location():
            folder_path = filedialog.askdirectory()
            if folder_path:
                self.download_video_path.set(folder_path)

        def clear_download_location():
            self.download_video_path.set("No location selected!")

        location_label_frame = ttk.Frame(download_settings_frame)
        self.download_location_label = ttk.Label(
            location_label_frame, text="Download Location:", font=(None, 11, "bold"))
        self.download_location_text = ttk.Entry(
            location_label_frame, textvariable=self.download_video_path, width=25, state="readonly")

        self.download_location_label.pack(side="left", padx=5, pady=5)
        self.download_location_text.pack(side="left", padx=5, pady=5)

        download_location_photo = get_photo_icon(
            os.path.join("img", "folder.png"))

        self.download_location_button = ttk.Button(
            location_label_frame, image=download_location_photo, width=5, padding=0, command=get_download_location)
        self.download_location_button.image = download_location_photo
        self.download_location_button.pack(side="left", padx=5, pady=5)

        stop_photo = get_photo_icon(
            os.path.join("img", "stop.png"))

        self.clear_download_location_button = ttk.Button(
            location_label_frame, image=stop_photo, width=5, padding=0, command=clear_download_location)
        # self.clear_download_location_button.image = stop_photo
        self.clear_download_location_button.pack(side="left", padx=5, pady=5)

        location_label_frame.pack()

        max_quality_frame = ttk.Frame(download_settings_frame)

        self.max_quality_label = ttk.Label(
            max_quality_frame, text="Max Download Quality:", font=(None, 11, "bold"))

        self.max_quality_dropdown = ttk.Combobox(
            max_quality_frame, textvariable=self.max_quality, values=DOWNLOAD_QUALITY_OPTIONS, state="readonly")

        self.max_quality_label.pack(side="left", padx=5, pady=5)
        self.max_quality_dropdown.pack(side="left", padx=5, pady=5)

        max_quality_frame.pack()
        
        max_download_speed_frame = ttk.Frame(download_settings_frame)

        self.max_download_speed_label = ttk.Label(
            max_download_speed_frame, text="Max Download Speed (KB/S):", font=(None, 11, "bold"))

        self.max_download_speed_entry = ttk.Entry(
            max_download_speed_frame, textvariable=self.max_download_speed, validate='key', validatecommand=self.num_check)

        self.max_download_speed_label.pack(side="left", padx=5, pady=5)
        self.max_download_speed_entry.pack(side="left", padx=5, pady=5)

        max_download_speed_frame.pack()

        download_settings_frame.pack()

        toggle_download_button()

        ttk.Separator(modal, orient="horizontal").pack(
            fill=tk.X, pady=5)

        # OUTPUT SETTINGS

        ttk.Label(modal, text="Output Settings",
                  font=(None, 14, "bold")).pack(pady=(20, 5))

        output_settings_frame = ttk.Frame(modal)

        def get_text_output_location():
            file_name = filedialog.asksaveasfilename(
                defaultextension=".txt", filetypes=[("Text Files", "*.txt")])
            if file_name:
                self.output_text_path.set(file_name)

        def clear_text_output_location():
            self.output_text_path.set("No file selected!")

        text_output_frame = ttk.Frame(output_settings_frame)
        self.text_output_label = ttk.Label(
            text_output_frame, text="Timestamp Output File:", font=(None, 11, "bold"))
        self.text_output_text = ttk.Entry(
            text_output_frame, textvariable=self.output_text_path, width=25, state="readonly")

        self.text_output_label.pack(side="left", padx=5, pady=5)
        self.text_output_text.pack(side="left", padx=5, pady=5)

        self.text_location_button = ttk.Button(
            text_output_frame, image=download_location_photo, width=5, padding=0, command=get_text_output_location)
        self.text_location_button.image = download_location_photo
        self.text_location_button.pack(side="left", padx=5, pady=5)

        self.clear_text_output_location_button = ttk.Button(
            text_output_frame, image=stop_photo, width=5, padding=0, command=clear_text_output_location)
        self.clear_text_output_location_button.pack(
            side="left", padx=5, pady=5)

        text_output_frame.pack()

        output_settings_frame.pack()

        ttk.Separator(modal, orient="horizontal").pack(
            fill=tk.X, pady=5)

        style = ttk.Style()
        style.configure("Custom.TButton", font=("Helvetica", 14))
        ttk.Button(modal, text="Save Settings", command=on_close_save,
                   style="Custom.TButton").pack(pady=20)

        self.version_label = ttk.Label(
            modal, text=f"Autocomper v{VERSION}", font=(None, 10, "normal"), cursor="hand2")

        self.version_label.pack(side="bottom", padx=5, pady=(5, 15))
        
        def open_latest_release(event):
            webbrowser.open_new(REPO_URL)

        self.version_label.bind("<Button-1>", open_latest_release)

        modal.bind("<Return>", on_close_save)
        modal.bind("<Escape>", on_close_no_save)

        folder_tooltip = CustomHovertip(
            self.download_location_button, 'Choose Output Location')
        clear_tooltip = CustomHovertip(
            self.clear_download_location_button, 'Clear Output Location')
        
        max_speed_tooltip = CustomHovertip(
            self.max_download_speed_entry, 'Max allowable download speed in kilobytes per second. 0 means no limit.')

        folder_tooltip_two = CustomHovertip(
            self.text_location_button, 'Choose Timestamp TXT Output Location')
        clear_tooltip_two = CustomHovertip(
            self.clear_text_output_location_button, 'Clear Timestamp TXT Output Location')
        timestamp_output_label_tooltip = CustomHovertip(
            self.text_output_label, "Output file to save timestamps, if applicable.\nIf not chosen, they will be saved to 'timestamps.txt' in the selected output directory."
        )

        install_modal_grab(modal)
        self.root.wait_window(modal)

    def _set_processing_stage(self, stage):
        """Record what the worker is doing, for the cancel-wait messages."""
        self._processing_stage = str(stage or "")

    def _download_key(self, upload):
        """Identity used for the per-run Full Download failure bookkeeping."""
        source = upload.get_source()
        if isinstance(source, MediaSource):
            return stable_source_id(source)
        return media_identity_key(upload.get_url() or upload.get_path() or "")

    def _mark_download_failure(self, upload, reason):
        self._download_failures[self._download_key(upload)] = str(reason)
        print(f"{Fore.YELLOW}Full Download failed for {upload.get_path()}: "
              f"{reason}{Style.RESET_ALL}")

    def _clear_download_failure(self, upload):
        self._download_failures.pop(self._download_key(upload), None)

    def handle_url_downloads(self):
        keep_downloaded_vids = self.keep_downloaded_vids.get()
        download_path = self.download_video_path.get()
        browser_cookies = browser_cookie_setting_value(
            self.remote_browser_cookies.get(),
            cookies_file=self.remote_cookies_file.get(),
        )

        # Full Download 的用户要的是"把影片留下来"，所以默认落在远程缓存根目录
        # 下的 video/ 子目录（随缓存一起定位/换盘，且 Clear Cache 不会删它），
        # 而不是系统 TEMP 用完即丢。勾了 Keep 且选了自定义目录才用它。
        download_path = str(download_path or "")
        use_custom = (keep_downloaded_vids
                      and download_path
                      and download_path != "No location selected!"
                      and os.path.isdir(download_path))
        if not use_custom:
            if (keep_downloaded_vids and download_path
                    and download_path != "No location selected!"):
                print(f"{Fore.YELLOW}Configured download directory missing: "
                      f"{download_path}")
            try:
                # 只在真的要写缓存目录时才创建：U 盘/移动盘没插时不该在这里炸，
                # 而且自定义目录可用时完全不需要碰缓存目录。
                cache_download_dir = self.remote_cache_store.video_download_dir()
            except OSError as exc:
                raise Exception(
                    f"Could not create the download folder "
                    f"({self.remote_cache_store.root}\\video): {exc}. "
                    f"Pick a Download Location in Settings, or fix the remote "
                    f"cache folder.") from exc
            download_path = str(cache_download_dir)
            print(f"{Fore.CYAN}Falling back to the cache folder: {download_path}"
                  f"{Style.RESET_ALL}")
        os.makedirs(download_path, exist_ok=True)

        print(f"{Fore.CYAN}Full Download saves complete media to: {download_path}"
              f"{Style.RESET_ALL}")
        print(f"{Fore.CYAN}Downloaded files are kept there and processed as local "
              f"files (no clip re-download); Clear Cache does not touch them."
              f"{Style.RESET_ALL}")

        indices_to_delete = []
        for i, video in enumerate(self.uploaded_videos):
            media_type = video.get_type()
            media_path = video.get_path()
            media_url = video.get_url()

            print(
                f"{Fore.GREEN}[{i + 1}/{len(self.uploaded_videos)}]{Style.RESET_ALL} Downloading {media_path}")

            if not video.get_is_url():
                print(f"{Fore.YELLOW}Not a URL, skipping...")
                continue

            # 任务边界（每个 URL 开始下载之前）：暂停在这里等待，取消优先。这一阶段
            # 一个单位就是一整支 VOD，所以这里是"暂停后不再开始下一个下载"的唯一位置；
            # 已经在下载的那个文件不会被打断（绝不在子进程运行时等待）。
            if pause_or_cancel(cancel_pending):
                raise InterruptedError("Operation cancelled by user.")

            if video.get_source() is None:
                try:
                    video.set_source(resolve_source(media_url, browser_cookies=browser_cookies))
                except Exception as exc:
                    reason, hint = classify_resolve_failure(exc)
                    detail = f"{reason}. {hint}".strip()
                    raise RuntimeError(
                        f"Could not resolve remote source {media_url}: {detail}") from exc

            source = video.get_source()
            generic = source_is_generic(source)
            identity = download_identity(source)
            # 1) 真重复：下载索引里已有同一 source（BV 号/视频 ID）且**同为视频/音频**
            #    的文件 → 直接复用。同名不同片（up 主常用同一个标题）不会被误判，
            #    音频模式留下的 .mp3 也不会被当成视频输入复用。
            recorded = lookup_downloaded_file(download_path, identity, media_type)
            if recorded:
                self.uploaded_videos[i].set_path(recorded)
                self.uploaded_videos[i].set_is_url(False)
                self._clear_download_failure(video)
                print(f"{Fore.GREEN}Already downloaded (same source): {recorded}"
                      f"{Style.RESET_ALL}")
                continue

            # 2) 目标文件名：标题被占用时先判断"是不是同一部影片"
            stem = sanitize_download_name(str(media_path))
            existing = media_file_for_stem(download_path, stem, media_type)
            if existing is not None:
                same = download_matches_source(existing, source)
                if same is True:
                    register_download(download_path, identity,
                                      os.path.basename(existing),
                                      media_type=media_type,
                                      title=str(media_path),
                                      duration=getattr(source, "duration", None))
                    self.uploaded_videos[i].set_path(existing)
                    self.uploaded_videos[i].set_is_url(False)
                    self._clear_download_failure(video)
                    print(f"{Fore.GREEN}Existing file matches this source "
                          f"(same duration); reusing: {existing}{Style.RESET_ALL}")
                    continue
                if same is None and generic:
                    # Generic sites are often unattended batches; a modal question would
                    # block the whole run. Keep both files (the existing one is not ours
                    # to overwrite) and use the next free name.
                    print(f"{Fore.CYAN}Existing file has no download record; saving this "
                          f"source under a new name.{Style.RESET_ALL}")
                elif same is None:
                    # 老文件（本功能之前下载的）没有索引记录、时长也测不出来：
                    # 交给用户决定，绝不静默覆盖或静默复用。弹窗必须在主线程
                    # （worker 线程直接碰 Tk 会和主线程轮询抢 Tcl 锁）。
                    answer = self._ask_choice_blocking(
                        "Media Already Exists",
                        (f"A file named '{os.path.basename(existing)}' already "
                         f"exists and has no download record.\n\n"
                         f"Yes = use it as this video\n"
                         f"No = download this video as a new file "
                         f"('{stem} (2)…')\n"
                         f"Cancel = skip this item"))
                    if answer is None:
                        print(f"{Fore.YELLOW}Skipped {media_path}.")
                        # 跳过的 URL 条目必须从列表里摘掉：留着它会在检测阶段
                        # 被当成"本地路径"处理，直接把整批运行打断。
                        indices_to_delete.append(i)
                        continue
                    if answer:
                        register_download(download_path, identity,
                                          os.path.basename(existing),
                                          media_type=media_type,
                                          title=str(media_path),
                                          duration=getattr(source, "duration", None))
                        self.uploaded_videos[i].set_path(existing)
                        self.uploaded_videos[i].set_is_url(False)
                        self._clear_download_failure(video)
                        print(f"{Fore.GREEN}Using existing download: {existing}"
                              f"{Style.RESET_ALL}")
                        continue
                stem = unique_download_stem(download_path, stem)
                print(f"{Fore.CYAN}Name already used by another video; saving as "
                      f"'{stem}'{Style.RESET_ALL}")

            if media_type == 'video':
                success, result = download_video(
                    media_url, stem, download_path, self.max_quality.get(), self.max_download_speed.get(), self.final_bar,
                    browser_cookies=browser_cookies,
                    concurrency=self.remote_audio_concurrency.get(),
                    chunk_size=self.remote_audio_chunk_size.get() * 1024 * 1024,
                    # Generic sites keep yt-dlp's resumable downloader: our parallel
                    # range transport cannot resume across attempts, which matters for
                    # multi-GB films.
                    allow_parallel=not generic)
                if success:
                    if result:
                        self.uploaded_videos[i].set_path(result)
                        self.uploaded_videos[i].set_is_url(False)
                        self._clear_download_failure(video)
                        register_download(download_path, identity,
                                          os.path.basename(result),
                                          media_type=media_type,
                                          title=str(media_path),
                                          duration=getattr(source, "duration", None))
                    elif generic:
                        self._mark_download_failure(
                            video, "no video track (this source is audio-only; "
                                   "use Audio mode) to process it")
                        print(f"{Fore.YELLOW}No video found; skipped for this run "
                              f"(try Audio mode).{Style.RESET_ALL}")
                    else:
                        indices_to_delete.append(i)
                        print(f"{Fore.YELLOW}No video found, skipping")
                elif generic:
                    self._mark_download_failure(video, result)
                    print(f"{Fore.YELLOW}Skipped this source for this run; the next "
                          f"Process retries it from its partial file.{Style.RESET_ALL}")
                else:
                    raise Exception(
                        f"Failed to download {media_path}: {result}\nPress 'Process' again and it should start from where you left off.")
            elif media_type == 'audio':
                success, result = download_audio(
                    media_url, stem, download_path, self.max_download_speed.get(), self.final_bar,
                    browser_cookies=browser_cookies,
                    concurrency=self.remote_audio_concurrency.get(),
                    chunk_size=self.remote_audio_chunk_size.get() * 1024 * 1024,
                    allow_parallel=not generic)
                if success and result:
                    self.uploaded_videos[i].set_path(result)
                    self.uploaded_videos[i].set_is_url(False)
                    self._clear_download_failure(video)
                    register_download(download_path, identity,
                                      os.path.basename(result),
                                      media_type=media_type,
                                      title=str(media_path),
                                      duration=getattr(source, "duration", None))
                elif success and generic:
                    self._mark_download_failure(video, "no audio track")
                    print(f"{Fore.YELLOW}No audio found; skipped for this run.")
                elif success:
                    indices_to_delete.append(i)
                    print(f"{Fore.YELLOW}No audio found, skipping")
                elif generic:
                    self._mark_download_failure(video, result)
                    print(f"{Fore.YELLOW}Skipped this source for this run; the next "
                          f"Process retries it from its partial file.{Style.RESET_ALL}")
                else:
                    raise Exception(
                        f"Failed to download {media_path}: {result}\nPress 'Process' again and it should start from where you left off.")

            print(f"{Fore.GREEN}Done!")

        for idx in reversed(indices_to_delete):
            del self.uploaded_videos[idx]
        if self._download_failures:
            print(f"{Fore.YELLOW}Full Download: {len(self._download_failures)} source(s) "
                  f"failed and stayed in the list; the next Process retries them "
                  f"(partial files are kept).{Style.RESET_ALL}")
        self.update_listbox()

    def process_videos(self):
        self.clear_transfer_progress()
        self.disable_objects()
        self._set_processing_stage("Starting")
        self.final_bar.reset_total_progress(1)
        cleanup_temp_children()

        # 注意：这里不要从 preferences.ini 重读设置。preset 只写控件、不写
        # preferences.ini，所以任何"开跑前重读一遍"都会把用户刚加载的 preset 或刚改的
        # 输出帧率冲掉（下拉框显示 60fps、实际按 auto 出片）。下面所有设置本来就一律
        # 从控件读，因此那种重读只有副作用。同理见 open_settings_modal()：Settings
        # 弹窗只回滚它自己拥有的字段，不碰主界面的选择。

        try:
            precision = self.precision.get()
            block_size = self.block_size.get()
            threshold = self.threshold.get()
            selected_model = os.path.join(self.models_dir, self.model.get())
            if not os.path.isfile(selected_model):
                available = [f for f in os.listdir(self.models_dir) if f.endswith('.onnx')]
                if not available:
                    raise Exception(f"No models found in directory {self.models_dir}")
                self.model.set(available[0])
                selected_model = os.path.join(self.models_dir, available[0])
            merge_clips = self.merge_clips.get()
            combine = self.combine_vids.get()
            normalize = self.normalize_audio.get()
            save_timestamps = self.save_txt.get()

            # Parse focus index from dropdown
            focus_idx = self.focus_idx.get()  # user-configurable sound class

            # Get model location if in a compiled app
            selected_model = get_bundle_filepath(selected_model)
            use_gpu = self.use_gpu.get()
            cache_store = prepare_remote_cache_store(self.remote_cache_store)
            shared_session = create_inference_session(selected_model, use_gpu=use_gpu)

            self.stdout_text["state"] = tk.NORMAL
            self.stdout_text.delete("1.0", tk.END)
            self.stdout_text["state"] = tk.DISABLED
            self.root.update_idletasks()
            log_shared_session_providers(shared_session)




            if not self.uploaded_videos:
                raise Exception("Please pick some videos to compile.")

            if not self.output_video_path.get() or self.output_video_path.get() == "No location selected!":
                raise Exception("Please specify an output location.")

            output_video_path = self.output_video_path.get()

            dict_list = []
            incomplete_failures = []
            # filename -> [(s,e)]：被排除的片段（Review 取消勾选 / Strict FP 丢弃），
            # 传给 compile_vid 防止 merge 桥接把已删片段带回成片
            excluded = {}

            if combine and os.path.exists(output_video_path):
                if not messagebox.askyesno("Confirm Overwrite",
                                           f"Output file \'{output_video_path}\' already exists and will be overwritten. Would you like to continue?"):
                    raise (Exception("Operation cancelled."))

            if not combine:
                for video in self.uploaded_videos:
                    video = video.get_path()
                    print(video)
                    temp = str(video.split('/')[-1]).rsplit('.', 1)
                    temp = '.'.join(temp[:-1])
                    temp = str(output_video_path + '/' + temp + "_comped.mp4")
                    if os.path.exists(temp):
                        if not messagebox.askyesno("Confirm Overwrite",
                                                   f"Output file \'{video}\' already exists and will be overwritten. Would you like to continue?"):
                            raise (Exception("Operation cancelled."))

            resolve_remote, audio_cache, full_download = remote_mode_actions(self.remote_mode.get())
            unsupported_generic = generic_sources_in_unsupported_mode(
                self.uploaded_videos, self.remote_mode.get())
            if unsupported_generic:
                listed = ", ".join(unsupported_generic[:5])
                if len(unsupported_generic) > 5:
                    listed += f" (+{len(unsupported_generic) - 5} more)"
                cookie_urls = [value for value in unsupported_generic
                               if known_platform_video_family(value)]
                if cookie_urls:
                    raise Exception(
                        "These Bilibili/YouTube/Twitch URLs were resolved through "
                        "yt-dlp's generic extractor, which usually means the video "
                        "needs a logged-in session (age, region, or login): "
                        f"{listed}. Configure Remote Browser Cookies (Firefox/Chrome/"
                        "Edge) or a cookies.txt file and add them again; switching "
                        "to Full Download would only download the generic fallback, "
                        "not the normal platform stream.")
                raise Exception(GENERIC_MODE_REJECTION.format(urls=listed))
            detection_size = detection_block_size(self.remote_mode.get(), block_size)
            if self.remote_mode.get() == "Remote Stream":
                print(f"Remote Stream block size: {detection_size}s")
            browser_cookies = browser_cookie_setting_value(
                self.remote_browser_cookies.get(),
                cookies_file=self.remote_cookies_file.get(),
            )
            preflight_failure = preflight_cookie_source(browser_cookies)
            if preflight_failure:
                print(f"{Fore.YELLOW}Cookie preflight warning: {preflight_failure}")
            max_height = convert_quality_str_to_int(self.max_quality.get())
            _resolve_limiter = ResolveLimiter()
            # 探测限流器独立于 resolve：CDN 探测是 FFmpeg 请求，可容忍更短
            # 间隔（1s），而 yt-dlp resolve 需要 2s 间隔防 412 限流。
            _probe_limiter = ResolveLimiter(min_interval=1.0)

            def _prepare_remote_source(value):
                """读前准备：只在检测缓存未命中、确实要读音频时才逐源挑选最快的音频 CDN
                候选并把 audio_url 钉死在读取前一刻；限流器照旧生效，防大批次触发限流。
                已有检测结果的源不会走到这里（见 sound_reader.get_timestamps 的
                prepare_source_func），因此不会再有"什么都不用做却先测一轮 CDN"的浪费。
                Audio Cache / Full Download 的输入是本地路径，直接跳过（见
                prepare_remote_audio_source 的类型守卫）。
                """
                prepare_remote_audio_source(value, _probe_limiter, log_func=print)

            refresh_func = LimitedRefresher(
                lambda source: refresh_remote_source(
                    source, browser_cookies=browser_cookies
                ),
                limiter=_resolve_limiter,
                retries=3,
                logger=print,
            )
            audio_cache_paths = {}
            # Remote Stream 模式的 re-verify 音频保留：检测读过的窗口音频留到 re-verify 用完
            # （键 = stable_source_id，见 RetainedHitAudio）。仅 Remote Stream，因为另外两种
            # 模式的检测输入本来就是本地文件/缓存，re-verify 直接复用那个文件。
            retained_audio = {}
            retained_audio_budget = RetainedAudioBudget()
            resolved_local_entries = []
            remote_entries = []
            remote_failures = []
            if any(x.get_is_url() for x in self.uploaded_videos) and full_download:
                self._set_processing_stage("Full Download")
                # 下载中的 Pause 会中止当前传输（.part 保留）而不是等到文件结束。
                # 等 Resume 后重新进入 handle_url_downloads：已完成的条目走下载索引，
                # 当前条目从 .part 续传；Cancel 仍然优先。
                while True:
                    try:
                        self.handle_url_downloads()
                        break
                    except PauseRequested:
                        if not wait_while_paused():
                            raise InterruptedError("Operation cancelled by user.")
            elif resolve_remote and not audio_cache:
                self._set_processing_stage("Resolving sources")
                resolved_local_entries, remote_entries = resolve_remote_uploads(
                    self.uploaded_videos, browser_cookies=browser_cookies,
                    max_height=max_height, limiter=_resolve_limiter, logger=print,
                    pause_ask=self._ask_throttle_pause,
                    pause_progress=self._throttle_pause_progress,
                    cancel_check=cancel_pending,
                )
            elif audio_cache:
                self._set_processing_stage("Resolving sources")
                resolved_local_entries, remote_entries = resolve_remote_uploads(
                    self.uploaded_videos, browser_cookies=browser_cookies,
                    max_height=max_height, limiter=_resolve_limiter, logger=print,
                    pause_ask=self._ask_throttle_pause,
                    pause_progress=self._throttle_pause_progress,
                    cancel_check=cancel_pending,
                )
                failed_remote_ids = set()
                _audio_probe_cooldown = ProbeCooldown()
                # staleness 刷新专用变体：跳过 refresh_remote_source 的内层候选
                # 探测（外层马上会探测，内层纯冗余且完全静默）。共享同一个
                # resolve 限流器与退避策略。
                _stale_refresh_func = LimitedRefresher(
                    lambda stale_source: refresh_remote_source(
                        stale_source, browser_cookies=browser_cookies,
                        probe_candidates=False,
                    ),
                    limiter=_resolve_limiter,
                    retries=3,
                    logger=print,
                )
                self._set_processing_stage("Audio Cache download")
                for cache_index, (upload, source) in enumerate(remote_entries):
                    try:
                        # 音频已缓存时不再逐个探测 CDN 候选：Audio Cache 大批次
                        # 每次运行都会对所有源做 3 格式 × 4 变体 = 12 次探测，
                        # 90 个源就是上千次请求，极易触发 bilibili CDN 限流
                        # （表现为 speed=unknown + 后续 compile 全 403）。
                        cached_audio_path = resolve_cached_audio(source, cache_store)
                        if cached_audio_path is not None:
                            audio_cache_paths[stable_source_id(source)] = str(cached_audio_path)
                            print(
                                f"Audio cache hit for "
                                f"{source.platform or 'unknown'}:{source.source_id or 'unknown'}: "
                                f"{Path(cached_audio_path).name}"
                            )
                            # 缓存命中不代表内容与线上流一致：抽查几处，漂移就报
                            # （Bilibili 实测缓存比流整体偏 3.25s，且会累积）。
                            _report_cached_audio_alignment(source, cached_audio_path,
                                                           cache_store, _probe_limiter)
                            continue
                        # 大批量解析在开跑前一次性完成：排到后面时签名 URL 可能
                        # 已过期（>30min），探测前先做与检测路径相同的过期检查，
                        # 避免尾部源整组 403。
                        resolved_at = getattr(source, "resolved_at", None)
                        if (resolved_at is None
                                or time.monotonic() - resolved_at > REMOTE_REFRESH_THRESHOLD):
                            _refresh_started = time.monotonic()
                            print(f"{Fore.CYAN}Refreshing stale remote source for "
                                  f"{get_source_display_name(source)}...")
                            try:
                                updated = _stale_refresh_func(source)
                                if isinstance(updated, MediaSource) and updated is not source:
                                    source.__dict__.update(updated.__dict__)
                                print(f"{Fore.CYAN}  Source refreshed in "
                                      f"{time.monotonic() - _refresh_started:.1f}s")
                            except Exception as exc:
                                print(f"{Fore.YELLOW}  Source refresh failed ({exc}); "
                                      f"using existing URL.")
                        # 即时进度样本：立刻把进度条切到当前源（Progress: --），
                        # 消除上一个文件 100% / ETA 00:00 的冻结假象；探测与
                        # 冷却期间用户也能看出程序在推进。每源恰好一条。
                        self._queue_transfer_progress(
                            format_transfer_progress(0.0, None, 0.0),
                            f"Audio Cache [{cache_index + 1}/{len(remote_entries)}] "
                            f"{get_source_display_name(source)}")
                        print(f"{Fore.CYAN}Probing CDN mirrors for "
                              f"{get_source_display_name(source)}...")
                        # 连续多个源的候选组探测全失败（403/超时）说明 CDN 正在
                        # 限流：下一个源探测前先冷却，让限流窗口过去。任何一次
                        # 探测成功即清零；不减少镜像覆盖，只是放慢节奏。
                        _audio_probe_cooldown.wait_if_needed(log_func=print)
                        try:
                            _probe_stats = {}
                            _probe_limiter.wait()
                            select_audio_candidate(source, log_func=print,
                                                   stats=_probe_stats,
                                                   sustained=True)
                        except Exception as exc:
                            print(f"{Fore.YELLOW}  Audio candidate probe skipped: {type(exc).__name__}")
                            _probe_stats = {}
                        _audio_probe_cooldown.observe(_probe_stats)
                        audio_cache_paths[stable_source_id(source)] = fetch_audio_cache(
                            source, cache_store, log_func=print, refresh_func=refresh_func,
                            prefetch_chunk_size=self.remote_audio_chunk_size.get() * 1024 * 1024,
                            prefetch_concurrency=self.remote_audio_concurrency.get(),
                            progress_callback=lambda sample, source=source, cache_index=cache_index:
                                self._queue_transfer_progress(
                                    sample,
                                    f"Audio Cache [{cache_index + 1}/{len(remote_entries)}] "
                                    f"{get_source_display_name(source)}",
                                ),
                        )
                        # 新缓存写入后节流刷新 size 显示（后台线程 → 主线程投递）
                        if hasattr(self, "_ui_queue"):
                            self._ui_queue.put((self._maybe_refresh_cache_size, ()))
                        # 刚下完也抽查一次：缓存与流若整体错位，检测出的时间戳
                        # 就会整体偏（clips 仍会被逐片重新对齐，但用户该知道）。
                        _report_cached_audio_alignment(
                            source, audio_cache_paths[stable_source_id(source)],
                            cache_store, _probe_limiter)
                    except InterruptedError:
                        # A cancel must stop the whole run, not be recorded as a
                        # per-source failure (the writer checks cancel_pending
                        # inside every range).
                        raise
                    except Exception as exc:
                        message = (
                            f"Could not cache audio for {get_source_display_name(source)}: {exc}"
                        )
                        remote_failures.append(message)
                        failed_remote_ids.add(stable_source_id(source))
                        print(f"{Fore.YELLOW}Remote VOD skipped: {message}")
                remote_entries = [
                    (upload, source) for upload, source in remote_entries
                    if stable_source_id(source) not in failed_remote_ids
                ]

                # 上一轮某些远程源检测失败（或整批只跑到一半被取消）：本次如果重新
                # 解析到了这些源且 detection cache 里有失败标记，就询问是否重试。
                if remote_entries:
                    previously_failed = []
                    for upload, source in remote_entries:
                        if source is None:
                            continue
                        try:
                            if cache_store.has_detection_failure(
                                    *_detection_cache_args(
                                        source, selected_model, precision,
                                        detection_block_size(self.remote_mode.get(), block_size, True),
                                        threshold, focus_idx,
                                    )):
                                previously_failed.append(source)
                        except Exception:
                            continue
                    if previously_failed:
                        # 全自动：以前失败过的源本次直接重试，不弹对话框问用户。以前这里问
                        # "Retry Failed Sources?"（是=重试 / 否=本次跳过），但本程序默认就是
                        # 全自动跑批，一个要用户当场做选择的模态框会卡住无人值守的批次；
                        # 而"静默跳过"又是这个标记当初要解决的问题。所以固定为重试：清掉标记
                        # 并把源名打进日志（用户要求：保留透明度，只是不需要他做选择），
                        # 成功路径会再清一次（见 _clear_detection_failure），因此同一个源不会
                        # 每次运行都被反复重试。
                        for source in previously_failed:
                            try:
                                cache_store.clear_detection_failure(
                                    *_detection_cache_args(
                                        source, selected_model, precision,
                                        detection_block_size(self.remote_mode.get(), block_size, True),
                                        threshold, focus_idx,
                                    )
                                )
                            except Exception:
                                pass
                        listed = ", ".join(get_source_display_name(source)
                                           for source in previously_failed[:8])
                        more = " ..." if len(previously_failed) > 8 else ""
                        print(f"{Fore.CYAN}Re-detecting {len(previously_failed)} remote "
                              f"source(s) that failed detection in a previous run: "
                              f"{listed}{more}")
                        print(f"{Fore.CYAN}  A source that failed part way keeps its finished "
                              f"blocks and continues from there. It is not analysed again; on "
                              f"the platforms that read one ordered stream its audio is read "
                              f"again up to that point (Bilibili fetches each block on its own, "
                              f"so there it is skipped).")


            res = ()
            if self.use_custom_resolution.get():
                res = (
                    self.custom_resolution_width_var.get(),
                    self.custom_resolution_height_var.get()
                )
            else:
                res = None

            padding = ()
            if self.use_custom_padding.get():
                padding = (
                    self.custom_padding_before.get(),
                    self.custom_padding_after.get()
                )
            else:
                padding = None

            self.clear_transfer_progress("Transfers complete; getting timestamps...")

            # --- Check for existing timestamps.txt ---
            # 候选与保存逻辑一致：设置里的路径最高优先，其次是 base 固定名；
            # 另外把 _reverified / _selected 两个派生文件也纳入候选——它们以前
            # 只写不读，导致"跳过检测重跑"静默丢掉 reverify 扩展与 Review 勾选，
            # 成片变短、切点生硬（测试者反馈）。多个候选时让用户选，不再需要
            # 手动重命名文件。
            _cfg_txt = self.output_text_path.get()
            base_txt = _resolve_txt_paths(output_video_path, _cfg_txt)
            # 派生文件名一律从 base 推导，所以 base 所在目录必须真实存在：配置里
            # 指向一个已被删除/换机的目录时，写入会静默失败（_write_timestamps_txt
            # 吞 OSError），ReviewDialog 的 open() 还会在 Tk 回调里抛异常 → 窗口
            # 永不关闭、worker 卡在 wait_window（回退到输出目录的旧行为）。
            _base_dir = os.path.dirname(base_txt) or "."
            if not os.path.isdir(_base_dir):
                _fallback_txt = os.path.join(
                    os.path.dirname(output_video_path), "timestamps.txt")
                print(f"{Fore.YELLOW}Timestamps folder does not exist "
                      f"({_base_dir}); falling back to {_fallback_txt}"
                      f"{Style.RESET_ALL}")
                base_txt = _fallback_txt
            _legacy_txt = []
            if os.path.isdir(output_video_path):
                _legacy_txt.append(os.path.join(output_video_path, "timestamps.txt"))
            else:
                _legacy_txt.append(os.path.join(os.path.dirname(output_video_path),
                                                "timestamps.txt"))
            # 同文件夹发现：两遍流程把 timestamps_reverified_selected.txt 放在影片
            # 旁边（或改名成 timestamps.txt）时，以前只有"配置的绝对路径 / 输出目录
            # 固定名"两个地方会去找，文件在影片目录里就永远读不到。现在把影片所在
            # 目录（以及输出目录、配置目录）里的 timestamps 家族 txt 一并列出来，
            # 只扫这些文件夹、只认这类文件名 —— 不做全盘搜索，避免串到别的项目。
            _media_paths = []
            for upload in getattr(self, "uploaded_videos", []) or []:
                try:
                    if upload.get_is_url():
                        continue
                    _media_paths.append(upload.get_path())
                except Exception:
                    continue
            _search_folders = timestamps_search_folders(
                output_video_path, base_txt, _media_paths)
            candidates = timestamps_load_candidates(base_txt, _cfg_txt, _legacy_txt,
                                                    folders=_search_folders)
            summaries = {c["path"]: timestamps_file_summary(c["path"])
                         for c in candidates}
            preference = self.timestamps_load_preference.get() or "ask"
            # "Fix Short Deliveries…" 选定的清单：这一轮直接加载它的片段，不再走
            # 候选/偏好逻辑，也不问 "Skip Detection"（用户已经明确选了它）。
            # 用完即清，避免下一轮悄悄复用上一轮的旧清单。
            forced = getattr(self, "_forced_short_timestamps", None)
            forced_used = False
            if forced:
                self._forced_short_timestamps = None
                if os.path.isfile(forced):
                    forced_used = True
                    print(f"{Fore.CYAN}Loading the short-delivery list: "
                          f"{forced}{Style.RESET_ALL}")
                else:
                    print(f"{Fore.YELLOW}The selected short-delivery file is gone; "
                          f"choosing a timestamps file normally: {forced}"
                          f"{Style.RESET_ALL}")
            if forced_used:
                txt_path = forced
            else:
                default_choice = pick_timestamps_candidate(candidates, preference,
                                                           summaries)
                txt_path = default_choice["path"] if default_choice else None
            if txt_path:
                auto_use = True if forced_used else self.skip_detection_auto.get()
                extra = ""
                if len(candidates) > 1 and not forced_used:
                    extra = (f"\n\n{len(candidates)} timestamp files were found "
                             f"in that folder; you can pick which one to load.")
                if auto_use or messagebox.askyesno(
                    "Skip Detection",
                    f"Found existing timestamps file:\n{txt_path}\n\nSkip AI detection and use saved timestamps directly?{extra}"
                ):
                    if (len(candidates) > 1 and not forced_used
                            and preference in ("ask", "newest")):
                        chosen = self._choose_timestamps_source(candidates, summaries)
                        if chosen:
                            txt_path = chosen
                    if len(candidates) > 1 and not forced_used:
                        _others = ", ".join(
                            os.path.basename(c["path"])
                            for c in candidates if c["path"] != txt_path)
                        if _others:
                            print(f"{Fore.CYAN}Other timestamp files present but not "
                                  f"loaded: {_others}{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}Loading timestamps from {txt_path}...")
                    with_videos, _ = _parse_timestamps_txt(txt_path)

                    # Build basename -> [paths] map (handle duplicates), plus the
                    # source-URL -> source map for entries that are still URLs. A downloaded
                    # Full Download entry is indexed by its path (see the helper's note).
                    remote_name_map, basename_map = _index_uploads_for_timestamp_match(
                        self.uploaded_videos)

                    dict_list = []
                    loaded = 0
                    for entry in with_videos:
                        if entry['filename'] in remote_name_map:
                            entry['filename'] = remote_name_map[entry['filename']]
                            dict_list.append(entry)
                            loaded += 1
                            continue
                        if not entry.get('filename'):
                            # 手编文件里"片段出现在任何标题之前"是允许的（parser 会
                            # 保留但 filename=None）：以前这里 basename(None) 抛
                            # TypeError，把整批加载打断，报错还看不出原因。
                            print(f"{Fore.YELLOW}  Skipping {len(entry.get('timestamps', []))} "
                                  f"clip(s) that appear before any media title in "
                                  f"{os.path.basename(txt_path)}.{Style.RESET_ALL}")
                            continue
                        base = os.path.basename(entry['filename'])
                        candidates = basename_map.get(base, [])
                        if len(candidates) == 1:
                            # Unique basename: direct match
                            entry['filename'] = candidates[0]
                            dict_list.append(entry)
                            loaded += 1
                        elif len(candidates) > 1:
                            # Duplicate basename: try exact path match first
                            entry_norm = os.path.normpath(entry['filename'])
                            matched = False
                            for c in candidates:
                                if os.path.normpath(c) == entry_norm:
                                    entry['filename'] = c
                                    dict_list.append(entry)
                                    loaded += 1
                                    matched = True
                                    break
                            if not matched:
                                # Fallback: use first candidate
                                print(f"{Fore.YELLOW}  Ambiguous: {base} (using first match)")
                                entry['filename'] = candidates[0]
                                dict_list.append(entry)
                                loaded += 1
                        else:
                            print(f"{Fore.YELLOW}  Not in list: {base}")

                    print(f"{Fore.GREEN}Loaded {loaded} of {len(with_videos)} video(s).")
                    if loaded == 0:
                        raise Exception("No videos from timestamps matched the current list.")
                    # 跳过检测这条路径也要做同一道"无画面区间"裁剪：否则
                    # timestamps_reverified.txt / timestamps_selected.txt 会写上
                    # materialize 马上要丢掉的片段，文件与实际编译内容不一致
                    #（和检测路径同一类偏差，测试者报的 231/115 就是它）。
                    dropped_no_footage = _drop_intervals_without_footage(
                        dict_list, self.is_video, padding)
                    if dropped_no_footage:
                        loaded = sum(1 for entry in dict_list if entry.get('timestamps'))
                    _list_remote = sum(
                        1 for v in self.uploaded_videos if v.get_source() is not None)
                    if _list_remote > loaded:
                        print(
                            f"{Fore.YELLOW}WARNING: {_list_remote - loaded} source(s) "
                            f"in the current list have no timestamp data in {txt_path}. "
                            f"They were likely skipped in the earlier run. If you want to recover "
                            f"them, cancel and re-run WITHOUT skipping detection, so the missed "
                            f"sources are re-detected.")

                    total_progress = ((4 if combine else 2) if self.is_video else (2 if combine else 1)) * (loaded + (1 if combine and loaded > 1 else 0)) * 100
                    self.final_bar.reset_total_progress(total_progress)

                    print(f"Compiling and writing to {output_video_path.split('/')[-1]}...")
                    if self.use_verify.get():
                        self._set_processing_stage("Verification")
                        print(f"{Fore.CYAN}Running verification scan...")
                        dict_list = _verify_and_expand(
                            dict_list, selected_model,
                            window=self.verify_window_var.get(),
                            focus_idx=focus_idx,
                            logger=self.final_bar,
                            threshold=threshold,
                            use_gpu=use_gpu, ort_session=shared_session,
                            cache_store=cache_store, refresh_func=refresh_func,
                            audio_cache_paths=audio_cache_paths,
                            retained_audio=retained_audio,
                            progress_callback=self._queue_transfer_progress)
                    # auto-deselect originals fully covered by new reverify clips
                    for entry in dict_list:
                        ts = entry.get('timestamps', [])
                        news = [t for t in ts if t.get('source') == 'new']
                        if not news:
                            continue
                        filtered = []
                        for t in ts:
                            if t.get('source') == 'original':
                                covered = any(g['start'] <= t['start'] and g['end'] >= t['end'] for g in news)
                                if covered:
                                    continue
                            filtered.append(t)
                        entry['timestamps'] = filtered
                    # Reverify 后写入固定的 timestamps_reverified.txt（保留 [new] 标记），
                    # 由 base 文件派生固定名，每次覆盖，不按影片名堆积。
                    # 仅在"勾了 reverify 且未勾 Review"时写：勾了 Review 时由
                    # ReviewDialog 写入 timestamps_selected.txt（仅勾选片段）。
                    if self.use_verify.get() and save_timestamps and not self.use_review.get():
                        reverified_path = _txt_suffixed_path(base_txt, "_reverified")
                        if _write_timestamps_txt(dict_list, reverified_path):
                            print(
                                f"{Fore.GREEN}Saved re-verified timestamps to {reverified_path}!")
                    pre_review = {source_key(e['filename']): [(t['start'], t['end']) for t in e.get('timestamps', [])]
                                  for e in dict_list}
                    if self.use_review.get():
                        self._set_processing_stage("Review")
                        dlg = ReviewDialog(self.root, dict_list, padding,
                                          output_video_path,
                                          use_verify=self.use_verify.get(),
                                          txt_path=base_txt,
                                          cache_store=cache_store)
                        if dlg.result is None:
                            print(f"{Fore.YELLOW}Review cancelled.")
                            self.reenable_disabled_objects()
                            return
                        if not dlg.result:
                            raise Exception("No segments selected after review.")
                        dict_list = dlg.result
                        for entry in dict_list:
                            fn = entry['filename']
                            sel = {(round(t['start'], 3), round(t['end'], 3)) for t in entry['timestamps']}
                            removed = [iv for iv in pre_review.get(source_key(fn), [])
                                       if (round(iv[0], 3), round(iv[1], 3)) not in sel]
                            if removed:
                                excluded.setdefault(source_key(fn), []).extend(removed)
                        _save_selected_txt(dict_list, base_txt)
                    ensure_temp_dir()
                    remote_temp = tempfile.mkdtemp(dir=TEMP_DIR, prefix='remote-compile-')
                    remote_failures = []
                    # 下载开始前预检磁盘：大批次会把所有远程片段写进 TEMP，
                    # 磁盘不足时中间失败（Errno 28）会拖垮整个 compile。提前报错更清晰。
                    # 全本地批次（如 Full Download 下载完的影片）不下载任何片段，
                    # 不做这个预检（否则会用远程片段的估算量误报磁盘不足）。
                    if any(isinstance(entry.get('filename'), MediaSource)
                           for entry in dict_list):
                        check_compile_disk_space(
                            remote_temp,
                            _total_clip_seconds(dict_list, padding),
                            convert_quality_str_to_int(self.max_quality.get()))
                    # 刷新由 materialize 负责：每个源的签名 URL 在它第一个 clip
                    # 开始下载之前刷一次（ensure_source_fresh）。检测可能已耗时
                    # 数小时，所以"开跑前统一刷一遍"会让排到后面的源又变过期。
                    try:
                        self._set_processing_stage("Preparing clips")
                        self.clear_transfer_progress("Preparing remote clips...")
                        remote_failure_records = []
                        compile_entries = []
                        compile_entries = materialize_remote_entries(
                            dict_list, remote_temp, cache_store=cache_store, padding=padding,
                            is_video=self.is_video, failures=remote_failures,
                            refresh_func=refresh_func,
                            progress_callback=self._show_remote_clip_progress,
                            max_parallel=self.remote_download_concurrency.get(),
                            failure_records=remote_failure_records,
                            placement_reference=_placement_reference_mode(
                                self.remote_mode.get()))
                        for line in _summarize_remote_failures(remote_failures):
                            print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")
                        _short = short_delivery_records()
                        if _short:
                            print(f"{Fore.YELLOW}{len(_short)} clip(s) were delivered "
                                  f"shorter than requested and end early (the CDN sent "
                                  f"less than the requested window)."
                                  f"{Style.RESET_ALL}")
                        _low = low_quality_records()
                        if _low:
                            _names = ", ".join(item["name"] for item in _low[:5])
                            _more = "" if len(_low) <= 5 else f" (+{len(_low) - 5} more)"
                            print(f"{Fore.CYAN}{len(_low)} source(s) only offer a "
                                  f"lower quality stream than the usual 1080p/720p "
                                  f"(their best stream is what was fetched; this is a "
                                  f"source limitation, not a fetch downgrade): "
                                  f"{_names}{_more}{Style.RESET_ALL}")
                        for line in _summarize_placement(placement_records()):
                            print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")
                        skipped_report = _write_skipped_report(
                            remote_failure_records, output_video_path, _short)
                        if skipped_report:
                            print(f"{Fore.CYAN}Skipped-clips report: {skipped_report}{Style.RESET_ALL}")
                        # 一轮完全没有短交付（且这一轮没有失败）时删掉上一轮的旧清单，
                        # 否则 Review 会继续按旧数据把这些片段标成 Short。纯本地批次不动它。
                        _has_remote = any(isinstance(entry.get("filename"), MediaSource)
                                           for entry in dict_list)
                        short_list = _write_short_deliveries_txt(
                            _short, base_txt,
                            remove_when_empty=(_has_remote and not remote_failure_records))
                        if short_list:
                            print(f"{Fore.CYAN}Short-delivery timestamps (importable): "
                                  f"{short_list}{Style.RESET_ALL}")
                        if not compile_entries:
                            raise RuntimeError("No compile-ready VOD results remain after remote fetch failures.")
                        self.clear_transfer_progress("Starting compile...")
                        self._set_processing_stage("Compile")
                        compile_vid(compile_entries, output_video_path, merge_clips,
                                    combine, res, self.final_bar, normalize,
                                    self.is_video, None, excluded=excluded,
                                    progress_callback=lambda sample: self._queue_transfer_progress(
                                        sample, "Compile"),
                                    batch_size=self.merge_batch_size.get(),
                    upscale_sharpen=self.upscale_sharpen.get(),
                    max_parallel=self.merge_parallel.get(),
                    clip_parallel=self.clip_parallel.get(),
                    integrity_parallel=self.integrity_parallel.get(),
                    verify_clips=self.verify_clips.get(),
                    scratch_dir=self.merge_scratch_dir.get(),
                    output_fps=output_fps_choice(self.output_frame_rate.get()))
                    except Exception as exc:
                        raise Exception(f"{_compile_failure_label(compile_entries)}: {exc}") from exc
                    finally:
                        shutil.rmtree(remote_temp, ignore_errors=True)
                    if remote_failures:
                        print(f"{Fore.YELLOW}Skipped {len(remote_failures)} remote clip(s); "
                              f"see the Remote fetch summary above for which VODs are missing.{Style.RESET_ALL}")
                    print(f"{Fore.GREEN}Wrote final video to {output_video_path.split('/')[-1]}.")
                    messagebox.showinfo("Info", f"Video(s) exported to {output_video_path}. Enjoy!")
                    print(f"{Fore.GREEN}SUCCESS!")
                    self.reenable_disabled_objects()
                    return

            try:
                vids_with_clips = 0
                self.final_bar.reset_total_progress(
                    (len(self.uploaded_videos) * 100 * 2))

                if resolve_remote:
                    processing_uploads = processing_uploads_for_batch(
                        self.uploaded_videos, resolved_local_entries, remote_entries)
                elif full_download and self._download_failures:
                    processing_uploads = [
                        upload for upload in self.uploaded_videos
                        if self._download_key(upload) not in self._download_failures
                    ]
                    skipped_failed = len(self.uploaded_videos) - len(processing_uploads)
                    if skipped_failed:
                        print(f"{Fore.YELLOW}Skipping {skipped_failed} source(s) whose "
                              f"Full Download failed; they stay in the list and the "
                              f"next Process retries them.{Style.RESET_ALL}")
                else:
                    processing_uploads = list(self.uploaded_videos)
                def run_detection(upload, i):
                    """Run detection for one upload; returns True on success."""
                    nonlocal vids_with_clips
                    self._set_processing_stage("Detection")
                    # 任务边界（按源）：暂停在这里等待，取消优先。检测内部的按块暂停
                    # 在 sound_reader 的块循环里，粒度约一块音频。
                    if pause_or_cancel(cancel_pending):
                        raise InterruptedError("Detection cancelled by user.")
                    input_video_path = remote_detection_input(
                        upload, self.remote_mode.get(), audio_cache_paths
                    )
                    if input_video_path is None:
                        # 缓存条目丢失（损坏重下失败）：报失败并跳过这个源，
                        # 绝不能拿 None 继续走检测（见 remote_detection_input）。
                        report_missing_detection_input(
                            upload, audio_cache, incomplete_failures)
                        return False
                    current_block_size = detection_block_size(
                        self.remote_mode.get(), block_size,
                        isinstance(input_video_path, MediaSource),
                    )
                    print(
                        f"{Fore.GREEN}[{i + 1}/{len(processing_uploads)}]{Style.RESET_ALL} Getting timestamps for "
                        f"{get_source_display_name(input_video_path)}")
                    if isinstance(input_video_path, MediaSource):
                        # 超大批次在开头一次性解析所有 URL，排到后面的源可能早已过期：
                        # 检测前若解析已超阈值则重新 resolve 一次新鲜 URL。
                        source_resolved_at = getattr(input_video_path, "resolved_at", None)
                        if (source_resolved_at is not None
                                and time.monotonic() - source_resolved_at > REMOTE_REFRESH_THRESHOLD):
                            print(
                                f"{Fore.CYAN}Refreshing stale remote source for "
                                f"{get_source_display_name(input_video_path)}...")
                            try:
                                updated = refresh_func(input_video_path)
                                if isinstance(updated, MediaSource) and updated is not input_video_path:
                                    input_video_path.__dict__.update(updated.__dict__)
                            except Exception as exc:
                                print(f"{Fore.YELLOW}  Source refresh failed ({exc}); using existing URL.")
                        # 逐源选择 audio candidate 的探测**不再在这里**无条件执行：它现在
                        # 由 get_timestamps 在"两个检测缓存都没命中、确实要读音频"时回调
                        # prepare_source_func，于是已有检测结果的源完全不做这项网络探测
                        # （见 prepare_source_func 的说明）。限流器仍在回调里生效。
                    retain_hits = None
                    if (self.use_verify.get()
                            and self.remote_mode.get() == "Remote Stream"
                            and isinstance(input_video_path, MediaSource)):
                        # 检测本来就要把整条音轨读一遍；顺手留下 re-verify 稍后要扫的那几个
                        # 小窗口，收尾时就不用为每个 clip 再下载一次。
                        retain_key = stable_source_id(input_video_path)
                        _dispose_retained_audio(retained_audio.pop(retain_key, None))
                        try:
                            retain_window = float(self.verify_window_var.get())
                        except Exception:                       # noqa: BLE001
                            retain_window = 5.0
                        ensure_temp_dir()
                        try:
                            retain_hits = RetainedHitAudio(
                                TEMP_DIR, retain_window,
                                budget=retained_audio_budget)
                        except OSError as exc:
                            # 保不住音频不是错误：re-verify 会照旧下载那几个窗口。
                            print(f"{Fore.YELLOW}  Could not keep the detection audio for "
                                  f"re-verify ({exc}); those windows will be downloaded "
                                  f"again.{Style.RESET_ALL}")
                            retain_hits = None
                        if retain_hits is not None:
                            retained_audio[retain_key] = retain_hits
                    # Local inputs still know which source they came from. Hand that to
                    # get_timestamps so Audio Cache / Full Download get a disk checkpoint
                    # and a result cache keyed by source + kind + settings, exactly like a
                    # Remote Stream source (but never sharing its key).
                    local_cache_identity = None
                    local_cache_kind = None
                    if not isinstance(input_video_path, MediaSource):
                        local_cache_identity = upload.get_source()
                        if local_cache_identity is not None:
                            local_cache_kind = "download" if full_download else "audio-cache"
                    progress_prefix = (
                        "Remote Stream"
                        if isinstance(input_video_path, MediaSource)
                        else ("Full Download" if full_download else "Audio Cache")
                    )
                    try:
                        timestamps, used_existing_data = get_timestamps(
                            input_video_path, precision, current_block_size, threshold, focus_idx, selected_model, self.final_bar,
                            use_gpu=use_gpu, ort_session=shared_session, cache_store=cache_store,
                            refresh_func=refresh_func,
                            prefetch_chunk_size=self.remote_audio_chunk_size.get() * 1024 * 1024,
                            prefetch_concurrency=self.remote_audio_concurrency.get(),
                            prepare_source_func=_prepare_remote_source,
                            select_candidate_func=(
                                lambda source: select_audio_candidate(
                                    source, log_func=print, sustained=True)
                                if isinstance(source, MediaSource) else None
                            ),
                            progress_callback=lambda sample, upload=upload, i=i:
                                self._queue_transfer_progress(
                                    sample,
                                    f"{progress_prefix} [{i + 1}/{len(processing_uploads)}] "
                                    f"{get_source_display_name(upload)}",
                                ),
                            retain_audio=retain_hits,
                            cache_identity=local_cache_identity,
                            cache_kind=local_cache_kind,
                        )
                    except RemoteAudioIncompleteError as exc:
                        failure = f"{get_source_display_name(input_video_path)}: {exc}"
                        incomplete_failures.append(failure)
                        print(f"{Fore.YELLOW}Remote VOD skipped: {failure}")
                        _mark_detection_failure(cache_store, input_video_path,
                                                 precision, current_block_size, threshold,
                                                 focus_idx, selected_model, str(exc))
                        return False
                    except RemoteAudioStallError as exc:
                        failure = f"{get_source_display_name(input_video_path)}: {exc}"
                        incomplete_failures.append(failure)
                        print(f"{Fore.YELLOW}Remote VOD skipped (stalled): {failure}")
                        _mark_detection_failure(cache_store, input_video_path,
                                                 precision, current_block_size, threshold,
                                                 focus_idx, selected_model, str(exc))
                        return False
                    except InterruptedError:
                        # 取消（含"暂停后被取消"）必须冒泡：被下面的宽泛 except 吞掉
                        # 会把这个源记成"失败"、写进检测失败缓存，还会让整批继续跑下去。
                        raise
                    except Exception as exc:
                        if isinstance(input_video_path, MediaSource):
                            failure = f"{get_source_display_name(input_video_path)}: {exc}"
                            incomplete_failures.append(failure)
                            print(f"{Fore.YELLOW}Remote VOD skipped: {failure}")
                            _mark_detection_failure(cache_store, input_video_path,
                                                     precision, current_block_size, threshold,
                                                     focus_idx, selected_model, str(exc))
                            return False
                        if audio_cache and upload.get_is_url():
                            # Audio Cache 模式的检测输入是本地缓存 m4a：文件损坏
                            # 会导致检测异常。删除损坏缓存、记录失败，并立即重新
                            # 下载一次再检测，避免整个程序崩溃退出、已检测结果丢失。
                            failure = f"{get_source_display_name(upload)}: {exc}"
                            incomplete_failures.append(failure)
                            print(f"{Fore.YELLOW}Audio cache corrupt for {failure}; "
                                  f"re-downloading once and retrying.")
                            _handle_corrupt_audio_cache(
                                cache_store, upload, audio_cache_paths,
                                precision, current_block_size, threshold,
                                focus_idx, selected_model, str(exc))
                            try:
                                retried_input = _retry_audio_cache_detection(
                                    upload, audio_cache_paths, cache_store,
                                    refresh_func, self.remote_audio_chunk_size.get(),
                                    self.remote_audio_concurrency.get())
                            except Exception as retry_exc:
                                print(f"{Fore.YELLOW}  Audio cache re-download failed: {retry_exc}")
                                return False
                            if retried_input is None:
                                return False
                            input_video_path = retried_input
                            # 重下后的文件仍可能损坏（下载再次中断）：重测也必须
                            # 捕获异常，重下后仍失败则跳过该源，绝不让程序崩溃。
                            try:
                                timestamps, used_existing_data = get_timestamps(
                                    input_video_path, precision, current_block_size,
                                    threshold, focus_idx, selected_model, self.final_bar,
                                    use_gpu=use_gpu, ort_session=shared_session,
                                    cache_store=cache_store, refresh_func=refresh_func,
                                    prefetch_chunk_size=self.remote_audio_chunk_size.get() * 1024 * 1024,
                                    prefetch_concurrency=self.remote_audio_concurrency.get(),
                                    progress_callback=lambda sample, upload=upload, i=i:
                                        self._queue_transfer_progress(
                                            sample,
                                            f"{progress_prefix} [{i + 1}/{len(processing_uploads)}] "
                                            f"{get_source_display_name(upload)}",
                                        ),
                                    cache_identity=local_cache_identity,
                                    cache_kind=local_cache_kind,
                                )
                            except InterruptedError:
                                raise       # 取消同样不能被当成"重下后仍失败"
                            except Exception as retry_detect_exc:
                                print(f"{Fore.YELLOW}  Audio cache re-detect failed after re-download: "
                                      f"{retry_detect_exc}")
                                return False
                            # 走成功路径的收尾（strict FP / dict_list / cache 清除）
                        else:
                            raise
                    timestamps = {'filename': timestamps['filename'],
                                  'timestamps': [dict(t) for t in timestamps['timestamps']]}
                    source_for_result = upload.get_source() if audio_cache and upload.get_is_url() else input_video_path
                    if isinstance(source_for_result, MediaSource):
                        timestamps = preserve_remote_result(timestamps, source_for_result)
                    if self.use_strict_fp.get():
                        before = len(timestamps['timestamps'])
                        dropped_ts = [t for t in timestamps['timestamps'] if t.get('suspect')]
                        if dropped_ts:
                            excluded.setdefault(source_key(timestamps['filename']), []).extend(
                                (t['start'], t['end']) for t in dropped_ts)
                        timestamps['timestamps'] = [
                            t for t in timestamps['timestamps'] if not t.get('suspect')]
                        dropped = before - len(timestamps['timestamps'])
                        if dropped:
                            print(f"{Fore.CYAN}Strict FP filter: dropped {dropped} suspect clip(s).")
                    dict_list.append(timestamps)
                    # 必须用 source_for_result（写入标记时用的同一身份）：Audio Cache
                    # 检测跑在本地缓存 m4a 上，标记却是按 MediaSource 写的，只看
                    # input_video_path 永远清不掉（见 _clear_detection_failure）。
                    _clear_detection_failure(cache_store, source_for_result, precision,
                                             current_block_size, threshold, focus_idx,
                                             selected_model)
                    if used_existing_data: print(f"{Fore.GREEN}Using existing timestamp data from previous run.")
                    num_found = len(timestamps['timestamps'])
                    if num_found > 1:
                        print(
                            f"{Fore.GREEN}Found {len(timestamps['timestamps'])} clips.")
                        vids_with_clips += 1
                    elif num_found == 1:
                        print(
                            f"{Fore.GREEN}Found 1 clip.")
                        vids_with_clips += 1
                    else:
                        print(
                            f"{Fore.YELLOW}Could not find any clips.")
                    return True

                failed_uploads = []
                detection_timings = []
                for i, upload in enumerate(processing_uploads):
                    t0 = time.monotonic()
                    ok = run_detection(upload, i)
                    if ok:
                        detection_timings.append(time.monotonic() - t0)
                        eta = format_detection_eta(
                            len(detection_timings), len(processing_uploads),
                            detection_timings)
                        if eta:
                            print(f"{Fore.CYAN}[{i + 1}/{len(processing_uploads)}] "
                                  f"{eta}{Style.RESET_ALL}")
                    if not ok and upload.get_is_url():
                        failed_uploads.append(upload)

                # 网络中断耐心循环：断网时所有网络调用立即失败（RST 无等待），
                # 旧的单次 10s 重试撞上持续几十秒的断网会烧穿整批。现在按
                # (10,30,60,120,300)s 阶梯等待 + 平台连通性探针，探测通过才重试
                # 失败集；取消随时可中断；永久性失败（VOD 已删等）不受益但也
                # 只是 bounded 的重试，最终仍走 skipped 报告。
                if failed_uploads:
                    def _patience_wait(seconds):
                        print(
                            f"{Fore.CYAN}Network appears unreachable — waiting "
                            f"{seconds}s before retrying {len(failed_uploads)} failed "
                            f"remote source(s)...{Style.RESET_ALL}")
                        return _cancellable_wait(seconds)

                    still_failed, recovered_n = _outage_retry_cycles(
                        failed_uploads, run_detection,
                        probe_ok=lambda: network_probe_ok(
                            _probe_hosts_for(failed_uploads)),
                        wait_fn=_patience_wait,
                        index_base=len(processing_uploads))
                    if recovered_n:
                        print(
                            f"{Fore.GREEN}Network patience recovered {recovered_n} "
                            f"previously failed source(s); remaining failures listed "
                            f"below.{Style.RESET_ALL}")
                    if still_failed:
                        print(
                            f"{Fore.YELLOW}Skipped {len(still_failed)} remote source(s) "
                            f"after all network patience cycles; see the skipped VOD list "
                            f"above.{Style.RESET_ALL}")

                if incomplete_failures:
                    print(
                        f"{Fore.YELLOW}{len(incomplete_failures)} remote VOD(s) were skipped:"
                    )
                    for failure in incomplete_failures:
                        print(f"{Fore.YELLOW}  - {failure}")

                if not dict_list:
                    raise Exception(
                        "No timestamps found for any input media. "
                        "Every remote source failed to resolve/detect (see the skipped VOD list above)."
                    )

                # 写 timestamps.txt / Reverify / Review 之前统一裁剪掉"没有画面"的
                # 区间：必须和 materialize 用同一套规则（含 padding），否则文件里的
                # 片段数、日志里的 "Found N clips" 和实际准备数会互相对不上。
                dropped_no_footage = _drop_intervals_without_footage(
                    dict_list, self.is_video, padding)
                if dropped_no_footage:
                    vids_with_clips = sum(
                        1 for entry in dict_list if entry.get('timestamps'))

                # Set values for progress bar
                # If saving individually, or there is only one video
                if not combine or vids_with_clips == 1:
                    if self.is_video:
                        total_progress = 4 * vids_with_clips * 100
                    else:
                        total_progress = 2 * vids_with_clips * 100

                    self.final_bar.reset_total_progress(total_progress)
                else:
                    if self.is_video:
                        total_progress = 4 * (vids_with_clips + 1) * 100
                    else:
                        total_progress = 2 * (vids_with_clips + 1) * 100

                self.final_bar.reset_total_progress(total_progress)

                # Save txt file with timestamp info (detection results)
                if save_timestamps:
                    try:
                        txt_path = _resolve_txt_paths(
                            output_video_path, self.output_text_path.get())
                        # 防御：如果保存路径的目录不存在（比如从别的 PC 继承的配置），回退
                        txt_dir = os.path.dirname(txt_path) or '.'
                        if not os.path.isdir(txt_dir):
                            print(f"{Fore.YELLOW}Configured output directory missing: {txt_dir}")
                            print(f"{Fore.YELLOW}Falling back to output video location.")
                            txt_path = os.path.join(os.path.dirname(output_video_path), "timestamps.txt")

                        if _write_timestamps_txt(dict_list, txt_path):
                            print(
                                f"{Fore.GREEN}Saved timestamps to {txt_path}!")
                    except Exception:
                        raise

                # --- re-verify and/or review before final compile ---
                if self.use_verify.get():
                    self._set_processing_stage("Verification")
                    print(f"{Fore.CYAN}Running verification scan...")
                    dict_list = _verify_and_expand(
                        dict_list, selected_model,
                        window=self.verify_window_var.get(),
                        focus_idx=focus_idx,
                        logger=self.final_bar,
                        threshold=threshold,
                        use_gpu=use_gpu, ort_session=shared_session,
                        cache_store=cache_store, refresh_func=refresh_func,
                        audio_cache_paths=audio_cache_paths,
                        retained_audio=retained_audio,
                        progress_callback=self._queue_transfer_progress)
                # auto-deselect originals fully covered by new reverify clips
                for entry in dict_list:
                    ts = entry.get('timestamps', [])
                    news = [t for t in ts if t.get('source') == 'new']
                    if not news:
                        continue
                    filtered = []
                    for t in ts:
                        if t.get('source') == 'original':
                            covered = any(g['start'] <= t['start'] and g['end'] >= t['end'] for g in news)
                            if covered:
                                continue
                        filtered.append(t)
                    entry['timestamps'] = filtered
                # Reverify 后写入固定的 timestamps_reverified.txt（保留 [new] 标记），
                # 由 base 文件派生固定名，每次覆盖。仅在"勾了 reverify 且未勾
                # Review"时写：勾了 Review 时由 ReviewDialog 写入
                # timestamps_selected.txt（仅勾选片段）。
                if self.use_verify.get() and save_timestamps and not self.use_review.get():
                    # 派生文件名一律从 base 推导（不是从"这次读了哪个文件"），
                    # 否则读了 _reverified 会写出 _reverified_reverified.txt。
                    reverified_path = _txt_suffixed_path(base_txt, "_reverified")
                    if _write_timestamps_txt(dict_list, reverified_path):
                        print(
                            f"{Fore.GREEN}Saved re-verified timestamps to {reverified_path}!")
                pre_review = {source_key(e['filename']): [(t['start'], t['end']) for t in e.get('timestamps', [])]
                              for e in dict_list}
                if self.use_review.get():
                    self._set_processing_stage("Review")
                    dlg = ReviewDialog(self.root, dict_list, padding,
                                      output_video_path,
                                      use_verify=self.use_verify.get(),
                                      txt_path=base_txt,
                                      cache_store=cache_store)
                    if dlg.result is None:
                        print(f"{Fore.YELLOW}Review cancelled.")
                        self.reenable_disabled_objects()
                        return
                    if not dlg.result:
                        raise Exception("No segments selected after review.")
                    dict_list = dlg.result
                    for entry in dict_list:
                        fn = entry['filename']
                        sel = {(round(t['start'], 3), round(t['end'], 3)) for t in entry['timestamps']}
                        removed = [iv for iv in pre_review.get(source_key(fn), [])
                                   if (round(iv[0], 3), round(iv[1], 3)) not in sel]
                        if removed:
                            excluded.setdefault(source_key(fn), []).extend(removed)
                    # 保存固定名 timestamps_selected.txt（仅勾选的片段）
                    _save_selected_txt(dict_list, base_txt)

                print(
                    f"Compiling and writing to {output_video_path.split('/')[-1]}...")
                ensure_temp_dir()
                remote_temp = tempfile.mkdtemp(dir=TEMP_DIR, prefix='remote-compile-')
                remote_failures = []
                # 下载开始前预检磁盘（与上一 compile 路径一致）；全本地批次跳过
                # （Full Download 下载完的影片不产生远程片段下载）。
                if any(isinstance(entry.get('filename'), MediaSource)
                       for entry in dict_list):
                    check_compile_disk_space(
                        remote_temp,
                        _total_clip_seconds(dict_list, padding),
                        convert_quality_str_to_int(self.max_quality.get()))
                # 刷新由 materialize 负责：每个源的签名 URL 在它第一个 clip
                # 开始下载之前刷一次（ensure_source_fresh）——检测可能耗时数小时，
                # "开跑前统一刷"会让尾部源轮到自己时 URL 又过期（403）。
                try:
                    self._set_processing_stage("Preparing clips")
                    self.clear_transfer_progress("Preparing remote clips...")
                    remote_failure_records = []
                    compile_entries = []
                    compile_entries = materialize_remote_entries(
                            dict_list, remote_temp, cache_store=cache_store, padding=padding,
                            is_video=self.is_video, failures=remote_failures,
                            refresh_func=refresh_func,
                            progress_callback=self._show_remote_clip_progress,
                            max_parallel=self.remote_download_concurrency.get(),
                            failure_records=remote_failure_records,
                            placement_reference=_placement_reference_mode(
                                self.remote_mode.get()))
                    for line in _summarize_remote_failures(remote_failures):
                        print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")
                    _short = short_delivery_records()
                    if _short:
                        print(f"{Fore.YELLOW}{len(_short)} clip(s) were delivered "
                              f"shorter than requested and end early (the CDN sent "
                              f"less than the requested window).{Style.RESET_ALL}")
                    _low = low_quality_records()
                    if _low:
                        _names = ", ".join(item["name"] for item in _low[:5])
                        _more = "" if len(_low) <= 5 else f" (+{len(_low) - 5} more)"
                        print(f"{Fore.CYAN}{len(_low)} source(s) only offer a lower "
                              f"quality stream than the usual 1080p/720p (their best "
                              f"stream is what was fetched; this is a source "
                              f"limitation, not a fetch downgrade): "
                              f"{_names}{_more}{Style.RESET_ALL}")
                    for line in _summarize_placement(placement_records()):
                        print(f"{Fore.YELLOW}{line}{Style.RESET_ALL}")
                    skipped_report = _write_skipped_report(
                        remote_failure_records, output_video_path, _short)
                    if skipped_report:
                        print(f"{Fore.CYAN}Skipped-clips report: {skipped_report}{Style.RESET_ALL}")
                    # 一轮完全没有短交付（且这一轮没有失败）时删掉上一轮的旧清单，
                    # 否则 Review 会继续按旧数据把这些片段标成 Short。纯本地批次不动它。
                    _has_remote = any(isinstance(entry.get("filename"), MediaSource)
                                       for entry in dict_list)
                    short_list = _write_short_deliveries_txt(
                        _short, base_txt,
                        remove_when_empty=(_has_remote and not remote_failure_records))
                    if short_list:
                        print(f"{Fore.CYAN}Short-delivery timestamps (importable): "
                              f"{short_list}{Style.RESET_ALL}")
                    if not compile_entries:
                        raise RuntimeError("No compile-ready VOD results remain after remote fetch failures.")
                    self.clear_transfer_progress("Starting compile...")
                    self._set_processing_stage("Compile")
                    compile_vid(compile_entries, output_video_path, merge_clips,
                                combine, res, self.final_bar, normalize,
                                self.is_video, None, excluded=excluded,
                                progress_callback=lambda sample: self._queue_transfer_progress(
                                    sample, "Compile"),
                                batch_size=self.merge_batch_size.get(),
                    upscale_sharpen=self.upscale_sharpen.get(),
                    max_parallel=self.merge_parallel.get(),
                    clip_parallel=self.clip_parallel.get(),
                    integrity_parallel=self.integrity_parallel.get(),
                    verify_clips=self.verify_clips.get(),
                    scratch_dir=self.merge_scratch_dir.get(),
                    output_fps=output_fps_choice(self.output_frame_rate.get()))
                except Exception as exc:
                    raise Exception(f"{_compile_failure_label(compile_entries)}: {exc}") from exc
                finally:
                    shutil.rmtree(remote_temp, ignore_errors=True)
                if remote_failures:
                    print(f"{Fore.YELLOW}Skipped {len(remote_failures)} remote clip(s); "
                          f"see the Remote fetch summary above for which VODs are missing.{Style.RESET_ALL}")
                print(
                    f"{Fore.GREEN}Wrote final video to {output_video_path.split('/')[-1]}.")
                messagebox.showinfo(
                    "Info", f"Video(s) exported to {output_video_path}. Enjoy!")
            except Exception as e:
                raise Exception(
                    "Encountered error during video processing: " + str(e))

            print(f"{Fore.GREEN}SUCCESS!")

            try:
                cleanup_temp_children()
            except:
                # Sometimes deleting the temp dir can fail
                # OSes will auto-delete this directory anyway
                # so this isn't a huge problem
                pass

            if not self.keep_downloaded_vids.get():
                self.remove_urls_from_list()

            self.root.update_idletasks()
            self._set_processing_stage("")
            self.clear_transfer_progress("Completed")
            self.reenable_disabled_objects()

        except Exception as e:
            if cancel_pending() or isinstance(e, InterruptedError):
                # 用户取消：不弹错误框，静默收尾
                cleanup_temp_children()
                self.clear_transfer_progress("Cancelled")
                self.reenable_disabled_objects()
                return
            messagebox.showerror("Error", e)
            print(f"\n{Fore.RED}FAILURE: " + str(e))
            cleanup_temp_children()
            self.clear_transfer_progress("Failed")
            self.reenable_disabled_objects()
            return


class StdoutRedirector:

    def __init__(self, text_widget, root):
        self.text_widget = text_widget
        self.root = root
        self.queue = queue.Queue()
        self.text_widget["state"] = tk.DISABLED
        self.root.after(100, self._poll)

    def write(self, text):
        self.queue.put(text)

    def flush(self):
        return

    def _poll(self):
        # 每轮最多渲染 120 条，突发日志（如 queuing/done 批量打印）分摊到
        # 多个 poll 周期，避免主线程一次性大插入导致 UI 卡顿。
        rendered = 0
        try:
            while rendered < 120:
                text = self.queue.get_nowait()
                try:
                    self._render(text)
                    rendered += 1
                except Exception:
                    pass
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _render(self, text):
        # 仅在用户停留在底部时自动滚动，长日志每次渲染不再强制全量重排
        at_bottom = self.text_widget.yview()[1] >= 0.999
        self.text_widget["state"] = tk.NORMAL

        # Check/apply colorama colors
        # This is the worst code ever written but hey it works
        if Fore.RED in text:
            text = text.replace(Fore.RED, "")
            self.text_widget.tag_configure("red", foreground="red")
            self.text_widget.insert(tk.END, text, "red")
        elif Fore.YELLOW in text:
            text = text.replace(Fore.YELLOW, "")
            self.text_widget.tag_configure("yellow", foreground="yellow")
            self.text_widget.insert(tk.END, text, "yellow")
        elif Fore.GREEN in text:
            r, g, b = 144, 238, 144
            light_green = f"#{r:02x}{g:02x}{b:02x}"
            text = text.replace(Fore.GREEN, "")

            if Style.RESET_ALL in text:
                middle_index = text.find(Style.RESET_ALL)

                text = text.replace(Style.RESET_ALL, "")

                self.text_widget.insert(tk.END, text)

                start_index = self.text_widget.index("end-1c linestart")
                middle_index = self.text_widget.index(
                    f"{start_index}+{middle_index}c")

                self.text_widget.tag_configure(
                    light_green, foreground=light_green)
                self.text_widget.tag_configure(
                    "white", foreground="white")

                self.text_widget.tag_add(
                    light_green, start_index, middle_index)
                self.text_widget.tag_add("white", middle_index, tk.END)
            else:
                self.text_widget.tag_configure(
                    light_green, foreground=light_green)
                self.text_widget.insert(tk.END, text, light_green)
        else:
            self.text_widget.insert(tk.END, text)

        if at_bottom:
            self.text_widget.see(tk.END)  # Scroll to the end of the text
        self.text_widget["state"] = tk.DISABLED


class FinalRenderBar(ProgressBarLogger):
    def __init__(self, ui, init_state=None, bars=None, ignored_bars=None,
                 logged_bars='all', min_time_interval=0, ignore_bars_under=0,
                 progress_callback=None):
        self.ui = ui
        self.progress_callback = progress_callback
        self.reset_total_progress(100)

        super().__init__(init_state, bars, ignored_bars,
                         logged_bars, min_time_interval, ignore_bars_under)

    def set_current_progress(self, current_progress):
        self.current_progress = current_progress

    def reset_total_progress(self, max_value):
        self.max_value = max_value
        self.current_progress = 0
        self.total_progress = 0

        self.ui['value'] = self.total_progress
        self.ui['maximum'] = self.max_value

    def callback(self, **changes):
        for (parameter, value) in changes.items():
            # print ('Parameter %s is now %s' % (parameter, value))
            return

    # Normal proglog callback
    def bars_callback(self, bar, attr, value, old_value=None):
        self.current_progress = (value / self.bars[bar]['total']) * 100

        if self.current_progress >= 100:
            self.total_progress += self.current_progress
            self.current_progress = 0

        self.ui['value'] = self.total_progress + self.current_progress

    # YT-DLP progress hook stuff
    def debug(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass

    def hook(self, d):
        if d.get('status') == 'downloading':
            current = d.get('downloaded_bytes') or 0
            total = d.get('total_bytes') or d.get('total_bytes_estimate')
            elapsed = d.get('elapsed') or 0
            if total:
                self.current_progress = min(100.0, float(current) / float(total) * 100)
            else:
                percent_str = re.sub(r'\x1b\[[0-9;]*m', '', d.get('_percent_str', ''))
                try:
                    self.current_progress = float(percent_str.strip('%'))
                except ValueError:
                    pass
            if self.progress_callback is not None:
                sample = format_transfer_progress(current, total, elapsed)
                self.progress_callback(sample, "Full Download")
            else:
                self.ui['value'] = self.current_progress
        elif d.get('status') in ('finished', 'error') and self.progress_callback is not None:
            self.progress_callback({
                "current": 1 if d.get('status') == 'finished' else 0, "total": 1,
                "percent": 100 if d.get('status') == 'finished' else 0,
                "text": "Full Download completed" if d.get('status') == 'finished' else "Full Download failed",
            })


def main():
    root = TkinterDnD.Tk()
    sv_ttk.set_theme("dark")

    app = VideoProcessorApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
