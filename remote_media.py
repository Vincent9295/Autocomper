"""Metadata resolution and input expansion for remote VOD sources."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import tempfile
import os
import re
import subprocess
import threading
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from utils import (FFMPEG_PATH, cancel_pending, js_runtime_options, run_tracked, run_tracked_progress,
                   is_twitch_platform, is_youtube_platform, register_proc,
                   unregister_proc)
from remote_prefetch import (
    CdnTooSlowError,
    _probe_real_size,
    _parse_hls_playlist,
    _size_from,
    download_stream_to_file,
    iter_hls_bytes,
    read_range_bounded,
    supports_hls_prefetch,
    supports_range_prefetch,
)
from progress import format_transfer_progress, format_hls_progress

# "Preparing clips"（远程片段下载）阶段的看门狗参数：
#   - progress_stall_timeout：out_time 连续这么久不前进即判定卡死并重试
#     （正常的慢速 CDN 只要有数据前进就会重置计时器）。
#   - heartbeat：只在"确实卡了"（进度停滞 ≥30s）时每 60s 打一条，并附一条
#     成因提示（该提示整个进程只打一次，见 utils 的 reset_heartbeat_hint_memory：
#     以前每个片段都会重打一遍，长批次里刷屏）。以前每 60s 无条件打一条，慢线路
#     下满屏都是心跳；现在正常的（哪怕偏慢但有前进的）下载完全不刷日志。
_SEGMENT_PROGRESS_STALL_TIMEOUT = 120.0
# 校验扫描（reverify）用的原始 PCM 采样率。写 WAV 的这一侧必须钉住它：消费侧
# （autocomper._read_wav_pcm / _scan_reverify_audio）按这个速率把帧序号换算成秒，
# 双方不一致就会把片段位置整体缩放（48 kHz 源按 32 kHz 读 → 位置晚 1.5 倍、每个
# 窗口只扫前 6.67 秒）。见 round 47 审计 P1-1。
PCM_SCAN_SAMPLE_RATE = 32000


def _is_raw_pcm(codec) -> bool:
    """True for the raw PCM codecs whose sample rate has to be pinned for the scanner."""
    return str(codec or "").strip().lower().startswith("pcm_")
_SEGMENT_HEARTBEAT_INTERVAL = 60.0
_SEGMENT_HEARTBEAT_STALL_THRESHOLD = 30.0
_SEGMENT_HEARTBEAT_HINT = (
    "Note: a clip fetch this slow is usually caused by Max Download Concurrency "
    "being too high for your connection, or by an unstable network path to the CDN. "
    "Lowering Max Download Concurrency in Remote Settings (or waiting for a stable "
    "network) normally fixes it. The clip is retried automatically, the run is not "
    "frozen.")
# 单次取片段的超时不再一律 600s：按"这个 clip 预计要下多少字节"算，5 秒的
# clip 不该独占 10 分钟。下限保证慢但稳定的线路仍能跑完（约 0.15 MB/s ≈
# 1.2 Mbit/s 的持续吞吐就来得及），上限维持原来的 600s。
_SEGMENT_TIMEOUT_FLOOR = 120.0
_SEGMENT_TIMEOUT_CAP = 600.0
_SEGMENT_MIN_THROUGHPUT = 0.15 * 1024 * 1024          # bytes/second
# 与 utils.check_compile_disk_space 同一套码率估算（每秒钟媒体约多少字节）。
_QUALITY_BYTES_PER_SECOND = ((480, 200 * 1024), (720, 350 * 1024), (1080, 500 * 1024))
_DEFAULT_BYTES_PER_SECOND = 500 * 1024
# Audio Cache 的 FFmpeg 回落下载是"单文件、无续传"的：卡死判定后重试会从 0 重新
# 下载整个 VOD，所以阈值放宽（无输出 30s 看门狗仍然生效，那是真·连接挂死）。
_AUDIO_CACHE_FALLBACK_STALL_TIMEOUT = 300.0
_PLATFORM_LABELS = {"youtube": "YouTube", "bilibili": "Bilibili",
                    "bilibiliweb": "Bilibili", "twitch": "Twitch"}


def platform_display_name(platform) -> str:
    """Human-readable platform name for logs/progress.

    yt-dlp 报的 Twitch key 是 ``twitchvod`` / ``twitchstream`` / ``twitchclips``
    等，本项目描述符还有 ``twitch-vods``：精确查表会让这些来源在日志/心跳里
    显示成原始 key，所以按平台族兜底。
    """
    key = str(platform or "").strip()
    label = _PLATFORM_LABELS.get(key.lower())
    if label:
        return label
    if is_twitch_platform(key):
        return "Twitch"
    return key or "Remote"
# 交付比请求短超过这个秒数就重取一次（最后一次尝试仍短则接受并记录）。
# 以前静默接受：clip 被对齐裁到实际交付长度，结尾比 padding 预期早、切点生硬。
_SHORT_SEGMENT_TOLERANCE = 0.3
# 连续失败多久就放弃一个片段（秒）。它只针对"反复失败且毫无进展"的片段：慢速但
# 稳定产出数据的下载不会触发（stall_timeout 只管"完全没有数据"的连接）。
#
# 为什么从 90 提到 240：90 秒在慢 CDN 上会被**两次 40-50 秒的正常尝试**耗光，而预算
# 耗尽会让后面所有判定（包括"短交付先让给重新解析"）都不再重试、直接接受当前这一份
# ——这正是"偶尔一个片段画面冻住/糊掉"能进成片的路径。放宽到 240 秒后，一个片段仍最多重试
# allowed_attempts 次（次数上限没变，由调用方的 retries 决定），只是不再被墙钟提前掐死。
_SEGMENT_FAIL_BUDGET_SECONDS = 240.0
# clip 取回的"首行输出"启动宽限（秒）。ffmpeg 必须先打开输入、按 -ss 定位、再从
# 上一个关键帧一路解码到 clip 起点，这段工作它**一行都不打印**（round 57 实测，
# 1080p60 的 YouTube VOD：单并发 12-13 秒静默，用户设置的 6 并发 28-35 秒），
# 而原来的 30 秒无输出看门狗正好压在这条线上：健康 clip 被当成"URL 过期"杀掉
# 再重试，日志里 31/36 个失败 clip 都是这么来的。首行到达后仍按调用方的
# stall_timeout（30s）判定，真的挂死照样被杀，只是判死点推后到 120 秒。
_SEGMENT_FIRST_OUTPUT_TIMEOUT = 120.0
# clip 取回是"解码 -> 裁剪 -> 重编码"的短任务，但 ffmpeg 默认会按分辨率开
# 十几个编解码线程。用户把 Max Download Concurrency 设到 6 时就是 6×十几 个
# 线程抢 8 个逻辑核，每个 clip 的静默期被拖长 2-3 倍（round 57 实测：单并发
# 12-13s，6 并发 28-35s）。compile 一直用 -threads 2 限制自己，这里对齐。
# 注意：这只是每进程上限，不改变并发数；慢线路上的总吞吐由并发 x 带宽决定。
_SEGMENT_THREADS = "2"
_short_delivery_records: list[dict[str, Any]] = []
_short_delivery_lock = threading.Lock()


def reset_short_delivery_records() -> None:
    """Clear the per-run short-delivery log (called before materialize)."""
    with _short_delivery_lock:
        _short_delivery_records.clear()


def short_delivery_records() -> list[dict[str, Any]]:
    """Clips whose downloaded segment was shorter than the requested window."""
    with _short_delivery_lock:
        return list(_short_delivery_records)


def _log_short_delivery(source, start, end, actual, expected,
                        detect_interval=None) -> None:
    """Record a clip that was accepted although the CDN delivered less than asked.

    The record is what the end-of-phase report persists, so it carries everything
    the user needs later: the source label *and* URL (to find the VOD again), the
    exact interval that was requested, the detected interval it belongs to (that
    is what the importable short-delivery timestamps file lists, so re-running
    does not apply padding twice), and the delivered/expected seconds. Only the
    accepted branch calls this (after the re-fetch ladder), so ``accepted`` is
    always true here; it is kept explicit because the report separates these
    clips from the ones that never made it into the film.
    """
    shortfall = max(0.0, float(expected) - float(actual))
    platform = getattr(source, "platform", None) or "remote"
    source_id = getattr(source, "source_id", None) or "?"
    label = f"{platform}:{source_id}"
    detect_start, detect_end = float(start), float(end)
    if detect_interval is not None:
        try:
            candidate_start, candidate_end = (float(detect_interval[0]),
                                              float(detect_interval[1]))
        except (TypeError, ValueError, IndexError):
            candidate_start = candidate_end = None
        if (candidate_start is not None and candidate_end is not None
                and 0 <= candidate_start < candidate_end):
            detect_start, detect_end = candidate_start, candidate_end
    record = {"name": label, "start": float(start), "end": float(end),
              "actual": float(actual), "expected": float(expected),
              "shortfall": shortfall, "accepted": True,
              "platform": platform, "source_id": source_id,
              "detect_start": detect_start, "detect_end": detect_end,
              "url": str(getattr(source, "source_url", "") or "")}
    with _short_delivery_lock:
        _short_delivery_records.append(record)
    print(f"  {label} clip {float(start):g}-{float(end):g}s was delivered "
          f"{shortfall:.2f}s short ({actual:.2f}s of {expected:.2f}s); "
          f"the clip will end earlier than the padding suggests.")


# ── 源侧只有低清：说明，不告警 ────────────────────────────────────────────
# 取回策略是"永远抓最高档，失败重试 1-2 次后跳过，绝不改抓更低档"。所以当落盘
# 清晰度低于预期时只有两种可能：
#   1. 源里明明有更高档却拿到了低档（旧缓存/异常）→ 重取一次，仍不行就如实报告；
#   2. 源的最高档本来就是 480p/360p（低码率上传、竖屏小分辨率）→ 这不是降级，
#      不能报成"质量下降"，否则低清源会永远挂着一条误导性告警。
# 第 2 种在这里登记一次，由 autocomper 在批次汇总里统一说明。
_low_quality_records: list[dict[str, Any]] = []
_low_quality_lock = threading.Lock()


def reset_low_quality_records() -> None:
    """Clear the per-run "source only offers a low quality" log."""
    with _low_quality_lock:
        _low_quality_records.clear()


def low_quality_records() -> list[dict[str, Any]]:
    """Clips whose source's best stream is itself below the requested quality."""
    with _low_quality_lock:
        return list(_low_quality_records)


def _log_low_quality(source, start, end, delivered, best) -> None:
    """登记"源本身只有低清档"（每个源只登记并打印一次）。"""
    platform = getattr(source, "platform", None) or "remote"
    source_id = getattr(source, "source_id", None) or "?"
    label = f"{platform}:{source_id}"
    with _low_quality_lock:
        # 同一个源只登记 + 打印一次：一个只有 480p 的 VOD 有几十个片段，逐条打印
        # 就是刷屏。判断放在锁内，避免并发抓取时重复打印。
        if any(item["name"] == label for item in _low_quality_records):
            return
        _low_quality_records.append({
            "name": label, "delivered": int(delivered), "best": int(best)})
    print(f"  {label}: this source's own best stream is {best}p "
          f"(the clip is {delivered}p) - a source limitation, not a downgrade.")


# ── 灰块检查用完重试预算后"保留"的片段（可见性，不再丢片段）─────────────
# 灰块检查是像素统计，误报会直接丢掉整个片段——实测过一版误报（低饱和游戏画面 +
# VTuber 模型的直播，帧灰占比 0.63-0.85，命中 51/3620 个缓存片段）。现在绝对门槛
# 抬到 0.95，并且**最后一次尝试就接受**：最坏只是白下载一次。这里把"仍然保留"的
# 情况登记下来（每个源一次），由 autocomper 在批次汇总里说明，避免静默。
_glitch_kept_records: list[dict[str, Any]] = []
_glitch_kept_lock = threading.Lock()


def reset_glitch_kept_records() -> None:
    with _glitch_kept_lock:
        _glitch_kept_records.clear()


def glitch_kept_records() -> list[dict[str, Any]]:
    with _glitch_kept_lock:
        return list(_glitch_kept_records)


def _log_glitch_kept(source, start, end, detail) -> None:
    platform = getattr(source, "platform", None) or "remote"
    source_id = getattr(source, "source_id", None) or "?"
    label = f"{platform}:{source_id}"
    with _glitch_kept_lock:
        if any(item["name"] == label for item in _glitch_kept_records):
            return
        _glitch_kept_records.append({"name": label, "detail": str(detail)[:120]})
    print(f"  {label}: clip {float(start):g}-{float(end):g}s was kept even though the "
          f"grey check flagged it ({str(detail)[:80]}); re-fetching did not change it.")


# 取回时实测到的清晰度（按落盘路径记录，供 autocomper 写进 materialize entry，
# 供 compile 侧区分"降级"与"源只有低清"）。避免编译阶段再探一遍文件。
_quality_measurements: dict[str, dict[str, Any]] = {}
_quality_measurements_lock = threading.Lock()


def reset_quality_measurements() -> None:
    with _quality_measurements_lock:
        _quality_measurements.clear()


def quality_measurement(path) -> dict[str, Any] | None:
    key = os.path.normcase(os.path.normpath(str(path)))
    with _quality_measurements_lock:
        record = _quality_measurements.get(key)
    return dict(record) if record else None


def _record_quality_measurement(path, delivered, expected, is_source_best) -> None:
    if not delivered:
        return
    key = os.path.normcase(os.path.normpath(str(path)))
    with _quality_measurements_lock:
        if len(_quality_measurements) >= 8192:
            _quality_measurements.clear()
        _quality_measurements[key] = {
            "delivered": int(delivered), "expected": int(expected or 0),
            "is_source_best": bool(is_source_best)}


class RemoteMediaError(Exception):
    """Base error for remote media input and resolution failures."""


class SourceResolveError(RemoteMediaError):
    """A single source could not be resolved."""


class KnownPlatformFallbackError(SourceResolveError):
    """A Bilibili/YouTube/Twitch URL came back through yt-dlp's generic extractor.

    That almost always means the platform extractor needed a signed-in session (age,
    region, subscriber-only, login) and yt-dlp fell back to the generic webpage parser.
    It is not a real generic site, so the caller must not treat it as one.
    """

    def __init__(self, url: str, family: str):
        label = _KNOWN_PLATFORM_LABELS.get(family, family.title())
        super().__init__(
            f"{url} is a {label} video, but yt-dlp returned its generic extractor. "
            f"This usually means the page needs a logged-in session (age, region, or "
            f"login). Configure Remote Browser Cookies (Firefox/Chrome/Edge) or a "
            f"cookies.txt file in Remote Settings and add the URL again. Switching to "
            f"Full Download would only download the generic fallback, not the normal "
            f"{label} stream.")
        self.url = url
        self.family = family


class LiveBroadcastError(SourceResolveError):
    """The URL points at an ongoing broadcast instead of a finished replay.

    直播/正在进行的 HLS 只有一个几分钟的滑动窗口：检测能"找到片段"（音频按实时
    读取），但 compile 阶段按绝对时间取片段时，窗口外的片段全部取不到——用户看到
    的是"找到的片段全部抓取失败"。所以在解析阶段就明确拒绝，让批次跳过该源并给出
    可操作提示，而不是先花几小时检测再全量失败。
    """


# 只把明确"正在进行中"的标记当作直播：yt-dlp 对回放给 was_live/post_live，
# 对直播给 is_live。post_live（刚结束、回放仍在转码）不拒绝，只提示。
_LIVE_STATUSES = {"is_live", "live"}


def _live_flags(value) -> tuple[bool, bool]:
    """Return (is_live, still_processing) from an info dict or MediaSource."""
    metadata = getattr(value, "metadata", None)
    if metadata is None:
        metadata = value if isinstance(value, Mapping) else {}
    if not isinstance(metadata, Mapping):
        metadata = {}
    status = str(metadata.get("live_status") or "").strip().lower()
    is_live = metadata.get("is_live") is True or status in _LIVE_STATUSES
    processing = status in {"post_live", "is_upcoming"}
    return bool(is_live), bool(processing)


def source_is_live(value) -> bool:
    """Whether the resolved metadata describes an ongoing broadcast."""
    return _live_flags(value)[0]


def source_is_still_processing(value) -> bool:
    """Whether the broadcast just ended / has not started (replay may be partial)."""
    return _live_flags(value)[1]


class SourceExpansionError(RemoteMediaError):
    """An input value could not be interpreted or expanded."""


class SegmentFetchError(RemoteMediaError):
    """A requested remote media segment could not be materialized."""


# Audio Cache: max CDN switches per source (avoids infinite re-probing when every
# host is slow) and the per-range no-byte watchdog the offset writer uses. A
# slow-but-steady range is allowed to finish; 45 s of silence is not.
_AUDIO_CACHE_MAX_CDN_SWITCHES = 6
_AUDIO_CACHE_STALL_TIMEOUT = 45.0


_FFMPEG_DETAIL_MAX = 400


def _sanitize_ffmpeg_detail(detail):
    """Trim a raw ffmpeg error block for safe, compact logging.

    FFmpeg progress output adds dozens of lines per failed remote fetch and
    signed stream URLs carry expiring tokens. Keep only the tail of the text
    (the actual error line lives at the end) and redact every URL query
    string so logs stay readable, token-free, and cheap to render.
    """
    text = str(detail or "")
    text = re.sub(r"(https?://[^\s?]+)\?[^\s]*", r"\1?[redacted]", text)
    if len(text) > _FFMPEG_DETAIL_MAX:
        text = "..." + text[-_FFMPEG_DETAIL_MAX:]
    return text


_BROWSER_COOKIE_NAMES = ("firefox", "chrome", "edge")
_COOKIES_FILE_PREFIX = "cookiesfile:"
_BILIBILI_HOST_MARKERS = ("bilibili.com", "b23.tv")
# B 站 upos 镜像池。所有候选都只改写 host、保留原签名 path/query，所以只有和
# 原始链接同一对象族的 bilivideo 镜像能进这里。2026-10-17 用三个真实 VOD 实测：
# 同一区间从下面每个 host 取回**字节完全一致**（sha256 相同），速度差异可达
# 数十倍且分钟级波动——所以池子只提供"可替换的候选"，由 select_audio_candidate
# 用真实字节吞吐 + 字节一致性来决定用谁。
# **Akamai 不在这里**：把别的 host 的签名链接改写过去会 403/超时（实测；原生
# 签发的 Akamai 链接仍可用，见 _bilibili_cdn_variants 的原生放行）。
_BILIBILI_CDN_HOSTS = (
    # Native Bilibili URLs are preferred by the resolver.  This list is the
    # fallback layer when those are exhausted; it follows the newer mirror
    # ordering and includes cosov, which playurl also uses for native backups.
    "upos-sz-mirror08c.bilivideo.com",
    "upos-sz-mirrorhw.bilivideo.com",
    "upos-sz-mirrorhwb.bilivideo.com",
    "upos-sz-mirrorcos.bilivideo.com",
    "upos-sz-mirrorcosb.bilivideo.com",
    "upos-sz-mirrorcoso1.bilivideo.com",
    "upos-sz-mirrorali.bilivideo.com",
    "upos-sz-mirroralib.bilivideo.com",
    "upos-sz-mirroraliov.bilivideo.com",
    "upos-sz-mirrorcosov.bilivideo.com",
)
_BILIBILI_AKAMAI_SUFFIX = ".akamaized.net"
_REMOTE_SEEK_PAD = 10.0
# 输入读取窗余量（秒）：覆盖 HLS 分片粒度导致的 seek 落点偏差（实测 ~1s），
# 保证 trim 终点前的内容一定被读到。余量只扩大下载范围，不改变输出内容。
_REMOTE_READ_MARGIN = 3.0
# Playlist 条目 hydration 的解析超时。普通 resolve 用 90s，但 playlist 浏览时
# 每个条目都可能触发一次 hydration（4 并发），慢网络下 90s/条会堆积大量后台
# 线程；缩短到 30s 避免翻页时资源膨胀。
_PLAYLIST_HYDRATION_TIMEOUT = 30.0
# 大型合集列表实测 2000+。导入走 extract_flat（轻量、无逐视频 metadata），
# 旧 1000 上限是全量 metadata 时代的保守值；仍保留一个天花板防止病态列表
# 冻死选择树 UI。autocomper.MAX_PLAYLIST_ENTRIES 即本常量的再导出。
MAX_PLAYLIST_ENTRIES = 5000


def _segment_is_http(url) -> bool:
    return str(url).startswith(("http://", "https://"))


@dataclass
class MediaSource:
    platform: str
    source_url: str
    source_id: str
    display_name: str = ""
    duration: float | None = None
    audio_url: str = ""
    video_url: str = ""
    http_headers: dict[str, str] = field(default_factory=dict)
    audio_headers: dict[str, str] = field(default_factory=dict)
    video_headers: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    audio_candidates: list[dict[str, Any]] = field(default_factory=list)
    video_candidates: list[dict[str, Any]] = field(default_factory=list)
    max_height: int | None = None
    resolved_at: float | None = None


@dataclass
class PlaylistEntry:
    """Flat metadata for one playlist item; no stream URL is resolved."""

    platform: str
    entry_id: str
    title: str
    webpage_url: str
    duration: float | None = None
    upload_date: str = ""
    index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlaylistDescriptor:
    """Bounded, paged flat metadata for a playlist-like input."""

    platform: str
    source_url: str
    title: str
    total_count: int
    page_size: int = 30
    _entries: list[PlaylistEntry] = field(default_factory=list, repr=False)
    _hydrate_entry: Callable[[PlaylistEntry], Mapping[str, Any] | None] | None = field(
        default=None, repr=False
    )
    _hydrated_indices: set[int] = field(default_factory=set, repr=False)

    def load_page(self, page_index: int, hydrate: bool = True) -> list[PlaylistEntry]:
        try:
            page_index = int(page_index)
        except (TypeError, ValueError):
            return []
        if page_index < 0:
            return []
        start = page_index * self.page_size
        page = self._entries[start:start + self.page_size]
        if hydrate:
            for entry in page:
                self.hydrate_entry(entry)
        return list(page)

    def needs_hydration(self, entry: PlaylistEntry) -> bool:
        return bool(
            self._hydrate_entry
            and entry.index not in self._hydrated_indices
        )

    def limit_entries(self, count):
        """Keep only the first ``count`` flat entries (generic-site safety cap)."""
        try:
            count = max(0, int(count))
        except (TypeError, ValueError):
            return self
        self._entries = self._entries[:count]
        self.total_count = len(self._entries)
        return self

    def hydrate_entry(self, entry: PlaylistEntry) -> PlaylistEntry:
        if not self._hydrate_entry or entry.index in self._hydrated_indices:
            return entry
        error = None
        try:
            hydrated = self._hydrate_entry(entry)
        except Exception as exc:
            hydrated = None
            error = _classify_hydration_error(exc)
        if hydrated:
            _merge_entry_metadata(entry, hydrated)
            entry.metadata["_resolved_info"] = dict(hydrated)
            self._hydrated_indices.add(entry.index)
            entry.metadata["hydration_failed"] = False
            entry.metadata.pop("hydration_error", None)
        elif error is None:
            # 回调返回 None **且没抛异常** = "这条 flat 条目已经够完整，无需补齐"
            # （remote 侧的两个 hydrate 闭包就是这么写的）。旧代码把它当成失败，
            # 于是完整的条目显示 "Failed: unknown error"、日期列被清空，
            # 而 "Retry Failed" 重试永远不会成功（再调一次还是 None）。
            self._hydrated_indices.add(entry.index)
            entry.metadata["hydration_failed"] = False
            entry.metadata.pop("hydration_error", None)
        else:
            entry.metadata["hydration_failed"] = True
            entry.metadata["hydration_error"] = error
        return entry

    def failed_hydration_entries(self) -> list[PlaylistEntry]:
        """Entries whose last hydration attempt failed (retry candidates)."""
        return [entry for entry in self._entries
                if getattr(entry, "metadata", {}).get("hydration_failed")]


def apply_audio_candidate(source: MediaSource, candidate: Mapping[str, Any]) -> MediaSource:
    """Apply a real yt-dlp audio candidate without changing source identity."""
    url = str(candidate.get("url") or "")
    if not url:
        raise ValueError("audio candidate has no url")
    source.audio_url = url
    headers = candidate.get("http_headers") or {}
    source.audio_headers = {str(key): str(value) for key, value in headers.items()}
    for key in ("filesize", "filesize_approx", "clen"):
        source.metadata.pop(key, None)
    for key in ("filesize", "filesize_approx", "clen"):
        if candidate.get(key) is not None:
            source.metadata[key] = candidate.get(key)
    return source


def _probe_failure_detail(result_or_exc) -> str:
    """Return a concise failure detail (returncode + stderr tail) for a probe."""
    rc = getattr(result_or_exc, "returncode", None)
    stderr = getattr(result_or_exc, "stderr", None) or ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    lines = [str(line).strip() for line in str(stderr).splitlines() if str(line).strip()]
    tail = "\n".join(lines[-3:])[-300:]
    detail = f"rc={rc}" if rc is not None else type(result_or_exc).__name__
    if tail:
        detail += f" stderr={tail}"
    return detail


def probe_audio_candidate(
    source: MediaSource,
    candidate: Mapping[str, Any],
    duration: float = 3,
    timeout: float = 5,
    run_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
) -> float | None:
    """Probe a bounded portion of an audio candidate and return FFmpeg speed.

    ``timeout`` is deliberately short (5s): a probe is only a latency heuristic
    for candidate selection. On a large batch, every candidate that hangs eats
    a full timeout per URL (90 VODs × 12 URLs = up to ~6h of pure timeouts),
    which also looks like a CDN rate-limit stall in the logs.
    """
    url = str(candidate.get("url") or "")
    if not url:
        return None
    try:
        duration_value = float(duration)
        timeout_value = float(timeout)
    except (TypeError, ValueError):
        return None
    if duration_value <= 0 or timeout_value <= 0:
        return None
    if not (math.isfinite(duration_value) and math.isfinite(timeout_value)):
        return None
    headers = candidate.get("http_headers") or source.audio_headers or source.http_headers
    command = [
        str(FFMPEG_PATH), "-hide_banner", "-loglevel", "info", "-t", format(duration_value, ".12g"),
    ]
    if headers:
        command.extend(["-headers", _format_http_headers(headers)])
    command.extend(["-i", url, "-vn", "-f", "null", "-"])
    runner = run_func or run_tracked
    try:
        result = runner(command, timeout=timeout_value, text=True)
    except Exception as exc:
        if log_func is not None:
            log_func(f"Audio probe failed ({_probe_failure_detail(exc)}); skipping candidate")
        return None
    if isinstance(result, (int, float)):
        return float(result)
    if getattr(result, "returncode", 0) not in (0, None):
        if log_func is not None:
            log_func(f"Audio probe failed ({_probe_failure_detail(result)}); skipping candidate")
        return None
    output = "\n".join(str(value or "") for value in (
        getattr(result, "stderr", ""), getattr(result, "stdout", "")
    ))
    match = re.search(r"speed\s*=\s*([0-9]+(?:\.[0-9]+)?)x", output, re.IGNORECASE)
    return float(match.group(1)) if match else None


class ProbeCooldown:
    """跨源探测连败冷却：CDN 持续 403 时放慢探测节奏，等限流窗口过去。

    连续 ``threshold`` 个源的候选组全部探测失败（403/超时）时，下一个源
    探测前先等待 ``cooldown`` 秒；任何一次有候选测出有效速度即清零。
    不减少镜像探测覆盖，只在大批次尾部自动放慢，避免越跑越多 403。
    """

    def __init__(self, threshold: int = 2, cooldown: float = 30.0):
        self.threshold = max(1, int(threshold))
        self.cooldown = float(cooldown)
        self._streak = 0

    def wait_if_needed(self, sleep_func=time.sleep, log_func=None) -> bool:
        if self._streak < self.threshold:
            return False
        if log_func is not None:
            log_func(
                f"Bilibili CDN probes failed for {self._streak} sources in a row; "
                f"cooling down {self.cooldown:g}s before the next source")
        sleep_func(self.cooldown)
        self._streak = 0
        return True

    def observe(self, stats: Mapping[str, int] | None) -> None:
        if not stats:
            return
        groups = int(stats.get("groups") or 0)
        failed = int(stats.get("failed_groups") or 0)
        if groups <= 0:
            return
        if failed >= groups:
            self._streak += 1
        else:
            self._streak = 0


_AUDIO_PROBE_BYTES = 1024 * 1024
_AUDIO_PROBE_SECONDS = 2.5
_AUDIO_PROBE_MIN_BYTES = 64 * 1024
_AUDIO_PROBE_HASH_BYTES = 256 * 1024
_AUDIO_PROBE_MAX_CANDIDATES = 5
_AUDIO_MIN_BANDWIDTH = 1.0
# Bilibili's dispatched node can serve a fast initial burst and then throttle a few
# seconds later (measured: 2-10 MB/s for a moment, then 0.2-0.9 MB/s). A 1 MiB probe
# is entirely inside that burst, so it cannot tell that node from a genuinely fast
# mirror. The sustained probe ignores a short warm-up and averages the rest of a
# bounded window instead.
_AUDIO_SUSTAINED_SECONDS = 5.0
_AUDIO_SUSTAINED_WARMUP = 1.5
_AUDIO_SUSTAINED_MAX_BYTES = 64 * 1024 * 1024
_AUDIO_SUSTAINED_MIN_BANDWIDTH = 2.0
# A mirror must beat the current node by this factor before a transfer is
# disturbed. Host speed fluctuates on a minutes timescale, so a single probe
# sample is a veto (dead/very slow), not a precise ranking.
_AUDIO_SWITCH_GAIN = 1.25


class _BilibiliHostHealth:
    """Per-host failure memory shared by every source in a batch.

    A batch resolves hundreds of signed URLs; without shared memory the same
    dead mirror is probed again for every source. Two consecutive connection
    failures put a host on a short cooldown, but the host is never removed
    outright: a temporary local network problem must not empty the pool.
    """

    def __init__(self, failure_threshold: int = 2, cooldown_seconds: float = 180.0):
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = float(cooldown_seconds)
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}

    def report_success(self, host: str) -> None:
        host = str(host or "").lower()
        if not host:
            return
        with self._lock:
            self._failures.pop(host, None)
            self._cooldown_until.pop(host, None)

    def report_failure(self, host: str) -> None:
        host = str(host or "").lower()
        if not host:
            return
        with self._lock:
            count = self._failures.get(host, 0) + 1
            self._failures[host] = count
            if count >= self.failure_threshold:
                self._cooldown_until[host] = time.monotonic() + self.cooldown_seconds

    def is_cooling(self, host: str) -> bool:
        host = str(host or "").lower()
        if not host:
            return False
        with self._lock:
            until = self._cooldown_until.get(host)
            if until is None:
                return False
            if time.monotonic() >= until:
                self._cooldown_until.pop(host, None)
                self._failures.pop(host, None)
                return False
            return True

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._cooldown_until.clear()


_HOST_HEALTH = _BilibiliHostHealth()


def reset_bilibili_host_health() -> None:
    """Clear the cross-source host health (tests and a fresh batch)."""
    _HOST_HEALTH.reset()


def _host_of_url(url: str) -> str:
    try:
        return urlsplit(str(url or "")).netloc.lower()
    except ValueError:
        return ""


@dataclass(frozen=True)
class AudioProbe:
    """One bounded byte-range sample of an audio candidate."""

    speed: float                      # MB/s (bytes / wall-clock)
    digest: str = ""                  # sha256 of the first 256 KiB, "" if too short
    bytes_read: int = 0


def probe_audio_candidate_bandwidth(
    source: MediaSource,
    candidate: Mapping[str, Any],
    probe_bytes: int = _AUDIO_PROBE_BYTES,
    deadline: float = _AUDIO_PROBE_SECONDS,
    request_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
) -> AudioProbe | None:
    """Measure one audio candidate with the shared bounded byte probe."""
    url = str(candidate.get("url") or "")
    if not url:
        return None
    headers = candidate.get("http_headers") or source.audio_headers or source.http_headers
    return _probe_url_bandwidth(
        url, headers, probe_bytes=probe_bytes, deadline=deadline,
        request_func=request_func, log_func=log_func)


def _probe_url_bandwidth(
    url: str,
    headers: Mapping[str, str] | None = None,
    probe_bytes: int = _AUDIO_PROBE_BYTES,
    deadline: float = _AUDIO_PROBE_SECONDS,
    request_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
) -> AudioProbe | None:
    """Measure a signed media URL with a bounded 1 MiB byte-range read.

    The old probe ran ``ffmpeg -t 3`` and read the reported ``speed=``. Three
    seconds of 318 kbps audio is about 120 KiB, which every host serves out of
    its initial burst, so a 0.17 MB/s node and an 11 MB/s node both reported
    ~260-300x (measured side by side). This reads real bytes with a hard
    deadline, validates the status/Content-Range, and returns MB/s plus a sha256
    of the first 256 KiB so two hosts can be proven to serve the same object
    before their ranges are mixed.
    """
    url = str(url or "")
    if not url:
        return None
    try:
        probe_bytes = int(probe_bytes)
    except (TypeError, ValueError):
        return None
    if probe_bytes <= 0:
        return None
    minimum = min(probe_bytes, _AUDIO_PROBE_MIN_BYTES)
    try:
        data, elapsed, status, content_range = read_range_bounded(
            url, 0, probe_bytes - 1, headers, deadline=deadline,
            request_func=request_func)
    except Exception as exc:                                  # noqa: BLE001
        if log_func is not None:
            log_func(f"Audio probe failed ({type(exc).__name__}); skipping candidate")
        return None
    if status != 206:
        if log_func is not None:
            log_func(f"Audio probe failed (HTTP {status or 'no response'}); "
                     f"skipping candidate")
        return None
    if content_range and not content_range.lower().startswith("bytes 0-"):
        if log_func is not None:
            log_func("Audio probe failed (server did not return the requested "
                     "range); skipping candidate")
        return None
    if len(data) < minimum:
        if log_func is not None:
            log_func(f"Audio probe failed (only {len(data)} bytes); skipping candidate")
        return None
    elapsed = max(float(elapsed), 0.001)
    digest = (hashlib.sha256(data[:_AUDIO_PROBE_HASH_BYTES]).hexdigest()
              if len(data) >= _AUDIO_PROBE_HASH_BYTES else "")
    return AudioProbe(len(data) / elapsed / (1024 * 1024), digest, len(data))


def probe_audio_candidate_sustained(
    source: MediaSource,
    candidate: Mapping[str, Any],
    seconds: float = _AUDIO_SUSTAINED_SECONDS,
    warmup: float = _AUDIO_SUSTAINED_WARMUP,
    max_bytes: int = _AUDIO_SUSTAINED_MAX_BYTES,
    request_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
) -> AudioProbe | None:
    """Measure an audio candidate for long enough to leave its initial burst.

    The bounded 1 MiB probe above answers "is this node reachable", not "will it still
    be fast after a few seconds". Bilibili nodes are measured going from 2-10 MB/s to
    0.2-0.9 MB/s within seconds, so the initial burst would always win. This reads for
    ``seconds``, ignores ``warmup`` seconds, and averages the rest.
    """
    url = str(candidate.get("url") or "")
    if not url:
        return None
    headers = candidate.get("http_headers") or source.audio_headers or source.http_headers
    return _probe_url_sustained(
        url, headers, seconds=seconds, warmup=warmup, max_bytes=max_bytes,
        request_func=request_func, log_func=log_func)


def _probe_url_sustained(
    url: str,
    headers: Mapping[str, str] | None = None,
    seconds: float = _AUDIO_SUSTAINED_SECONDS,
    warmup: float = _AUDIO_SUSTAINED_WARMUP,
    max_bytes: int = _AUDIO_SUSTAINED_MAX_BYTES,
    request_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
) -> AudioProbe | None:
    """Read one range for a real time window and average only the steady part."""
    url = str(url or "")
    if not url:
        return None
    try:
        seconds = max(1.0, float(seconds))
        warmup = max(0.0, min(float(warmup), seconds - 0.5))
        max_bytes = max(_AUDIO_PROBE_MIN_BYTES, int(max_bytes))
    except (TypeError, ValueError):
        return None
    if request_func is not None:
        # Test seam: reuse the bounded probe's request contract (data, elapsed, status,
        # content_range) rather than inventing a second one.
        return _probe_url_bandwidth(
            url, headers, probe_bytes=max_bytes, deadline=seconds,
            request_func=request_func, log_func=log_func)

    request = Request(url, headers={**dict(headers or {}),
                                    "Range": f"bytes=0-{max_bytes - 1}"})
    started = time.monotonic()
    data = bytearray()
    measured = 0
    status = 0
    try:
        with urlopen(request, timeout=2.0) as response:
            status = int(getattr(response, "status", response.getcode()))
            if status != 206:
                if log_func is not None:
                    log_func(f"Sustained probe failed (HTTP {status}); skipping candidate")
                return None
            while True:
                now = time.monotonic() - started
                if now >= seconds or len(data) >= max_bytes:
                    break
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                data.extend(chunk)
                if time.monotonic() - started >= warmup:
                    measured += len(chunk)
    except Exception as exc:                                  # noqa: BLE001
        if log_func is not None:
            log_func(f"Sustained probe failed ({type(exc).__name__}); skipping candidate")
        return None
    elapsed = time.monotonic() - started
    if len(data) < _AUDIO_PROBE_MIN_BYTES:
        if log_func is not None:
            log_func(f"Sustained probe failed (only {len(data)} bytes); skipping candidate")
        return None
    steady_seconds = max(0.25, elapsed - warmup)
    # If the node was so fast that the byte cap filled during warm-up, fall back to the
    # total average: it has already delivered far more than one block, so it is healthy.
    speed = (measured / steady_seconds) if measured else (len(data) / max(0.001, elapsed))
    digest = (hashlib.sha256(bytes(data[:_AUDIO_PROBE_HASH_BYTES])).hexdigest()
              if len(data) >= _AUDIO_PROBE_HASH_BYTES else "")
    return AudioProbe(speed / (1024 * 1024), digest, len(data))


def _candidate_groups(candidates: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split a flat (format x cdn-host) candidate list into per-format groups."""
    groups: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(candidates):
        first = candidates[index]
        group = [first]
        index += 1
        if first.get("cdn_variant_index") is not None:
            while (index < len(candidates)
                   and candidates[index].get("format_id") == first.get("format_id")):
                group.append(candidates[index])
                index += 1
        groups.append(group)
    return groups


def select_audio_candidate(
    source: MediaSource,
    min_realtime_speed: float | None = None,
    probe_duration: float = 3,
    run_func: Callable[..., Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
    stats: dict[str, Any] | None = None,
    *,
    min_bandwidth: float = _AUDIO_MIN_BANDWIDTH,
    probe_bytes: int = _AUDIO_PROBE_BYTES,
    deadline: float = _AUDIO_PROBE_SECONDS,
    max_candidates: int = _AUDIO_PROBE_MAX_CANDIDATES,
    probe_func: Callable[[Mapping[str, Any]], Any] | None = None,
    sustained: bool = False,
    sustained_seconds: float = _AUDIO_SUSTAINED_SECONDS,
    sustained_warmup: float = _AUDIO_SUSTAINED_WARMUP,
) -> dict[str, Any] | None:
    """Keep the current audio CDN unless it is measurably worse than a mirror.

    The current URL is measured first; a healthy node is kept without probing
    anything else (one 1 MiB read per source). Only when it is below
    ``min_bandwidth`` are alternatives from the *same quality tier* probed, and a
    switch also requires a 1.25x gain and (when both reads are long enough)
    identical bytes. This deliberately avoids the old behaviour of chasing a
    noisy ``speed=`` sample: a host can go from 22 MB/s to unreachable in
    minutes, so a switch is a veto-based rescue, not a ranking contest.

    ``run_func`` / ``min_realtime_speed`` are the legacy ffmpeg-probe seam used
    by the old tests; production uses ``probe_func`` (default: the byte probe).
    ``sustained`` switches to a five-second steady-state sample (the initial burst is
    ignored), because a Bilibili node can look fast for 1 MiB and then throttle to
    0.2-0.9 MB/s; that mode also raises the "healthy enough" bar to 2 MB/s.
    ``stats`` receives ``groups``/``failed_groups`` for ``ProbeCooldown`` plus
    ``probed``/``current_speed``/``chosen`` for diagnostics.
    """
    candidates = list(source.audio_candidates or [])
    if str(source.platform or "").strip().lower() not in {"bilibili", "bilibiliweb"}:
        # audio_candidates 对非 Bilibili 只是不同码率的音频格式，不是 CDN 镜像；
        # 对它们做"速度探测 + 选路"毫无意义，还可能凭空多打几次 CDN 请求
        # （YouTube 每个格式一次探测），并产生误导性的 "CDN probe failed
        # repeatedly"。CDN 候选切换（apply_audio_candidate 改 audio_url）只对
        # Bilibili 的多 CDN 候选有效。
        return None
    if not candidates:
        return None
    if min_realtime_speed is not None:
        try:
            min_bandwidth = float(min_realtime_speed)
        except (TypeError, ValueError):
            pass
    try:
        threshold = float(min_bandwidth)
    except (TypeError, ValueError):
        threshold = _AUDIO_MIN_BANDWIDTH
    if sustained and threshold <= _AUDIO_MIN_BANDWIDTH:
        # A 1 MiB burst can read 2-10 MB/s and then settle at 0.2-0.9; requiring a
        # sustained node to beat the old 1 MB/s bar would still keep the bursty one.
        threshold = _AUDIO_SUSTAINED_MIN_BANDWIDTH
    stats_state: dict[str, Any] = {
        "groups": 1, "failed_groups": 0, "probed": 0,
        "current_speed": None, "chosen": None,
    }
    legacy = run_func is not None

    def measure(candidate: Mapping[str, Any], note: str = "") -> AudioProbe | None:
        if probe_func is not None:
            raw = probe_func(candidate)
        elif sustained:
            raw = probe_audio_candidate_sustained(
                source, candidate, seconds=sustained_seconds,
                warmup=sustained_warmup, log_func=log_func)
        elif legacy:
            raw = probe_audio_candidate(
                source, candidate, duration=probe_duration, run_func=run_func,
                log_func=log_func)
        else:
            raw = probe_audio_candidate_bandwidth(
                source, candidate, probe_bytes=probe_bytes, deadline=deadline,
                log_func=log_func)
        if isinstance(raw, AudioProbe):
            sample = raw
        else:
            try:
                sample = AudioProbe(float(raw)) if raw is not None else None
            except (TypeError, ValueError):
                sample = None
        stats_state["probed"] += 1
        if log_func is not None:
            format_id = candidate.get("format_id") or "unknown"
            abr = candidate.get("abr") or candidate.get("tbr") or "unknown"
            cdn = candidate.get("cdn_host") or _host_of_url(candidate.get("url", ""))
            suffix = f" cdn={cdn}" if cdn else ""
            if sample is None:
                value = "unavailable"
            elif legacy:
                value = f"{sample.speed:g}x"
            else:
                value = f"{sample.speed:.2f} MB/s"
                if sustained:
                    value += f" (sustained {sustained_seconds:g}s)"
            log_func(f"Audio candidate {format_id} abr={abr}{suffix} "
                     f"read={value}{note}")
        return sample

    current_url = str(source.audio_url or "")
    current_candidate = next(
        (item for item in candidates if str(item.get("url")) == current_url), None)
    if current_candidate is None and current_url:
        current_candidate = {
            "url": current_url,
            "http_headers": dict(source.audio_headers or {}),
            "format_id": None,
            "cdn_host": _host_of_url(current_url),
        }
    groups = _candidate_groups(candidates)
    current_group = next(
        (group for group in groups
         if any(str(item.get("url")) == current_url for item in group)), None)

    current_sample = None
    if current_candidate is not None:
        current_sample = measure(current_candidate, " (current)")
        if current_sample is not None:
            _HOST_HEALTH.report_success(_host_of_url(current_url))
            stats_state["current_speed"] = current_sample.speed
    if current_sample is not None and current_sample.speed >= threshold:
        if stats is not None:
            stats.update(stats_state)
        return None

    # Same quality tier only: a mirror is a different host for the same signed
    # object, never a reason to drop to a lower bitrate. If the current URL is
    # not in the candidate list (e.g. it was refreshed), fall back to the highest
    # tier's group so a dead dispatched node can still be rescued.
    pool = current_group if current_group is not None else (groups[0] if groups else [])
    reference_digest = current_sample.digest if current_sample is not None else ""
    alternatives: list[dict[str, Any]] = []
    seen_urls = {current_url}
    seen_hosts = {_host_of_url(current_url)} if current_url else set()
    for item in pool:
        url = str(item.get("url") or "")
        if not url or url in seen_urls:
            continue
        host = _host_of_url(url)
        if host in seen_hosts:
            continue                       # a re-signed URL for the same node
        if _HOST_HEALTH.is_cooling(host):
            continue
        seen_urls.add(url)
        seen_hosts.add(host)
        alternatives.append(item)

    best: tuple[AudioProbe, dict[str, Any]] | None = None
    probed = 0
    for candidate in alternatives:
        if probed >= max(1, int(max_candidates)):
            break
        host = _host_of_url(candidate.get("url", ""))
        probed += 1
        sample = measure(candidate)
        if sample is None:
            _HOST_HEALTH.report_failure(host)
            continue
        _HOST_HEALTH.report_success(host)
        if reference_digest and sample.digest and sample.digest != reference_digest:
            if log_func is not None:
                log_func(f"Audio candidate cdn={host} serves different bytes; "
                         f"not switching")
            continue
        if best is None or sample.speed > best[0].speed:
            best = (sample, candidate)
        if sample.speed >= threshold * 3:
            break

    if best is None:
        if current_sample is None and stats_state["probed"] > 0:
            stats_state["failed_groups"] = 1
            if log_func is not None:
                log_func("CDN probe failed repeatedly; keeping the default audio "
                         "URL (download may be slower)")
        elif log_func is not None:
            log_func("Keeping the current audio CDN: no mirror was clearly faster")
        if stats is not None:
            stats.update(stats_state)
        return None

    best_sample, best_candidate = best
    gain_ok = (current_sample is None
               or best_sample.speed >= current_sample.speed * _AUDIO_SWITCH_GAIN)
    if best_sample.speed < threshold or not gain_ok:
        if log_func is not None:
            current_text = (f"{current_sample.speed:.2f} MB/s"
                            if current_sample is not None else "unavailable")
            log_func(f"Keeping the current audio CDN ({current_text}; best mirror "
                     f"{best_sample.speed:.2f} MB/s is not clearly better)")
        if stats is not None:
            stats.update(stats_state)
        return None

    apply_audio_candidate(source, best_candidate)
    stats_state["chosen"] = _host_of_url(best_candidate.get("url", ""))
    if log_func is not None:
        log_func(f"Bilibili CDN selected: {stats_state['chosen']} "
                 f"read={best_sample.speed:.2f} MB/s")
    if stats is not None:
        stats.update(stats_state)
    return best_candidate


def build_audio_cache_command(source: MediaSource, output_file: str | Path) -> list[str]:
    """Build an argv-only FFmpeg command that stores compressed remote audio."""
    if not source.audio_url:
        raise ValueError("MediaSource has no audio_url")

    command = [
        str(FFMPEG_PATH),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        # 网络读守卫：半开的 CDN 连接不能永久挂住 worker（与取段命令对齐）。
        "-rw_timeout",
        "60000000",
    ]
    headers = source.audio_headers or source.http_headers
    if headers:
        command.extend(["-headers", _format_http_headers(headers)])
    selected_codec = ""
    for candidate in source.audio_candidates or []:
        if str(candidate.get("url") or "") == source.audio_url:
            selected_codec = str(
                candidate.get("acodec") or candidate.get("codec") or ""
            ).lower()
            break
    output_suffix = Path(output_file).suffix.lower()
    copy_aac = output_suffix in {".m4a", ".mp4"} and (
        selected_codec.startswith("aac") or selected_codec.startswith("mp4a")
    )
    command.extend([
        "-i",
        source.audio_url,
        "-vn",
        "-c:a",
        "copy" if copy_aac else "aac",
    ])
    if not copy_aac:
        command.extend(["-b:a", "128k"])
    command.extend([
        "-movflags",
        "+faststart",
        str(output_file),
    ])
    return command


def build_hls_remux_command(input_file: str | Path, output_file: str | Path) -> list[str]:
    return [
        str(FFMPEG_PATH), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(input_file), "-vn", "-c:a", "copy", "-movflags", "+faststart",
        str(output_file),
    ]


def _audio_cache_timeout(source: MediaSource, timeout: float | None) -> float:
    if timeout is not None:
        return timeout
    try:
        duration = float(source.duration) if source.duration is not None else 0
    except (TypeError, ValueError):
        duration = 0
    # 非/无限时长（JSON 缓存可往返 Infinity 字面量）按未知处理；
    # 上限 24h：inf*3 若不加守卫会让 run_tracked 的 timeout 失效（永不超时）。
    if duration <= 0 or not math.isfinite(duration):
        return 1800.0
    return min(24 * 3600.0, max(1800.0, duration * 3))


def _audio_cache_format_identity(source: MediaSource) -> dict[str, Any]:
    """Return stable fields for the currently selected audio format."""
    for candidate in source.audio_candidates or []:
        if str(candidate.get("url") or "") != source.audio_url:
            continue
        identity = {
            key: candidate.get(key)
            for key in ("format_id", "abr", "tbr", "sample_rate", "channels")
            if candidate.get(key) is not None
        }
        codec = candidate.get("acodec") or candidate.get("codec")
        if codec is not None:
            identity["acodec"] = codec
            identity["codec"] = codec
        return identity
    return {}


def resolve_cached_audio(
    source: MediaSource,
    cache_store: Any,
    output_file: str | Path | None = None,
) -> Path | None:
    """Return the cached audio path if it already exists, without probing the network.

    Mirrors ``fetch_audio_cache``'s cache-hit lookup so callers can skip the
    per-candidate CDN speed probes when the audio is already cached (large Audio
    Cache batches would otherwise fire hundreds of probes every run and can trip
    bilibili's CDN rate limiting).
    """
    if cache_store is None or not source.audio_url:
        return None
    requested_format = Path(output_file).suffix.lstrip(".") if output_file else "m4a"
    audio_format = requested_format or "m4a"
    return cache_store.resolve_audio_cache(
        stable_source_id(source), source.audio_url, audio_format,
        format_identity=_audio_cache_format_identity(source),
    )



def _audio_cache_retry_reason(error: SegmentFetchError) -> str:
    detail = str(error)
    if "timed out after" in detail.lower():
        return "timeout"
    if "ffmpeg audio cache fetch failed (rc=" in detail.lower():
        return detail.split(":", 1)[0]
    if "without output" in detail.lower():
        return "no output"
    return "error"


def fetch_audio_cache(
    source: MediaSource,
    cache_store: Any,
    output_file: str | Path | None = None,
    run_func: Callable[..., Any] | None = None,
    timeout: float | None = None,
    retries: int = 2,
    logger: Callable[[str], Any] | None = None,
    log_func: Callable[[str], Any] | None = None,
    refresh_func: Callable[[MediaSource], MediaSource | None] | None = None,
    progress_callback: Callable[[dict[str, Any]], Any] | None = None,
    prefetch_chunk_size: int = 4 * 1024 * 1024,
    prefetch_concurrency: int = 4,
) -> Path:
    """Fetch one compressed audio stream, persist it, and reuse it thereafter."""
    if cache_store is None:
        raise ValueError("cache_store is required for audio caching")
    if retries < 0:
        raise ValueError("retries must not be negative")
    if not source.audio_url:
        raise SegmentFetchError(f"Could not cache audio for {source.source_url}: no audio_url")

    requested_format = Path(output_file).suffix.lstrip(".") if output_file else "m4a"
    audio_format = requested_format or "m4a"
    identity = stable_source_id(source)
    format_identity = _audio_cache_format_identity(source)
    log = log_func or logger
    cache_label = f"{source.platform or 'unknown'}:{source.source_id or 'unknown'}"

    def report(message: str) -> None:
        if log is not None:
            log(message)

    cached = cache_store.resolve_audio_cache(
        identity, source.audio_url, audio_format, format_identity=format_identity
    )
    if cached is not None:
        report(f"Audio cache hit for {cache_label}: {Path(cached).name}")
        return Path(cached)

    destination = Path(output_file) if output_file else cache_store.get_audio_cache_path(
        identity, source.audio_url, audio_format, format_identity=format_identity
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".remote-audio-", suffix="." + audio_format,
                                     dir=str(destination.parent))
    os.close(fd)
    Path(temporary).unlink(missing_ok=True)
    temporary_path = Path(temporary)
    transport_path = None
    runner = run_func or run_tracked
    effective_timeout = _audio_cache_timeout(source, timeout)
    try:
        duration_value = float(source.duration) if source.duration is not None else None
    except (TypeError, ValueError):
        duration_value = None
    duration_label = f"{duration_value:g}s" if duration_value is not None else "unknown"
    last_error: Exception | None = None
    platform_label = platform_display_name(source.platform)

    if source.platform in {"youtube", "bilibili"} \
            and not supports_range_prefetch(source) \
            and str(source.audio_url or "").startswith(("http://", "https://")) \
            and run_func is None:
        # yt-dlp 元数据缺 filesize 时 supports_range_prefetch 为 False，会静默
        # 回落 FFmpeg 单连接慢路径（用户表现为 Audio Cache 龟速）。先用
        # bytes=0-0 探测真实流大小写入候选元数据；拿到就走并行预取，探测
        # 失败才回落（行为同旧版）。
        try:
            probed_size = _probe_real_size(
                source.audio_url,
                dict(getattr(source, "audio_headers", None)
                     or getattr(source, "http_headers", None) or {}))
        except Exception:
            probed_size = None
        if probed_size:
            for item in (getattr(source, "audio_candidates", None) or []):
                if isinstance(item, dict) and str(item.get("url") or "") == str(source.audio_url):
                    item["filesize"] = probed_size
                    break
            else:
                metadata = getattr(source, "metadata", None)
                if isinstance(metadata, dict):
                    metadata["filesize"] = probed_size
            report(f"{platform_label} audio stream size probed: {probed_size} bytes "
                   f"for {cache_label}")

    if source.platform in {"youtube", "bilibili"} and supports_range_prefetch(source):
        prefetch_stats: dict[str, Any] = {}
        try:
            report(f"{platform_label} audio cache prefetch for {cache_label}")

            def refresh_url():
                """Refresh the signed URL once (called only on 403/expiry)."""
                if refresh_func is None:
                    return None
                try:
                    updated = refresh_func(source)
                except Exception:                              # noqa: BLE001
                    return None
                if isinstance(updated, MediaSource) and updated is not source:
                    source.__dict__.update(updated.__dict__)
                return (source.audio_url, dict(source.audio_headers or {}))

            # Mid-transfer switching must not probe: a 1 MiB probe competes with
            # the running ranges and measures the line's spare bandwidth, not the
            # mirror's capacity (every mirror read "0.03-0.25 MB/s" while the
            # transfer itself was 0.24 MB/s). Rotate through same-tier mirrors
            # instead; the writer verifies the first 256 KiB already on disk
            # against the new host and only then uses it.
            rotation: list[dict[str, Any]] = []
            seen_rotation_hosts: set[str] = set()
            current_url = str(source.audio_url or "")
            current_format = next(
                (item.get("format_id")
                 for item in (source.audio_candidates or [])
                 if str(item.get("url")) == current_url), None)
            for item in source.audio_candidates or []:
                if str(item.get("url")) == current_url:
                    continue
                if (current_format is not None
                        and item.get("format_id") != current_format):
                    continue
                host = _host_of_url(item.get("url", ""))
                if not host or host in seen_rotation_hosts:
                    continue
                seen_rotation_hosts.add(host)
                rotation.append(item)
            rotation_index = [0]
            previous_host = [_host_of_url(current_url)]

            def switch_url():
                """Rotate to the next mirror; never probe during a transfer."""
                if str(source.platform or "").lower() not in {"bilibili", "bilibiliweb"}:
                    return None
                if not rotation:
                    # A natively dispatched Akamai URL has no same-family
                    # mirrors; a fresh resolve is the only safe way off it.
                    if (_is_native_akamai_host(previous_host[0])
                            and refresh_func is not None):
                        refreshed = refresh_url()
                        if refreshed and refreshed[0] != current_url:
                            return refreshed
                    return None
                for _ in range(len(rotation)):
                    item = rotation[rotation_index[0] % len(rotation)]
                    rotation_index[0] += 1
                    host = _host_of_url(item.get("url", ""))
                    if _HOST_HEALTH.is_cooling(host):
                        continue
                    apply_audio_candidate(source, item)
                    _HOST_HEALTH.report_failure(previous_host[0])
                    previous_host[0] = host
                    return (source.audio_url, dict(source.audio_headers or {}))
                return None

            def transfer_progress(done, total, elapsed):
                # The offset writer reports (bytes, size, elapsed); the UI
                # callback expects the formatted progress sample.
                if progress_callback is not None:
                    progress_callback(format_transfer_progress(done, total, elapsed))

            download_stream_to_file(
                source.audio_url, temporary_path,
                headers=dict(source.audio_headers or {}),
                size=_size_from(source),
                chunk_size=prefetch_chunk_size,
                concurrency=prefetch_concurrency,
                logger=log,
                progress_callback=transfer_progress,
                stall_timeout=_AUDIO_CACHE_STALL_TIMEOUT,
                refresh_func=refresh_url if refresh_func is not None else None,
                switch_func=switch_url,
                max_switches=_AUDIO_CACHE_MAX_CDN_SWITCHES,
                stats=prefetch_stats,
                cancel_check=cancel_pending,
            )
            if temporary_path.stat().st_size == 0:
                raise SegmentFetchError(
                    f"{platform_label} audio cache prefetch produced no output")
            report(
                f"{platform_label} audio cache prefetch wrote "
                f"{prefetch_stats.get('written', temporary_path.stat().st_size)} bytes "
                f"in {prefetch_stats.get('ranges', 0)} range(s)"
                f"{', 1 host switch' if prefetch_stats.get('switches') else ''}")
            registered = cache_store.save_audio_cache_file(
                identity, source.audio_url, audio_format, temporary_path,
                metadata=format_identity,
            )
            report(
                f"Audio cache completed for {cache_label}: "
                f"{registered.stat().st_size} bytes"
            )
            return Path(registered)
        except InterruptedError:
            temporary_path.unlink(missing_ok=True)
            raise
        except CdnTooSlowError as exc:
            # Every mirror stayed hopeless. Falling back to single-connection
            # FFmpeg would just crawl on the same CDN, so let the caller mark
            # this source failed and move to the next one.
            temporary_path.unlink(missing_ok=True)
            report(f"{platform_label} audio cache aborted: {exc}")
            raise SegmentFetchError(
                f"{platform_label} audio cache too slow for {cache_label}: {exc}") from exc
        except Exception as exc:
            last_error = exc
            temporary_path.unlink(missing_ok=True)
            report(f"{platform_label} audio cache prefetch failed for {cache_label}; falling back to FFmpeg")

    if is_twitch_platform(source.platform) and supports_hls_prefetch(source):
        fd, transport = tempfile.mkstemp(prefix=".remote-hls-", suffix=".ts", dir=str(destination.parent))
        os.close(fd)
        transport_path = Path(transport)
        try:
            report(f"Twitch HLS audio cache prefetch for {cache_label}")
            if progress_callback is not None:
                # 立刻切到当前源的进度卡（此前 Twitch 只在 FFmpeg 回落路径
                # 才有字节监视，HLS 预取期间界面完全没有动静）。
                progress_callback(format_hls_progress(0.0, duration_value, 0.0))
            with transport_path.open("wb") as handle:
                for chunk in iter_hls_bytes(
                    source, concurrency=prefetch_concurrency, logger=log,
                    progress_callback=progress_callback,
                    refresher=refresh_func,
                ):
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if not transport_path.is_file() or transport_path.stat().st_size == 0:
                raise SegmentFetchError("Twitch HLS audio cache prefetch produced no output")
            result = runner(build_hls_remux_command(transport_path, temporary_path),
                            timeout=effective_timeout, text=True)
            if getattr(result, "returncode", 0) != 0:
                detail = _sanitize_ffmpeg_detail(
                    getattr(result, "stderr", "") or getattr(result, "stdout", "") or "unknown error"
                )
                raise SegmentFetchError(f"FFmpeg HLS remux failed (rc={result.returncode}): {detail}")
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise SegmentFetchError("FFmpeg HLS remux completed without output")
            registered = cache_store.save_audio_cache_file(
                identity, source.audio_url, audio_format, temporary_path,
                metadata=format_identity,
            )
            report(f"Audio cache completed for {cache_label}: {registered.stat().st_size} bytes")
            return Path(registered)
        except Exception as exc:
            last_error = exc
            temporary_path.unlink(missing_ok=True)
            report(f"Twitch HLS audio cache prefetch failed for {cache_label}; falling back to FFmpeg")
        finally:
            transport_path.unlink(missing_ok=True)

    refreshed = False
    attempt = 0
    allowed_attempts = int(retries) + 1
    while attempt < allowed_attempts:
        try:
            report(
                f"Audio cache starting download for {cache_label} "
                f"(attempt {attempt + 1}/{int(retries) + 1}; "
                f"duration={duration_label}; timeout={effective_timeout:g}s)"
            )
            command = build_audio_cache_command(source, temporary_path)
            stop_monitor = threading.Event()
            monitor_started = time.monotonic()
            # 已知源时长且是生产路径时，用 FFmpeg 自己的 -progress（out_time =
            # 已写入媒体时间）报百分比/实时倍速/ETA：Twitch 没有 Content-Length，
            # 字节监视只能显示 MB 与 MB/s，界面看起来"没有进度"。
            use_media_progress = bool(
                progress_callback is not None and run_func is None
                and duration_value and duration_value > 0)

            def monitor_file():
                while not stop_monitor.wait(0.75):
                    if progress_callback is None:
                        continue
                    try:
                        current_size = temporary_path.stat().st_size
                    except FileNotFoundError:
                        current_size = 0
                    progress_callback(format_transfer_progress(
                        current_size, None, time.monotonic() - monitor_started))

            monitor = None
            if not use_media_progress:
                monitor = threading.Thread(target=monitor_file,
                                           name="audio-cache-progress", daemon=True)
                monitor.start()
            try:
                if use_media_progress:
                    def report_media_progress(current_seconds, total_seconds, elapsed):
                        progress_callback(format_hls_progress(
                            current_seconds, total_seconds or duration_value, elapsed))
                    result = run_tracked_progress(
                        command, duration=duration_value, timeout=effective_timeout,
                        progress_callback=report_media_progress, stall_timeout=30,
                        progress_stall_timeout=_AUDIO_CACHE_FALLBACK_STALL_TIMEOUT,
                        heartbeat_label=f"{platform_label}:{source.source_id or '?'}",
                        heartbeat_interval=_SEGMENT_HEARTBEAT_INTERVAL,
                        heartbeat_verb="downloading")
                else:
                    result = runner(command, timeout=effective_timeout, text=True)
            finally:
                stop_monitor.set()
                if monitor is not None:
                    monitor.join(timeout=1)
            return_code = getattr(result, "returncode", 0)
            if return_code != 0:
                detail = _sanitize_ffmpeg_detail(
                    getattr(result, "stderr", "") or getattr(result, "stdout", "") or "unknown error"
                )
                raise SegmentFetchError(f"FFmpeg audio cache fetch failed (rc={return_code}): {detail}")
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise SegmentFetchError(
                    f"FFmpeg audio cache fetch completed without output: {temporary_path}"
                )
            registered = cache_store.save_audio_cache_file(
                identity, source.audio_url, audio_format, temporary_path,
                metadata=format_identity,
            )
            report(
                f"Audio cache completed for {cache_label}: "
                f"{registered.stat().st_size} bytes"
            )
            return Path(registered)
        except subprocess.TimeoutExpired:
            last_error = SegmentFetchError(
                f"Audio cache timed out after {effective_timeout:g} seconds"
            )
            if refresh_func is not None and not refreshed:
                refreshed = True
                try:
                    updated = refresh_func(source)
                    if isinstance(updated, MediaSource) and updated is not source:
                        source.__dict__.update(updated.__dict__)
                    report("Audio cache refreshed remote source; retrying")
                    allowed_attempts += 1
                    continue
                except Exception:
                    report("Audio cache source refresh failed; continuing with the existing retry policy")
            if attempt < int(retries):
                report(
                    f"Audio cache retry for {cache_label} "
                    f"({attempt + 1}/{int(retries)}): timeout"
                )
                time.sleep(min(2 ** attempt, 8))
        except Exception as exc:
            last_error = exc if isinstance(exc, SegmentFetchError) else SegmentFetchError(
                f"Could not cache remote audio for {source.source_url}: {exc}"
            )
            if refresh_func is not None and not refreshed:
                refreshed = True
                try:
                    updated = refresh_func(source)
                    if isinstance(updated, MediaSource) and updated is not source:
                        source.__dict__.update(updated.__dict__)
                    report("Audio cache refreshed remote source; retrying")
                    allowed_attempts += 1
                    continue
                except Exception:
                    report("Audio cache source refresh failed; continuing with the existing retry policy")
            if attempt < int(retries):
                report(
                    f"Audio cache retry for {cache_label} "
                    f"({attempt + 1}/{int(retries)}): "
                    f"{_audio_cache_retry_reason(last_error)}"
                )
                time.sleep(min(2 ** attempt, 8))
        finally:
            temporary_path.unlink(missing_ok=True)
        attempt += 1
    report(
        f"Audio cache failed for {cache_label} after "
        f"{int(retries) + 1} attempt(s): "
        f"{_audio_cache_retry_reason(last_error) if last_error else 'error'}"
    )
    raise last_error or SegmentFetchError(
        f"Could not cache remote audio for {source.source_url}"
    )


def _format_http_headers(headers: Mapping[str, str]) -> str:
    values = []
    for key, value in headers.items():
        key = str(key)
        value = str(value)
        if any(char in key or char in value for char in ("\r", "\n")):
            raise ValueError("HTTP headers must not contain newline characters")
        values.append(f"{key}: {value}")
    return "\r\n".join(values) + ("\r\n" if values else "")


def _segment_number(value: float, name: str) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return format(number, ".12g")


# ── fMP4 HLS（Twitch 新版切片）窗口抓取 ─────────────────────────────────────
# Twitch 的一部分 VOD 用 fMP4 打包 HLS（playlist 带 #EXT-X-MAP 初始化段、分片是
# .mp4）而不是老的 MPEG-TS。对这种 playlist，ffmpeg 的网络 seek 会退化：它打开
# 正确分片后仍逐片顺序读取、几十秒内吐不出任何帧（实测 605s 处的 clip：60s 内
# 输出 0 字节，而同一个分片单独下载只需 0.4s），于是每个 clip 都被 stall/超时
# 看门狗判失败 → 用户看到"找到的片段全部抓取失败"，且原因落进汇总的
# "other error" 桶（测试者 2026-09-11 的报告，VOD 2870466234）。
# 对策：不信 ffmpeg 的网络 seek——自己按 playlist 的 EXTINF 定位分片，下载
# init + 覆盖窗口的分片，先 copy remux 成本地 mp4，再按普通本地文件精确裁剪
# （本地 -ss 不走 HLS demuxer 的 seek 路径）。窗口数学已逐像素验证：本地裁剪的
# 帧序列与"直接从目标分片取参考帧"完全一致（0/276480 字节差异）。
#
# ── 同一对策也适用于 MPEG-TS：超长 VOD 的深位置 seek 会退化（2026-09-18 实测）──
# 长 Twitch VOD 上 ffmpeg 对 **TS** playlist 的网络 seek 从某个位置起同样退化，
# 现象与 fMP4 那类一样（打开正确分片后逐片顺序读、始终不吐帧），而且比"找不到
# 位置"更早出现：
#   VOD 2401406950（39.2h）：24h / 26.5h 的 clip 10s 内成功（ffmpeg 只请求
#     0、1、目标分片及其邻居，5 个分片）；27h / 28h 则 208 / 262 次请求、读了
#     0.3MB 却 45s 吐不出帧 → 看门狗判失败。
#   VOD 2874334880（48h，几天前的新 VOD，同样是 TS）：26.5h 起同样失败。
# 关键对照：**同样的分片直接按 URL 下载完全正常**（8MB / 0.3-0.5s，38h 处也一样），
# manifest 也覆盖完整时长 → 平台没问题，是 ffmpeg 的 seek 在长 playlist 上退化。
# 所以 TS playlist 也在"网络命令失败后"走一次本地窗口裁剪；首次仍先试网络命令，
# 保证本来能用的位置行为不变（见 fetch_segment 里的 _hls_local_retry）。
_HLS_SEGMENT_SUFFIXES = (".mp4", ".m4s", ".cmfv", ".cmfa", ".m4v")
# 已经证明"网络 seek 出不了帧"的源（identity -> True）。一次失败就够：同一批
# 批次里同一个源的后续 clip 直接走本地窗口，不必每个 clip 再白等一次单次超时
# （实测深位置第一次网络尝试要跑满 120s）。进程内记忆，不影响别的源/别的运行。
_hls_seek_broken: set[str] = set()
_hls_seek_broken_lock = threading.Lock()


def _mark_hls_seek_broken(identity) -> None:
    with _hls_seek_broken_lock:
        _hls_seek_broken.add(str(identity))


def _hls_seek_is_broken(identity) -> bool:
    with _hls_seek_broken_lock:
        return str(identity) in _hls_seek_broken


def reset_hls_seek_memory() -> None:
    """Forget which sources needed the local window (tests / new batches)."""
    with _hls_seek_broken_lock:
        _hls_seek_broken.clear()


_HLS_PLAN_TTL = 300.0
_HLS_SEGMENT_TIMEOUT = 60.0
_hls_manifest_cache: dict[str, tuple[float, tuple]] = {}
_hls_manifest_lock = threading.Lock()


def _is_hls_manifest(url) -> bool:
    return urlsplit(str(url or "")).path.lower().endswith((".m3u8", ".m3u"))


def _segment_file_suffix(url) -> str:
    suffix = Path(urlsplit(str(url or "")).path).suffix.lower()
    return suffix if suffix in _HLS_SEGMENT_SUFFIXES else ".bin"


def _http_read_bytes(url, headers, timeout=_HLS_SEGMENT_TIMEOUT) -> bytes:
    request = Request(str(url), headers={str(k): str(v) for k, v in (headers or {}).items()})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def hls_playlist_entries(playlist_url, headers=None, refresh=False):
    """Parsed HLS playlist for a VOD: ([(url, media_seconds), ...], total).

    Cached per URL for ``_HLS_PLAN_TTL`` seconds: a compile fetches many clips
    from one source and the playlist itself is small.
    """
    key = str(playlist_url)
    now = time.monotonic()
    if not refresh:
        with _hls_manifest_lock:
            cached = _hls_manifest_cache.get(key)
        if cached is not None and now - cached[0] <= _HLS_PLAN_TTL:
            return cached[1]
    manifest = _http_read_bytes(playlist_url, headers).decode("utf-8", "replace")
    entries = _parse_hls_playlist(
        manifest, str(playlist_url),
        lambda url: _http_read_bytes(url, headers))
    with _hls_manifest_lock:
        if len(_hls_manifest_cache) >= 64:
            _hls_manifest_cache.clear()
        _hls_manifest_cache[key] = (now, entries)
    return entries


def hls_is_fragmented_mp4(entries) -> bool:
    """Whether the playlist is fMP4 (init segment via #EXT-X-MAP / .mp4 parts)."""
    if not entries:
        return False
    for url, seconds in entries:
        if seconds <= 0:                     # #EXT-X-MAP init segment
            return True
        if _segment_file_suffix(url) in _HLS_SEGMENT_SUFFIXES:
            return True
    return False


def plan_hls_window(entries, start, end, fmp4_only=True):
    """Segments needed for [start, end] (plus seek/read margins), or None.

    ``fmp4_only`` (default) keeps the historical behaviour: ``None`` for TS
    playlists, because ffmpeg seeks those over the network perfectly well. That
    assumption is false past a certain position on very long Twitch VODs, so the
    retry ladder asks for the plan again with ``fmp4_only=False`` to cut from a
    local window instead of letting ffmpeg seek the network stream (see the
    measurement note above ``_HLS_LOCAL_FALLBACK_...``).
    """
    if fmp4_only and not hls_is_fragmented_mp4(entries):
        return None
    seek_start = max(0.0, float(start) - _REMOTE_SEEK_PAD)
    window_end = float(end) + _REMOTE_READ_MARGIN
    picked, offset = [], 0.0
    for url, seconds in entries:
        if seconds <= 0:
            picked.append((url, offset, 0.0))       # init segment, no timeline
            continue
        if offset + seconds > seek_start and offset < window_end:
            picked.append((url, offset, seconds))
        offset += seconds
    media = [item for item in picked if item[2] > 0.0]
    if not media:
        return None
    first_offset = media[0][1]
    inner = max(0.0, seek_start - first_offset)
    return {
        "entries": picked,
        "first_offset": first_offset,
        "inner_seek": inner,
        # 窗口文件里第 0 秒对应的时间轴位置（本地裁剪的换算基准）
        "window_start": first_offset + inner,
        "media_total": offset,
    }


def hls_window_plan(playlist_url, headers, start, end, fmp4_only=True):
    """Window plan for a stream URL, or None when not applicable.

    Any failure here (playlist unreadable, window not found) just means "use the
    normal network command" — this must never turn a working source into a
    failing one.
    """
    if not _is_hls_manifest(playlist_url):
        return None
    try:
        entries, _total = hls_playlist_entries(playlist_url, headers)
    except Exception:
        return None
    plan = plan_hls_window(entries, start, end, fmp4_only=fmp4_only)
    if plan is not None:
        plan["playlist_url"] = str(playlist_url)
        plan["headers"] = {str(k): str(v) for k, v in (headers or {}).items()}
    return plan


class _HlsWindow:
    """A local file holding the needed HLS segments, plus its cleanup.

    ``file_start`` is the media time of the file's first frame (the playlist
    offset of the first downloaded segment) and ``inner_seek`` the position
    inside the file that corresponds to the requested read origin — the cut has
    to be expressed relative to those two, not to the clip start.
    """

    def __init__(self, path: Path, temp_dir: Path, file_start: float,
                 inner_seek: float, seconds: float):
        self.path = Path(path)
        self.temp_dir = Path(temp_dir)
        self.file_start = float(file_start)
        self.inner_seek = float(inner_seek)
        self.seconds = float(seconds)

    @property
    def read_origin(self) -> float:
        """Media time of the frame the local seek lands on."""
        return self.file_start + self.inner_seek

    def cleanup(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def materialize_hls_window(plan, work_dir, timeout=_HLS_SEGMENT_TIMEOUT,
                           runner=None, retries=1, remux_timeout=None):
    """Download a window's segments and remux them into one local MP4.

    ``timeout`` bounds ONE segment read (a segment is a few MB, 60s is generous
    even on a slow line); ``remux_timeout`` bounds the local remux that assembles
    them, which is proportional to the whole window, so callers pass the clip's
    adaptive budget instead of the flat 60s.

    Raises SegmentFetchError on failure: at this point we know the source is
    fMP4, where the network-seek command cannot work, so the caller's existing
    retry/refresh ladder is the right response (falling back would burn a stall
    watchdog timeout for nothing).
    """
    remux_timeout = timeout if remux_timeout is None else float(remux_timeout)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".remote-hls-window-", dir=str(work_dir)))
    headers = dict(plan.get("headers") or {})
    try:
        lines = ["#EXTM3U", "#EXT-X-VERSION:7", "#EXT-X-TARGETDURATION:10",
                 "#EXT-X-PLAYLIST-TYPE:VOD"]
        seconds_total = 0.0
        for index, (url, _offset, seconds) in enumerate(plan["entries"]):
            name = f"s{index:05d}{_segment_file_suffix(url)}"
            last_error = None
            for attempt in range(max(1, int(retries) + 1)):
                try:
                    data = _http_read_bytes(url, headers, timeout=timeout)
                    if not data:
                        raise SegmentFetchError(f"empty HLS segment: {url}")
                    (temp_dir / name).write_bytes(data)
                    last_error = None
                    break
                except Exception as exc:                            # noqa: BLE001
                    last_error = exc
                    if attempt < int(retries):
                        time.sleep(min(2 ** attempt, 4))
            if last_error is not None:
                raise SegmentFetchError(
                    f"Could not download HLS segment {name}: {last_error}")
            if seconds <= 0:
                lines.append(f'#EXT-X-MAP:URI="{name}"')
            else:
                lines.append(f"#EXTINF:{seconds:.3f},")
                lines.append(name)
                seconds_total += seconds
        lines.append("#EXT-X-ENDLIST")
        playlist_path = temp_dir / "window.m3u8"
        playlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        window_file = temp_dir / "window.mp4"
        command = [
            str(FFMPEG_PATH), "-y", "-hide_banner", "-loglevel", "error",
            "-allowed_extensions", "ALL",
            "-i", str(playlist_path),
            "-c", "copy", "-movflags", "+faststart",
            str(window_file),
        ]
        result = (runner or run_tracked)(command, timeout=remux_timeout, text=True)
        return_code = getattr(result, "returncode", 0)
        if return_code != 0 or not window_file.is_file() or window_file.stat().st_size == 0:
            detail = _sanitize_ffmpeg_detail(
                getattr(result, "stderr", "") or getattr(result, "stdout", "")
                or "no output")
            raise SegmentFetchError(
                f"Could not assemble the HLS window (rc={return_code}): {detail}")
        return _HlsWindow(window_file, temp_dir, plan["first_offset"],
                          plan["inner_seek"], seconds_total)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def build_local_window_command(window_file, file_start, inner_seek, start, end,
                               output_file, audio_only=False, codec=None,
                               has_audio=True):
    """Cut [start, end] out of a local window file (exact local seek).

    ``file_start`` is the media time of the window file's first frame and
    ``inner_seek`` the file-relative position to seek to (the plan's read
    origin). The trim window is then expressed relative to that origin, which is
    what makes the cut land exactly on [start, end].

    Output options mirror ``build_segment_command`` so the produced clip is
    interchangeable with the network path's result.
    """
    start_value, end_value = float(start), float(end)
    if end_value <= start_value or start_value < 0:
        raise ValueError("segment end must be greater than a non-negative start")
    duration = end_value - start_value
    inner = max(0.0, float(inner_seek))
    origin = float(file_start) + inner
    trim_start = max(0.0, start_value - origin)
    trim_end = trim_start + duration
    read_span = trim_end + _REMOTE_READ_MARGIN
    command = [
        str(FFMPEG_PATH), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", _segment_number(inner, "window seek"),
        "-t", _segment_number(read_span, "window read span"),
        "-i", str(window_file),
    ]
    trim_start_text = _segment_number(trim_start, "trim start")
    trim_end_text = _segment_number(trim_end, "trim end")
    if audio_only:
        command.extend([
            "-af",
            f"asetpts=PTS-STARTPTS,atrim=start={trim_start_text}:end={trim_end_text},"
            "asetpts=PTS-STARTPTS",
        ])
    else:
        command.extend([
            "-vf",
            f"setpts=PTS-STARTPTS,trim=start={trim_start_text}:end={trim_end_text},"
            "setpts=PTS-STARTPTS",
        ])
        if has_audio:
            command.extend([
                "-af",
                f"asetpts=PTS-STARTPTS,atrim=start={trim_start_text}:end={trim_end_text},"
                "asetpts=PTS-STARTPTS",
            ])
    command.extend(["-t", _segment_number(duration, "duration")])
    if audio_only:
        command.append("-vn")
        if codec:
            command.extend(["-c:a", str(codec)])
        if _is_raw_pcm(codec):
            # 消费侧按 32 kHz 单声道解释这些采样，所以这里必须钉死速率（见
            # PCM_SCAN_SAMPLE_RATE 的注释）。
            command.extend(["-ar", str(PCM_SCAN_SAMPLE_RATE), "-ac", "1"])
    else:
        command.extend(["-map", "0:v:0"])
        if has_audio:
            command.extend(["-map", "0:a:0", "-c:a", "aac", "-shortest"])
        else:
            command.extend(["-map", "0:a:0?"])
        if codec:
            command.extend(["-c:v", str(codec)])
    command.extend([
        "-avoid_negative_ts", "make_zero",
        "-reset_timestamps", "1",
    ])
    if Path(output_file).suffix.lower() in {".mp4", ".m4a", ".mov"}:
        command.extend(["-movflags", "+faststart"])
    command.append(str(output_file))
    return command


def build_segment_command(
    source: MediaSource,
    start: float,
    end: float,
    output_file: str | Path,
    audio_only: bool = False,
    codec: str | None = None,
) -> list[str]:
    """Build an argv-only FFmpeg command for one remote time interval."""
    start_value = float(start)
    end_value = float(end)
    if (start_value < 0 or end_value <= start_value
            or not math.isfinite(start_value) or not math.isfinite(end_value)):
        raise ValueError("segment end must be greater than a non-negative start")

    if audio_only and not source.audio_url:
        raise ValueError("MediaSource has no audio_url")
    if not audio_only and not source.video_url:
        stream_name = "audio_url" if audio_only else "video_url"
        raise ValueError(f"MediaSource has no {stream_name}")

    duration = end_value - start_value
    seek_start = max(0.0, start_value - _REMOTE_SEEK_PAD)
    trim_offset = start_value - seek_start
    # 输入读取窗余量：HLS/TS 的输入 -t 按 seek "落点"计时，而落点可能比分片
    # 边界晚（Twitch ~1s 分片）→ 读取在 trim 终点前 δ(~1s) 处停止，段尾缺失。
    # 实测 58/678 个缓存 Twitch 段少交付 ~1.0s，该缺口在 concat 逐段累积成
    # 全局 A/V 失步。加固定余量保证 trim 永远拿得到完整窗口；trim 过滤器
    # 与输出 -t 仍精确裁剪，内容不受余量影响。
    input_duration = trim_offset + duration + _REMOTE_READ_MARGIN
    seek_text = _segment_number(seek_start, "seek start")
    input_duration_text = _segment_number(input_duration, "input duration")
    trim_start_text = _segment_number(trim_offset, "trim offset")
    trim_end_text = _segment_number(trim_offset + duration, "trim end")
    duration_text = _segment_number(duration, "duration")

    command = [
        str(FFMPEG_PATH),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        # 解码线程上限（见 _SEGMENT_THREADS 的实测记录）。
        "-threads",
        _SEGMENT_THREADS,
        "-ss",
        seek_text,
        "-t",
        input_duration_text,
    ]
    input_headers = (source.audio_headers or source.http_headers) if audio_only else (
        source.video_headers or source.http_headers
    )
    if input_headers:
        command.extend(["-headers", _format_http_headers(input_headers)])
    embedded_audio = not audio_only and source_has_embedded_audio(source)
    stream_url = str(source.audio_url if audio_only else source.video_url)
    if _segment_is_http(stream_url):
        # 签名 URL 过期/CDN 半连接时 FFmpeg 会永久挂起而不退出：
        # 给远程网络输入加读写超时，让 FFmpeg 自行中止并暴露错误给上层 refresh 重试。
        command.extend(["-rw_timeout", "60000000"])
    command.extend(["-i", stream_url])
    if not audio_only and source.audio_url and not embedded_audio:
        audio_headers = source.audio_headers or source.http_headers
        if audio_headers:
            command.extend(["-headers", _format_http_headers(audio_headers)])
        command.extend([
            "-ss", seek_text,
            "-t", input_duration_text,
            "-i", str(source.audio_url),
        ])
    if audio_only:
        command.extend([
            "-af",
            f"asetpts=PTS-STARTPTS,atrim=start={trim_start_text}:end={trim_end_text},"
            "asetpts=PTS-STARTPTS",
        ])
    else:
        command.extend([
            "-vf",
            f"setpts=PTS-STARTPTS,trim=start={trim_start_text}:end={trim_end_text},"
            "setpts=PTS-STARTPTS",
        ])
        if source.audio_url or embedded_audio:
            command.extend([
                "-af",
                f"asetpts=PTS-STARTPTS,atrim=start={trim_start_text}:end={trim_end_text},"
                "asetpts=PTS-STARTPTS",
            ])
    command.extend(["-t", duration_text])
    if audio_only:
        command.append("-vn")
        if codec:
            command.extend(["-c:a", str(codec)])
        if _is_raw_pcm(codec):
            # 同 build_local_window_command：扫描侧按 32 kHz 单声道解释原始 PCM。
            command.extend(["-ar", str(PCM_SCAN_SAMPLE_RATE), "-ac", "1"])
    else:
        command.extend(["-map", "0:v:0"])
        if source.audio_url or embedded_audio:
            command.extend([
                "-map", "0:a:0" if embedded_audio else "1:a:0", "-c:a", "aac", "-shortest"
            ])
        else:
            command.extend(["-map", "0:a:0?"])
        if codec:
            command.extend(["-c:v", str(codec)])
    command.extend([
        # 编码线程上限（见 _SEGMENT_THREADS）。这一处位于输出位置，作用于编码器；
        # 命令开头那一处作用于解码器。
        "-threads", _SEGMENT_THREADS,
        "-avoid_negative_ts", "make_zero",
        "-reset_timestamps", "1",
    ])
    if Path(output_file).suffix.lower() in {".mp4", ".m4a", ".mov"}:
        # moov 前置（faststart）：materialized clip 之后的每次 ffmpeg -i
        # 校验/探测/seek 都只需读文件头，避免大段 clip（moov 在尾部）被
        # 整段读取，造成 prepare→compile 收尾时数秒卡顿。
        command.extend(["-movflags", "+faststart"])
    command.append(str(output_file))
    return command


def _segment_has_stream(path, want_video=True):
    """Return True if the segment file contains a readable video/audio stream.

    ffmpeg exits 0 even for some empty/truncated outputs, so the raw exit code
    and the file-size check alone are not enough to trust a downloaded segment.
    探测超时/异常属于"不确定"而非"无流"——重探一次再下结论，防止把好
    segment 误判成 unreadable（慢盘/AV 扫描可能让 10s 探测超时）。
    """
    kind = r"Video:" if want_video else r"Audio:"
    pattern = re.compile(r"Stream #\d+:\d+.*" + kind)
    for attempt in (1, 2):
        try:
            out = run_tracked([FFMPEG_PATH, "-hide_banner", "-i", str(path)],
                              timeout=10, text=True)
        except Exception:
            if attempt == 2:
                return False
            time.sleep(1)
            continue
        stderr = getattr(out, "stderr", None)
        if stderr is None:
            return True
        if not isinstance(stderr, str):
            stderr = str(stderr)
        # 无匹配是确定性结果（真无流），不重试
        return bool(pattern.search(stderr))
    return False


def _segment_duration(path) -> float | None:
    """Return the container duration of a downloaded segment in seconds.

    Uses the same bounded ffmpeg probe as `_segment_has_stream` so a corrupt or
    truncated download (which ffmpeg may still exit 0 for) can be detected
    before it enters the compile stage. 探测失败重试一次：返回 None 会同时关掉
    50% 截断检查和短交付检查，在并发抓取（磁盘忙）时不该静默失效。
    """
    stderr = None
    for probe_attempt in range(2):
        try:
            out = run_tracked(
                [FFMPEG_PATH, "-hide_banner", "-i", str(path),
                 "-probesize", "32M", "-analyzeduration", "100M"],
                timeout=10, text=True)
            stderr = getattr(out, "stderr", None)
        except Exception:
            stderr = None
        if isinstance(stderr, str) and "Duration:" in stderr:
            break
        if probe_attempt == 0:
            time.sleep(0.5)
    if not isinstance(stderr, str):
        return None
    m = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", stderr)
    if not m:
        return None
    h, mi, s, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 100.0


# ── 下载损坏自检（比特流级）──────────────────────────────────────────────
# 实测（2026-09-21）：同一位置、同一条命令连下两次，字节数不同
# （3,043,583 vs 3,085,423），坏的那次 ffmpeg 自己报
#   `Invalid NAL unit size (66913 > 25073)` / `missing picture in access unit`
#   / `Error splitting the input into NAL units`
# 而**退出码仍然是 0**、时长和帧数也都正常 —— 于是坏数据被当成好片段写进缓存，
# 成片里就是那 2-3 秒的大块色块。以前抓取成功时把 stderr 丢掉了，所以"证据"被
# 扔了，用户只能靠肉眼发现。
#
# 这里用一次 `-c copy -f null` 的**纯解复用校验**：它会把整个文件按包过一遍，
# 解析每一帧的 NAL 结构并解 H.264 参数集，但**不真正解码画面**。实测 0.05s/片段
# （一个 8 秒 1080p 片段），比完整解码（0.42s）便宜一个数量级，而对这个故障
# 报的错完全一样（同样的 2 条消息）。完整的像素级错误留给 decode 复核。
_SEGMENT_CORRUPTION_MARKERS = (
    "Invalid NAL unit size",
    "Error splitting the input into NAL units",
    "missing picture in access unit",
    "corrupt decoded frame",
    "error while decoding MB",
    "concealing errors",
    "Invalid data found when processing input",
    "Packet corrupt",
    "Truncating packet",
    "non-existing PPS",
    "no frame!",
)
# 小于这个体积的文件不做解复用自检（见 segment_corruption_messages）。
_CORRUPTION_CHECK_MIN_BYTES = 64 * 1024


def segment_corruption_messages(path, timeout: float = 120.0) -> list[str]:
    """片段比特流是否损坏？返回命中的错误行（空列表 = 干净）。

    `-c copy -f null` 只解复用：退出码对这种损坏不可靠（实测坏文件 rc=0），
    所以判据只能是 stderr 里有没有出现上面那些解析器/解码器错误。
    任何异常都返回空列表——宁可漏报也不误报（误报会白白重抓一遍）。

    小于 ``_CORRUPTION_CHECK_MIN_BYTES`` 的文件直接跳过：真实片段是几 MB，
    而测试里的占位字节只有几十 KB，没必要也不该去解它们（那会让"文件根本不是
    媒体"变成一次误判）。
    """
    try:
        if Path(path).stat().st_size < _CORRUPTION_CHECK_MIN_BYTES:
            return []
    except OSError:
        return []
    command = [
        str(FFMPEG_PATH), "-hide_banner", "-v", "error",
        "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-",
    ]
    try:
        # 直接用 subprocess 而不是 run_tracked：这是一次"本地文件、只解复用"的
        # 快速校验（实测 0.05s），不碰网络、也不需要登记进取消表；而且测试普遍
        # 会 patch `run_tracked` 来伪造网络命令，这道自检不该跟着被伪造。
        completed = subprocess.run(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:                                              # noqa: BLE001
        return []
    stderr = completed.stderr
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    if not isinstance(stderr, str):
        return []
    hits = []
    for line in stderr.splitlines():
        stripped = line.strip()
        if stripped and any(marker in stripped
                            for marker in _SEGMENT_CORRUPTION_MARKERS):
            hits.append(stripped)
    return hits


def _fetch_needs_corruption_check(run_func, result) -> bool:
    """要不要为这次取回做解复用校验？

    生产路径（run_func=None）恒真——实测一次只解复用的校验 0.05s，可以每片段都做。
    测试注入的假执行写的是占位字节（不是真下载），默认跳过；需要覆盖这道自检的
    测试给 runner 显式打上 ``_checks_enabled = True``。
    """
    if run_func is None:
        return True
    return bool(getattr(run_func, "_checks_enabled", False))


# ── 解码级"灰块"自检（2026-09-27，第十八轮）───────────────────────────────
# 为什么还需要第二道：`-c copy -f null` 只看**解析器**错误。测试者实测的坏片段
# 解析完全通过（日志里 0 条 corruption 警告），但解码出来是整块平灰——缺失的宏块
# 被 H.264 concealment 填成灰色。这类损坏只能解码成像素才看得见。
#
# ⚠ 只用"灰占比高"是不够的，而且绝对门槛必须取"接近满幅"：
#   * 0.60 那一版把一个**低饱和游戏画面 + VTuber 模型**的直播片段判成损坏——实测
#     绒米Romi 缓存 3,620 个片段里 51 个误报，帧灰占比 0.63-0.85，导出帧看是完全
#     正常的画面。而误报会重抓一次、再命中就**丢掉整个片段**，比不检查更糟。
#   * 真正的"缺失宏块填灰"实测接近满幅：帧灰占比 **0.997**（向阳Hihi 那例），
#     整段灰占比中位 0.11 → 峰值 0.997，是**突变**而不是"一直偏灰"。
# 所以门槛取 0.95：真损坏仍命中，51 个误报（最高 0.852）全部放行。代价是漏掉
# "部分灰化"（63-85%）的损坏——那类需要独立的平坦度判据，而块级方案已被实测证伪
# （干净片段的"冻结灰块"占比可达 0.556）。
_GLITCH_GRAY_LOW = 100              # H.264 concealment 填的灰大致落在 100-160
_GLITCH_GRAY_HIGH = 160
_GLITCH_GRAY_SHARE = 0.95           # 绝对灰占比门槛（近满幅才算）
_GLITCH_BASELINE_RATIO = 2.0        # 相对该片段自身中位灰占比的倍数
_GLITCH_BASELINE_MARGIN = 0.20      # 且至少高出这么多（避免基线接近 0 时误判）
_GLITCH_FREEZE_DIFF = 4.0           # 帧间平均绝对差低于此值 = "画面冻住"
_GLITCH_MIN_CONSECUTIVE = 2         # 连续这么多可疑帧才判为损坏（挡掉单帧白屏）
_GLITCH_CHECK_MIN_BYTES = 256 * 1024  # 小于此体积不做（占位/极短片段）
_GLITCH_SCALE = 96                  # 解码宽度（高度自动 16:9）
# 只分析片段开头的这个长度（秒）。代价是每 1 秒素材约 0.044 秒算力：8 秒片段 0.35s、
# 60 秒 2.6s、4 分钟片段 5.3s。损坏实测只持续 2.2 秒，而每个片段都是**抓回来当场
# 验过**的（合并后的长片段由这些片段拼成），所以只验开头一段是合理取舍。
# 代价（如实记录）：极少数"只有中后段坏"的长片段会漏掉。
_GLITCH_MAX_SECONDS = 60.0
_GLITCH_MAX_SECONDS_AT_30FPS = 1800  # 帧数上限，等价于上面的秒数


def count_glitch_blocks(frames, width: int, height: int) -> tuple[int, int, float]:
    """统计"灰块帧"，返回 ``(可疑帧数, 最长连续可疑帧数, 最大灰占比)``。

    ``frames`` 是连续的灰度帧字节；纯函数，便于直接喂合成数据测试。

    判定一个帧可疑需要同时满足（见上方常量的实测依据）：
      * 灰占比 ≥ ``_GLITCH_GRAY_SHARE`` 且 ≥ 该片段中位灰占比 ×
        ``_GLITCH_BASELINE_RATIO`` + ``_GLITCH_BASELINE_MARGIN``（**相对**变化，
        所以整段一致的低细节素材不会被判可疑）；
      * 与前一帧的平均绝对差 < ``_GLITCH_FREEZE_DIFF``（填充块是冻住的）。
    """
    frame_size = int(width) * int(height)
    if frame_size <= 0 or not frames:
        return 0, 0, 0.0
    total = len(frames) // frame_size
    if total <= 0:
        return 0, 0, 0.0
    views = [memoryview(frames)[index * frame_size:(index + 1) * frame_size]
             for index in range(total)]
    shares = []
    for block in views:
        gray = sum(1 for value in block
                   if _GLITCH_GRAY_LOW <= value <= _GLITCH_GRAY_HIGH)
        shares.append(gray / frame_size)
    ordered = sorted(shares)
    # 基线取 25 分位而不是中位数：损坏可能占片段的一半以上（实测 168 帧里 43 帧冻结、
    # 最长 40 帧），中位数会被拉高，把阈值推到不可达。低分位代表"这段素材平时长什么样"。
    baseline = ordered[len(ordered) // 4] if ordered else 0.0
    threshold = max(_GLITCH_GRAY_SHARE,
                    baseline * _GLITCH_BASELINE_RATIO + _GLITCH_BASELINE_MARGIN)
    suspicious = 0
    longest = 0
    worst = 0.0
    run_length = 0        # 当前连续可疑（灰占比超阈值）帧数
    run_frozen = 0        # 其中"与前一帧逐像素相同"的帧数（= 复制出来的填充帧）

    def motion(first, second):
        return sum(abs(a - b) for a, b in zip(first, second)) / frame_size

    for index, block in enumerate(views):
        share = shares[index]
        worst = max(worst, share)
        if share < threshold:
            run_length = run_frozen = 0
            continue
        run_length += 1
        if index > 0 and motion(block, views[index - 1]) < _GLITCH_FREEZE_DIFF:
            run_frozen += 1
        # 段首帧必然与前一帧不同（那是损坏开始的那一帧），冻结帧数达到门槛就把整段
        # 记入 suspicious（段首帧也算，它是同一段损坏的一部分）。
        if run_frozen >= _GLITCH_MIN_CONSECUTIVE:
            suspicious = max(suspicious, run_length)
            longest = max(longest, run_length)
    return suspicious, longest, worst


# ── "冻结段"（画面被顶替）检测 ────────────────────────────────────────────
# 2026-09-30 实测定性的另一类损坏，和上面的"灰块"不是一回事：B 站对同一场录播存在
# 两次转码产物，其中一次在某处**丢了约 20 帧动画（0.67 秒）并用上一帧顶替**，而音频
# 与整条时间轴都正常。观众看到的就是"这段糊掉/冻住"。
#
# 已知坏片段（缓存 6b20d3f3…，源 bilibili:BV1QH4y1N7pc 2028.6-2033.6s）与同一窗口的
# 好副本逐帧对齐后，偏移从 0 漂到 -20 帧再回到 0——即那 20 帧内容真的缺失了，任何
# 重编码/锐化都补不回来，只能换一份取回。
#
# **判据的口径**（为什么是这四个条件）：
#   * 只在**画面区**（左半幅）量：右侧弹幕面板本来就会长时间不动，而且好/坏两份的
#     弹幕静止段完全一致——整帧口径会把两件事混在一起，这正是前六次检测失败的原因。
#   * 静止段长度 ≥ ``_HOLD_MIN_FRAMES``（0.5 秒）只是**必要**条件，不是判据：
#     实测 37.6% 的健康片段都有 ≥16 帧的静止段（封面/待机/安静的瞬间）。
#   * 真正的判据是"这一段承载的是**一帧**的能量，而整段之外画面仍在动"：
#       - 段内最大帧间差 ≤ ``_HOLD_MAX_INSIDE_DELTA``：健康片段的长静止段内部仍残留
#         0.13-0.99 的真实运动（亚像素/颗粒），被顶替的段落只有 0.000-0.018；
#       - 段外中位帧间差 ≥ ``_HOLD_MIN_OUTSIDE_DELTA``：排除"整条片段本来就静止"
#         （那种片段段外也接近 0，静止是内容而不是故障）；
#       - 段内/段外中位比 ≤ ``_HOLD_MAX_RATIO``。
#   实测分离度：坏片段段内最大 0.0176，健康样本最低 0.1253（约 7 倍）；367 个健康
#   片段中同时满足"段长 ≥15 且段内 ≤0.05"的有 **0** 个（单看任何一条都会误报
#   10%-47%）。
#
# 语义同 ``segment_glitch_messages``：**宁可漏报也不误报**，任何异常都返回空列表。
_HOLD_CROP = "960:1080:0:0"     # 画面区：1920x1080 的左半幅（右半幅是弹幕面板）
_HOLD_WIDTH = 320
_HOLD_HEIGHT = 180
_HOLD_DELTA = 1.0               # 低于此值视为"这一帧没动"（同上方的 _GLITCH_FREEZE_DIFF 口径）
_HOLD_MIN_FRAMES = 15           # 静止段至少这么长（0.5 秒 @30fps）才进入判定
_HOLD_MAX_INSIDE_DELTA = 0.05   # 静止段内部**最大**帧间差（关键判据）
_HOLD_MIN_OUTSIDE_DELTA = 0.5   # 段外中位帧间差：低于此值说明整条片段本来就静止
_HOLD_MAX_RATIO = 0.02          # 段内/段外中位比
_HOLD_FPS = 30.0                # 只用来把帧数换算成秒，供日志阅读（不做时间换算依据）
_HOLD_TIMEOUT = 300.0

try:                            # numpy 只用来把逐帧统计向量化；拿不到就走纯 Python 路径
    import numpy as _HOLD_NUMPY
except Exception:               # noqa: BLE001 - 缺 numpy 不该让取回路径失败
    _HOLD_NUMPY = None


def _hold_mean_delta(first, second, frame_size: int) -> float:
    """两帧的平均绝对差（灰度 0-255）。"""
    return sum(abs(a - b) for a, b in zip(first, second)) / frame_size


def hold_passage(frames, width: int, height: int) -> dict[str, float] | None:
    """找最长的"没动"静止段并量出它的形态；纯函数，便于直接喂合成数据测试。

    返回 ``None`` 表示帧数不足、无法判定；否则返回 ``run / inside_max / inside_median /
    outside_median / ratio / frames``。判据由 :func:`segment_hold_messages` 施加。
    """
    frame_size = int(width) * int(height)
    if frame_size <= 0 or not frames:
        return None
    total = len(frames) // frame_size
    if total < _HOLD_MIN_FRAMES:
        return None
    views = [memoryview(frames)[index * frame_size:(index + 1) * frame_size]
             for index in range(total)]
    if _HOLD_NUMPY is not None:
        # 向量化：一次算完整条片段的帧间平均绝对差。逐字节跑 Python 循环在这个尺寸下
        # 约 0.8s/片段，向量化后约 0.03s——2292 个片段差出半小时，值得多一条降级路径。
        stack = _HOLD_NUMPY.frombuffer(bytes(frames[:total * frame_size]),
                                       dtype=_HOLD_NUMPY.uint8)
        stack = stack.reshape(total, frame_size).astype(_HOLD_NUMPY.int16)
        deltas = _HOLD_NUMPY.abs(stack[1:] - stack[:-1]).mean(axis=1).tolist()
    else:
        deltas = [_hold_mean_delta(views[index], views[index - 1], frame_size)
                  for index in range(1, total)]
    longest = 1
    run_start = 0
    current = 1
    start = 0
    for index, value in enumerate(deltas):
        if value < _HOLD_DELTA:
            if current == 1:
                start = index
            current += 1
            if current > longest:
                longest = current
                run_start = start
        else:
            current = 1
    if longest < 2:
        return {"run": float(longest), "inside_max": 0.0, "inside_median": 0.0,
                "outside_median": 0.0, "ratio": 0.0, "frames": float(total)}
    inside = deltas[run_start:run_start + longest - 1]
    outside = [value for index, value in enumerate(deltas)
               if not (run_start <= index < run_start + longest - 1)]
    inside_median = sorted(inside)[len(inside) // 2]
    outside_median = sorted(outside)[len(outside) // 2] if outside else 0.0
    return {
        "run": float(longest),
        "inside_max": max(inside),
        "inside_median": inside_median,
        "outside_median": outside_median,
        "ratio": (inside_median / outside_median) if outside_median else 0.0,
        "frames": float(total),
    }


def hold_passage_messages(path, timeout: float = _HOLD_TIMEOUT,
                          region: str | None = None) -> list[str]:
    """这次取回的片段里有没有"动画被顶替"的冻结段？返回说明行（空列表 = 没有）。

    参数 ``region`` 只给测试用（默认画面区）；任何异常都返回空列表——误报会白白重抓
    一遍，比漏报更糟，所以这里只报告证据非常明确的情况。
    """
    crop = region or _HOLD_CROP
    command = [
        str(FFMPEG_PATH), "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(path), "-an",
        "-vf", f"crop={crop},scale={_HOLD_WIDTH}:{_HOLD_HEIGHT}:flags=neighbor,format=gray",
        "-f", "rawvideo", "-",
    ]
    try:
        # CREATE_NO_WINDOW 是必须的：这是 GUI 进程，每跑一次 ffmpeg 都会闪出一个控制台
        # 窗口（项目里其他所有 ffmpeg 调用点都带这个标志；漏掉就会在下载片段时"秒弹秒关"）。
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:                                        # noqa: BLE001
        return []
    if getattr(result, "returncode", 1) != 0:
        return []
    raw = getattr(result, "stdout", None)
    if not raw or not isinstance(raw, (bytes, bytearray)):
        return []
    stats = hold_passage(bytes(raw), _HOLD_WIDTH, _HOLD_HEIGHT)
    if not stats:
        return []
    if stats["run"] < _HOLD_MIN_FRAMES:
        return []
    if stats["inside_max"] > _HOLD_MAX_INSIDE_DELTA:
        return []
    if stats["outside_median"] < _HOLD_MIN_OUTSIDE_DELTA:
        return []
    if stats["ratio"] > _HOLD_MAX_RATIO:
        return []
    seconds = stats["run"] / _HOLD_FPS
    return [
        f"the picture stops moving for {stats['run']:.0f} frames (~{seconds:.2f}s) while the "
        f"rest of the clip keeps moving (largest movement inside that passage: "
        f"{stats['inside_max']:.3f} against {stats['outside_median']:.2f} elsewhere)"
    ]


def segment_hold_messages(path, timeout: float = _HOLD_TIMEOUT) -> list[str]:
    """兼容包装：见 :func:`hold_passage_messages`。"""
    return hold_passage_messages(path, timeout=timeout)


def segment_glitch_messages(path, timeout: float = 180.0) -> list[str]:
    """片段能不能解出正常画面？返回说明行（空列表 = 干净）。

    用一次低分辨率灰度解码统计"整块灰 + 冻住"的帧（判定见 count_glitch_blocks）。
    任何异常都返回空列表——宁可漏报也不误报（误报会白白重抓一遍）。

    代价与可取消性（2026-09-27 审计后加）：
      * 只解片段开头 ``_GLITCH_MAX_SECONDS`` 秒（并限帧），长片段不再白烧几十秒；
      * 进程登记进 ``register_proc``（以前绕过登记表，Stop 杀不掉它，长片段会拖过
        关闭宽限期并弹出"上一次运行仍在关闭中"）。
    """
    try:
        if Path(path).stat().st_size < _GLITCH_CHECK_MIN_BYTES:
            return []
    except OSError:
        return []
    height = int(round(_GLITCH_SCALE * 9 / 16))
    command = [
        str(FFMPEG_PATH), "-hide_banner", "-nostdin",
        "-t", f"{_GLITCH_MAX_SECONDS:g}",
        "-i", str(path), "-an",
        "-frames:v", str(_GLITCH_MAX_SECONDS_AT_30FPS),
        "-vf", f"scale={_GLITCH_SCALE}:{height}",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ]
    process = None
    try:
        # 同 segment_corruption_messages：直接 subprocess 而不是 run_tracked
        # （本地文件、不解网络，且测试会 patch run_tracked 伪造网络命令）；
        # 但必须登记，否则取消时杀不掉。
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        register_proc(process)
        try:
            data = process.communicate(timeout=timeout)[0] or b""
        except subprocess.TimeoutExpired:
            return []
    except Exception:                                              # noqa: BLE001
        return []
    finally:
        if process is not None:
            unregister_proc(process)
            if process.poll() is None:
                try:
                    process.kill()
                    process.wait(timeout=10)
                except Exception:                                  # noqa: BLE001
                    pass
    if not isinstance(data, (bytes, bytearray)):
        return []
    suspicious, longest, worst = count_glitch_blocks(bytes(data),
                                                     _GLITCH_SCALE, height)
    if longest < _GLITCH_MIN_CONSECUTIVE:
        return []
    return [
        f"{suspicious} frame(s) decode to flat gray concealment blocks "
        f"(longest run {longest}, worst {worst:.0%} of the frame)"
    ]


def _refresh_with_backoff(
    refresh_func: Callable[[MediaSource], MediaSource | None],
    source: MediaSource,
    logger: Callable[[str], Any] | None = None,
    attempts: int = 3,
) -> MediaSource | None:
    """Retry a refresh with rate-limit backoff so one rate-limited resolve does not
    cascade into hard-retrying an expired URL. Re-raises the last failure."""
    from remote_rate import LimitedRefresher, ResolveLimiter
    if isinstance(refresh_func, LimitedRefresher):
        return refresh_func(source)
    limited = LimitedRefresher(
        refresh_func, limiter=ResolveLimiter(), retries=attempts, logger=logger
    )
    return limited(source)


# ── 落盘清晰度自检：抓到的这一档是不是源里的最高档？────────────────────────
# 策略是"永远抓最高档（或用户 Quality 上限档）；失败就重试 1-2 次，再不行跳过，
# 绝不改抓更低档"。所以落盘清晰度低于预期时只有两种可能，必须分开处理：
#   1. 源里明明有更高档 → 这次取回被降了档（或缓存里躺着旧的低档片段）：
#      不写缓存、争取多一次尝试；仍不行就如实交付并由编译侧点名。
#   2. 源的最高档本来就低（低码率上传、竖屏小分辨率）→ 不是降级，登记说明即可，
#      绝不能报成"画质下降"，否则低清源每次都挂着误导性告警。
# 容差与 compile 的 _QUALITY_DOWNSCALE_TOLERANCE 一致：1080→1088 取整不误报，
# 720→480（0.667）会被抓到。
_QUALITY_DOWNSCALE_TOLERANCE = 0.85
# "取回成功但档位不对"时额外争取的尝试次数（0 = 关掉这层）。
_QUALITY_RETRY_LIMIT = 1


def _video_quality_gate(source, path, audio_only: bool = False):
    """落盘片段的档位是否需要"重抓一次"？

    返回 (是否需要重取, 交付高度, 预期高度, 是否源内最高档)。**重试预算由调用方
    掌握**（取回循环用 `quality_retries` 限制只多试一次；缓存命中路径直接信这个
    结果，因为它不需要预算——不复用缓存本来就是免费的）。
    """
    if audio_only:
        return False, 0, 0, True
    expected = _video_expected_height(source)
    if expected <= 0:
        return False, 0, 0, True
    delivered = _display_height_of(delivered_video_size(path))
    if delivered <= 0:
        return False, 0, expected, True          # 量不出来就不动它
    source_best = _video_source_best_height(source)
    at_source_best = source_best <= 0 or delivered >= source_best
    if delivered >= expected * _QUALITY_DOWNSCALE_TOLERANCE:
        return False, delivered, expected, at_source_best
    if at_source_best:
        # 源里最高档就这个水平：不是降级，登记一次说明。
        return False, delivered, expected, True
    return True, delivered, expected, False


def _candidate_display_height(candidate: Mapping[str, Any] | None) -> int:
    """候选流的"档位高度"（短边）；未知返回 0。

    平台是按短边标档位的：1920x1080 是 1080p，1080x1920 也是 1080p，720x1280
    是 720p。用短边做刻度，横向源和竖屏源才能放在一起比较，不会把竖屏 1080x1920
    判成"低于横向 1080"。候选里没有 width 时退回 height（此时拿到的 height 本身
    就是平台标注的档位）。
    """
    if not isinstance(candidate, Mapping):
        return 0

    def number(name):
        try:
            value = int(candidate.get(name) or 0)
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    height = number("height")
    width = number("width")
    if width and height:
        return min(width, height)
    return height or width


def _video_expected_height(source: MediaSource) -> int:
    """这个片段本该交付的档位高度（短边；用户 Quality 上限已生效）；未知返回 0。"""
    candidates = [c for c in (getattr(source, "video_candidates", None) or [])
                  if isinstance(c, Mapping)]
    if not candidates:
        return 0
    current = str(source.video_url or "")
    for candidate in candidates:
        if str(candidate.get("url") or "") == current:
            height = _candidate_display_height(candidate)
            if height:
                return height
            break
    return _candidate_display_height(candidates[0])


def _rotate_video_candidate_to_range_media(source: MediaSource) -> bool:
    """把"只能顺序读的清单流"换成同画质或更高的直链流（DASH/range 可寻址）。

    :func:`_candidate_sort_key` 已经让直链档优先，这里是兜底：老版本抓到的缓存
    源、或源本身只给了清单档（``_stream_url`` 的回退路径）时，``video_url`` 仍可能
    是 playlist。ffmpeg 在这种输入上做 ``-ss`` 会从第 0 片顺序读（见
    ``_is_playlist_delivery``），一个深窗口能把单次取回跑满 60s 读超时才失败，
    每个 clip 都白等一轮。

    **只换不降**（同 :func:`_rotate_video_candidate`）：只在 height >= 当前档位的
    候选里换，且只换到"非清单"的 URL；换不动就返回 False，让调用方按原路径重试，
    绝不为了绕开清单而降清晰度。
    """
    candidates = [c for c in (getattr(source, "video_candidates", None) or [])
                  if isinstance(c, dict) and str(c.get("url") or "")]
    if not candidates:
        return False
    current = str(source.video_url or "")
    current_height = _candidate_height(
        next((c for c in candidates if str(c.get("url")) == current), None))
    if current_height <= 0:
        current_height = max([_candidate_height(c) for c in candidates] or [0])
    for candidate in candidates:
        url = str(candidate.get("url"))
        if url == current or _is_playlist_delivery(url):
            continue
        height = _candidate_height(candidate)
        if height and current_height and height < current_height:
            continue
        source.video_url = url
        headers = candidate.get("http_headers")
        if headers:
            source.video_headers = dict(headers)
        return True
    return False


def _video_source_best_height(source: MediaSource) -> int:
    """源里最高的显示高度（不看 Quality 上限）；未知返回 0。

    用来区分"被降档"和"源只有低清"：前者要重取并如实报告，后者是源侧限制。
    """
    heights = [_candidate_display_height(candidate)
               for candidate in (getattr(source, "video_candidates", None) or [])]
    return max(heights) if heights else 0


def selected_video_height(source: MediaSource) -> int:
    """当前选中的视频流的显示高度；未知返回 0。

    解析出来的最高档位就是"这个片段本该交付的清晰度"。落盘后拿它和文件实际
    分辨率比对（见 compile 的片段画质校验），就能把"某次取回被降到了低档位"
    这种平时看不出来的故障变成日志里的一行。``max_height``（Max Download
    Quality）已经在这一步之前作用过，所以这里是"用户允许的最高档"而不是
    "站点提供的最高档"。
    """
    return _video_expected_height(source)


# ── 落盘片段的实际分辨率（一次极轻量的 ffmpeg 探测）────────────────────────
# 取回后要判断"拿到的这一档是不是源里的最高档"。**不能**用纯 Python 解析 SPS：
# B 站/Twitch 的片段是 mp4，SPS 放在 avcC 盒里而不是 annex-B 码流里，直接在
# mdat 里扫起始码会被伪起始码骗到（实测 40 个片段全部解析失败或给出荒谬尺寸）。
# 所以这里用一次刻意的最小化 ffmpeg 探测：只解 2 帧、最小的分析量，输出到 null，
# 从 `Stream ... Video: ... WxH` 拿尺寸。一次进程、无解码负担，失败返回 None。
_VIDEO_SIZE_TIMEOUT = 20.0


def delivered_video_size(path) -> tuple[int, int] | None:
    """落盘片段的 (宽, 高)；探测不出来返回 None（宁可漏报也不误报）。

    ``-v error`` 不会打印输入流信息，所以这里用 ``-v info`` 只抓 `Video:` 那一行，
    并且只解码 2 帧到 null（分析量也压到最小），成本约等于一次容器探测。
    """
    command = [
        str(FFMPEG_PATH), "-hide_banner", "-v", "info",
        "-probesize", "512k", "-analyzeduration", "500000",
        "-i", str(path), "-map", "0:v:0", "-frames:v", "2", "-f", "null", "-",
    ]
    try:
        result = run_tracked(command, timeout=_VIDEO_SIZE_TIMEOUT, text=True)
    except Exception:                                              # noqa: BLE001
        return None
    stderr = str(getattr(result, "stderr", None) or "")
    video_line = ""
    for line in stderr.splitlines():
        if "Video:" in line and "Stream #" in line:
            video_line = line
            break
    if not video_line:
        return None
    match = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video_line)
    if not match:
        return None
    try:
        return int(match.group(1)), int(match.group(2))
    except (TypeError, ValueError):
        return None


def _display_height_of(size: tuple[int, int] | None) -> int:
    """(宽, 高) → 档位高度（短边）。

    与 `_candidate_display_height` 同一把尺子：平台按短边标档，所以 1920x1080 与
    1080x1920 都是 1080、1280x720 与 720x1280 都是 720。这样横向源与竖屏源可以
    用同一个阈值比较，不会把竖屏 1080x1920 判成"低于横向 1080"。
    """
    if not size:
        return 0
    width, height = size
    return int(min(width, height))


def _candidate_height(candidate: Mapping[str, Any] | None) -> int:
    """候选流的原始 height 字段；未知返回 0。

    **轮换同档判定用这个，不用显示高度**：竖屏候选的 height 是 720/1080，
    横向源是 1080/720/480，用同一把尺子（原始 height）比才不会把"竖屏 720"
    错当成"低于横向 1080"。显示高度那把尺子只用于"落盘清晰度 vs 源最高档"
    的画质判定。
    """
    if not isinstance(candidate, Mapping):
        return 0
    try:
        value = int(candidate.get("height") or 0)
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def _rotate_video_candidate(source: MediaSource) -> bool:
    """无视频流失败后轮换到同画质或更高的视频候选（不同 CDN 边缘/格式）。

    视频输入拿不到帧而音频输入正常（音频走另一个 host）→ 产出只有音轨的
    片段。给该源一次换线机会；没有其他不同 URL 的候选时返回 False。

    **只换不降**：候选列表里既有"同一档位的另一个 CDN 边缘"也有"更低清晰度
    的档位"（B 站 720p/480p/360p 是三个独立 format_id + 独立 URL）。一次
    偶发的 CDN 边缘故障如果顺手换到低档位，片段就以低分辨率落了盘并进了
    缓存——成片里表现为"偶尔糊掉的片段"，而且因为编译只会把它放大到目标
    尺寸，事后完全看不出来源是 480p（实测：同一批 233 个片段里有 12 个
    480p/360p，而同源兄弟片段都是 720p/1080p，写入时间交错在同一分钟内）。
    所以这里只在 height >= 当前 height 的候选里换线；一个都没有就返回
    False，让调用方走原来的"重试同一 URL / refresh"路径——宁可让这个片段
    显式失败并在日志里报出来，也不静默降画质。同档位的多 CDN 镜像不受影响
    （height 相等），跨平台的换线恢复能力保持不变。
    """
    candidates = [c for c in (getattr(source, "video_candidates", None) or [])
                  if isinstance(c, dict) and str(c.get("url") or "")]
    current = str(source.video_url or "")
    urls = [str(c.get("url")) for c in candidates]
    try:
        current_index = urls.index(current)
    except ValueError:
        current_index = -1
    current_height = _candidate_height(
        candidates[current_index] if current_index >= 0 else None)
    if current_height <= 0:
        # 当前流不在候选表里 / 探测不到高度（未知尺寸的源）：退化成
        # "只换 URL 中最好的那一档"，绝不低于候选表里的最高高度。
        current_height = max([_candidate_height(c) for c in candidates] or [0])
    for step in range(1, len(urls) + 1):
        idx = (current_index + step) % len(urls)
        if urls[idx] == current:
            continue
        height = _candidate_height(candidates[idx])
        # 两侧都未知（如单一直播流/无 height 元数据的源）按同档位处理：
        # 此时"换一个 URL"就是换一个边缘，不存在画质差异。
        if height and current_height and height < current_height:
            continue
        source.video_url = urls[idx]
        headers = candidates[idx].get("http_headers")
        if headers:
            source.video_headers = dict(headers)
        return True
    return False


# ═══ 片段落点校验（placement verification）═══════════════════════════════════
# 取回的区间不一定是请求的区间。"内容整体挪了、时长却完全正确"是同一类故障：
#   * Twitch（fMP4 HLS 视频轨，VOD 2840821927 @15501.40s）：窗口里的内容比请求
#     位置晚 0.61s，而同一位置的 audio-only 轨是准的（+0.01s）。同一 VOD 在
#     15493.40/15503.40 却完全准确——说明是"某个请求位置刚好落进坏区间"
#     （playlist 段偏移与段内媒体时间戳不一致），不是整条流的固定偏移。
#   * Bilibili Audio Cache（BV1NG4y1r7nK）：缓存的检测音频与线上流整体差
#     3.25s，时间戳在缓存里是对的，落到流上就早了 3.25s（与请求位置无关）。
# 用户看到的就是"clip 太早停/开头被吃掉"。这类问题只能在内容层面测：把 clip
# 开头的音频与"检测时间轴"做逐延迟归一化互相关，量出真实落点偏移 δ 再修。
#   1. |δ| ≤ 容差 → 不动（绝大多数 clip，只多两次本地解码）。
#   2. 按 start−δ 重取（Bilibili 这类整体偏移，实测一次就落到目标上）。
#   3. 仍不准 → 带 pre-roll 重取，按量出来的偏移在本地裁（Twitch 这类"请求
#      位置落进坏区间"的情况，实测 pre-roll 后 δ=-0.02s，裁出来 δ=-0.00s）。
# 修不动就保留原片段并记录（可见性优先），校验本身的任何异常都不让 clip 失败。
_PLACEMENT_SR = 8000                # 互相关采样率
_PLACEMENT_TOLERANCE = 0.15         # |δ| ≤ 该值视为对齐（≈2 帧 @60fps 余量）
_PLACEMENT_PROBE_SECONDS = 4.0
_PLACEMENT_MAX_LAG = 8.0            # 在"意图位置 ± 该值"范围内找峰值
_PLACEMENT_STABLE_SPREAD = 0.25     # 头/尾两次测量的最大分歧（超过即视为内部错乱）
_PLACEMENT_PREROLL = 8.0            # 修复用 pre-roll / post-roll
_PLACEMENT_MAX_SPAN = 180.0         # 参与测量的最大跨度（超长合并 clip 不必整段进 FFT）
_PLACEMENT_MIN_CORRELATION = 0.5    # 峰值质量门槛：低于它不修（宁可不动）
_PLACEMENT_PEAK_MARGIN = 0.92       # 最佳峰须明显高于次佳峰（挖掉 ±0.5s 后的）
_PLACEMENT_MIN_LEVEL = 40.0         # int16 RMS 下限：静音区间测不了
_PLACEMENT_CACHE_SPREAD = 1.5       # 缓存抽查：两个采样点允许的最大偏移分歧
_PLACEMENT_CACHE_KEY = "cache_placement"   # 缓存 sidecar 里的抽查结果字段
_CACHE_START_TOLERANCE = 0.05       # 片段缓存命中：起点允许的偏差
_PLACEMENT_DECODE_TIMEOUT = 120.0
_placement_records: list[dict[str, Any]] = []
_placement_lock = threading.Lock()


def reset_placement_records() -> None:
    """Clear the per-run placement log (called before materialize)."""
    with _placement_lock:
        _placement_records.clear()


def placement_records() -> list[dict[str, Any]]:
    """Per-clip placement measurements taken while fetching remote segments."""
    with _placement_lock:
        return list(_placement_records)


def _record_placement(record: dict[str, Any]) -> None:
    with _placement_lock:
        _placement_records.append(record)


def _placement_numpy():
    """numpy 是打包依赖，但只在真正做落点校验时才需要（惰性导入）。"""
    try:
        import numpy
    except Exception:                                    # pragma: no cover - 环境问题
        return None
    return numpy


def _placement_source_label(source) -> str:
    return f"{getattr(source, 'platform', None) or 'remote'}:" \
           f"{getattr(source, 'source_id', None) or '?'}"


def _cached_reference_path(source, cache_store) -> Path | None:
    """The cached detection audio for ``source`` when it is already on disk."""
    if cache_store is None:
        return None
    try:
        cached = resolve_cached_audio(source, cache_store)
    except Exception:                                    # noqa: BLE001
        return None
    if cached is None:
        return None
    path = Path(cached)
    return path if path.is_file() else None


def _decode_placement_pcm(path, start=None, duration=None):
    """Decode a window of a local file to mono int16 samples (None on failure).

    Uses a plain ``subprocess.run`` (like ``compile._decode_audio_region``): this
    is a short local decode that runs two or three times per clip, and
    ``run_tracked``'s watchdog polling costs ~0.3s per call — measurable at this
    frequency. Cancellation stays responsive because the network fetches and the
    repair cut (the long steps) all go through the tracked runners.
    """
    numpy = _placement_numpy()
    if numpy is None:
        return None
    command = [str(FFMPEG_PATH), "-v", "error"]
    if start is not None:
        command += ["-ss", f"{max(0.0, float(start)):.3f}"]
    if duration is not None:
        command += ["-t", f"{max(0.05, float(duration)):.3f}"]
    command += ["-i", str(path), "-vn", "-map", "0:a:0?", "-ac", "1",
                "-ar", str(int(_PLACEMENT_SR)), "-f", "s16le", "-"]
    try:
        result = subprocess.run(command, capture_output=True,
                                timeout=_PLACEMENT_DECODE_TIMEOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:                                    # noqa: BLE001
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    samples = numpy.frombuffer(result.stdout, dtype=numpy.int16).astype(numpy.float64)
    return samples if len(samples) else None


def _placement_level(samples) -> float:
    if samples is None or len(samples) == 0:
        return 0.0
    return math.sqrt(float((samples * samples).mean()))


def _placement_span(duration) -> float:
    """How much of the clip is measured.

    A merged/very long clip does not need its whole length in the correlation:
    the head and a second probe inside the measured span are enough to tell a
    uniform offset from an internally scrambled window, and capping the span
    keeps the reference window, the decode and the FFT bounded.
    """
    return max(0.0, min(float(duration), _PLACEMENT_MAX_SPAN))


def _slice_reference(samples, base, at, seconds):
    """Slice ``seconds`` of reference audio that starts at absolute time ``at``."""
    numpy = _placement_numpy()
    if numpy is None or samples is None:
        return None
    start = int(round((float(at) - float(base)) * _PLACEMENT_SR))
    length = int(round(float(seconds) * _PLACEMENT_SR))
    if start < 0 or length <= 0 or start + length > len(samples):
        return None
    return samples[start:start + length]


def _locate_probe(probe, region, region_base, intended, max_lag=_PLACEMENT_MAX_LAG):
    """Locate ``probe`` inside ``region`` near absolute time ``intended``.

    Returns ``(correlation, measured_seconds)`` or None when the match is too
    weak or ambiguous to trust. Per-lag energy normalisation is required: with a
    global normalisation a short probe against a long region peaks at about
    sqrt(len(probe)/len(region)) no matter where it actually belongs, which is
    how an earlier investigation wrongly concluded "the content is uncorrelated".
    """
    numpy = _placement_numpy()
    if numpy is None or probe is None or region is None:
        return None
    count = int(len(probe))
    if count < _PLACEMENT_SR // 2 or len(region) < count:
        return None
    if _placement_level(probe) < _PLACEMENT_MIN_LEVEL:
        return None
    lag = int(round(max(0.0, float(max_lag)) * _PLACEMENT_SR))
    center = int(round((float(intended) - float(region_base)) * _PLACEMENT_SR))
    low = max(0, center - lag)
    high = min(len(region) - count, center + lag)
    if high <= low:
        return None
    window = region[low:high + count]
    base = float(region_base) + low / _PLACEMENT_SR
    centered_probe = probe - probe.mean()
    centered = window - window.mean()
    energy = float((centered_probe ** 2).sum())
    if energy <= 0:
        return None
    size = 1 << int(numpy.ceil(numpy.log2(len(centered) + count)))
    cross = numpy.fft.irfft(
        numpy.fft.rfft(centered, size) * numpy.conj(numpy.fft.rfft(centered_probe, size)),
        size)[:len(centered) - count + 1]
    cumulative = numpy.concatenate(([0.0], numpy.cumsum(centered ** 2)))
    denominator = numpy.sqrt((cumulative[count:] - cumulative[:-count]) * energy)
    values = numpy.divide(cross, denominator, out=numpy.zeros_like(cross),
                          where=denominator > 0)
    index = int(numpy.argmax(values))
    peak = float(values[index])
    if peak < _PLACEMENT_MIN_CORRELATION:
        return None
    # 歧义检查：把最佳峰 ±0.5s 挖掉后，次佳峰不能接近最佳峰（音乐/重复段落会
    # 出现多个等高峰，此时任何"纠正"都是猜）。
    guard = max(1, int(0.5 * _PLACEMENT_SR))
    others = numpy.concatenate((values[:max(0, index - guard)],
                                values[min(len(values), index + guard + 1):]))
    if len(others) and float(others.max()) > peak * _PLACEMENT_PEAK_MARGIN:
        return None
    return peak, base + index / _PLACEMENT_SR


class _PlacementReference:
    """Audio of the detection timeline, used to locate a clip's real content.

    Audio Cache batches detect on the cached file, so that file is the authority
    (a local full download: no seek involved, absolutely trustworthy). Remote
    Stream batches detect on the live audio-only rendition, so a small window of
    it is fetched — a few hundred KB, ~1% of the video clip it validates.
    """

    def __init__(self, source, mode, cache_store, scratch_dir, logger=None):
        self.source = source
        self.mode = str(mode or "auto")
        self.cache_store = cache_store
        self.scratch_dir = Path(scratch_dir) if scratch_dir else Path(tempfile.gettempdir())
        self.logger = logger
        self.cached = (_cached_reference_path(source, cache_store)
                       if self.mode in ("cache", "auto") else None)
        self._windows: dict[tuple[float, float], Any] = {}

    @property
    def available(self) -> bool:
        if self.cached is not None:
            return True
        # Audio Cache 批次的时间戳定义在缓存音频上：缓存不在时绝不能用线上流当
        # 参照（两者本来就可能差好几秒，那会把 clip 对齐到错误的时间轴），
        # 而是放弃校验、保留原片段。Remote Stream / auto 才允许现取线上音频。
        if self.mode == "cache":
            return False
        return bool(getattr(self.source, "audio_url", None))

    @property
    def absolute(self) -> bool:
        """True when the reference needs no self-check (a local full download)."""
        return self.cached is not None

    def read(self, start, seconds):
        key = (round(float(start), 2), round(float(seconds), 2))
        if key not in self._windows:
            self._windows[key] = self._read(start, seconds)
        return self._windows[key]

    def _read(self, start, seconds):
        start = max(0.0, float(start))
        seconds = float(seconds)
        if seconds <= 0:
            return None
        if self.cached is not None:
            samples = _decode_placement_pcm(self.cached, start, seconds)
            if samples is not None:
                return samples, start
            return None
        if self.mode == "cache" or not getattr(self.source, "audio_url", None):
            return None
        try:
            handle, name = tempfile.mkstemp(prefix=".placement-ref-", suffix=".wav",
                                            dir=str(self.scratch_dir))
            os.close(handle)
        except OSError:
            return None
        window_path = Path(name)
        try:
            fetch_segment(self.source, start, start + seconds, window_path,
                          timeout=None, retries=1, audio_only=True,
                          codec="pcm_s16le", verify_placement=False,
                          allow_covering_cache=False, logger=None)
            samples = _decode_placement_pcm(window_path)
        except InterruptedError:
            raise
        except Exception:                                # noqa: BLE001
            return None
        finally:
            try:
                window_path.unlink(missing_ok=True)
            except OSError:
                pass
        if samples is None or len(samples) == 0:
            return None
        return samples, start


def measure_clip_placement(path, nominal_start, duration, read_reference):
    """Measure where a local clip file's content actually sits on the timeline.

    ``nominal_start`` is the media time the file's first sample is supposed to
    hold. Returns ``{"delta", "head", "tail", "spread", "stable",
    "correlation", "probes"}`` in seconds — ``delta`` > 0 means the content sits
    that much LATER than intended (the beginning of the moment got cut off) —
    or None when it cannot be measured (silence, no reference, weak/ambiguous
    match, too short).
    """
    if read_reference is None:
        return None
    duration = float(duration)
    span = _placement_span(duration)
    if span < 2.0:
        return None
    probe_seconds = min(_PLACEMENT_PROBE_SECONDS, max(1.0, span * 0.4))
    head_at = 0.2
    tail_at = max(head_at, span - probe_seconds - 0.2)
    head = _decode_placement_pcm(path, head_at, probe_seconds)
    if head is None or len(head) < _PLACEMENT_SR // 2:
        return None
    tail = _decode_placement_pcm(path, tail_at, probe_seconds) \
        if tail_at > head_at + 0.5 else None
    span_start = max(0.0, float(nominal_start) - _PLACEMENT_MAX_LAG)
    span_seconds = (float(nominal_start) + span + _PLACEMENT_MAX_LAG) - span_start
    reference = read_reference(span_start, span_seconds)
    if reference is None:
        return None
    samples, base = reference
    found = []
    for name, samples_probe, at in (("head", head, float(nominal_start) + head_at),
                                    ("tail", tail, float(nominal_start) + tail_at)):
        if samples_probe is None:
            continue
        hit = _locate_probe(samples_probe, samples, base, at)
        if hit is not None:
            found.append((name, hit[0], hit[1] - at))
    if not found:
        return None
    head_delta = next((delta for name, _corr, delta in found if name == "head"), None)
    tail_delta = next((delta for name, _corr, delta in found if name == "tail"), None)
    deltas = [delta for _name, _corr, delta in found]
    spread = (max(deltas) - min(deltas)) if len(deltas) > 1 else 0.0
    # 只有尾部探针可测时不算"一致"：便宜的做法（改请求区间）动的是整段内容，
    # 而尾部偏移并不代表开头（开头可能是淡入/静音，量不出来）。头部单点可测
    # 就够了——落点偏移本来就是按开头定义的。
    stable = spread <= _PLACEMENT_STABLE_SPREAD and (len(found) > 1 or head_delta is not None)
    return {"delta": sum(deltas) / len(deltas),
            "head": head_delta, "tail": tail_delta, "spread": spread,
            "stable": stable,
            "correlation": max(corr for _name, corr, _delta in found),
            "probes": len(found)}


def _placement_reference_stable(reference, nominal_start, duration) -> bool:
    """Is the reference's own timeline self-consistent?

    Only Remote Stream mode needs this: there the reference is a freshly fetched
    window of the same rendition family the clip comes from, so a rendition that
    misplaces content on seek could bias the measurement (and "correcting" a
    good clip is worse than doing nothing). Re-read the same span with a
    pre-roll — a different window plan — and require the overlap to agree.
    """
    span_start = max(0.0, float(nominal_start) - _PLACEMENT_MAX_LAG)
    span_seconds = ((float(nominal_start) + _placement_span(duration)
                     + _PLACEMENT_MAX_LAG) - span_start)
    first = reference.read(span_start, span_seconds)
    if first is None:
        return False
    shifted = reference.read(max(0.0, span_start - _PLACEMENT_PREROLL),
                             span_seconds + _PLACEMENT_PREROLL)
    if shifted is None:
        return False
    probe_at = span_start + min(3.0, span_seconds / 3.0)
    probe = _slice_reference(first[0], first[1], probe_at, _PLACEMENT_PROBE_SECONDS)
    if probe is None:
        return False
    hit = _locate_probe(probe, shifted[0], shifted[1], probe_at)
    if hit is None:
        return False
    return abs(hit[1] - probe_at) <= _PLACEMENT_TOLERANCE


def _placement_fetch(source, fetch_start, fetch_end, destination, *, timeout,
                     stall_timeout, progress_callback, logger, refresh_func=None,
                     audio_only=False, codec=None) -> bool:
    """Fetch one repair window into ``destination`` (False when it failed).

    Written to its own path so the already-fetched clip stays usable: a repair
    that fails must leave the original segment untouched. Cache is bypassed on
    purpose — a repair must read the stream, not the very data being checked.
    ``timeout`` is normally None so the fetch sizes its own budget from the
    repair window (the pre-roll window is bigger than the clip it repairs).
    """
    if fetch_start < 0 or fetch_end <= fetch_start:
        return False
    destination = Path(destination)
    destination.unlink(missing_ok=True)
    try:
        fetch_segment(source, float(fetch_start), float(fetch_end), destination,
                      cache_store=None, timeout=timeout, retries=1, logger=logger,
                      progress_callback=progress_callback,
                      stall_timeout=stall_timeout, verify_placement=False,
                      allow_covering_cache=False, refresh_func=refresh_func,
                      audio_only=bool(audio_only), codec=codec)
    except InterruptedError:
        raise
    except Exception as exc:                             # noqa: BLE001
        if logger is not None:
            logger(f"Clip placement repair fetch failed "
                   f"({fetch_start:g}-{fetch_end:g}s): {_sanitize_ffmpeg_detail(exc)}")
        return False
    return destination.is_file() and destination.stat().st_size > 0


def _placement_cut(window_file, offset, duration, output_file, *, has_audio,
                   timeout, logger=None, audio_only=False, codec=None) -> bool:
    """Cut [offset, offset+duration] out of a local window file (exact trim).

    Reuses the fMP4 window path's cut command, so a repaired clip is byte-for-byte
    the same kind of file as a normal one (compile cannot tell them apart).
    """
    command = build_local_window_command(
        window_file, 0.0, 0.0, float(offset), float(offset) + float(duration),
        output_file, audio_only=bool(audio_only), codec=codec,
        has_audio=bool(has_audio))
    try:
        result = run_tracked(command, timeout=timeout, text=True)
    except InterruptedError:
        raise
    except Exception as exc:                             # noqa: BLE001
        if logger is not None:
            logger(f"Clip placement cut failed: {_sanitize_ffmpeg_detail(exc)}")
        return False
    return_code = getattr(result, "returncode", 0)
    if return_code != 0:
        if logger is not None:
            logger(f"Clip placement cut failed (rc={return_code}): "
                   f"{_sanitize_ffmpeg_detail(getattr(result, 'stderr', '') or '')}")
        return False
    return Path(output_file).is_file() and Path(output_file).stat().st_size > 0


def cached_segment_is_aligned(source, path, nominal_start, duration, *, cache_store=None,
                              mode="auto", logger=None, scratch_dir=None) -> bool | None:
    """Is a cached segment's content still on the detected moment?

    True/False when it can be measured, None when it cannot (silence, a missing
    reference, a weak match) — in which case the caller keeps using the cache.
    ``scratch_dir`` should be a temp directory: for a stream reference the
    fetcher writes a window file, and the cache tree is not the place for it.
    """
    reference = _PlacementReference(source, mode, cache_store,
                                    scratch_dir or Path(path).parent, logger=logger)
    if not reference.available:
        return None
    measured = measure_clip_placement(path, nominal_start, duration, reference.read)
    if measured is None:
        return None
    return abs(float(measured["delta"])) <= _PLACEMENT_TOLERANCE


def cached_segment_span(path):
    """(nominal start, duration) a cached segment claims, or None if unknown.

    ``CacheStore.find_cached_segment`` may return a *covering* entry — a
    reverify/preview window that spans the requested clip — so the file's head is
    not necessarily the requested window's head. Measuring against the wrong
    origin would report a bogus offset and re-download a perfectly good clip, so
    the entry's own sidecar metadata is the only safe origin.
    """
    try:
        metadata = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        start = float(metadata["start"])
        end = float(metadata["end"])
    except Exception:                                    # noqa: BLE001
        return None
    if not math.isfinite(start) or not math.isfinite(end) or end - start < 2.0:
        return None
    return start, end - start


def correct_clip_placement(source, path, nominal_start, duration, *, cache_store=None,
                           mode="auto", logger=None, timeout=None, stall_timeout=30,
                           progress_callback=None, refresh_func=None,
                           has_audio=None, audio_only=False, codec=None) -> dict[str, Any]:
    """Measure a fetched clip's content position and repair it when it drifted.

    Always returns a record (also appended to ``placement_records()`` for the
    run summary) and never raises for a repair problem: the calling fetch is
    already successful, a clip with imperfect placement beats no clip at all.
    """
    path = Path(path)
    record: dict[str, Any] = {
        "name": _placement_source_label(source),
        "start": float(nominal_start),
        "end": float(nominal_start) + float(duration),
        "delta": None, "head": None, "tail": None, "correlation": None,
        "action": "unmeasurable", "corrected": False, "mislocated": False,
        "delta_before": None, "reason": "",
    }
    reference = _PlacementReference(source, mode, cache_store, path.parent, logger=logger)
    if not reference.available:
        record["reason"] = "no-reference"
        _record_placement(record)
        return record
    measured = measure_clip_placement(path, nominal_start, duration, reference.read)
    if measured is None:
        record["reason"] = "unmeasurable"
        _record_placement(record)
        return record
    record.update({key: measured[key] for key in
                   ("delta", "head", "tail", "correlation", "spread")})
    # 修复成功后 delta 会被替换成"修复后"的值；原始偏移单独留一份给汇总。
    record["delta_before"] = record["delta"]
    delta = float(measured["delta"])
    if abs(delta) <= _PLACEMENT_TOLERANCE:
        record["action"] = "aligned"
        _record_placement(record)
        return record
    record["mislocated"] = True
    if not measured["stable"]:
        # 头尾量出来的偏移不一致：窗口内部被拉伸/错乱，没有单一的平移量可修。
        record["action"] = "unstable"
        _record_placement(record)
        return record
    if not reference.absolute and not _placement_reference_stable(
            reference, float(nominal_start), float(duration)):
        record["action"] = "reference-unstable"
        _record_placement(record)
        return record
    if logger is not None:
        logger(f"Clip {record['start']:g}-{record['end']:g}s content sits "
               f"{delta:+.2f}s off the detection timeline "
               f"(correlation {measured['correlation']:.2f}); re-aligning")
    # 修复的代价与 clip 长度成正比（重取同长度窗口，pre-roll 那条再多 16s）：这是
    # 把整段内容搬到正确位置的必要成本，且只有偏移的 clip 才会付。每次修复都用
    # 自己的自适应 timeout 取，取不到就退回"保留原片段 + 汇报"，不会把 clip 弄丢。
    if has_audio is None:
        has_audio = source_has_embedded_audio(source)
    # 候选文件名必须保留原扩展名：裁剪命令的输出格式由扩展名决定（.mp4/.m4a/.wav）。
    candidate = path.with_name(f"{path.stem}.placement{path.suffix}")
    duration = float(duration)
    # 修法 1：整体平移请求区间。Bilibili Audio Cache 那种"缓存与流整体差 X 秒"
    # 一次就够（实测请求 +3.25s 后内容正好落在目标上）。
    if _placement_fetch(source, float(nominal_start) - delta,
                        float(nominal_start) - delta + duration, candidate,
                        timeout=None, stall_timeout=stall_timeout,
                        progress_callback=progress_callback, logger=logger,
                        refresh_func=refresh_func, audio_only=audio_only, codec=codec):
        re_measured = measure_clip_placement(candidate, nominal_start, duration,
                                             reference.read)
        if re_measured is not None and abs(re_measured["delta"]) <= _PLACEMENT_TOLERANCE:
            os.replace(candidate, path)
            record.update({"action": "shifted", "corrected": True,
                           "delta": re_measured["delta"], "head": re_measured["head"],
                           "tail": re_measured["tail"],
                           "correlation": re_measured["correlation"]})
            _record_placement(record)
            return record
        candidate.unlink(missing_ok=True)
    # 修法 2：带 pre-roll 重取，按量出来的偏移在本地裁。Twitch 那种"某个请求
    # 位置落进坏区间"的偏移（±1-2s 的窄带）平移请求救不了，pre-roll 能绕开。
    pre = _PLACEMENT_PREROLL
    pre_start = max(0.0, float(nominal_start) - pre)
    pre_end = float(nominal_start) + duration + pre
    if _placement_fetch(source, pre_start, pre_end, candidate, timeout=None,
                        stall_timeout=stall_timeout,
                        progress_callback=progress_callback, logger=logger,
                        refresh_func=refresh_func, audio_only=audio_only, codec=codec):
        pre_duration = _segment_duration(candidate) or (pre_end - pre_start)
        inside = measure_clip_placement(candidate, pre_start, pre_duration, reference.read)
        # 窗口开头的静音会让 head 探针过不了 level 门限（head=None → stable=False），
        # 但窗口本身可能已经完全对齐：Typicatly 那 19 段就是卡在这里——pre-roll
        # 窗口每个可测点都在 −0.021s，按名义偏移裁出来就是对的，却因为 head 不可测
        # 放弃了整个修法 2。所以"head 不可测、其余探针一致对齐"时按窗口原点处理
        # （head 视为 0.0），照常本地裁；裁完仍要重测通过，猜错不会被留下。
        usable_head = None if inside is None else inside["head"]
        if (usable_head is None and inside is not None and inside["tail"] is not None
                and abs(float(inside["delta"])) <= _PLACEMENT_TOLERANCE):
            if logger is not None:
                logger("Pre-roll window's head probe is silent but the rest of the "
                       "window is aligned; cutting it at the nominal offset")
            usable_head = 0.0
        if (inside is not None and usable_head is not None
                and (inside["stable"] or usable_head == 0.0)):
            # 窗口内"意图起点"的位置：窗口自身的落点偏移是 head，窗口里偏移 o 的
            # 内容对应的媒体时间 = pre_start + o + head，令它等于意图起点即可。
            # （实测 Twitch：pre_start=15495.40、head=-0.02 → 偏移 6.02s。）
            offset = (float(nominal_start) - pre_start) - float(usable_head)
            if offset >= 0.0 and offset + duration <= pre_duration + _PLACEMENT_TOLERANCE:
                cut = path.with_name(f"{path.stem}.cut{path.suffix}")
                cut.unlink(missing_ok=True)
                if _placement_cut(candidate, offset, duration, cut, has_audio=has_audio,
                                  timeout=timeout, logger=logger, audio_only=audio_only,
                                  codec=codec):
                    final = measure_clip_placement(cut, nominal_start, duration,
                                                   reference.read)
                    if (final is not None
                            and abs(final["delta"]) <= _PLACEMENT_TOLERANCE):
                        os.replace(cut, path)
                        record.update({"action": "preroll", "corrected": True,
                                       "offset": offset, "delta": final["delta"],
                                       "head": final["head"], "tail": final["tail"],
                                       "correlation": final["correlation"]})
                        _record_placement(record)
                        return record
                cut.unlink(missing_ok=True)
        candidate.unlink(missing_ok=True)
    record["action"] = "unfixed"
    if logger is not None:
        logger(f"Clip {record['start']:g}-{record['end']:g}s could not be re-aligned "
               f"({delta:+.2f}s off); keeping it as fetched")
    _record_placement(record)
    return record


def _placement_stream_self_consistent(reference, position, probe_seconds) -> bool:
    """Is the live reference's own timeline self-consistent at ``position``?

    Second opinion before telling the user their cached audio is out of sync:
    re-read the same span with a pre-roll (a different window plan) and require
    the overlap to agree. A rendition whose seek is unreliable at that position
    would otherwise produce a false "your cache drifted" warning.
    """
    first = reference.read(max(0.0, float(position) - _PLACEMENT_MAX_LAG),
                           float(probe_seconds) + 2 * _PLACEMENT_MAX_LAG)
    if first is None:
        return False
    probe = _slice_reference(first[0], first[1], float(position), float(probe_seconds))
    if probe is None:
        return False
    shifted = reference.read(
        max(0.0, float(position) - _PLACEMENT_MAX_LAG - _PLACEMENT_PREROLL),
        float(probe_seconds) + 2 * _PLACEMENT_MAX_LAG + _PLACEMENT_PREROLL)
    if shifted is None:
        return False
    hit = _locate_probe(probe, shifted[0], shifted[1], float(position))
    return hit is not None and abs(hit[1] - float(position)) <= _PLACEMENT_TOLERANCE


def _cache_drift_lines(source, path, at, delta, checked, spread=None) -> list[str]:
    """The warning shown when a cached detection audio is off the stream.

    Deliberately hedged about the cause: a cache↔stream mismatch means either the
    cached download has duplicated/missing audio (re-download it) or the
    rendition's own seek is unreliable at that position (re-downloading changes
    nothing). The clips are re-aligned individually either way.
    """
    varies = ""
    if spread is not None and spread > _PLACEMENT_CACHE_SPREAD:
        varies = (f" The offset varies by {spread:.1f}s between the sampled "
                  f"positions, which points at duplicated/missing audio inside the "
                  f"cached download rather than a single constant shift.")
    return [
        f"Cached audio for {_placement_source_label(source)} disagrees with the live "
        f"stream by up to {delta:+.2f}s (worst at {at / 60:.0f}min, "
        f"{checked} position(s) checked).{varies}",
        f"Clips from this source are re-aligned individually while fetching, so they "
        f"still land on the detected moment. If the exported timestamps look shifted "
        f"when you check them against the VOD, delete {path.name} from the remote "
        f"cache so it is downloaded again; if they look right, this is the stream's "
        f"own seek rather than your cache and nothing needs to be done.",
    ]


def _load_cache_check(cache_path) -> dict[str, Any] | None:
    """The previous verification of this exact cache file, if it still applies.

    The Audio Cache pre-pass is deliberately probe-free on cache hits (probing
    every source tripped bilibili's CDN rate limit before). The result is stored
    in the cache's own sidecar metadata keyed by size+mtime, so a source is
    checked once per downloaded file: repeat runs cost no requests, a re-download
    invalidates the record, and a known drift is re-reported for free.
    """
    marker = Path(cache_path).with_suffix(".json")
    try:
        record = json.loads(marker.read_text(encoding="utf-8")).get(_PLACEMENT_CACHE_KEY)
        stat = Path(cache_path).stat()
    except Exception:                                    # noqa: BLE001
        return None
    if not isinstance(record, dict):
        return None
    try:
        if int(record.get("size", -1)) != int(stat.st_size):
            return None
        if abs(float(record.get("mtime", 0.0)) - stat.st_mtime) > 1.0:
            return None
    except (TypeError, ValueError):
        return None
    return record


def _save_cache_check(cache_path, *, checked, drift=None, at=None, spread=None) -> None:
    """Persist a verification result next to the cache (never creates the file)."""
    marker = Path(cache_path).with_suffix(".json")
    temporary = marker.with_name(marker.name + ".placement.tmp")
    try:
        if not marker.is_file():
            return
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            return
        stat = Path(cache_path).stat()
        metadata[_PLACEMENT_CACHE_KEY] = {
            "size": int(stat.st_size), "mtime": float(stat.st_mtime),
            "checked": int(checked), "drift": None if drift is None else float(drift),
            "at": None if at is None else float(at),
            "spread": None if spread is None else float(spread),
        }
        temporary.write_text(json.dumps(metadata, ensure_ascii=True, sort_keys=True),
                             encoding="utf-8")
        os.replace(temporary, marker)
    except Exception:                                    # noqa: BLE001
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def verify_cached_audio_alignment(source, cache_path, *, cache_store=None,
                                  samples=2, probe_seconds=6.0, logger=None,
                                  scratch_dir=None, refresh=False) -> list[str]:
    """Spot-check that a cached detection audio still matches the live stream.

    Audio Cache batches detect on the cached file and compile from the stream, so
    a cache that drifted from the stream shifts every timestamp it produced (the
    per-clip placement check still re-aligns the clips, but the user should know
    the cache is off, because re-downloading it is the real fix). Returns
    printable lines; an empty list means "checked and aligned" or "not checked".

    Each cache file is verified once: the result is stored in its sidecar
    metadata (see ``_load_cache_check``) and replayed from there afterwards, so a
    repeat run neither re-probes the CDN nor loses a known warning.
    """
    path = Path(cache_path)
    if not path.is_file() or not getattr(source, "audio_url", None):
        return []
    if not refresh:
        previous = _load_cache_check(path)
        if previous is not None:
            if previous.get("drift") is None:
                return []
            return _cache_drift_lines(source, path, float(previous.get("at") or 0.0),
                                      float(previous["drift"]),
                                      int(previous.get("checked") or 0),
                                      spread=previous.get("spread"))
    duration = _segment_duration(path)
    if not duration or duration < 300.0:
        return []
    reference = _PlacementReference(source, "stream", cache_store,
                                    scratch_dir or Path(tempfile.gettempdir()),
                                    logger=logger)
    if not reference.available:
        return []
    margin = 30.0
    count = max(1, int(samples))
    span = duration - 2 * margin
    positions = [margin + span * (index + 1) / (count + 1) for index in range(count)]
    checked, deltas, worst = 0, [], None
    for position in positions:
        probe = _decode_placement_pcm(path, position, probe_seconds)
        if probe is None:
            continue
        window = reference.read(max(0.0, position - _PLACEMENT_MAX_LAG),
                                probe_seconds + 2 * _PLACEMENT_MAX_LAG)
        if window is None:
            continue
        hit = _locate_probe(probe, window[0], window[1], position)
        if hit is None:
            continue
        checked += 1
        delta = hit[1] - position
        deltas.append(delta)
        if worst is None or abs(delta) > abs(worst[1]):
            worst = (position, delta, hit[0])
    if not checked:
        return []
    if all(abs(delta) <= _PLACEMENT_TOLERANCE for delta in deltas):
        _save_cache_check(path, checked=checked)
        return []
    worst_at, worst_delta, _worst_corr = worst
    spread = (max(deltas) - min(deltas)) if len(deltas) > 1 else 0.0
    # 报之前先确认这不是"线上流自己 seek 抖动"：多个采样点一致（缓存整体错位就是
    # 这样）就够了；采样点之间分歧较大时（缓存可能中间有重复/缺失音频），必须再
    # 确认最坏那一点上流自身是自洽的。证据不足就不报——误报会让用户白重下几十 GB。
    if spread > _PLACEMENT_CACHE_SPREAD and not _placement_stream_self_consistent(
            reference, worst_at, probe_seconds):
        return []
    _save_cache_check(path, checked=checked, drift=worst_delta, at=worst_at,
                      spread=spread)
    lines = _cache_drift_lines(source, path, worst_at, worst_delta, checked,
                               spread=spread)
    if logger is not None:
        for line in lines:
            logger(line)
    return lines


def estimate_segment_fetch_timeout(source, duration, explicit=None) -> float:
    """Per-clip fetch timeout derived from the clip's expected download size.

    以前每次尝试固定 600s：一个 5 秒的 clip 卡在网络里也要独占 10 分钟。现在
    按 "预计字节数 / 可接受的最低持续吞吐" 计算，这样慢但稳定的线路（≥0.15 MB/s）
    依然来得及下完，只有真正没进展的才会更早被放弃。要看更早的失败由
    progress-stall 看门狗（120s 无进展）负责。显式传入的 timeout 优先。
    """
    if explicit is not None and float(explicit) > 0:
        return float(explicit)
    per_second = _DEFAULT_BYTES_PER_SECOND
    height = None
    try:
        value = int(getattr(source, "max_height", None) or 0)
        height = value if value > 0 else None
    except (TypeError, ValueError):
        height = None
    if height is None:
        for candidate in (getattr(source, "video_candidates", None) or []):
            try:
                value = int(candidate.get("height") or 0)
            except (TypeError, ValueError, AttributeError):
                value = 0
            if value > 0:
                height = value
                break
    if height:
        for limit, bytes_per_second in _QUALITY_BYTES_PER_SECOND:
            if height <= limit:
                per_second = bytes_per_second
                break
        else:
            per_second = 800 * 1024
    expected_bytes = max(1.0, float(duration)) * per_second
    return min(_SEGMENT_TIMEOUT_CAP,
               max(_SEGMENT_TIMEOUT_FLOOR, expected_bytes / _SEGMENT_MIN_THROUGHPUT))


def _cached_clip_is_below_quality(source, cached, audio_only, logger) -> bool:
    """缓存命中的片段是否比源现在能给的档位更低？

    True 表示"别复用这个缓存文件"（调用方继续走正常取回流程）。只有"源里确实
    有更高档、而缓存是更低档"时才是 True；源本身只有低清档时返回 False，
    由取回路径统一登记说明（这里不重复登记，避免缓存命中路径误报）。

    这次判定会探一次文件的真实分辨率（一次极轻量 ffmpeg 探测）。调用方只在
    "本来就要做落点校验"时才调用它，从而不给纯缓存命中的路径增加开销。
    """
    needs_refetch, delivered, expected, _is_source_best = _video_quality_gate(
        source, cached, audio_only=audio_only)
    if needs_refetch and logger is not None:
        logger(f"Cached clip is {delivered}p while the source offers "
               f"{expected}p; re-fetching it instead of reusing the cache")
    elif delivered:
        # 记下这次量到的档位（含"这就是源里最高档"），编译侧直接用它，
        # 不必再探一遍文件。
        _record_quality_measurement(cached, delivered, expected, _is_source_best)
    return needs_refetch


def fetch_segment(
    source: MediaSource,
    start: float,
    end: float,
    output_file: str | Path,
    cache_store: Any | None = None,
    padding_before: float = 0,
    padding_after: float = 0,
    timeout: float | None = None,
    retries: int = 2,
    run_func: Callable[..., Any] | None = None,
    audio_only: bool = False,
    codec: str | None = None,
    allow_covering_cache: bool = True,
    refresh_func: Callable[[MediaSource], MediaSource | None] | None = None,
    logger: Callable[[str], Any] | None = None,
    progress_callback: Callable[..., Any] | None = None,
    stall_timeout: float = 30,
    max_total_duration: float = 0,
    verify_placement: bool = True,
    placement_reference: str = "auto",
    local_window_retry: bool = True,
    record_interval: tuple[float, float] | None = None,
) -> Path:
    """Fetch a requested remote interval, optionally reusing covering cache.

    ``timeout`` bounds ONE ffmpeg attempt. When omitted it is derived from the
    clip's expected size (see ``estimate_segment_fetch_timeout``) instead of the
    old flat 600s.

    ``max_total_duration`` optionally bounds the WHOLE segment fetch (all
    retries, source refreshes and backoff sleeps). It defaults to 0 (unbounded):
    a clip whose download is merely slow (but steadily producing data) must be
    allowed to finish rather than being killed by an arbitrary wall-clock
    budget — the per-attempt ``stall_timeout`` already abandons a genuinely
    hung connection (no data). Only a caller with a specific reason may pass a
    positive budget.

    ``verify_placement`` measures the fetched clip's real content position and
    repairs it when the rendition handed back a shifted window (see the
    placement block above); ``placement_reference`` selects what "the detection
    timeline" is: ``"cache"`` (Audio Cache batches: the cached file detection ran
    on), ``"stream"`` (Remote Stream batches: the live audio-only rendition) or
    ``"auto"`` (prefer the cache). Repair fetches pass ``verify_placement=False``
    so a check never recurses into itself.

    ``record_interval`` is the *detected* interval this fetch belongs to, when
    the caller knows it (materialize does). A short delivery is recorded with it
    so the persisted short-delivery list can be re-imported as a timestamps file:
    its clip lines must be detection intervals, not the padded request window.
    """
    if padding_before < 0 or padding_after < 0:
        raise ValueError("segment padding must not be negative")
    if retries < 0:
        raise ValueError("retries must not be negative")
    expected_seconds = ((float(end) + float(padding_after))
                        - max(0.0, float(start) - float(padding_before)))
    timeout = estimate_segment_fetch_timeout(source, expected_seconds, explicit=timeout)
    _fetch_started = time.monotonic()

    identity = stable_source_id(source)
    padding = float(padding_before) + float(padding_after)
    extension = Path(output_file).suffix.lstrip(".") or ("m4a" if audio_only else "mp4")
    media_type = "audio" if audio_only else "video"
    if cache_store is not None:
        if allow_covering_cache:
            cached = cache_store.find_cached_segment(
                identity, start, end, padding, extension=extension, media_type=media_type
            )
            if cached is not None:
                # 命中条目可能比请求区间宽：`find_cached_segment` 是"覆盖即命中"
                # （上次跑用了更大的 padding、或旧版本的扩展窗口都会产生这种条目），
                # 而 materialize 交给 compile 的语义是"这个文件就是整个 clip"
                # （时间戳 [0, duration]）——从更宽的条目里按 clip 时长切，内容就会
                # 从条目自己的起点开始，整体错位。所以只接受"起点一致"的命中
                # （尾部多余无所谓：compile 按 clip 时长裁掉）。
                requested_start = max(0.0, float(start) - float(padding_before))
                span = cached_segment_span(cached)
                starts_exact = (span is not None
                                and abs(span[0] - requested_start)
                                <= _CACHE_START_TOLERANCE)
                if not starts_exact:
                    if logger is not None:
                        logger("Cached clip starts at a different position than "
                               "requested; re-fetching the exact window")
                else:
                    # 落点校验本来就要真解码一次缓存片段，所以只在"会做落点校验"
                    # 时顺带做画质判定（多一次极轻量探测）；纯缓存命中的路径不
                    # 额外探文件，画质记录留给编译侧自己探。
                    can_verify = (verify_placement and run_func is None
                                  and not (max_total_duration and max_total_duration > 0))
                    if not can_verify:
                        # 不做落点校验的调用（预览、注入的 runner、有整段预算）：
                        # 直接复用缓存，行为与以前完全一致。
                        return Path(cached)
                    if _cached_clip_is_below_quality(source, cached, audio_only, logger):
                        # 缓存里躺着旧的低档片段（旧版本抓的、或当时源只有低清档）：
                        # 不复用它，继续往下走正常取回流程。
                        pass
                    elif _fetch_has_audio(source, audio_only):
                        aligned = cached_segment_is_aligned(
                            source, cached, span[0], span[1], cache_store=cache_store,
                            mode=placement_reference, logger=logger,
                            scratch_dir=Path(output_file).parent)
                        if aligned is False:
                            if logger is not None:
                                logger("Cached clip content is off the detected moment; "
                                       "re-fetching it instead of reusing the cache")
                        else:
                            return Path(cached)
                    # 无音轨可锚定 / 判定要重取 → 落到下面的正常取回流程

    destination = Path(output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".remote-segment-", suffix="." + extension,
                                     dir=str(destination.parent))
    os.close(fd)
    Path(temporary).unlink(missing_ok=True)
    temporary_path = Path(temporary)
    runner = run_func or run_tracked

    def run_command(command):
        if progress_callback is None:
            return runner(command, timeout=timeout, text=True)
        expected_duration = max(0.0, (float(end) + float(padding_after)) -
                                max(0.0, float(start) - float(padding_before)))

        def report(current, total, elapsed):
            progress_callback(current, total or expected_duration, elapsed)

        return run_tracked_progress(
            command, duration=expected_duration, timeout=timeout,
            progress_callback=report, stall_timeout=stall_timeout,
            # 首行输出前的合法静默（seek + 从上一个关键帧解到 clip 起点）比帧间
            # 停滞长得多，见 _SEGMENT_FIRST_OUTPUT_TIMEOUT 的实测记录。
            first_output_timeout=_SEGMENT_FIRST_OUTPUT_TIMEOUT,
            # "Preparing clips"（materialize 下载）阶段的卡死：ffmpeg 仍在按
            # 0.5s 打 progress、out_time 却不动时，原有"30s 无输出"看门狗永远
            # 不触发，界面就停在 "Preparing clips: n/N · ETA 00:00"（测试者反馈）。
            # 进度不前进超时就抛 ProgressStallTimeout（TimeoutExpired 子类，
            # 走既有的 retry/refresh 阶梯）。
            progress_stall_timeout=_SEGMENT_PROGRESS_STALL_TIMEOUT,
            # 心跳只在进度停滞 ≥30s 后每 30s 打一条（正常的慢下载不再刷屏），
            # 并附一条成因提示（并发过高 / 线路不稳），让用户知道不是卡死。
            heartbeat_label=(f"{source.platform or 'remote'}:"
                             f"{source.source_id or '?'} {start:g}-{end:g}s"),
            heartbeat_interval=_SEGMENT_HEARTBEAT_INTERVAL,
            heartbeat_verb="fetching",
            heartbeat_stall_threshold=_SEGMENT_HEARTBEAT_STALL_THRESHOLD,
            heartbeat_hint=_SEGMENT_HEARTBEAT_HINT,
        )
    last_error: Exception | None = None
    refreshed = False
    # 403 后已经试过几次"换到另一个 CDN host"（有上限，避免在 host 之间打转）。
    host_switches = 0
    attempt = 0
    allowed_attempts = int(retries) + 1
    # 这一轮交付的片段是否"短但可用"（用于跳过缓存写入，见下）。
    short_delivery = False
    # 取回成功但清晰度低于源里能给的档位时额外争取的尝试次数（见 _video_quality_gate）。
    quality_retries = 0
    # 持续失败预算：只针对"反复失败无进展"的片段。慢速但稳定产出的下载
    # 有数据（stall 不触发）不会被误杀；连续失败累计超过该秒数则放弃，
    # 避免 materialize 卡在单个坏片段上无限 refresh 探测。
    _fail_budget_started: float | None = None
    # 第一次网络命令失败后置位：长 playlist 上 ffmpeg 的网络 seek 会退化
    # （见文件头的实测记录），此时连 TS playlist 也改用本地分片窗口裁剪。
    # 首轮仍先走网络命令，保证本来能用的位置行为完全不变。
    hls_local_retry = False
    # 异常处理里要用它判断"这个源是不是走 HLS 窗口路径"，而 run_func（测试注入）
    # 分支下不会赋值——先初始化，否则第一次失败就 UnboundLocalError。
    window_url = ""
    while attempt < allowed_attempts:
        if (max_total_duration and max_total_duration > 0
                and time.monotonic() - _fetch_started > max_total_duration):
            raise SegmentFetchError(
                f"Segment fetch for {start}-{end} exceeded "
                f"{max_total_duration:g}s budget; giving up on this clip "
                f"(the VOD stream for this interval may be unavailable).")
        # 清单流（YouTube 的 HLS 档 / 回退路径拿到的 playlist）在 ffmpeg 里做 -ss 会
        # 从第 0 片顺序读，深窗口必然跑满读超时、一个字节都产不出来（见
        # _is_playlist_delivery）。取回前先换到同画质或更高的直链档，换不动就照原样
        # 重试；只对"视频轨 + 独立音频"这种在清单上取不到帧的形状做，避免动到
        # Bilibili 自己的分片音频路径。
        if (not audio_only and source.video_url
                and _is_playlist_delivery(source.video_url)
                and (source_has_embedded_audio(source) or not source.audio_url)
                and _rotate_video_candidate_to_range_media(source)
                and logger is not None):
            logger("This source was served as a sequential playlist; switching to "
                   "the same-or-higher-quality direct stream so the clip can seek "
                   "straight to its position")
        try:
            fetch_start = max(0.0, float(start) - float(padding_before))
            fetch_end = float(end) + float(padding_after)
            # fMP4 HLS（Twitch 新版切片）：ffmpeg 的网络 seek 在这种 playlist 上
            # 会退化成逐片顺序读取、吐不出帧，所以改成"下载窗口分片 + 本地裁剪"。
            # 任何准备阶段的失败都退回原来的网络命令（不能把本来能用的源搞坏）。
            hls_window = None
            if run_func is None:
                embedded_audio = source_has_embedded_audio(source)
                if audio_only:
                    window_url = source.audio_url
                    window_headers = source.audio_headers or source.http_headers
                    window_has_audio = True
                elif source.video_url and (embedded_audio or not source.audio_url):
                    # 分片窗口只覆盖一个 playlist：音视频分开的源（视频轨无音轨 +
                    # 独立 audio_url）继续走网络命令，避免窗口里没有音轨。
                    window_url = source.video_url
                    window_headers = source.video_headers or source.http_headers
                    window_has_audio = embedded_audio
                else:
                    window_url = ""
                    window_headers = {}
                    window_has_audio = False
                if window_url:
                    plan = hls_window_plan(window_url, window_headers, fetch_start, fetch_end)
                    if plan is None:
                        # 这个源之前已经证明网络 seek 出不了帧（同一批次里别的
                        # clip 失败过）→ 直接组本地窗口，不再白等一次超时。
                        if hls_local_retry or _hls_seek_is_broken(identity):
                            plan = hls_window_plan(window_url, window_headers,
                                                   fetch_start, fetch_end,
                                                   fmp4_only=False)
                            if plan is not None and logger is not None:
                                logger("Remote seek stalled; cutting this clip from a "
                                       "locally assembled segment window instead")
                    if plan is not None:
                        # 分片读取用固定的 60s/次读（单个分片几 MB，够宽松）；窗口
                        # remux 是整个窗口的本地活，用本 clip 的自适应 timeout
                        # （长合并 clip 的窗口可能几百 MB，60s 会误杀并触发整窗重下）。
                        hls_window = materialize_hls_window(
                            plan, Path(temporary_path).parent, remux_timeout=timeout)
            try:
                if hls_window is not None:
                    command = build_local_window_command(
                        hls_window.path, hls_window.file_start, hls_window.inner_seek,
                        fetch_start, fetch_end, temporary_path,
                        audio_only=audio_only, codec=codec,
                        has_audio=window_has_audio,
                    )
                else:
                    command = build_segment_command(
                        source,
                        fetch_start,
                        fetch_end,
                        temporary_path,
                        audio_only=audio_only,
                        codec=codec,
                    )
                result = run_command(command)
            finally:
                if hls_window is not None:
                    hls_window.cleanup()
            return_code = getattr(result, "returncode", 0)
            if return_code != 0:
                raw_detail = (getattr(result, "stderr", "")
                              or getattr(result, "stdout", "") or "unknown error")
                has_403 = "403" in str(raw_detail)
                detail = _sanitize_ffmpeg_detail(raw_detail)
                if has_403:
                    detail = (
                        f"{detail} (The CDN edge refused this request (403); "
                        f"AutoComper will try the same signed object on another "
                        f"CDN host, then refresh the source.)"
                    )
                raise SegmentFetchError(f"FFmpeg segment fetch failed (rc={return_code}): {detail}")
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise SegmentFetchError(f"FFmpeg segment fetch completed without output: {temporary_path}")
            if run_func is None and not _segment_has_stream(
                    temporary_path, want_video=not audio_only):
                error = SegmentFetchError(
                    f"FFmpeg segment fetch produced an unreadable segment "
                    f"(no {'video' if not audio_only else 'audio'} stream): "
                    f"{temporary_path}"
                    + ("" if audio_only else
                       " (the VOD's video track may end before this clip's "
                       "start, or the video CDN edge is currently unreachable "
                       "from this network)"))
                if not audio_only:
                    error.no_video_stream = True
                raise error
            if run_func is None:
                # 时长校验：下载部分成功但内容不完整/损坏时（URL 过期、CDN
                # 半连接），ffmpeg 可能退出 0 且流存在，但返回的 segment 远短于
                # 请求区间。明显偏短的 segment 直接当作损坏走 refresh/retry，
                # 阻止损坏数据进入 compile（超长 reverify 合并 clip 最容易踩中）。
                expected_duration = (
                    float(end) + float(padding_after)
                ) - max(0.0, float(start) - float(padding_before))
                actual_duration = _segment_duration(temporary_path)
                if (expected_duration > 0 and actual_duration is not None
                        and actual_duration > 0):
                    if actual_duration < expected_duration * 0.5:
                        raise SegmentFetchError(
                            f"FFmpeg segment fetch produced a truncated segment "
                            f"({actual_duration:g}s vs expected ~{expected_duration:g}s): "
                            f"{temporary_path}")
                    shortfall = expected_duration - actual_duration
                    # 有整段预算的调用（预览：max_total_duration>0）本来就不该
                    # 为一个窗口再抓一遍，也不该往 materialize 的短交付汇总里写
                    # 预览记录。
                    if (shortfall > _SHORT_SEGMENT_TOLERANCE and not audio_only
                            and not (max_total_duration and max_total_duration > 0)):
                        # 交付比请求短（但过了 50% 门槛）：以前静默接受，clip 会被
                        # 对齐裁到实际交付长度 → 结尾比 padding 预期早、切点生硬
                        # （测试者反馈）。先按失败重试（走 refresh 阶梯）；最后一次
                        # 尝试仍短就接受，宁可短一点也不丢整个 clip。
                        #
                        # 但"连续失败太久就放弃"的预算（`_SEGMENT_FAIL_BUDGET_SECONDS`）
                        # 不能把短交付算进去：慢 CDN 上两次 40-50s 的抓取就够触发，
                        # 结果是"接受一个短 clip"变成"丢掉整个 clip"。预算已耗尽时
                        # 直接走接受分支（该值已从 90 提到 240，正是为了少走这条）。
                        #
                        # 还有一层：同一 URL 永远返回同一份字节（实测多次），所以
                        # **没重新解析过的重试只会拿到同样短的那一份**，白白消耗重试
                        # 名额和预算，最后仍走接受分支。所以只要这次取回还没换过
                        # payload（`refreshed` 未置位）就先失败一次，把机会留给
                        # refresh 阶梯；等 refresh 真的跑过（或压根没有 refresh_func）
                        # 再考虑接受。
                        budget_exhausted = (
                            _fail_budget_started is not None
                            and time.monotonic() - _fail_budget_started
                            > _SEGMENT_FAIL_BUDGET_SECONDS)
                        retry_can_learn = (refresh_func is not None and not refreshed)
                        if ((attempt + 1 < allowed_attempts or retry_can_learn)
                                and not budget_exhausted):
                            raise SegmentFetchError(
                                f"FFmpeg segment delivered {actual_duration:g}s of the "
                                f"requested {expected_duration:g}s "
                                f"({shortfall:g}s short); re-fetching")
                        _log_short_delivery(source, start, end, actual_duration,
                                            expected_duration,
                                            detect_interval=record_interval)
                        short_delivery = True
            if (verify_placement and run_func is None and not short_delivery
                    and _fetch_has_audio(source, audio_only)
                    and not (max_total_duration and max_total_duration > 0)):
                # 落点校验：取回的内容是否真的落在请求的位置上（见 placement
                # 说明块）。只对有音轨的取回做（音频是唯一便宜的内容锚点）；
                # 任何异常都不影响已经成功的这次取回。
                try:
                    correct_clip_placement(
                        source, temporary_path, fetch_start,
                        float(end) + float(padding_after) - fetch_start,
                        cache_store=cache_store, mode=placement_reference,
                        logger=logger, timeout=timeout, stall_timeout=stall_timeout,
                        progress_callback=progress_callback, refresh_func=refresh_func,
                        audio_only=audio_only, codec=codec)
                except InterruptedError:
                    raise
                except Exception as exc:                     # noqa: BLE001
                    if logger is not None:
                        logger("Clip placement check skipped: "
                               f"{_sanitize_ffmpeg_detail(exc)}")
            # 下载损坏自检（比特流级）：这次抓到的字节是不是坏的？坏的那次
            # ffmpeg 退出码仍是 0、时长帧数都正常，但解析器会报
            # "Invalid NAL unit size" / "Error splitting the input into NAL units"。
            # 这种片段一旦进缓存，成片里就是 2-3 秒的大块色块，所以这里直接当失败
            # 处理，走既有重试/refresh 阶梯重抓一次（实测重抓即可拿到干净字节）。
            # `-c copy -f null` 只要 0.05s/片段，可以每个片段都验。
            corruption_hits = []
            if _fetch_needs_corruption_check(run_func, result):
                corruption_hits = segment_corruption_messages(temporary_path)
            if corruption_hits:
                if logger is not None:
                    logger("Downloaded clip is corrupt at the bitstream level "
                           f"({corruption_hits[0]}); re-fetching instead of using it")
                raise SegmentFetchError(
                    "downloaded segment is corrupt: " + corruption_hits[0])
            # 解码级"灰块"自检：解析通过但画面是坏的（缺失宏块被填成平灰）也要重抓。
            # 上一道只看解析器错误，实测坏片段可以一条都不报（见上方常量处实测）。
            #
            # 只在**还有重试预算**时判定为失败：这道检查依赖像素统计，误报会直接丢掉
            # 整个片段（比不检查更糟）。实测过一版误报：低饱和游戏画面 + VTuber 模型
            # 的直播截图，帧灰占比 0.63-0.85，被当成损坏（51/3620 个缓存片段）。
            # 现在绝对门槛抬到 0.95（真损坏实测 0.997），再加上"最后一次尝试就接受"，
            # 所以最坏情况只是多下载一次，不会丢片段。
            glitch_hits = []
            if _fetch_needs_corruption_check(run_func, result):
                glitch_hits = segment_glitch_messages(temporary_path,
                                                      timeout=timeout)
            if glitch_hits:
                if attempt + 1 < allowed_attempts:
                    if logger is not None:
                        logger("Downloaded clip does not decode to a clean picture "
                               f"({glitch_hits[0]}); re-fetching instead of using it")
                    raise SegmentFetchError(
                        "downloaded segment decodes to gray blocks: " + glitch_hits[0])
                if logger is not None:
                    logger("Downloaded clip still looks gray after re-fetching "
                           f"({glitch_hits[0]}); keeping it rather than dropping the clip")
                _log_glitch_kept(source, start, end, glitch_hits[0])
            # 画面被顶替（冻结段）自检：这是 2026-09-30 定性的另一类损坏——同一窗口的
            # 两次取回里，坏的那份**丢了约 20 帧动画并用上一帧顶替**（音频与时间轴正常），
            # 观众看到"糊掉/冻住"。判据与实测分离度见上方 _HOLD_* 常量。
            #
            # 为什么是"重取"而不是"重切"：那 20 帧内容真的不在这一份产物里，本地的任何
            # 裁剪/重编码都补不回来；而同一 URL **永远**返回同一份字节（实测 6/6 对完全相同、
            # 坏副本存活 ≥21h），所以必须走上面的 refresh 分支换一次重新解析——新解析拿到
            # 的是另一个 payload（实测同窗口的干净副本正是这样取到的）。
            #
            # 只有**还有重试预算**时才判为失败（与灰块检查同一取舍）：误报会直接丢掉整个
            # 片段，比不检查更糟；最后一次尝试一律接受并如实报告。
            hold_hits = []
            if _fetch_needs_corruption_check(run_func, result):
                hold_hits = hold_passage_messages(temporary_path)
            if hold_hits:
                if attempt + 1 < allowed_attempts:
                    if logger is not None:
                        logger("Downloaded clip has a passage where the picture stops "
                               f"moving while the audio continues ({hold_hits[0]}); "
                               "re-fetching it instead of using this copy")
                    error = SegmentFetchError(
                        "downloaded segment holds a frozen passage: " + hold_hits[0])
                    error.picture_hold = True
                    raise error
                if logger is not None:
                    logger("Downloaded clip still holds a frozen passage after "
                           f"re-fetching ({hold_hits[0]}); keeping it rather than "
                           "dropping the clip")
                _log_glitch_kept(source, start, end, hold_hits[0])
            # 落盘清晰度自检：永远抓最高档，所以"低于预期"要么是这次被降了档
            # （争取多一次尝试，且不写缓存），要么是源本身只有低清档（登记说明，
            # 不算降级、不跳过）。见 _video_quality_gate 上方的说明。
            quality_decision = _video_quality_gate(source, temporary_path,
                                                   audio_only=audio_only)
            needs_refetch, delivered_h, expected_h, is_source_best = quality_decision
            if needs_refetch and quality_retries < _QUALITY_RETRY_LIMIT:
                quality_retries += 1
                allowed_attempts += 1
                if logger is not None:
                    logger(f"Remote segment was delivered at {delivered_h}p while "
                           f"the source offers {expected_h}p; re-fetching it at the "
                           f"source's own quality instead of using the lower one")
                # 不写缓存、不进失败计数：这只是"换一次再抓"，属于同一片段的
                # 下一次尝试（预算由 `_SEGMENT_FAIL_BUDGET_SECONDS` 与单次超时兜底）。
                continue
            # 只有"源里最高档就这个水平"才在这里登记说明（is_source_best）；
            # "源里有更高档但我们没能拿到"是真正的降级，**不能**报成源侧限制，
            # 留给编译侧的画质校验点名（它拿得到 expected/delivered 两个数）。
            if delivered_h and is_source_best and delivered_h < expected_h:
                _log_low_quality(source, start, end, delivered_h,
                                 _video_source_best_height(source))
            _record_quality_measurement(destination, delivered_h, expected_h,
                                        is_source_best)
            data = temporary_path.read_bytes()
            if cache_store is not None and not short_delivery:
                # 短交付的片段不写缓存：缓存命中是按"声称覆盖了请求区间"判断的，
                # 存进去以后下一轮会直接命中，既不重抓也不报告，可见性只在第一轮
                # 存在（重新抓一次还会顺带刷新签名 URL）。
                fetched_start = max(0.0, float(start) - float(padding_before))
                fetched_end = float(end) + float(padding_after)
                cache_store.save_segment_cache(
                    identity, fetched_start, fetched_end, 0, data,
                    extension=extension, media_type=media_type)
            cache_store_class = cache_store if cache_store is not None else type("Atomic", (), {})
            saver = getattr(cache_store_class, "save_file", None)
            if saver is None:
                from remote_cache import CacheStore
                saver = CacheStore.save_file
            saver(destination, data)
            _fail_budget_started = None
            return destination
        except InterruptedError:
            raise
        except Exception as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                # 这条超时是按 clip 体量算出来的（见 estimate_segment_fetch_timeout），
                # 不再把整条 ffmpeg 命令行灌进日志；直接说清楚"允许多久 + 可能原因"。
                last_error = SegmentFetchError(
                    f"Segment fetch for {start:g}-{end:g}s timed out after "
                    f"{timeout:g}s (this clip's size allows {timeout:g}s); the CDN "
                    f"delivered no usable data in time")
            else:
                last_error = exc if isinstance(exc, SegmentFetchError) else SegmentFetchError(
                    f"Could not fetch remote segment {start}-{end}: "
                    f"{_sanitize_ffmpeg_detail(exc)}"
                )
            # 网络命令失败一次后，下一次尝试改用本地分片窗口（长 playlist 上
            # ffmpeg 的 seek 退化时这是唯一能出帧的路径），并把持续失败预算重新
            # 计时：组窗口是几百 MB 的下载 + 一次 remux，本身可能几十秒，预算太短
            # 会把它掐死，于是退回"每个坏 clip 都失败"的原地状态。
            #
            # 顺序很重要：这一步必须先于预算检查。深位置的第一次网络尝试通常会
            # 直接跑满单次超时（实测 120s），若先检查预算，第一次失败就已经超过
            # 整个预算，预算立刻抛错，`hls_local_retry` 永远没机会置位（实测踩过）。
            if not hls_local_retry:
                hls_local_retry = True
                _fail_budget_started = time.monotonic()
                # 记住这个源：长 playlist 上 ffmpeg 的网络 seek 一退化成"逐片
                # 顺序读、不吐帧"，后续 clip 也会一样，直接把它们送到本地窗口。
                if window_url:
                    _mark_hls_seek_broken(identity)
            elif _fail_budget_started is None:
                _fail_budget_started = time.monotonic()
            elif time.monotonic() - _fail_budget_started > _SEGMENT_FAIL_BUDGET_SECONDS:
                raise SegmentFetchError(
                    f"Segment fetch for {start}-{end} kept failing for "
                    f"{_SEGMENT_FAIL_BUDGET_SECONDS:g}s; "
                    f"giving up on this clip (the VOD stream for this interval "
                    f"may be unavailable).")
            # 无视频流（音频正常）→ 大概率是当前 video_url 的 CDN 边缘对本
            # 网络不可用：轮换到下一个视频候选换线重试（不消耗 refresh 名额；
            # 刷新的重新解析可能选回同一个坏边缘）。轮换**只换不降**（见
            # _rotate_video_candidate）：这里换不动就什么都不做，让下面的
            # 重试/refresh 阶梯继续跑——绝不用降清晰度来"修好"一次网络故障。
            if isinstance(exc, SegmentFetchError) and getattr(exc, "no_video_stream", False):
                if _rotate_video_candidate(source):
                    if logger is not None:
                        logger("Remote segment produced no video stream; "
                               "retrying with another candidate of the same or "
                               "higher quality")
                elif logger is not None:
                    logger("Remote segment produced no video stream and no "
                           "same-or-higher-quality candidate is left; retrying "
                           "this clip instead of dropping to a lower quality")
            # 403 = 这个 CDN 边缘拒绝了本次请求，不代表这份签名失效：B 站海外池
            # （Akamai）对国内网络会拒绝，而同一签名 path 在国内镜像上字节相同。
            # 所以先换 host 重试，再花一次 playurl 去 refresh——refresh 有可能又抽
            # 回同一个池，换 host 至少能让"整源只有海外池 URL"的情况立刻恢复。
            # force_mirror=True：这个 URL 刚刚真的被拒了，所以不再用探针判断它
            # "看起来能用"（同日实测同一 URL 能被字节探针 206、几十秒后仍被
            # ffmpeg 403，海外池是间歇性的，不是要么全好要么全坏）。
            if (host_switches < _BILIBILI_HOST_SWITCH_LIMIT
                    and isinstance(exc, SegmentFetchError)
                    and "403" in str(exc)):
                switched = switch_bilibili_streams_to_mainland(
                    source, log_func=logger, force_mirror=True,
                    failed_attributes=_bilibili_failed_url_attributes(exc, audio_only))
                if switched:
                    host_switches += 1
                    allowed_attempts += 1
                    if logger is not None:
                        logger("Remote segment refused by its CDN edge (403); "
                               "retrying the same media object on another host")
                    continue
            if refresh_func is not None and not refreshed:
                refreshed = True
                try:
                    updated = _refresh_with_backoff(refresh_func, source, logger=logger)
                    if isinstance(updated, MediaSource) and updated is not source:
                        source.__dict__.update(updated.__dict__)
                    if logger is not None:
                        logger("Remote segment source refreshed; retrying")
                    allowed_attempts += 1
                    continue
                except Exception:
                    if logger is not None:
                        logger("Remote segment source refresh failed; continuing with the existing retry policy")
            if attempt < int(retries):
                time.sleep(min(2 ** attempt, 8))
        finally:
            temporary_path.unlink(missing_ok=True)
        attempt += 1

    raise last_error or SegmentFetchError(f"Could not fetch remote segment {start}-{end}")


def stable_source_id(source: MediaSource) -> str:
    """Return an identity based on platform and VOD identity, not stream URLs."""
    platform = (source.platform or "unknown").strip().lower()
    source_id = (source.source_id or "").strip()
    if source_id:
        return f"{platform}:{source_id}"

    parts = urlsplit(source.source_url.strip())
    canonical_url = urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, "", "")
    )
    return f"{platform}:{canonical_url}"


def is_known_platform(platform) -> bool:
    """True for the three platforms AutoComper has platform-specific support for.

    Everything else is a "generic" yt-dlp site: Full Download can still fetch it and the
    local detection/compile pipeline works, but Remote Stream / Audio Cache only support
    these three families (they rely on platform-specific audio loading and CDN handling).
    """
    key = str(platform or "").strip().casefold()
    if not key:
        return False
    if "bilibili" in key:
        return True
    if is_youtube_platform(key):
        return True
    if is_twitch_platform(key):
        return True
    return False


def source_is_generic(source) -> bool:
    """True for a resolved source outside the three supported platforms."""
    return isinstance(source, MediaSource) and not is_known_platform(source.platform)


def source_display_platform(source) -> str:
    """Platform label for generic sources (``soundcloud`` / ``generic (host)``)."""
    platform = str(getattr(source, "platform", "") or "").strip()
    label = platform or "unknown"
    if label.casefold() in {"generic", "unknown"}:
        try:
            host = (urlsplit(str(getattr(source, "source_url", ""))).hostname or "").lower()
        except ValueError:
            host = ""
        if host:
            return f"{label} ({host})"
    return label


def source_has_embedded_audio(source: MediaSource) -> bool:
    """Return whether the selected video stream contains an audio codec."""
    acodec = source.metadata.get("acodec")
    return bool(acodec) and str(acodec).strip().lower() != "none"


def _fetch_has_audio(source: MediaSource, audio_only: bool) -> bool:
    """Will this segment fetch produce a file with an audio track?

    Audio is the only cheap content anchor, so this gates the placement check:
    an audio-only fetch always has it, a video rendition with embedded audio has
    it, and a video-only rendition plus a separate ``audio_url`` gets the audio
    muxed in as a second input (``build_segment_command`` maps ``1:a:0``) — which
    is exactly the Bilibili/YouTube shape whose cached audio drifts from the
    stream.
    """
    if audio_only:
        return True
    return source_has_embedded_audio(source) or bool(source.audio_url)


def parse_url_list(text: str) -> list[str]:
    """Parse a URL list while retaining first-seen order."""
    result = []
    seen = set()
    for line in text.splitlines():
        # BOM 可能出现在文件开头（utf-8 解码后残留 \ufeff），不剥掉会被当成 URL 的
        # 一部分交给 yt-dlp → "unsupported URL"，那条 URL 静默消失。
        value = line.strip().lstrip("\ufeff").strip()
        if not value or value.startswith("#") or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def read_url_list_file(path) -> list[str]:
    """Read a URL-list .txt tolerantly and return its URLs.

    UTF-8（含 BOM）优先，失败则回退系统本地编码并**替换**坏字节，而不是让整个导入
    因为一个非 UTF-8 文件直接失败（老版本、记事本"ANSI"、UTF-16 导出的清单都存在）。
    回退策略与 timestamps txt 的读取保持一致（autocomper._read_text_lines）。
    """
    import locale
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        fallback = locale.getpreferredencoding(False) or "utf-8"
        print(f"WARNING: {path} is not UTF-8; retrying as {fallback}. "
              f"Please re-save it as UTF-8.")
        text = raw.decode(fallback, errors="replace")
    return parse_url_list(text)


def _normalize_browser_cookies(browser_cookies: str | None) -> str | None:
    if browser_cookies is None:
        return None
    value = str(browser_cookies).strip()
    if value.casefold() == "none":
        return None
    if value.startswith(_COOKIES_FILE_PREFIX):
        cookies_path = value[len(_COOKIES_FILE_PREFIX):].strip()
        if not cookies_path:
            raise ValueError("cookies file path is empty")
        return f"{_COOKIES_FILE_PREFIX}{cookies_path}"
    lowered = value.casefold()
    if lowered not in (*_BROWSER_COOKIE_NAMES, "auto"):
        raise ValueError(
            "browser_cookies must be None, firefox, chrome, edge, auto, or a cookies file"
        )
    return lowered


def _ydl_options(
    browser_cookies: str | None = None,
    extract_flat: bool = False,
    url: str | None = None,
) -> dict[str, Any]:
    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "socket_timeout": 30,
    }
    options.update(js_runtime_options())
    if extract_flat:
        options["extract_flat"] = True
    normalized = _normalize_browser_cookies(browser_cookies)
    if normalized is None:
        return options
    if normalized.startswith(_COOKIES_FILE_PREFIX):
        options["cookies"] = normalized[len(_COOKIES_FILE_PREFIX):]
    elif normalized in _BROWSER_COOKIE_NAMES:
        options["cookiesfrombrowser"] = (normalized,)
    # 注意：这里不预注入 youtube player_client（如 default,web_embedded）。
    # 实测预注入会让 web_embedded 客户端给出需要 PO token 的媒体 URL，
    # 元数据解析成功但下载全部 403（Audio Cache 卡 0 MB/s）。
    # tv_downgraded 坏客户端的 page-reload 错误由
    # _extract_with_cookie_policy 的匿名回退梯子处理。
    return options


_BILIBILI_BACKUP_PATCH_LOCK = threading.Lock()
_BILIBILI_BACKUP_PATCHED = False


def _bilibili_stream_backup_map(play_info: Any) -> dict[str, list[str]]:
    """Map each Bilibili base URL to the backup URLs carried with it.

    playurl returns baseUrl plus backupUrl for the same object.  The two
    entries can use different signed queries and hosts; a backup is therefore
    not interchangeable with a host-only rewrite.  yt-dlp keeps only baseUrl,
    so the backup list is attached to the matching temporary format below for
    our own failover code to use.
    """
    if not isinstance(play_info, Mapping):
        return {}
    streams: list[Any] = []
    dash = play_info.get("dash")
    if isinstance(dash, Mapping):
        for key in ("video", "audio"):
            values = dash.get(key)
            if isinstance(values, (list, tuple)):
                streams.extend(values)
        for key in ("dolby", "flac"):
            group = dash.get(key)
            if isinstance(group, Mapping) and isinstance(group.get("audio"), (list, tuple)):
                streams.extend(group["audio"])
    durl = play_info.get("durl")
    if isinstance(durl, (list, tuple)):
        streams.extend(durl)
    mapping: dict[str, list[str]] = {}
    for stream in streams:
        if not isinstance(stream, Mapping):
            continue
        base = stream.get("baseUrl") or stream.get("base_url") or stream.get("url")
        if not isinstance(base, str) or not base:
            continue
        raw = stream.get("backupUrl") or stream.get("backup_url") or []
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple)):
            continue
        backups: list[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                item = item.get("url") or item.get("backup_url")
            if not isinstance(item, str) or not item or item == base or item in backups:
                continue
            backups.append(item)
        if backups:
            mapping[base] = backups
    return mapping


def _attach_bilibili_backup_urls(formats: list[Any], play_info: Any) -> None:
    mapping = _bilibili_stream_backup_map(play_info)
    if not mapping:
        return
    for fmt in formats:
        if not isinstance(fmt, dict):
            continue
        backups = mapping.get(fmt.get("url"))
        if backups:
            fmt["_autocomper_bilibili_backup_urls"] = list(backups)


def _ensure_bilibili_backup_capture() -> None:
    """Attach playurl backups to Bilibili's temporary yt-dlp format dicts.

    The extractor discards backupUrl when it builds its public formats list.
    This wrapper only adds private metadata to those dicts; the extractor's
    format selection and all other extractors keep their normal behaviour.
    """
    global _BILIBILI_BACKUP_PATCHED
    with _BILIBILI_BACKUP_PATCH_LOCK:
        if _BILIBILI_BACKUP_PATCHED:
            return
        try:
            from yt_dlp.extractor.bilibili import BilibiliBaseIE
        except Exception:
            return
        original = getattr(BilibiliBaseIE, "extract_formats", None)
        if original is None or getattr(original, "_autocomper_backup_aware", False):
            _BILIBILI_BACKUP_PATCHED = True
            return

        def extract_formats_with_backups(self, play_info):
            formats = original(self, play_info)
            try:
                _attach_bilibili_backup_urls(formats, play_info)
            except Exception:
                # Backup metadata is an optional failover aid; never let it
                # break ordinary extraction.
                pass
            return formats

        extract_formats_with_backups._autocomper_backup_aware = True
        BilibiliBaseIE.extract_formats = extract_formats_with_backups
        _BILIBILI_BACKUP_PATCHED = True


def _make_ydl(
    ydl_factory: Callable[..., Any] | None,
    browser_cookies: str | None = None,
    extract_flat: bool = False,
    url: str | None = None,
):
    if ydl_factory is not None:
        return ydl_factory(_ydl_options(browser_cookies, extract_flat=extract_flat, url=url))
    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:
        raise SourceResolveError("yt-dlp is required to resolve remote media") from exc
    if url and _is_bilibili_url(url):
        _ensure_bilibili_backup_capture()
    return YoutubeDL(_ydl_options(browser_cookies, extract_flat=extract_flat))


def _extract_info(
    url: str,
    ydl_factory: Callable[..., Any] | None,
    browser_cookies: str | None = None,
    extract_flat: bool = False,
    resolve_timeout: float = 90,
) -> Mapping[str, Any]:
    """Resolve one URL with yt-dlp, enforcing a wall-clock timeout.

    yt-dlp's ``socket_timeout`` covers individual socket reads, but a resolve
    can still stall across many retries or in platform-specific handlers. A
    watchdog thread aborts after ``resolve_timeout`` so an unstable network can
    never hang the whole run forever.
    """

    def _do_extract() -> Mapping[str, Any]:
        ydl = _make_ydl(
            ydl_factory,
            browser_cookies=browser_cookies,
            extract_flat=extract_flat,
            url=url,
        )
        if hasattr(ydl, "__enter__"):
            with ydl as active_ydl:
                return active_ydl.extract_info(url, download=False)
        return ydl.extract_info(url, download=False)

    import queue as _queue
    import threading as _threading

    result_queue = _queue.Queue(maxsize=1)

    def worker():
        try:
            result_queue.put(_do_extract())
        except BaseException as exc:  # noqa: BLE001 - surface any resolve error
            result_queue.put(exc)

    thread = _threading.Thread(target=worker, name="ytdlp-resolve", daemon=True)
    thread.start()
    try:
        item = result_queue.get(timeout=resolve_timeout)
    except _queue.Empty:
        raise SourceResolveError(
            f"Could not resolve source {url}: timed out after "
            f"{resolve_timeout:g}s (network stalled or rate-limited)"
        )
    if isinstance(item, BaseException):
        if isinstance(item, SourceResolveError):
            raise item
        raise SourceResolveError(_readable_resolve_error(url, item)) from item
    info = item
    if not isinstance(info, Mapping):
        raise SourceResolveError(f"Could not resolve source {url}: invalid metadata")
    return info


def _readable_resolve_error(url: str, exc: Exception) -> str:
    detail = str(exc).strip() or exc.__class__.__name__
    lowered = detail.lower()
    if any(marker in lowered for marker in ("dpapi", "decrypt", "browser", "not installed", "not logged")):
        return (
            f"Could not read browser cookies for {url}: {detail}. "
            "On Windows, only Firefox is reliable. Chrome 127+ encrypts its cookies "
            "(App-Bound) and Edge locks its database while the browser is open. "
            "Close Edge, switch to Firefox, or import a cookies.txt file "
            "('Get cookies.txt LOCALLY' browser extension)."
        )
    return f"Could not resolve source {url}: {detail}"


def _is_bilibili_url(url: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower()
    return any(hostname == marker or hostname.endswith("." + marker) for marker in _BILIBILI_HOST_MARKERS)


_YOUTUBE_HOST_MARKERS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
_KNOWN_PLATFORM_LABELS = {
    "bilibili": "Bilibili",
    "youtube": "YouTube",
    "twitch": "Twitch",
}
_LOCALE_PREFIX_RE = re.compile(r"^/[A-Za-z]{2}(?:-[A-Za-z]{2})?/")


def _strip_known_locale_prefix(path: str, markers: tuple[str, ...]) -> str:
    """Drop a leading ``/en/`` / ``/zh-CN/`` before a known video marker.

    Bilibili switches its URL shape with the site language: an English-locale video is
    ``/en/video/BV...``. yt-dlp's BiliBili extractor only matches ``/video/BV...``, so
    without this normalisation it falls back to the generic extractor and the source is
    classified as a generic site. The same prefix appears in saved timestamps, which is
    why a review/compile could leave an ``/en`` URL behind.
    """
    match = _LOCALE_PREFIX_RE.match(path or "")
    if match and path[match.end():].lower().startswith(markers):
        return path[match.end() - 1:]
    return path


def canonical_known_platform_url(url: str) -> str:
    """Remove a locale prefix from Bilibili/YouTube/Twitch video URLs."""
    try:
        parsed = urlsplit(str(url or ""))
    except ValueError:
        return str(url or "")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if not host:
        return str(url or "")
    if _is_bilibili_url(url):
        path = _strip_known_locale_prefix(
            path, ("video/", "festival/", "bangumi/", "medialist/", "list/"))
    elif _is_youtube_url(url):
        path = _strip_known_locale_prefix(
            path, ("watch", "shorts/", "live/", "embed/"))
    elif host == "twitch.tv" or host.endswith(".twitch.tv"):
        path = _strip_known_locale_prefix(path, ("videos/", "clip/", "v/"))
    if path == parsed.path:
        return str(url or "")
    return urlunsplit((parsed.scheme, parsed.netloc, path,
                       parsed.query, parsed.fragment))


def _known_platform_video_family(url: str) -> str | None:
    """Return ``bilibili``/``youtube``/``twitch`` for a known-platform video URL.

    Only video-like paths are classified. Channel pages, articles and directories are
    deliberately left alone: those may legitimately resolve through the generic
    extractor, and treating them as login failures would be wrong. Locale prefixes such
    as ``/en/video/`` are normalised first.
    """
    url = canonical_known_platform_url(url)
    try:
        parsed = urlsplit(str(url or ""))
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if not host:
        return None
    if _is_bilibili_url(url):
        if host == "b23.tv" or path.startswith(("/video/", "/festival/", "/bangumi/",
                                                "/medialist/", "/list/")):
            return "bilibili"
    if _is_youtube_url(url):
        if host == "youtu.be" or path.startswith(("/watch", "/shorts/", "/live/",
                                                  "/embed/")):
            return "youtube"
    if host == "twitch.tv" or host.endswith(".twitch.tv") or host == "clips.twitch.tv":
        if (host == "clips.twitch.tv"
                or path.startswith(("/videos/", "/clip/", "/v/"))
                or "/clip/" in path):
            return "twitch"
    return None


def known_platform_video_family(url: str) -> str | None:
    """Public form of :func:`_known_platform_video_family` for UI error text."""
    return _known_platform_video_family(url)


def _reject_known_platform_generic(url: str, info: Mapping[str, Any]) -> None:
    """Raise when a known video URL resolved through yt-dlp's generic extractor."""
    family = _known_platform_video_family(url)
    if family is None:
        return
    platform = str(info.get("extractor_key") or info.get("extractor") or "").casefold()
    # Only an explicit generic extractor is a fallback. A missing key appears in
    # lightweight/fake info mappings and in hydrated test data; production yt-dlp
    # always names the extractor, and treating a missing key as generic would reject
    # perfectly usable hydrated entries.
    if platform in {"generic", "unknown"}:
        raise KnownPlatformFallbackError(str(url), family)


def _is_youtube_url(url: str) -> bool:
    hostname = (urlsplit(url).hostname or "").lower()
    return any(hostname == marker or hostname.endswith("." + marker)
               for marker in _YOUTUBE_HOST_MARKERS)


def _is_http_412_error(exc: Exception) -> bool:
    detail = str(exc).lower()
    return "412" in detail or "precondition failed" in detail


# YouTube bot-check / Twitch 鉴权类错误：无 cookie 的重试永远不会成功，
# 带 cookie 重试通常直接解决——这是 YouTube "Metadata failed" 的最常见根因。
_AUTH_REQUIRED_ERROR_MARKERS = (
    "sign in to confirm",
    "not a bot",
    "please sign in",
    "login required",
    "oauth",
    "authentication",
)


def _looks_like_auth_required_error(exc: Exception) -> bool:
    detail = str(exc).lower()
    return any(marker in detail for marker in _AUTH_REQUIRED_ERROR_MARKERS)


_YT_CLIENT_REGRESSION_MARKERS = (
    # yt-dlp #17389: tv_downgraded broke for cookie-authenticated requests.
    "page needs to be reloaded",
    # yt-dlp 2026.10.21 made tv_samsung a default client; with browser cookies the
    # cookie client set can come back without a usable format selector match
    # ("Requested format is not available"). Same class of client regression, and the
    # anonymous retry resolves it (measured on a public VOD).
    "requested format is not available",
)


def _is_yt_page_reload_error(exc: Exception) -> bool:
    """yt-dlp #17389：带 cookie 时 tv_downgraded 客户端已坏的标志性错误。"""
    return "page needs to be reloaded" in str(exc).lower()


def _is_youtube_client_regression_error(exc: Exception) -> bool:
    """True for a YouTube failure class where an anonymous retry is known to help."""
    detail = str(exc).lower()
    return any(marker in detail for marker in _YT_CLIENT_REGRESSION_MARKERS)


def _should_auto_use_cookies(url: str, exc: Exception) -> bool:
    if _is_bilibili_url(url) or _is_http_412_error(exc):
        return True
    return _looks_like_auth_required_error(exc)


def classify_resolve_failure(exc: Exception) -> tuple[str, str]:
    """Return (short_reason, actionable_hint) for a failed remote resolve.

    测试者报的"YouTube sources failing to resolve constantly"有两类完全不同的
    成因，日志里必须能一眼区分：
      - 解析太多被限流/机器人验证（等一会儿/cookies/降速就能恢复）；
      - yt-dlp 客户端被平台改坏（换新版包才能修，2026 年已发生两次：
        android_vr 403、tv_downgraded "page needs to be reloaded"）。
    """
    detail = str(exc)
    lowered = detail.lower()
    from remote_rate import is_throttling_error
    if isinstance(exc, LiveBroadcastError):
        return ("live broadcast (no replay yet)",
                "A live playlist only keeps the last few minutes, so clips found "
                "now could not be fetched later - AutoComper skipped this source "
                "instead of losing every clip. Wait until the stream ends and the "
                "replay is processed, then use the replay URL "
                "(e.g. twitch.tv/videos/<id>).")
    if "page needs to be reloaded" in lowered:
        return ("youtube page-reload error (yt-dlp client regression)",
                "Update AutoComper: this is fixed by the bundled yt-dlp "
                "(the tester build must be the latest package).")
    if "requested format is not available" in lowered:
        return ("youtube format unavailable (yt-dlp client regression)",
                "Update AutoComper: this is fixed by the bundled yt-dlp "
                "(the tester build must be the latest package).")
    if is_throttling_error(exc):
        return ("rate limited / bot check",
                "AutoComper is slowing resolves down automatically; if it keeps "
                "failing, wait 10-30 minutes, or configure browser cookies / a "
                "cookies.txt in Remote Settings (signed-in requests get a much "
                "higher quota).")
    if _looks_like_auth_required_error(exc):
        return ("sign-in required",
                "Configure browser cookies or a cookies.txt file in Remote "
                "Settings.")
    for marker in ("unable to extract", "failed to extract any player response",
                   "nsig extraction failed", "player response",
                   "signature extraction failed"):
        if marker in lowered:
            return ("youtube extraction failed (yt-dlp may be outdated)",
                    "Update AutoComper to the newest package; if it already is, "
                    "this is a platform-side extractor break.")
    if "timed out" in lowered or "timeout" in lowered:
        return ("timed out",
                "The network path to the platform is slow/unstable; retry or "
                "use a different route.")
    if "unavailable" in lowered or "private" in lowered or "removed" in lowered:
        return ("unavailable",
                "The video is private, removed, region-blocked or members-only.")
    short = detail.strip().replace("\n", " ")
    if len(short) > 90:
        short = short[:87] + "..."
    return (short or exc.__class__.__name__, "")


def _classify_hydration_error(exc: Exception) -> str:
    """Short failure reason for a playlist-picker status cell (~110-240px 列宽)。
    操作性建议（如配置 cookies）放在 cookie 回退耗尽后的报错与 README，不塞窄列。"""
    detail = str(exc).strip().replace("\n", " ")
    lowered = detail.lower()
    if _looks_like_auth_required_error(exc):
        return "sign-in required"
    if _is_yt_page_reload_error(exc):
        return "youtube page reload error"
    if "requested format is not available" in lowered:
        return "youtube format unavailable"
    if _is_http_412_error(exc) or "429" in lowered or "too many requests" in lowered:
        return "rate limited"
    if "timed out" in lowered or "timeout" in lowered:
        return "timed out"
    if "unavailable" in lowered or "private" in lowered or "removed" in lowered:
        return "unavailable"
    if len(detail) > 60:
        detail = detail[:57] + "..."
    return detail or exc.__class__.__name__


def _short_cookie_failure(browser: str, exc: Exception) -> str:
    detail = str(exc).strip().replace("\n", " ") or exc.__class__.__name__
    if len(detail) > 120:
        detail = detail[:117] + "..."
    return f"{browser}: {detail}"


_cookie_failure_last_printed: dict[str, float] = {}


def _cookie_failure_should_print(browser: str, url: str) -> bool:
    """Throttle per-browser cookie failure logs to avoid refresh-storm spam."""
    key = f"{browser}\x00{url}"
    now = time.monotonic()
    last = _cookie_failure_last_printed.get(key)
    if last is not None and now - last < 30:
        return False
    _cookie_failure_last_printed[key] = now
    return True


def _extract_with_cookie_policy(
    url: str,
    ydl_factory: Callable[..., Any] | None,
    browser_cookies: str | None,
    extract_flat: bool = False,
    resolve_timeout: float = 90,
) -> Mapping[str, Any]:
    url = canonical_known_platform_url(url)
    normalized = _normalize_browser_cookies(browser_cookies)
    if normalized not in (None, "auto"):
        try:
            info = _extract_info(url, ydl_factory, normalized, extract_flat=extract_flat,
                                 resolve_timeout=resolve_timeout)
            _reject_known_platform_generic(url, info)
            return info
        except SourceResolveError as exc:
            # YouTube 带 cookie 的解析被客户端改坏时（yt-dlp #17389 的 page-reload，
            # 以及 2026.10.21 起 tv_samsung 默认客户端给出的 "format not available"），
            # 公开视频匿名解析正常——回退匿名重试一次；仍失败则抛原始错误
            # （cookie 那条失败原因更具体）。
            if (_is_youtube_url(url) and _is_youtube_client_regression_error(exc)
                    and not isinstance(exc, KnownPlatformFallbackError)):
                try:
                    info = _extract_info(url, ydl_factory, None, extract_flat=extract_flat,
                                         resolve_timeout=resolve_timeout)
                    _reject_known_platform_generic(url, info)
                    return info
                except SourceResolveError:
                    raise exc
            raise

    try:
        info = _extract_info(url, ydl_factory, extract_flat=extract_flat,
                             resolve_timeout=resolve_timeout)
        _reject_known_platform_generic(url, info)
        return info
    except KnownPlatformFallbackError as fallback_error:
        # ``None`` means "never read browser cookies"; honour that and report the
        # login/age hint instead of silently falling back. ``auto`` retries every
        # configured browser before giving up.
        if normalized is None:
            raise
        failures = []
        for browser in _BROWSER_COOKIE_NAMES:
            try:
                info = _extract_info(url, ydl_factory, browser, extract_flat=extract_flat,
                                     resolve_timeout=resolve_timeout)
                _reject_known_platform_generic(url, info)
                return info
            except SourceResolveError as exc:
                failures.append(_short_cookie_failure(browser, exc))
                if _cookie_failure_should_print(browser, url):
                    print(f"Remote browser cookies failed ({url}): {failures[-1]}")
        label = _KNOWN_PLATFORM_LABELS.get(fallback_error.family,
                                           fallback_error.family.title())
        detail = "; ".join(failures)
        raise SourceResolveError(
            f"Could not resolve the {label} video {url} even with browser cookies"
            + (f": {detail}" if detail else "")
            + ". Sign-in appears to be required; configure Remote Browser Cookies "
              "(Firefox/Chrome/Edge) or a cookies.txt file in Remote Settings."
        ) from fallback_error
    except SourceResolveError as initial_error:
        if not _should_auto_use_cookies(url, initial_error):
            raise
        failures = []
        for browser in _BROWSER_COOKIE_NAMES:
            try:
                info = _extract_info(url, ydl_factory, browser, extract_flat=extract_flat,
                                     resolve_timeout=resolve_timeout)
                _reject_known_platform_generic(url, info)
                return info
            except SourceResolveError as exc:
                failures.append(_short_cookie_failure(browser, exc))
                if _cookie_failure_should_print(browser, url):
                    print(f"Remote browser cookies failed ({url}): {failures[-1]}")
        detail = "; ".join(failures)
        raise SourceResolveError(
            f"Could not resolve source {url}: {detail}. "
            "Sign-in appears to be required; configure browser cookies or a "
            "cookies.txt file in Remote Settings."
        ) from initial_error


def preflight_cookie_source(browser_cookies: str | None) -> str | None:
    """Return a human-readable failure reason for an unusable cookie source, or None.

    Only checks sources that can be validated locally without a network request:
    a cookies.txt file must exist and be readable; no full resolve is performed.
    ``None``/``auto``/browser names are considered usable here because they fall
    back to direct access at resolve time.
    """
    normalized = _normalize_browser_cookies(browser_cookies)
    if normalized is None:
        return None
    if normalized == "auto":
        return None
    if normalized.startswith(_COOKIES_FILE_PREFIX):
        cookies_path = normalized[len(_COOKIES_FILE_PREFIX):]
        if not os.path.isfile(cookies_path):
            return (
                f"Cookies file not found: {cookies_path}. "
                "Re-choose the file in Remote Settings (Remote Browser Cookies → Cookies File…)."
            )
        try:
            with open(cookies_path, "rb"):
                pass
        except OSError as exc:
            return f"Cookies file is not readable: {cookies_path} ({exc})"
        return None
    return None


def _codec_flag(fmt: Mapping[str, Any], key: str) -> int:
    """这条流的某个编解码器字段：1=有，0=明确没有（"none"），-1=未知。

    **必须区分"未知"和"没有"**：HLS master playlist 的变体常常没有 CODECS 属性，
    yt-dlp 于是不给 vcodec/acodec 字段。旧代码把"字段缺失"当成"没有"（`not in (None,
    "none")` 判 False），结果这种源的 audio/video 候选列表**双双为空**，而
    `_stream_url(audio=True)` 又会把顶层 url 当成音频交出去——导入时显示成功，
    取片段时才炸 "MediaSource has no video_url"（见远程导入的实测）。
    """
    if key not in fmt:
        return -1
    value = fmt.get(key)
    if value is None:
        return -1
    return 0 if str(value).strip().casefold() in ("", "none") else 1


def _stream_url(info: Mapping[str, Any], audio: bool) -> str:
    formats = info.get("requested_formats") or []
    for fmt in formats:
        if not isinstance(fmt, Mapping) or not fmt.get("url"):
            continue
        has_video = _codec_flag(fmt, "vcodec")
        has_audio = _codec_flag(fmt, "acodec")
        if audio:
            # 音频优先：明确带音频且没有视频 > 编解码器未知（可能是复用流）
            if has_audio == 1 and has_video != 1:
                return str(fmt["url"])
        elif has_video == 1:
            return str(fmt["url"])

    direct_url = info.get("url")
    if not direct_url:
        return ""
    if audio:
        # 顶层 url 只有在"确实带音频"或"编解码器未知"（单流/复用源）时才能当音频用；
        # 明确写着 vcodec 而没有 acodec 的是纯视频流，交出去只会让后续解析失败
        # （HLS master 不带 CODECS 时就是这种形状：候选列表为空、顶层 url 是视频清单）。
        direct_audio = _codec_flag(info, "acodec")
        direct_video = _codec_flag(info, "vcodec")
        if direct_audio == 1:
            return str(direct_url)
        return ""
    return str(direct_url)


def _is_native_akamai_host(host: str) -> bool:
    return str(host or "").lower().split(":")[0].endswith(_BILIBILI_AKAMAI_SUFFIX)


def _bilibili_cdn_variants(url: str) -> list[str]:
    """Return the original signed URL plus the known bilivideo CDN hosts.

    Akamai is **not** a rewrite target (a bilivideo-signed request rewritten to
    Akamai returns 403/timeout, measured), so it is absent from
    ``_BILIBILI_CDN_HOSTS``. A *natively dispatched* Akamai URL may still try the
    bilivideo mirrors: Bilibili sometimes sends the same signed path there, and
    every candidate is probe-checked (206 + same 256 KiB digest) before it is
    used, so a signature that does not work is rejected without harming the file.
    """
    parsed = urlsplit(str(url or ""))
    if not parsed.scheme or not parsed.netloc:
        return [str(url)] if url else []
    variants = []
    for host in (parsed.netloc,) + _BILIBILI_CDN_HOSTS:
        candidate = urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))
        if candidate not in variants:
            variants.append(candidate)
    return variants


# B 站 P2P/边缘慢节点（参考社区共识与 Bili23-Downloader 2.20 的实测名单）：
# 被调度到这些 host 的链接通常远慢于 upos 正式节点，mirror14b 甚至是 P2P
# （HEAD 404、直连 GET 会断）。黑名单只影响候选生成，全部被过滤时保留原列表兜底。
_BILIBILI_SLOW_CDN_MARKERS = (
    "mcdn",
    "pcdn",
    "szbdyd.com",
    "mountaintoys.cn",
    "nexusedgeio.com",
    "ahdohpiechei.com",
    "upos-sz-mirror14b.bilivideo.com",
)


def _is_slow_bilibili_cdn_host(host: str) -> bool:
    lowered = str(host or "").lower()
    # upos 官方快节点族（upcdn.bilivideo.com）子串里含 "pcdn"，不能误伤
    if "upcdn" in lowered:
        return False
    return any(marker in lowered for marker in _BILIBILI_SLOW_CDN_MARKERS)


def _expand_bilibili_audio_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded = []
    for candidate in candidates:
        for index, url in enumerate(_bilibili_cdn_variants(candidate.get("url", ""))):
            item = dict(candidate)
            item["url"] = url
            item["cdn_variant_index"] = index
            item["cdn_host"] = urlsplit(url).netloc
            expanded.append(item)
    filtered = [item for item in expanded
                if not _is_slow_bilibili_cdn_host(item.get("cdn_host"))]
    return filtered if filtered else expanded


_BILIBILI_CDN_SUFFIXES = (".bilivideo.com", ".bilivideo.cn", ".akamaized.net",
                          ".szbdyd.com")
# Full Download 的主机选择策略：只有原节点实测"明显慢"、且流足够大（探测量相对
# 整段下载可以忽略）时才去测镜像，最多 3 个候选；任何异常都保留原 URL。
_FAST_HOST_SKIP_SPEED = 3.0
_FAST_HOST_MIN_STREAM = 32 * 1024 * 1024
_FAST_HOST_MAX_CANDIDATES = 3


def is_bilibili_cdn_host(host: str) -> bool:
    """True for a Bilibili media CDN host (mirror substitution is safe there)."""
    lowered = str(host or "").lower().split(":")[0]
    return bool(lowered) and any(lowered.endswith(suffix)
                                 for suffix in _BILIBILI_CDN_SUFFIXES)


def select_fastest_bilibili_url(url, headers=None, size=None, log_func=None,
                                probe_func=None, cancel_check=None):
    """Return a faster same-object mirror for one Bilibili stream URL.

    Used by Full Download. The dispatched node is kept unless it measures
    clearly slow; only then are up to 3 mirrors sampled with the same bounded
    byte probe the audio selector uses, and a switch also requires identical
    bytes (sha256 of the first 256 KiB), because a mirror is only a different
    host for the same signed object.
    """
    original = str(url or "")
    parsed = urlsplit(original)
    if not is_bilibili_cdn_host(parsed.netloc):
        return original
    variants = _bilibili_cdn_variants(original)
    alternatives = [item for item in variants
                    if urlsplit(item).netloc != parsed.netloc
                    and not _is_slow_bilibili_cdn_host(urlsplit(item).netloc)]
    if not alternatives:
        return original
    if size is not None:
        try:
            if int(size) < _FAST_HOST_MIN_STREAM:
                return original
        except (TypeError, ValueError):
            pass
    probe = probe_func or _probe_url_bandwidth
    if callable(cancel_check) and cancel_check():
        return original
    try:
        measured = probe(original, dict(headers or {}))
    except Exception:                                          # noqa: BLE001
        measured = None
    original_speed = measured.speed if isinstance(measured, AudioProbe) else None
    if original_speed is not None and original_speed >= _FAST_HOST_SKIP_SPEED:
        return original
    reference_digest = measured.digest if isinstance(measured, AudioProbe) else ""
    best_url = original
    best_speed = original_speed if original_speed is not None else -1.0
    for candidate in alternatives[:_FAST_HOST_MAX_CANDIDATES]:
        if callable(cancel_check) and cancel_check():
            break
        try:
            sample = probe(candidate, dict(headers or {}))
        except Exception:                                      # noqa: BLE001
            sample = None
        if not isinstance(sample, AudioProbe):
            continue
        if reference_digest and sample.digest and sample.digest != reference_digest:
            continue
        if sample.speed > best_speed:
            best_speed = sample.speed
            best_url = candidate
    if best_url != original:
        gain_ok = (original_speed is None
                   or best_speed >= original_speed * _AUDIO_SWITCH_GAIN)
        if best_speed < _AUDIO_MIN_BANDWIDTH or not gain_ok:
            return original
    if best_url != original and log_func is not None:
        old_speed = (f"{original_speed:.2f} MB/s" if original_speed is not None
                     else "unmeasurable")
        log_func(f"Bilibili CDN: {urlsplit(best_url).netloc} ({best_speed:.2f} MB/s) "
                 f"chosen over {parsed.netloc} ({old_speed})")
    return best_url


# ── 海外池（Akamai）拒绝时换到国内边缘 ────────────────────────────────────────
# 2026-12-03 实测（BV1bbwweUEM5）：B 站 playurl 对**同一个对象**同时返回两条 URL
# ——国内 bilivideo 一条、海外 Akamai（`upos-hz-mirrorakam.akamaized.net`，多带一个
# `hdnts` token）一条——并且每次响应随机决定哪条是 baseUrl。yt-dlp 只用 baseUrl，
# 所以约 1/3 的解析拿到海外池链接。那个边缘对国内网络**间歇性**回
# `403 Access Denied`（`Server: AkamaiGHost`）：同一个 URL 可以上一分钟字节探针
# 206、下一分钟被 ffmpeg 403（当天两种都实测到）。Referer/UA/Cookie/hdnts 有效期
# 都单独试过：去掉 Referer/UA、加浏览器 Cookie、token 还有 2h，都救不回来，所以
# 这不是缺头、不是过期、也不是限流。
#
# 原因在 Akamai 那一侧：官方状态 API（akamaistatus.com，2026-12-02T20:14Z 抓取）
# 把 Content Delivery / Edge Delivery 标成 `degraded_performance`，事件
# 「Intermittent edge delivery issues with HTTP/3」（2026-11-27 起，尚未恢复）。
# 该事件自己的措辞是"HTTP/3 不完整交付"，而我们是 HTTP/1.1 的 403；但同类事件的
# 既有先例（2026-09-10「Elevated End User 403 Errors in US East」）说明边缘劣化
# 正是以 403 的形式出现，且"同一 URL 时好时坏"只有劣化能解释（策略变更不会来回）。
#
# 换源仍然只在 B 站 CDN 主机上、只在 403 类拒绝/长期冷却时发生；镜像必须先探活
# （206 + 请求区间），并且——只在"刚失败"的强制换源里——要求它至少有
# `_BILIBILI_MIRROR_MIN_SPEED` 的吞吐：海外用户（Akamai 本来是最快节点）不该因为
# 一次瞬时 403 被换到一条几乎不动的国内镜像，那种情况交给 refresh 重解析更好。
_BILIBILI_MIRROR_ATTEMPTS = 5
_BILIBILI_MIRROR_MIN_SPEED = 0.5      # MB/s, forced switch only
_BILIBILI_MIRROR_GOOD_SPEED = 5.0     # MB/s, stop probing further mirrors
# A source can need one switch for its video track and one for its audio track.
_BILIBILI_HOST_SWITCH_LIMIT = 2


def is_overseas_bilibili_host(host: str) -> bool:
    """True for Bilibili's overseas/Akamai pool, which refuses mainland clients."""
    return _is_native_akamai_host(host)


def _mainland_bilibili_mirrors(url: str) -> list[str]:
    """Same signed object on other Bilibili CDN hosts (overseas pool excluded)."""
    parsed = urlsplit(str(url or ""))
    if not is_bilibili_cdn_host(parsed.netloc):
        return []
    mirrors = []
    for candidate in _bilibili_cdn_variants(url):
        host = urlsplit(candidate).netloc
        if host.lower() == parsed.netloc.lower():
            continue
        if is_overseas_bilibili_host(host) or _is_slow_bilibili_cdn_host(host):
            continue
        mirrors.append(candidate)
    return mirrors


def _probe_bilibili_object(probe, url: str, headers) -> AudioProbe | None:
    """Run one bounded byte probe, treating any error as "not usable"."""
    try:
        return probe(str(url), dict(headers or {}))
    except Exception:                                          # noqa: BLE001
        return None


def prefer_mainland_bilibili_url(url, headers=None, log_func=None,
                                 probe_func=None, cancel_check=None,
                                 force_mirror=False) -> str:
    """Return ``url`` on a mainland edge when its host is the overseas pool.

    The dispatched host is **kept** unless it is the Akamai pool or it is already
    cooling down after repeated failures, so an ordinary bilivideo source costs
    nothing. A replacement is only returned when a bounded probe gets a 206 for
    the requested range with the full minimum bytes: the signed path+query
    identifies the object, so a mirror answering it is serving that exact object
    (and every answering bilivideo host returned identical bytes when measured).
    The fastest probed mirror wins; a forced switch additionally requires at least
    ``_BILIBILI_MIRROR_MIN_SPEED`` MB/s, because an overseas client (for whom the
    Akamai edge is the *best* node) must not be pushed onto a crawling mainland
    mirror by one transient 403 - a refresh is the better bet there.

    ``force_mirror`` is for the caller that has *just seen this URL fail* (the 403
    branch in :func:`fetch_segment`). The Akamai pool is intermittent rather than
    uniformly dead - the same URL can answer a byte-range probe and still refuse
    ffmpeg a minute later (measured 2026-12-03) - so a probe is not evidence that
    the refusal is over. With ``force_mirror`` the original is not measured and a
    verified mirror is used even if the original would have probed clean.

    No digest reference is available here because the pool being replaced is the
    one that refuses to serve the bytes in the first place.

    ``probe_func`` is the test seam: ``probe(url, headers) -> AudioProbe | None``.
    """
    original = str(url or "")
    if not original or not _segment_is_http(original):
        return original
    parsed = urlsplit(original)
    if not is_bilibili_cdn_host(parsed.netloc) or _is_playlist_delivery(original):
        return original
    host = parsed.netloc.lower()
    if (not force_mirror and not is_overseas_bilibili_host(host)
            and not _HOST_HEALTH.is_cooling(host)):
        return original
    mirrors = [candidate for candidate in _mainland_bilibili_mirrors(original)
               if not _HOST_HEALTH.is_cooling(urlsplit(candidate).netloc)]
    if not mirrors:
        return original
    probe = probe_func or _probe_url_bandwidth
    if not force_mirror:
        original_sample = _probe_bilibili_object(probe, original, headers)
        if isinstance(original_sample, AudioProbe):
            _HOST_HEALTH.report_success(host)
            return original
    _HOST_HEALTH.report_failure(host)
    best: tuple[AudioProbe, str] | None = None
    for candidate in mirrors[:_BILIBILI_MIRROR_ATTEMPTS]:
        if callable(cancel_check) and cancel_check():
            return original
        candidate_host = urlsplit(candidate).netloc
        sample = _probe_bilibili_object(probe, candidate, headers)
        if not isinstance(sample, AudioProbe):
            _HOST_HEALTH.report_failure(candidate_host)
            continue
        _HOST_HEALTH.report_success(candidate_host)
        if best is None or sample.speed > best[0].speed:
            best = (sample, candidate)
        if sample.speed >= _BILIBILI_MIRROR_GOOD_SPEED:
            break
    if best is None:
        if log_func is not None:
            log_func(f"Bilibili CDN: {host} is the overseas pool and no mainland "
                     f"mirror could be verified; keeping the dispatched URL")
        return original
    sample, candidate = best
    candidate_host = urlsplit(candidate).netloc
    if force_mirror and sample.speed < _BILIBILI_MIRROR_MIN_SPEED:
        # 海外用户（或任何一条本来能用的 Akamai 链路）不该被一次瞬时 403 换到
        # 几乎不动的镜像：保留原 URL，让 refresh 去重新解析（新的 token/边缘）。
        if log_func is not None:
            log_func(f"Bilibili CDN: {host} refused this request but every mainland "
                     f"mirror is crawling (best {sample.speed:.2f} MB/s); keeping it "
                     f"and refreshing the source instead")
        return original
    if log_func is not None:
        reason = ("is the overseas pool and refused this network"
                  if is_overseas_bilibili_host(host)
                  else "refused this network")
        log_func(f"Bilibili CDN: {host} {reason}; using {candidate_host} "
                 f"({sample.speed:.2f} MB/s) for the same signed object")
    return candidate


_CANDIDATE_ATTR = {"video_url": "video_candidates", "audio_url": "audio_candidates"}
_STREAM_HEADERS_ATTR = {"video_url": "video_headers", "audio_url": "audio_headers"}


def _bilibili_failed_url_attributes(exc: Exception, audio_only: bool = False) -> set[str] | None:
    """Which stream the failed FFmpeg attempt reported as its bad input."""
    if audio_only:
        return {"audio_url"}
    detail = str(exc or "")
    indexes = set(re.findall(r"in#(\d+)", detail))
    if not indexes:
        return None
    attributes = set()
    if "0" in indexes:
        attributes.add("video_url")
    if "1" in indexes:
        attributes.add("audio_url")
    return attributes or None


def _switch_bilibili_native_backup(source, attribute: str):
    """Move one stream to another native URL Bilibili issued for the same object.

    A backup belongs to the same rendition and carries its own signed query.
    Akamai is not chosen here because the clip path's open-ended Range requests
    are refused by that edge; Bilibili's other native edges accept them.
    """
    current = str(getattr(source, attribute, "") or "")
    candidates = getattr(source, _CANDIDATE_ATTR[attribute], None) or []
    candidate = next(
        (item for item in candidates
         if isinstance(item, dict) and str(item.get("url")) == current),
        None,
    )
    if candidate is None:
        return None
    backups = candidate.get("backup_urls") or ()
    if not isinstance(backups, (list, tuple)) or not backups:
        return None
    tried = getattr(source, "_bilibili_native_backup_tried", None)
    if tried is None:
        tried = set()
        setattr(source, "_bilibili_native_backup_tried", tried)
    current_host = _host_of_url(current)
    for url in backups:
        if not isinstance(url, str) or not url or url in tried:
            continue
        host = _host_of_url(url)
        if (not host or host == current_host
                or is_overseas_bilibili_host(host)
                or _HOST_HEALTH.is_cooling(host)):
            continue
        tried.add(url)
        return candidate, url
    return None


def switch_bilibili_streams_to_mainland(source, log_func=None, probe_func=None,
                                        force_mirror=False,
                                        failed_attributes=None) -> list[str]:
    """Move one Bilibili source's stream URLs to a different CDN source.

    A native backup issued by Bilibili for the same stream is tried before a
    host-rewritten mirror.  Backups carry their own signed query, whereas a
    host rewrite can be rejected only for that rewritten link.  On a real 403
    the mirror ladder also applies to mainland/non-Akamai hosts, because an
    overseas client can be refused there too.

    Returns the attributes that were changed (``"video_url"`` / ``"audio_url"``).
    Those two URL/header pairs are what ``build_segment_command`` reads, and the
    matching candidate entry is updated too so ``_rotate_video_candidate`` and
    ``select_audio_candidate`` keep resolving the same rendition.
    """
    if str(getattr(source, "platform", "") or "").strip().lower() not in {
            "bilibili", "bilibiliweb"}:
        return []
    switched: list[str] = []
    for attribute in ("video_url", "audio_url"):
        if failed_attributes is not None and attribute not in failed_attributes:
            continue
        current = str(getattr(source, attribute, "") or "")
        if not current or not is_bilibili_cdn_host(_host_of_url(current)):
            continue
        current_host = _host_of_url(current)
        if force_mirror or is_overseas_bilibili_host(current_host):
            native = _switch_bilibili_native_backup(source, attribute)
            if native is not None:
                candidate, replacement = native
                if force_mirror:
                    _HOST_HEALTH.report_failure(current_host)
                setattr(source, attribute, replacement)
                candidate["url"] = replacement
                candidate["cdn_host"] = _host_of_url(replacement)
                headers = candidate.get("http_headers")
                if headers:
                    setattr(source, _STREAM_HEADERS_ATTR[attribute], dict(headers))
                if log_func is not None:
                    action = "refused" if force_mirror else "checked"
                    log_func(f"Bilibili CDN: {current_host} {action}; using Bilibili's "
                             f"native backup {_host_of_url(replacement)} for the same stream")
                switched.append(attribute)
                continue
        headers = (getattr(source, _STREAM_HEADERS_ATTR[attribute], None)
                   or getattr(source, "http_headers", None) or {})
        replacement = prefer_mainland_bilibili_url(
            current, headers, log_func=log_func, probe_func=probe_func,
            force_mirror=bool(force_mirror))
        if not replacement or replacement == current:
            continue
        setattr(source, attribute, replacement)
        for candidate in getattr(source, _CANDIDATE_ATTR[attribute], None) or []:
            if isinstance(candidate, dict) and str(candidate.get("url")) == current:
                candidate["url"] = replacement
                candidate["cdn_host"] = _host_of_url(replacement)
        switched.append(attribute)
    return switched


def _is_playlist_delivery(url: str) -> bool:
    """Is this stream URL an HLS manifest rather than a range-capable media URL?

    实测（2026-09-29，YouTube BV 12h 长 VOD，窗口 7272s）：yt-dlp 2026.08.19 起把
    "Premium" HLS 档放进 ``requested_formats``，其清单条目报 tbr 5485 kbps（实际
    流只有 786 kbps），所以按 tbr 排序时它永远排第一。但 ffmpeg 在 HLS 输入上做
    ``-ss`` 会退化成"从 playlist 第 0 片开始顺序读"——一个 12h VOD 的 7272s 窗口
    要先把前面 ~5.6GB 全部读完。结果每个 clip 都卡到 rw_timeout，日志里是
    "clip fetch stalled / no usable data delivered"。同窗口改走同清晰度的 DASH
    档（itag 137，1080p）：0 字节 90s 超时 → rc=0、2,107,394 字节、18.4s。

    Bilibili 自己也是分片清单，这个判断只用于**排序偏好**与"是否换线"，
    绝不会把源里唯一的清单档丢掉（见 _rotate_video_candidate_to_range_media）。
    """
    value = str(url or "")
    return "/api/manifest/hls" in value or ".m3u8" in value


def _candidate_sort_key(candidate: Mapping[str, Any], audio: bool) -> tuple[Any, ...]:
    def number(name: str) -> float:
        try:
            value = float(candidate.get(name))
            return value if value >= 0 else 0
        except (TypeError, ValueError):
            return 0

    # 立即定位（range 可寻址）优先于"顺序清单"：同清晰度下先用 DASH/直链，
    # 清单档只在没有直链档时兜底。放在最前是因为它是**能不能取到**的问题，
    # 而不是画质问题——见 _is_playlist_delivery 的实测记录。
    rangeable = 0 if _is_playlist_delivery(candidate.get("url")) else 1
    if audio:
        abr = number("abr")
        tbr = number("tbr")
        return (
            rangeable,
            max(abr, tbr),
            1 if candidate.get("_requested") else 0,
            abr + tbr,
            str(candidate.get("format_id") or ""),
        )
    return (
        rangeable,
        1 if candidate.get("_requested") else 0,
        number("height"),
        number("tbr"),
        str(candidate.get("format_id") or ""),
    )


def _stream_candidates(info: Mapping[str, Any], audio: bool) -> list[dict[str, Any]]:
    requested_formats = info.get("requested_formats") or []
    all_formats = info.get("formats") or []
    if not isinstance(requested_formats, (list, tuple)):
        requested_formats = []
    if not isinstance(all_formats, (list, tuple)):
        all_formats = []
    base_headers = info.get("http_headers") or {}
    if not isinstance(base_headers, Mapping):
        base_headers = {}
    candidates = []
    seen_format_ids = set()
    seen_urls = set()
    for fmt, requested in [
        *((item, True) for item in requested_formats),
        *((item, False) for item in all_formats),
    ]:
        if not isinstance(fmt, Mapping) or not fmt.get("url"):
            continue
        format_id = fmt.get("format_id")
        format_id_key = str(format_id) if format_id is not None else ""
        url = str(fmt["url"])
        if (format_id_key and format_id_key in seen_format_ids) or url in seen_urls:
            continue
        if format_id_key:
            seen_format_ids.add(format_id_key)
        seen_urls.add(url)
        has_audio = _codec_flag(fmt, "acodec")
        has_video = _codec_flag(fmt, "vcodec")
        # 保持原有语义（字段缺失 = 没有）：音频候选只收"明确带音频且没有视频"的流。
        # 把"字段缺失"当"未知"会让纯视频流混进音频候选，反而选错流。
        if not ((audio and has_audio == 1 and has_video != 1)
                or (not audio and has_video == 1)):
            continue
        headers = dict(base_headers)
        format_headers = fmt.get("http_headers") or {}
        if isinstance(format_headers, Mapping):
            headers.update(format_headers)
        candidates.append({
            "url": url,
            "acodec": fmt.get("acodec"),
            "abr": fmt.get("abr"),
            "tbr": fmt.get("tbr"),
            # width 必须一起带上：_candidate_display_height 用短边标档（竖屏 720x1280
            # 是 720P），缺了 width 就退回 height=1280，与落盘测出来的 720 对不上，
            # 于是每个竖屏 clip 都被判成"被降档"多抓一遍（2026-09-23 起一直如此）。
            "height": fmt.get("height"),
            "width": fmt.get("width"),
            "http_headers": {str(key): str(value) for key, value in headers.items()},
            "format_id": format_id,
            "filesize": fmt.get("filesize"),
            "filesize_approx": fmt.get("filesize_approx"),
            "clen": fmt.get("clen"),
            "backup_urls": tuple(
                str(url) for url in (fmt.get("_autocomper_bilibili_backup_urls") or ())
                if isinstance(url, str) and url
            ),
            "source_format": "requested_formats" if requested else "formats",
            "codec_unknown": has_audio == -1 or has_video == -1,
            "_requested": requested,
        })
    candidates.sort(key=lambda item: _candidate_sort_key(item, audio), reverse=True)
    for candidate in candidates:
        candidate.pop("_requested", None)
    return candidates


def _selected_format_headers(info: Mapping[str, Any]) -> dict[str, str]:
    """Merge selected stream headers over the extractor-level fallbacks."""
    headers = info.get("http_headers") or {}
    merged = dict(headers) if isinstance(headers, Mapping) else {}
    formats = info.get("requested_formats") or info.get("formats") or []
    for fmt in formats:
        if not isinstance(fmt, Mapping) or not fmt.get("url"):
            continue
        has_audio = _codec_flag(fmt, "acodec")
        has_video = _codec_flag(fmt, "vcodec")
        if has_audio == 0 and has_video == 0:
            continue
        format_headers = fmt.get("http_headers") or {}
        if isinstance(format_headers, Mapping):
            merged.update(format_headers)
    return {str(key): str(value) for key, value in merged.items()}


def _metadata_without_cookie_values(info: Mapping[str, Any]) -> dict[str, Any]:
    """Keep cookies out of general metadata while retaining stream headers separately."""
    return {
        key: value
        for key, value in info.items()
        if str(key).lower() not in {
            "cookie", "cookies", "cookie_header", "http_headers",
            "formats", "requested_formats",
        }
    }


def _entry_url(entry: Mapping[str, Any]) -> str:
    for key in ("webpage_url", "original_url", "url"):
        value = entry.get(key)
        if value:
            return str(value)
    return ""


def _normalize_date(value: Any) -> str:
    if value is None or value == "":
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.isdigit():
        if len(text) == 8:
            return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
        try:
            stamp = float(text)
            if stamp > 100000000000:
                stamp /= 1000
            return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return ""
    candidate = text.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(candidate).date().isoformat()
    except ValueError:
        match = re.match(r"^(\d{4})[-/]?(\d{2})[-/]?(\d{2})", text)
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}" if match else ""


def _normalized_duration(entry: Mapping[str, Any]) -> float | None:
    value = entry.get("duration")
    if value is None:
        value = entry.get("duration_ms")
        if value is not None:
            try:
                return float(value) / 1000
            except (TypeError, ValueError):
                return None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _normalized_upload_date(entry: Mapping[str, Any]) -> str:
    for key in ("upload_date", "release_date", "timestamp", "release_timestamp", "created_at", "pubdate"):
        date = _normalize_date(entry.get(key))
        if date:
            return date
    return ""


def _bilibili_title_date(title: Any) -> str:
    match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", str(title or ""))
    if not match:
        return ""
    return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"


def _bilibili_bvid(entry: PlaylistEntry) -> str:
    match = re.search(r"\b(BV[0-9A-Za-z]+)\b", f"{entry.entry_id} {entry.webpage_url}")
    return match.group(1) if match else str(entry.entry_id)


def _default_bilibili_view_request(bvid: str) -> Mapping[str, Any]:
    endpoint = "https://api.bilibili.com/x/web-interface/view?bvid=" + quote(str(bvid), safe="")
    request = Request(endpoint, headers={"User-Agent": "AutoComper/1.0"})
    with urlopen(request, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, Mapping) or payload.get("code", 0) != 0:
        raise RuntimeError("Bilibili view API returned an error")
    return payload


def _entry_metadata(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in entry.items()
        if str(key).lower() not in {
            "formats", "requested_formats", "url", "manifest_url", "audio_url", "video_url",
        }
    }


def _playlist_platform(url: str, info: Mapping[str, Any]) -> str:
    forced = _forced_playlist_platform(url)
    if forced:
        return forced
    platform = str(info.get("extractor_key") or info.get("extractor") or "unknown").lower()
    if platform in {"youtubetab", "youtubeplaylist"}:
        return "youtube"
    return platform


def _forced_playlist_platform(url: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path.rstrip("/")
    query = parse_qs(parsed.query)
    if _is_bilibili_url(url):
        if re.fullmatch(r"/[^/]+/lists/[^/]+", path) and query.get("type") == ["series"]:
            return "bilibili-series"
        if re.fullmatch(r"/list/[^/]+", path) and "sid" in query:
            return "bilibili-collection"
        if re.fullmatch(r"/[^/]+/upload/video", path):
            return "bilibili-uploads"
        if re.fullmatch(r"/[^/]+", path) and (parsed.hostname or "").lower().startswith("space."):
            return "bilibili-uploads"
    hostname = (parsed.hostname or "").lower()
    if hostname == "twitch.tv" or hostname.endswith(".twitch.tv"):
        if re.fullmatch(r"/[^/]+/videos", path):
            return "twitch-vods"
    if hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if path == "/playlist" and "list" in query:
            return "youtube"
        if re.fullmatch(r"/@[^/]+/(?:videos|streams|shorts)", path):
            return "youtube-uploads"
        if re.fullmatch(r"/(?:channel|user|c)/[^/]+/(?:videos|streams|shorts)", path):
            return "youtube-uploads"
    return ""


def _flat_entry(platform: str, entry: Mapping[str, Any], index: int) -> PlaylistEntry | None:
    webpage_url = _entry_url(entry)
    if not webpage_url:
        return None
    entry_id = str(entry.get("id") or webpage_url)
    duration = _normalized_duration(entry)
    metadata = _entry_metadata(entry)
    return PlaylistEntry(
        platform=platform,
        entry_id=entry_id,
        title=str(entry.get("title") or "Unknown"),
        webpage_url=webpage_url,
        duration=duration,
        upload_date=_normalized_upload_date(entry),
        index=index,
        metadata=metadata,
    )


def _merge_entry_metadata(entry: PlaylistEntry, hydrated: Mapping[str, Any]) -> None:
    if entry.title == "Unknown" and hydrated.get("title"):
        entry.title = str(hydrated["title"])
    if entry.duration is None:
        entry.duration = _normalized_duration(hydrated)
    if not entry.upload_date:
        entry.upload_date = _normalized_upload_date(hydrated)
    if not entry.upload_date:
        entry.upload_date = _bilibili_title_date(entry.title)
    entry.metadata.update(_entry_metadata(hydrated))


def _descriptor_from_info(
    url: str,
    info: Mapping[str, Any],
    ydl_factory: Callable[..., Any] | None = None,
    browser_cookies: str | None = None,
    bilibili_view_request: Callable[[str], Mapping[str, Any] | None] | None = None,
    resolve_timeout: float = 90,
) -> PlaylistDescriptor:
    platform = _playlist_platform(url, info)
    entries = []
    seen_entry_ids = set()
    for index, raw_entry in enumerate(info.get("entries") or []):
        if not isinstance(raw_entry, Mapping):
            continue
        entry = _flat_entry(platform, raw_entry, index)
        if entry is None:
            continue
        # 同一 playlist 里 entry_id 重复（yt-dlp flat 提取偶发）会破坏 treeview
        # 的 iid 唯一性并让 selection 字典互相覆盖；保留首次出现的条目。
        if entry.entry_id in seen_entry_ids:
            continue
        seen_entry_ids.add(entry.entry_id)
        entries.append(entry)
        if len(entries) >= MAX_PLAYLIST_ENTRIES:
            break
    if platform.casefold().startswith("bilibili") and len(entries) > 1:
        part_count = len(entries)
        for part_number, entry in enumerate(entries, 1):
            entry.metadata["part_number"] = part_number
            entry.metadata["part_count"] = part_count
    hydrate_entry = None
    if platform.startswith("bilibili"):
        def hydrate_entry(entry: PlaylistEntry) -> Mapping[str, Any] | None:
            if entry.title != "Unknown" and entry.duration is not None and entry.upload_date:
                return None
            if bilibili_view_request is not None:
                try:
                    response = bilibili_view_request(_bilibili_bvid(entry))
                    data = response.get("data", response) if isinstance(response, Mapping) else None
                    if isinstance(data, Mapping):
                        api_metadata = {
                            "id": entry.entry_id,
                            "title": data.get("title"),
                            "duration": data.get("duration"),
                            "pubdate": data.get("pubdate"),
                            "webpage_url": entry.webpage_url,
                        }
                        if any(value not in (None, "") for key, value in api_metadata.items()
                               if key not in {"id", "webpage_url"}):
                            return api_metadata
                except Exception:
                    pass
            return _extract_with_cookie_policy(
                entry.webpage_url, ydl_factory, browser_cookies, extract_flat=False,
                resolve_timeout=resolve_timeout
            )
    elif platform.startswith("youtube") or is_twitch_platform(platform):
        def hydrate_entry(entry: PlaylistEntry) -> Mapping[str, Any] | None:
            if entry.title != "Unknown" and entry.duration is not None and entry.upload_date:
                return None
            return _extract_with_cookie_policy(
                entry.webpage_url, ydl_factory, browser_cookies, extract_flat=False,
                resolve_timeout=resolve_timeout
            )

    return PlaylistDescriptor(
        platform=platform,
        source_url=url,
        title=str(info.get("title") or url),
        total_count=len(entries),
        _entries=entries,
        _hydrate_entry=hydrate_entry,
    )


def _single_entry_from_info(url: str, info: Mapping[str, Any]) -> PlaylistEntry:
    platform = str(info.get("extractor_key") or info.get("extractor") or "unknown").lower()
    entry = _flat_entry(platform, info, 0)
    if entry is None:
        entry = PlaylistEntry(platform, str(info.get("id") or url), str(info.get("title") or url), url)
    return entry


def _text_descriptor(urls: list[str], source_url: str) -> PlaylistDescriptor:
    entries = [
        PlaylistEntry("text", url, url, url, index=index, metadata={"source": "text-list"})
        for index, url in enumerate(urls[:MAX_PLAYLIST_ENTRIES])
    ]
    return PlaylistDescriptor("text", source_url, "URL list", len(entries), _entries=entries)


def describe_input(
    value: str,
    ydl_factory: Callable[..., Any] | None = None,
    browser_cookies: str | None = None,
    bilibili_view_request: Callable[[str], Mapping[str, Any] | None] | None = None,
) -> PlaylistEntry | PlaylistDescriptor:
    """Describe one VOD or playlist without resolving stream URLs."""
    input_value = normalize_youtube_playlist_url(value.strip())
    if not input_value:
        raise SourceExpansionError("Input is empty")
    if not _is_url(input_value):
        path = Path(input_value)
        if not path.is_file():
            raise SourceExpansionError(f"Input does not exist: {input_value}")
        return _text_descriptor(read_url_list_file(path), input_value)
    try:
        info = _extract_with_cookie_policy(
            input_value, ydl_factory, browser_cookies, extract_flat=True
        )
    except ValueError as exc:
        raise SourceExpansionError(str(exc)) from exc
    if bilibili_view_request is None and ydl_factory is None and _is_bilibili_url(input_value):
        bilibili_view_request = _default_bilibili_view_request
    if info.get("_type") in ("playlist", "multi_video") or _forced_playlist_platform(input_value):
        return _descriptor_from_info(
            input_value,
            info,
            ydl_factory=ydl_factory,
            browser_cookies=browser_cookies,
            bilibili_view_request=bilibili_view_request,
            resolve_timeout=_PLAYLIST_HYDRATION_TIMEOUT,
        )
    return _single_entry_from_info(input_value, info)


def normalize_youtube_playlist_url(url: str) -> str:
    """Convert a YouTube watch URL carrying a playlist into its playlist URL."""
    parsed = urlsplit(url)
    if parsed.netloc.lower() not in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return url
    query = parse_qs(parsed.query)
    playlist_id = query.get("list", [""])[0]
    if not playlist_id or parsed.path != "/watch":
        return url
    return urlunsplit((parsed.scheme, parsed.netloc, "/playlist", f"list={playlist_id}", ""))


def _source_from_info(url: str, info: Mapping[str, Any], max_height: int | None = None) -> MediaSource:
    if info.get("_type") in ("playlist", "multi_video"):
        raise SourceResolveError(f"Source is a playlist, not a single VOD: {url}")
    if source_is_live(info):
        # 直播中：HLS 只有几分钟滑动窗口，检测完再取片段必然大面积失败。
        # 这里直接拒绝（批次会跳过该源并给出提示），而不是花几小时检测。
        raise LiveBroadcastError(
            f"{url} is still live, not a finished replay. A live playlist only "
            "keeps the last few minutes, so clips detected now cannot be fetched "
            "afterwards. Wait until the stream ends and the replay is processed, "
            "then process the replay URL (e.g. twitch.tv/videos/<id>).")

    platform = str(info.get("extractor_key") or info.get("extractor") or "unknown").lower()
    source_url = canonical_known_platform_url(
        str(info.get("webpage_url") or info.get("original_url") or url))
    source_id = str(info.get("id") or "")
    duration = info.get("duration")
    try:
        duration = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration = None
    headers = _selected_format_headers(info)
    metadata = _metadata_without_cookie_values(info)
    audio_candidates = _stream_candidates(info, audio=True)
    if platform in {"bilibili", "bilibiliweb"}:
        audio_candidates = _expand_bilibili_audio_candidates(audio_candidates)
    video_candidates = _stream_candidates(info, audio=False)
    audio_url = audio_candidates[0]["url"] if audio_candidates else _stream_url(info, audio=True)
    video_url = video_candidates[0]["url"] if video_candidates else _stream_url(info, audio=False)
    audio_headers = audio_candidates[0]["http_headers"] if audio_candidates else dict(headers)
    video_headers = video_candidates[0]["http_headers"] if video_candidates else dict(headers)
    if video_candidates and "acodec" in video_candidates[0]:
        metadata["acodec"] = video_candidates[0]["acodec"]
    if audio_candidates:
        for key in ("filesize", "filesize_approx", "clen"):
            if audio_candidates[0].get(key) is not None:
                metadata[key] = audio_candidates[0][key]
    return apply_video_quality_limit(
        MediaSource(
            platform=platform,
            source_url=source_url,
            source_id=source_id,
            display_name=str(info.get("title") or source_id or source_url),
            duration=duration,
            audio_url=audio_url,
            video_url=video_url,
            http_headers=headers,
            audio_headers=audio_headers,
            video_headers=video_headers,
            metadata=metadata,
            audio_candidates=audio_candidates,
            video_candidates=video_candidates,
            resolved_at=time.monotonic(),
        ),
        max_height,
    )


def _info_has_streams(info: Mapping[str, Any]) -> bool:
    """Return whether an info dict carries enough data to build a MediaSource.

    Bilibili playlist hydration uses the lightweight view API which returns
    only metadata (id/title/duration/pubdate/webpage_url) with no stream
    candidates. Reusing that as a full info would produce an empty-URL
    MediaSource, so import must fall back to a full resolve when no usable
    stream data is present.
    """
    if not isinstance(info, Mapping):
        return False
    for key in ("formats", "requested_formats"):
        value = info.get(key)
        if isinstance(value, (list, tuple)) and value:
            return True
    for key in ("url", "audio_url", "video_url", "manifest_url"):
        if str(info.get(key) or "").strip():
            return True
    return False


def source_from_hydrated_entry(entry: PlaylistEntry, max_height: int | None = None) -> MediaSource:
    """Build a MediaSource from an entry hydrated earlier, avoiding a second
    full yt-dlp extraction on import. Falls back to the single-VOD path when
    the cached info is a playlist or lacks stream candidates."""
    info = (entry.metadata or {}).get("_resolved_info")
    if not isinstance(info, Mapping):
        raise SourceResolveError(f"Source was not hydrated: {entry.webpage_url}")
    info = dict(info)
    page_url = canonical_known_platform_url(entry.webpage_url)
    # Force the canonical page URL: _resolved_info may have saved the English-locale
    # /en/video/... form, and setdefault would keep it as source_url/timestamps.
    info["webpage_url"] = page_url
    info.setdefault("id", entry.entry_id)
    if info.get("_type") in ("playlist", "multi_video"):
        raise SourceResolveError(f"Source is a playlist, not a single VOD: {entry.webpage_url}")
    if not _info_has_streams(info):
        raise SourceResolveError(
            f"Source metadata is not resolvable without a fresh extraction: {entry.webpage_url}"
        )
    source = _source_from_info(page_url, info, max_height)
    if not (source.audio_url or source.video_url):
        raise SourceResolveError(
            f"Source has no usable stream URLs: {page_url}"
        )
    family = _known_platform_video_family(page_url)
    if family and str(source.platform or "").casefold() == "generic":
        raise KnownPlatformFallbackError(page_url, family)
    return source


def apply_video_quality_limit(source: MediaSource, max_height: int | None) -> MediaSource:
    """Limit remote video segment quality to the configured maximum height.

    Prefers the highest video candidate at or below ``max_height``. If no
    candidate is at or below the limit, falls back to the lowest available
    candidate. ``None`` keeps the current highest-quality behavior. Audio
    candidates are never touched.
    """
    source.max_height = max_height
    candidates = list(source.video_candidates or [])
    if max_height is None or not candidates:
        return source
    try:
        max_height = int(max_height)
    except (TypeError, ValueError):
        return source

    def height_of(candidate):
        # 用"显示高度"（短边）而不是原始 height：竖屏 720x1280 在平台上就是 720P，
        # 拿 height=1280 去比 720 上限会把它当成超限，然后退回最低档。
        return _candidate_display_height(candidate)

    at_or_below = [
        candidate for candidate in candidates
        if height_of(candidate) > 0 and height_of(candidate) <= max_height
    ]
    if at_or_below:
        selected = max(at_or_below, key=height_of)
    else:
        with_height = [candidate for candidate in candidates if height_of(candidate) > 0]
        selected = min(with_height, key=height_of) if with_height else candidates[0]
    if selected.get("url"):
        source.video_url = str(selected["url"])
        if selected.get("http_headers"):
            source.video_headers = {str(k): str(v) for k, v in selected["http_headers"].items()}
    return source


def resolve_source(
    url: str,
    ydl_factory: Callable[..., Any] | None = None,
    browser_cookies: str | None = None,
    max_height: int | None = None,
) -> MediaSource:
    """Resolve one VOD with yt-dlp metadata extraction only."""
    value = canonical_known_platform_url(url.strip())
    if not value:
        raise SourceResolveError("Cannot resolve an empty source URL")
    try:
        info = _extract_with_cookie_policy(value, ydl_factory, browser_cookies)
    except ValueError as exc:
        raise SourceResolveError(str(exc)) from exc
    source = _source_from_info(value, info)
    family = _known_platform_video_family(value)
    if family and str(source.platform or "").casefold() == "generic":
        raise KnownPlatformFallbackError(value, family)
    return apply_video_quality_limit(source, max_height)


def _is_url(value: str) -> bool:
    return urlsplit(value).scheme in {"http", "https"}


def _dedupe_sources(sources: list[MediaSource]) -> list[MediaSource]:
    result = []
    seen = set()
    for source in sources:
        identity = stable_source_id(source)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(source)
    return result


def expand_input(
    value: str,
    ydl_factory: Callable[..., Any] | None = None,
    browser_cookies: str | None = None,
    failure_logger: Callable[[str], Any] | None = None,
) -> list[MediaSource]:
    """Expand a single URL or text file into independently resolved VODs."""
    input_value = value.strip()
    if not input_value:
        raise SourceExpansionError("Input is empty")

    if not _is_url(input_value):
        descriptor = describe_input(
            input_value, ydl_factory=ydl_factory, browser_cookies=browser_cookies
        )
    else:
        descriptor = describe_input(
            input_value, ydl_factory=ydl_factory, browser_cookies=browser_cookies
        )
    entries = [descriptor] if isinstance(descriptor, PlaylistEntry) else descriptor._entries
    sources = []
    failures = []
    for entry in entries:
        entry_url = entry.webpage_url
        try:
            sources.append(resolve_source(
                entry_url,
                ydl_factory=ydl_factory,
                browser_cookies=browser_cookies,
            ))
        except SourceResolveError as exc:
            failures.append(f"{entry_url}: {exc}")
            message = f"Remote source failed ({entry_url}): {exc}"
            (failure_logger or print)(message)
    if not sources:
        detail = "; ".join(failures) or "no sources were resolved"
        raise SourceExpansionError(f"No remote sources could be resolved: {detail}")
    return _dedupe_sources(sources)
