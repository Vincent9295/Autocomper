#!/usr/bin/env python
"""compile.py — native FFmpeg video/audio compilation."""

import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from colorama import Fore, Style

from progress import format_compile_progress
from utils import (FFMPEG_PATH, run_tracked, run_tracked_progress,
                   cancel_pending, pause_or_cancel)
import sys
import os

MERGE_THRESHOLD = 2  # seconds

# 编码"卡死"看门狗：ffmpeg 仍在按 0.5s 节奏打印 progress、但 out_time 长时间
# 不前进（NVENC 驱动死锁、输出盘被占用/被杀软扫描）时，原有"30s 无输出"看门狗
# 永远不触发，编译会挂着直到 concat 的小时级 timeout（测试者看到的
# "ETA 00:00、工作挂着、不继续下一轮"）。240s 无任何前进 → 判定卡死并走既有
# 回退/失败路径。判定完全在后台，不打日志（批量编译阶段进度卡已在刷新）。
_PROGRESS_STALL_TIMEOUT = 240.0

# 本地编码/合并的"无输出"判死线（秒）。compile 的输入全是本地文件，而
# run_tracked_progress 的默认无输出看门狗是 30 秒（远端音频读的语义）。实测
# 一次 1080p 批次合并会在内存吃紧时（用户日志：可用 815 MB、两个并行 worker
# 各预留 1.8 GB）静默几十秒——磁盘页面文件抖动、杀软扫描大文件、NVENC 会话
# 排队都会这样。30 秒判死会把已经跑了几小时的编译整轮丢掉（round 57 用户日志
# temp.txt："Batch 2 of layer 1 failed ... No data from FFmpeg for 30s"）。
# 240 秒与"进度不前进"看门狗同一个量级，且真的楔死仍然会被杀掉（有界）。
_LOCAL_NO_OUTPUT_TIMEOUT = 240.0
_LOCAL_STALL_MESSAGE = (
    "FFmpeg produced no output for {seconds:g}s while working on local files "
    "(disk, free memory, antivirus scanning a large output or a stuck GPU driver "
    "can cause this)")

# 第一层 concat 产物允许的 A/V 偏差：超过它就重封对齐（正常批次 ±5ms，
# 出问题的批次 ~75ms）。阈值取 30ms，避免为每批都做一次多余的重封。
_BATCH_ALIGN_TOLERANCE = 0.03

# 音频输出编码组。concat 链条里的任何 AAC 输入都会让 concat filter 的音频时间线
# 相对视频每段拉伸 ~20ms（AAC priming 残留，实测真实远程段 A-V 中位数 +21.3ms，
# 940 段批次尾部累积近 20s——"整体逐渐错位"根因）。因此：
#   - 进入后续 concat 的所有中间产物（cut 临时 clip、_batchL* 批次文件）
#     必须写 FLAC（无编码延迟、时长精确）；
#   - 只有最终输出的那一次编码才用 AAC。
_FLAC_AUDIO = ['-c:a', 'flac']
_AAC_AUDIO_OUT = ['-c:a', 'aac', '-b:a', '128k', '-ar', '44100']

_FFMPEG_DETAIL_MAX = 400


def _sanitize_ffmpeg_detail(detail):
    """Trim a raw ffmpeg error block for safe, compact logging."""
    text = str(detail or "")
    text = re.sub(r"(https?://[^\s?]+)\?[^\s]*", r"\1?[redacted]", text)
    if len(text) > _FFMPEG_DETAIL_MAX:
        text = "..." + text[-_FFMPEG_DETAIL_MAX:]
    return text


def _source_key(filename, entry=None):
    metadata = (entry or {}).get("source_metadata") or {}
    if metadata.get("source_id"):
        return f"{str(metadata.get('platform') or 'unknown').lower()}:{metadata['source_id']}"
    return os.path.normcase(os.path.normpath(str(filename)))

# 输入 -ss 在 MPEG-TS（尤其直播录像，PTS 不连续）上按字节估算落点，
# 视频可能落在目标数秒之外（实测 +3.5s），而音频落点正确。
# 此时 -vsync cfr 会用首帧填满 0..pts 空隙，-shortest 又在音频长度处截断，
# 导致整段 clip 画面冻结（用户报"corrupted"）。
# 对策：输入多回退 _SEEK_PAD 秒，再用输出 -ss/-to 精确定位（PTS 相对值不变）。
_SEEK_PAD = 10.0  # seconds


def _run_ffmpeg(command, timeout, progress_callback=None, duration=None, stage="FFmpeg"):
    if progress_callback is None:
        return run_tracked(command, timeout=timeout, text=True)

    def report(current, total, elapsed):
        progress_callback(format_compile_progress(current, total, elapsed, stage))

    return run_tracked_progress(
        command, duration=duration, timeout=timeout, progress_callback=report,
        # out_time 长时间不前进 = 编码卡死（NVENC 死锁/输出被占用）：抛
        # ProgressStallTimeout（TimeoutExpired 子类），既有回退分支会接住。
        # 刻意不打心跳日志：批量编译阶段进度卡本来就在刷新，"still encoding"
        # 每 60s 刷一行没有信息量（用户要求去掉）；心跳只保留在下载阶段
        # （Preparing clips，每个 clip 都是短任务，卡住需要立刻可见）。
        progress_stall_timeout=_PROGRESS_STALL_TIMEOUT,
        # 本地任务没有"远端 URL 过期"这回事：判死线放到 240s，并用本地文案
        # （见 _LOCAL_NO_OUTPUT_TIMEOUT / _LOCAL_STALL_MESSAGE）。
        stall_timeout=_LOCAL_NO_OUTPUT_TIMEOUT,
        stall_message=_LOCAL_STALL_MESSAGE,
    )


def _is_no_output_stall(exc) -> bool:
    """Is this the "FFmpeg produced no output for N seconds" stall?

    ``run_tracked_progress`` raises ``sound_reader.RemoteAudioStallError`` (a
    plain ``Exception``, not ``TimeoutExpired``) so the existing NVENC→x264
    fallback does not catch it. Compile is entirely local work: a silent FFmpeg
    here means a disk/RAM/antivirus/driver hiccup, which is worth a retry
    instead of throwing away a compile that has already run for hours.
    Lazy import: sound_reader imports utils, and compile must not import it at
    module level (see the same note in ``_ffmpeg_cut``).
    """
    from sound_reader import RemoteAudioStallError
    return isinstance(exc, RemoteAudioStallError)


def _retry_codec_after_stall(video_codec):
    """Codec list to retry a stalled local encode with.

    A stall is usually not the encoder's fault, so the same codec is retried;
    only NVENC gets the (already existing) fallback to libx264, which is what a
    stuck NVENC session needs.
    """
    if 'h264_nvenc' in video_codec:
        _fallback_to_x264()
        return list(_X264_CODEC)
    return list(video_codec)


def clip_safe_end(duration, entry=None):
    """Return the usable end time without shortening generated remote clips.

    对**本地文件**还要受视频轨时长约束：直播录制的容器时长 = max(音轨, 视频轨)，
    音轨常常比视频轨长（应用自己的记录：181/181 个源都这样）。只用容器时长的话，
    落在"有声音没画面"尾部的检测区间会被照常切成片段——实测视频轨 10s / 音轨 20s
    的源，切 12-18s 得到一个**完全没有视频流**的 mp4，单源编译出来就是纯音频成品，
    多源编译则是此后每个片段的画面比声音快 4 秒，而且 rc=0、没有任何告警。
    """
    metadata = (entry or {}).get('source_metadata') or {}
    if metadata.get('materialized_remote_segment'):
        return duration
    limit = duration
    filename = (entry or {}).get('filename')
    if filename and not isinstance(filename, str):
        filename = None                     # MediaSource：由取回层的终点裁剪负责
    if filename:
        try:
            video_duration = _video_stream_duration(filename)
        except Exception:                                    # noqa: BLE001
            video_duration = None
        if video_duration and video_duration > 0:
            limit = min(limit, float(video_duration))
    return max(0, limit - 0.5)


_PROBE_CACHE = {}


def _ffprobe(input_file: str):
    """ffmpeg -i 探测容器元数据（包内无 ffprobe）。

    -probesize/-analyzeduration 限制探测读取量，加快大批量片段的容器解析。
    """
    key = os.path.normcase(os.path.normpath(str(input_file)))
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    try:
        out = run_tracked([FFMPEG_PATH, '-hide_banner', '-i', input_file,
                           '-probesize', '32M', '-analyzeduration', '100M'],
                          timeout=10, text=True)
    except Exception:
        # 探测失败（超时/进程被杀）**不缓存**：'' 与"探测成功但无输出"无法区分，
        # 缓存它会让 _get_video_duration/_get_video_size 在整轮编译里静默退化
        # （时长 None → 不裁到视频轨末尾；尺寸 None → 甚至把有音轨的片段当无音轨
        # 补静音）。下次调用重试一次，代价只是一个探测进程。
        return ''
    result = out.stderr or ''
    _PROBE_CACHE[key] = result
    return result


def _get_video_size(input_file: str):
    """Return (width, height) of the first video stream, or (None, None)."""
    stderr = _ffprobe(input_file)
    m = re.search(r'Stream #0:\d+.*Video:.*?(\d{2,})x(\d{2,})', stderr)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def _get_frame_rate(input_file: str):
    """Return frame rate (fps) of the first video stream, or default 30."""
    stderr = _ffprobe(input_file)
    m = re.search(r'(\d+(?:\.\d+)?)\s*fps', stderr)
    if m:
        return float(m.group(1))
    return 30.0


# ── 视频轨实际时长（A=V 锚定的测量基础）──
# 容器 Duration = max(A, V) 会把较短的视频轨掩盖住（Twitch fetch 因 HLS 分片
# 落点少交付 δ 的段，容器时长=音频时长——这正是此前"全局 A−V≈0"测量全部
# 失效的盲区）。包内无 ffprobe，这里直接解析 mp4 头（faststart 下 moov 在
# 文件头，读取量极小）拿视频轨自己的 mdhd 时长，与 ffprobe
# -select_streams v 的 stream duration 等价。
_VSTREAM_CACHE = {}


def _mp4_box_header(f):
    """读一个 box 头，返回 (size, typ, header_len)；读不到返回 None。"""
    hdr = f.read(8)
    if len(hdr) < 8:
        return None
    size, typ = struct.unpack('>I4s', hdr)
    header_len = 8
    if size == 1:
        ext = f.read(8)
        if len(ext) < 8:
            return None
        size = struct.unpack('>Q', ext)[0]
        header_len = 16
    return size, typ, header_len


def _mp4_walk_containers(f, start, end, target):
    """在 [start, end) 内找名为 target 的容器 box（只遍历顶层/指定层）。"""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = _mp4_box_header(f)
        if head is None:
            return None
        size, typ, header_len = head
        if size == 0:
            size = end - pos
        if size < header_len or pos + size > end:
            return None
        if typ == target:
            return (pos + header_len, pos + size)
        pos += size
    return None


def _mp4_mdia_track_duration(f, start, end, handler):
    """在 mdia 内配对 hdlr + mdhd，返回该轨时长（秒）；类型不符返回 None。"""
    timescale = None
    duration = None
    matched = False
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = _mp4_box_header(f)
        if head is None:
            break
        size, typ, header_len = head
        if size == 0:
            size = end - pos
        if size < header_len or pos + size > end:
            break
        body = f.read(min(size - header_len, 32))
        if typ == b'hdlr':
            if len(body) >= 12 and body[8:12] == handler:
                matched = True
        elif typ == b'mdhd':
            if len(body) >= 20 and body[0] == 0:
                timescale = struct.unpack('>I', body[12:16])[0]
                duration = struct.unpack('>I', body[16:20])[0]
            elif len(body) >= 32 and body[0] == 1:
                timescale = struct.unpack('>I', body[20:24])[0]
                duration = struct.unpack('>Q', body[24:32])[0]
        pos += size
    if matched and timescale and duration is not None:
        return duration / float(timescale)
    return None


def _mp4_track_duration(path, handler):
    """mp4/mov 指定轨（hdlr 类型：b'vide'/b'soun'）的容器时长（秒）。

    只做头部解析（不解码）：moov→trak→mdia→(hdlr + mdhd)。这个值与
    ffprobe -select_streams 的 stream duration 一致，也是 concat filter
    拼接各输入时实际使用的轨时长。不可解析返回 None。"""
    key = (os.path.normcase(os.path.normpath(str(path))), handler)
    if key in _VSTREAM_CACHE:
        return _VSTREAM_CACHE[key]
    result = None
    try:
        with open(path, 'rb') as f:
            fsize = os.fstat(f.fileno()).st_size
            moov = _mp4_walk_containers(f, 0, fsize, b'moov')
            if moov:
                pos = moov[0]
                while pos + 8 <= moov[1]:
                    f.seek(pos)
                    head = _mp4_box_header(f)
                    if head is None:
                        break
                    size, typ, header_len = head
                    if size == 0:
                        size = moov[1] - pos
                    if size < header_len or pos + size > moov[1]:
                        break
                    if typ == b'trak':
                        mdia = _mp4_walk_containers(
                            f, pos + header_len, pos + size, b'mdia')
                        if mdia:
                            result = _mp4_mdia_track_duration(
                                f, mdia[0], mdia[1], handler)
                            if result is not None:
                                break
                    pos += size
    except OSError:
        result = None
    _VSTREAM_CACHE[key] = result
    return result


def _video_stream_duration(path):
    """mp4 视频轨容器时长（秒）；不可解析/非 mp4 返回 None。"""
    return _mp4_track_duration(path, b'vide')


# ── 输出帧率选择 ──────────────────────────────────────────────────────────
# 以前无条件锁 30fps（"防止 VFR / 25fps 导致的 A/V 偏移"）。这个锁不能去掉：
# 实测同长度、不同帧率的两个片段（30fps + 60fps）跑生产 concat，显式 fps=30 →
# 242 帧 / PTS 0.03333s 均匀 / A−V −9ms；而 fps=None → 201 帧 / PTS **0.04000s
# （塌到 25fps）**。所以正确做法是"仍然显式指定，但指定的值可以按源决定"。
#
# 实测真实 1080p60 素材（Twitch 7916 kbps，12.03s）：
#   -r 30 → 363 帧（丢一半）/ 9.83 MB / 编码 7.91s / 逻辑帧运动量 3.80
#   -r 60 → 722 帧（全保留）/ 9.58 MB（更小）/ 10.47s / 运动量 1.45
# 同 CRF 下 60fps 反而略小：30fps 版每帧要描述的变化翻倍。代价只有编码时间（约 +30%）。
_FPS_AUTO = "auto"
# Auto 只会落到这两档：源是 29.97/23.976 这类 NTSC 帧率时归到 30（不复制帧），
# 只有多数源确实在 48fps 以上才用 60。
_FPS_LEVELS = (30, 60)
_FPS_HIGH_THRESHOLD = 48


def _normalize_frame_rate(rate):
    """任意源帧率 → Auto 会用的档位（30 或 60）。

    只有确实跑在高帧率（> 48）才升到 60；其余（含 23.976 / 25 / 29.97 这类）
    都留在 30 —— 与其把 25fps 素材复制帧凑成 60，不如输出 30。
    """
    try:
        value = float(rate)
    except (TypeError, ValueError):
        return 0
    if value <= 0:
        return 0
    if value > _FPS_HIGH_THRESHOLD:
        return _FPS_LEVELS[-1]
    return _FPS_LEVELS[0]


def _video_frame_rate_majority(file_list):
    """多数片段属于哪一档帧率（30 / 60）；全部探不到返回 0。

    与 `_mixed_resolution_target` 同一套思路：一个 60fps 片段混在几百个 30fps
    片段里，不该把整批拉成 60fps（那会为 1 个片段把编码量翻倍）。`_get_frame_rate`
    复用 `_PROBE_CACHE`，而每个片段本来就会为时长探一次，所以这里没有额外进程。
    """
    counts = {}
    for fp in file_list:
        level = _normalize_frame_rate(_get_frame_rate(fp))
        if level:
            counts[level] = counts.get(level, 0) + 1
    if not counts:
        return 0
    # 平票取较高档（宁可保留更多帧，也不要丢掉运动）
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def _resolve_output_fps(output_fps, file_list):
    """把用户选择变成实际输出帧率 → (fps, 说明文本)。"""
    if isinstance(output_fps, str) and output_fps.strip().lower() == _FPS_AUTO:
        majority = _video_frame_rate_majority(file_list)
        if not majority:
            return 30, "no clip frame rate could be probed; using 30fps"
        return majority, f"most clips are {majority}fps"
    if output_fps is None:
        return 30, "30fps (default; no rate was chosen)"
    try:
        value = int(output_fps)
    except (TypeError, ValueError):
        # 有值但不是数字（旧配置/preset 里的手写文本）：要说清是"这个值不认"，
        # 而不是"没选过"——否则用户按日志排查时会被引到错误的方向。
        return 30, f"{output_fps!r} is not a supported output rate; using 30fps"
    if value in _FPS_LEVELS:
        return value, f"{value}fps (explicit choice)"
    return 30, f"{value} is not a supported output rate; using 30fps"


def _mixed_resolution_target(file_list, quiet=False):
    """混合分辨率检测（_ffmpeg_concat / _ffmpeg_concat_batched 共用）。

    返回目标 (w, h)；无混合或全部探测失败时返回 None。目标取出现次数最多的
    尺寸。显著低于目标的输入会被放大拼接——放大无法恢复细节，成片里这些
    片段偏软是源本身分辨率/码率不足（Bilibili 部分回放只给 360x640 低码率流），
    不是编码问题；日志明确点名，避免误判为编译退化。

    ``quiet`` 供 compile_vid 使用：那里接着调用 ``log_mixed_resolution``，
    它报得更细（每种分辨率的源/片段/分钟数 + 哪些源会被放大），重复打印会吵。
    """
    sizes = {}
    for fp in file_list:
        w, h = _get_video_size(fp)
        if w and h:
            sizes.setdefault((w, h), []).append(os.path.basename(fp))
    if not sizes:
        if not quiet:
            print("  No resolvable input resolutions; keeping source size.")
        return None
    if len(sizes) == 1:
        return None
    size_text = ", ".join(f"{w}x{h}" for w, h in sorted(sizes))
    if not quiet:
        print(f"{Fore.YELLOW}Mixed resolutions ({size_text}) -> re-encoding for sync...")
    # 目标取出现次数最多的尺寸；平票取面积更大的（宁可放大低清源，
    # 也不要把原生高分辨率内容降采样丢细节）。
    target = max(sizes, key=lambda k: (len(sizes[k]), k[0] * k[1]))
    if not quiet:
        print(f"  Target resolution: {target[0]}x{target[1]}")
    area = target[0] * target[1]
    upscaled = [name for (w, h), names in sizes.items()
                if w * h * 2 < area for name in names]
    if upscaled and not quiet:
        preview = ", ".join(upscaled[:3]) + ("..." if len(upscaled) > 3 else "")
        print(f"{Fore.YELLOW}  NOTE: {len(upscaled)} clip(s) are much lower-resolution "
              f"sources and will be upscaled; their softness is a source limitation, "
              f"not an encoding issue: {preview}{Style.RESET_ALL}")
    return target


# ── 混合分辨率：放大片段的高频补偿 ─────────────────────────────────────
# 被放大的片段本来就没有目标分辨率的细节（源决定，谁也变不出来），但"放大之后
# 要不要把高频补一点回来"是我们可以选的。实测（同一条真实 1080p30 素材切成
# 1080p/720p/480p/360p 四档混编，走真实 concat 图，用原始 1080p 做参照的 VMAF）：
#     现状 bicubic，无补偿        720p 86.6 / 480p 66.9 / 360p 69.5
#     lanczos + unsharp(5x5,0.8)  720p 96.2 / 480p 76.0 / 360p 80.7
#     原生 1080p 片段两者都是 97.9（一个像素都没动）
# 所以只对"确实被放大"的输入换成 lanczos 并加一层轻度锐化；原生尺寸、以及被
# 缩小的输入保持原样（缩小本身是锐的，锐化只会放大压缩块）。
#
# 核尺寸/强度的重新标定（2026-09-18，测试者反馈"成片仍有糊掉/glitch"）：
# VMAF 只测空间保真，测不到时间维度。用 6 段真实素材（B 站 720p 2/6 Mbps、
# 竖屏 480p、原生 1080p）走 app 自己的两遍编码实测"帧间活动比"（1.00 = 既不
# 增加也不减少闪烁），并同时量细节保留：
#     链                       细节保留   帧间活动(均值/最差)   体积
#     lanczos 无锐化            0.649      0.972 / 0.985        1.010
#     lanczos + unsharp 5x5 0.8  0.927      1.069 / 1.132        1.000
#     lanczos + unsharp 3x3 0.6  0.808      1.013 / 1.042        0.923
#     unsharp 3x3 0.8（更强）     0.918      1.075 / 1.151        1.043
# 5x5 核的 unsharp 把逐帧活动放大 9.4%，也就是压缩噪点/块边被"点亮"后逐帧
# 抖动——这正是"糊掉/glitch 只在 B 站源上、偶尔才出现"的成因。3x3 核在同等
# 主观锐度下把这项放大压到 4.5% 以内、最差片段 1.042（旧值 1.132）。实测还
# 排除了两条路线：unsharp 的 luma_threshold（本版 ffmpeg 里被接受但无效果）、
# 以及"先锐化再缩放"（同核同强度下帧间活动反而更高）。
_UPSCALE_SHARPEN_DEFAULT = 0.6
_UPSCALE_SHARPEN_MAX = 1.5
_UPSCALE_SHARPEN_KERNEL = 3     # unsharp 核边长：3 比 5 的帧间抖动明显更小
_UPSCALE_MIN_FACTOR = 1.05      # 放大倍数不到这个值就不动（实测 1.07x 收益极小）


def normalize_upscale_sharpen(value):
    """Clamp the upscale-sharpening strength; 0 disables it entirely."""
    try:
        strength = float(value)
    except (TypeError, ValueError):
        return _UPSCALE_SHARPEN_DEFAULT
    if not math.isfinite(strength) or strength < 0:
        return _UPSCALE_SHARPEN_DEFAULT
    return min(strength, _UPSCALE_SHARPEN_MAX)


def _upscale_factor(input_file, res):
    """How much this input is enlarged to reach ``res`` (None when unknown)."""
    if not res or not input_file:
        return None
    width, height = _get_video_size(input_file)
    if not width or not height:
        return None
    target_w, target_h = res
    try:
        return min(float(target_w) / float(width), float(target_h) / float(height))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def is_upscaled_input(input_file, res, min_factor=_UPSCALE_MIN_FACTOR):
    """True when this input is meaningfully enlarged to reach ``res``.

    Uses the same "fit" factor the scale filter applies, so a portrait clip that
    is letterboxed (and therefore actually shrunk) is never treated as upscaled.
    """
    factor = _upscale_factor(input_file, res)
    if factor is None:
        return False
    return factor >= float(min_factor)


def scaled_input_filter(input_file, res, sharpen=None):
    """Video filter chain that fits one concat input into ``res``.

    Upscaled inputs get a lanczos kernel and a mild unsharp pass; everything else
    keeps the previous behaviour. ``sharpen`` is the strength (0 disables the
    unsharp pass, None means the default).

    The unsharp kernel is deliberately small (3x3): the 5x5 kernel measured
    ~2x the frame-to-frame amplification of the 3x3 at equal detail, which is
    what makes compressed sources shimmer (see the calibration note above).
    """
    strength = (_UPSCALE_SHARPEN_DEFAULT if sharpen is None
                else normalize_upscale_sharpen(sharpen))
    target_w, target_h = res
    upscaled = bool(strength) and is_upscaled_input(input_file, res)
    chain = f'scale={target_w}:{target_h}:force_original_aspect_ratio=decrease'
    if upscaled:
        chain += ':flags=lanczos'
    chain += f',pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2'
    if upscaled:
        k = _UPSCALE_SHARPEN_KERNEL
        chain += f',unsharp={k}:{k}:{strength:g}:{k}:{k}:0.0'
    return chain


def resolution_report(dict_list):
    """Per-resolution source/clip counts for the compile log.

    Returns ``[(w, h), sources, clips, seconds]`` sorted by clip count, so the
    user can see what a mixed batch is actually made of (and how much of it will
    be upscaled) instead of only learning the distinct sizes.
    """
    report = {}
    for entry in dict_list or []:
        filename = entry.get("filename")
        size = _get_video_size(filename) if filename else (None, None)
        if not size[0] or not size[1]:
            continue
        row = report.setdefault(size, {"sources": 0, "clips": 0, "seconds": 0.0})
        row["sources"] += 1
        for ts in entry.get("timestamps") or []:
            try:
                row["clips"] += 1
                row["seconds"] += max(0.0, float(ts["end"]) - float(ts["start"]))
            except (TypeError, ValueError, KeyError):
                continue
    return sorted(((*size, row["sources"], row["clips"], row["seconds"])
                   for size, row in report.items()),
                  key=lambda item: (-item[3], -(item[0] * item[1])))


def log_mixed_resolution(dict_list, target, sharpen=None):
    """Print what the mixed-resolution batch is made of, and who gets upscaled."""
    if not target:
        return
    rows = resolution_report(dict_list)
    if not rows:
        return
    strength = (_UPSCALE_SHARPEN_DEFAULT if sharpen is None
                else normalize_upscale_sharpen(sharpen))
    total_clips = sum(row[3] for row in rows)
    parts = ", ".join(f"{w}x{h}: {sources} source(s), {clips} clip(s), "
                      f"{seconds / 60:.1f} min"
                      for w, h, sources, clips, seconds in rows)
    print(f"{Fore.YELLOW}Mixed resolutions - {parts}")
    up_clips = 0
    up_seconds = 0.0
    up_names = []
    for w, h, _sources, clips, seconds in rows:
        factor = min(float(target[0]) / w, float(target[1]) / h)
        if factor >= _UPSCALE_MIN_FACTOR:
            up_clips += clips
            up_seconds += seconds
            up_names.extend(os.path.basename(str(entry.get("filename")))
                            for entry in (dict_list or [])
                            if _get_video_size(entry.get("filename")) == (w, h))
    if up_clips and total_clips:
        share = up_clips * 100 // total_clips
        summary = (f" - {up_clips} of {total_clips} clip(s) ({share}%), "
                   f"{up_seconds / 60:.1f} min, come from smaller sources")
    elif up_clips:
        summary = f" - {up_clips} clip(s), {up_seconds / 60:.1f} min, come from smaller sources"
    else:
        summary = ""
    print(f"  Target resolution: {target[0]}x{target[1]}{summary}")
    if up_names:
        preview = ", ".join(up_names[:3]) + ("..." if len(up_names) > 3 else "")
        print(f"  Smaller sources: {preview}")
    if not up_clips:
        print("  Every clip is at or above the target resolution; nothing is upscaled.")
    elif strength:
        print(f"{Fore.YELLOW}  Enlarging cannot invent detail, so those clips get a "
              f"lanczos upscale plus mild sharpening (strength {strength:g}) to close "
              f"the visible gap. Set Upscale sharpening to 0 to disable."
              f"{Style.RESET_ALL}")
    else:
        print("  Upscale sharpening is disabled; those clips stay as soft as a plain "
              "upscale makes them.")


def _get_video_duration(input_file: str):
    """Return total duration of the media file in seconds, or None."""
    stderr = _ffprobe(input_file)
    m = re.search(r'Duration: (\d+):(\d+):(\d+)\.(\d+)', stderr)
    if m:
        h, mi, s, ms = map(int, m.groups())
        return h * 3600 + mi * 60 + s + ms / 100
    return None


# ═══ VIDEO cut / concat ═══════════════════════════════════════════════

_VIDEO_CODEC_CACHE = None
# NVENC 运行时失败后的"暂时退回 x264"状态。**不是永久的**：旧实现把全局的
# _VIDEO_CODEC_CACHE 直接改成 x264，于是一次 "Batch 1/5" 失败之后，剩下的批次和
# 后面整整两轮合并全部走 CPU（用户实测 2-3 小时的合并主要就是这么来的）。现在失败
# 只影响当下，隔一段时间重试一次（重试前先重新探针，连续失败则指数退避）。
_NVENC_RETRY_AFTER = 60.0           # 失败后至少等这么久再试一次 NVENC
_NVENC_RETRY_MAX = 600.0            # 连续失败时退避的上限
_nvenc_blocked_until = 0.0
_nvenc_fail_streak = 0


def _nvenc_available_now():
    """NVENC 现在可用吗？（探针一次，不改变编码器偏好）"""
    nvenc = ['-c:v', 'h264_nvenc', '-preset', '3', '-pix_fmt', 'yuv420p',
             '-rc', 'vbr', '-cq', '20', '-b:v', '0',
             '-maxrate', '12M', '-bufsize', '24M',
             '-rc-lookahead', '20', '-sar', '1:1']
    try:
        r = run_tracked([FFMPEG_PATH, '-hide_banner', '-loglevel', 'error',
                         '-f', 'lavfi', '-i', 'color=black:s=256x144:d=0.1']
                        + nvenc + ['-f', 'null', '-'], timeout=15)
        return getattr(r, "returncode", 1) == 0
    except Exception:
        return False


def get_video_codec():
    """NVENC 可用则用，否则回退 libx264。探针结果缓存。

    运行时失败由 `_fallback_to_x264` 暂时退回 CPU 并安排重试，见那里的说明。
    """
    global _VIDEO_CODEC_CACHE
    if _VIDEO_CODEC_CACHE is not None:
        if 'h264_nvenc' in _VIDEO_CODEC_CACHE and time.monotonic() < _nvenc_blocked_until:
            return list(_X264_CODEC)
        return list(_VIDEO_CODEC_CACHE)
    # 必须显式质量控制：无 -b:v/-cq 时 nvenc 默认码率极低（实测 1080p 仅 ~570 kb/s），
    # 高动态画面严重糊化/块状损坏。CQ 模式 + maxrate 封顶，兼顾画质与体积。
    nvenc = ['-c:v', 'h264_nvenc', '-preset', '3', '-pix_fmt', 'yuv420p',
             '-rc', 'vbr', '-cq', '20', '-b:v', '0',
             '-maxrate', '12M', '-bufsize', '24M',
             '-rc-lookahead', '20', '-sar', '1:1']
    # 探针帧必须 >= 256x144：新款 GPU（如 RTX 50 系）NVENC 最小编码尺寸 > 64x64，
    # 用 64x64 探测会误报 "Frame Dimension less than the minimum supported value"。
    _VIDEO_CODEC_CACHE = nvenc if _nvenc_available_now() else list(_X264_CODEC)
    if 'h264_nvenc' not in _VIDEO_CODEC_CACHE:
        # 正常回退：质量与 NVENC 一致（CRF18），仅速度较慢
        print(f"{Fore.YELLOW}NVENC unavailable, using libx264 (CPU). "
              f"This is fine - same output quality, just slower.{Style.RESET_ALL}")
    return list(_VIDEO_CODEC_CACHE)

def nvenc_retry_state():
    """(是否被临时停用, 连续失败次数, 还有多少秒重试) —— 供日志与测试读取。"""
    remaining = max(0.0, _nvenc_blocked_until - time.monotonic())
    return remaining > 0, _nvenc_fail_streak, remaining


def reset_nvenc_retry_state():
    """忘掉失败记录并重新允许 NVENC（每轮编译开始时调用；测试也用它隔离状态）。"""
    global _nvenc_blocked_until, _nvenc_fail_streak
    _nvenc_blocked_until = 0.0
    _nvenc_fail_streak = 0


_X264_CODEC = ['-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p',
               '-crf', '18', '-maxrate', '12M', '-bufsize', '24M', '-sar', '1:1']

# ── 逐段 A=V 时长强制相等（修 "next sound starts early" 的累积漂移）──
# Twitch 段实测：视频帧时间线 = req + 17~33ms（HLS 头偏移 + 帧粒度），
# 音频内容 = req − 45ms（priming 编辑）→ 每段 A−V ≈ −78ms，concat 逐段
# 累积 → 视频时间轴越来越落后于音频（"画面移后/转场提前"）。
# 修复：copy_cut 音频 asetpts 重基 + atrim 截尾 + apad 补齐到视频时长；
# re-encode 同理（CFR 视频 = eff，音频 atrim+apad 到 eff）→ 每段 A=V
# 精确相等，漂移归零。Bilibili 段容器 V=req 无头偏移，本就无此问题
# （与测试者"只影响 Twitch"的观察一致）。
_TAIL_WIN_S = 0.04                 # 包络窗 40ms
_TAIL_QUIET_FLOOR = 90.0           # "可闻"判定绝对下限（8k RMS int16 量纲）
_TAIL_QUIET_RATIO = 0.06           # "可闻"相对阈值：区域峰值 × 6%
_TAIL_FADE_S = 0.1                 # 截断处淡出时长


def _decode_audio_region(path, offset, duration, sr=8000):
    """解码 [offset, offset+duration) 的单声道音频，返回 float32 采样；
    失败返回 None。"""
    cmd = [FFMPEG_PATH, '-v', 'error', '-ss', f'{offset:.3f}',
           '-t', f'{duration:.3f}', '-i', path, '-map', '0:a:0?',
           '-ac', '1', '-ar', str(sr), '-f', 's16le', '-']
    r = subprocess.run(cmd, capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    if r.returncode != 0 or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32)


def tail_audible_end_seconds(samples, sr,
                             quiet_floor=_TAIL_QUIET_FLOOR,
                             quiet_ratio=_TAIL_QUIET_RATIO,
                             fade_s=_TAIL_FADE_S):
    """垫后/尾部分析：最后一个"可闻窗"的末端 + fade 边距 → clip 的有效
    终点（秒，相对 samples[0]）。全部静音 → fade_s；退化输入 → None。"""
    samples = np.asarray(samples, dtype=np.float32)
    win = max(1, int(_TAIL_WIN_S * sr))
    total = len(samples) // win
    if total < 2:
        return None
    env = np.abs(samples[:total * win].reshape(total, win)).mean(axis=1)
    peak = float(env.max())
    floor = max(quiet_floor, peak * quiet_ratio)
    audible = [i for i, v in enumerate(env) if v >= floor]
    if not audible:
        return fade_s
    return (audible[-1] + 1) * win / sr + fade_s


def _fallback_to_x264():
    """NVENC 这次失败了：当下改用 libx264，但**不永久放弃 NVENC**。

    旧实现把全局的 `_VIDEO_CODEC_CACHE` 直接改成 x264，于是日志里
    「Final merge (44 files) ... Batch 1/5 ... NVENC encode failed」之后，剩下的
    4 个批次和后面整整两轮合并全部走 CPU（实测 2-3 小时的合并主要就是这么来的）。

    现在的语义：临时停用 + 到时重试。重试前先重新探针（`_nvenc_available_now`），
    探针成功就继续用 NVENC；连续失败则指数退避（60s → 600s 封顶），既不会每次
    片段都白试一遍，也不会因为一次偶然的显存争用把整轮降级成 CPU。
    """
    global _nvenc_blocked_until, _nvenc_fail_streak
    _nvenc_fail_streak += 1
    wait = min(_NVENC_RETRY_MAX, _NVENC_RETRY_AFTER * (2 ** (_nvenc_fail_streak - 1)))
    _nvenc_blocked_until = time.monotonic() + wait
    print(f"{Fore.YELLOW}NVENC encode failed; using libx264 (CPU) for now. "
          f"AutoComper will try NVENC again in about {wait:.0f}s - quality is the same, "
          f"just slower.{Style.RESET_ALL}")


def _pad_clip_audio_if_missing(path: str, probe: str) -> bool:
    """临时片段有视频但无音频（源音轨在该区间缺失/EOF/有空洞）时，
    原地补一条静音音轨，让编译继续而不是整体失败。

    触发场景：源文件音轨短于视频轨（B 站分轨下载工具拼接的常见毛病）或
    音轨有空洞，clip 区间整体落在音频缺失段 → 切割的音频 filtergraph 在
    0 帧时 EOF，输出片段没有音轨 → concat 预检点名后整批失败。
    返回是否补音成功（补不了/无需补返回 False）。"""
    if re.search(r'Stream #0:\d+.*Video:', probe) is None:
        return False
    if re.search(r'Stream #0:\d+.*Audio:', probe) is not None:
        return False
    dm = re.search(r'Duration: (\d+):(\d+):(\d+)\.(\d+)', probe)
    if not dm:
        return False
    h, mi, s, centis = map(int, dm.groups())
    dur = h * 3600 + mi * 60 + s + centis / 100
    if dur <= 0:
        return False
    tmp = f"{path}.silence.tmp.mp4"
    cmd = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error',
           '-i', path,
           '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo',
           '-map', '0:v:0', '-map', '1:a:0',
           '-c:v', 'copy',
           '-t', f'{dur:.3f}',
           '-c:a', 'aac', '-b:a', '192k',
           '-avoid_negative_ts', 'make_zero',
           tmp]
    try:
        result = _run_ffmpeg(cmd, timeout=300)
        if result.returncode != 0 or not os.path.exists(tmp):
            return False
        os.replace(tmp, path)
        # 原地替换后 _PROBE_CACHE / _VSTREAM_CACHE 里的旧结果作废（文件变了）
        _PROBE_CACHE.pop(os.path.normcase(os.path.normpath(path)), None)
        for handler in (b'soun', b'vide'):
            _VSTREAM_CACHE.pop((os.path.normcase(os.path.normpath(path)), handler), None)
        print(f"{Fore.YELLOW}  Warning: clip {os.path.basename(path)} had no audio "
              f"stream in the source range; padded with silence."
              f"{Style.RESET_ALL}")
        return True
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def _align_cut_audio_to_video(path, tolerance=0.0001):
    """第二遍对齐：把音频轨重封到本文件视频轨的实际时长（A=V 逐帧相等）。

    CFR 输出的视频轨时长（容器 mdhd）由帧网格决定，编码前无法精确预测——
    请求时长落在网格上/差一帧/源段视频轨本身短缺（HLS 分片落点少交付 δ），
    输出视频轨都会偏离请求值 ±1 帧。concat filter 按各输入的容器轨时长独立
    拼接视频帧与音频采样，这个偏差会逐段线性累积（实测 testaudio.mp4 全局
    A−V = +54.5s）。先量后裁：读输出文件的视/音轨 mdhd；已相等（±tolerance）
    则跳过；否则 -c:v copy 重封音频到视频轨时长——视频零重编码，音频只重编
    一次 FLAC。测不准/失败时保留第一遍结果（不致命）。

    `tolerance` 供 concat 中间产物使用：实测第一层 6 合 1 里有约 14% 的批次会
    丢 ~75ms 音频（采样率混合 + concat filter 的采样边界），300 段累积
    −0.5s。对超阈值（默认 cut 路径 0.1ms / 批次 30ms）的结果做一次对齐即可
    把这一层归零，不必每批都重封。
    """
    v = _mp4_track_duration(path, b'vide')
    a = _mp4_track_duration(path, b'soun')
    if v is None or a is None or v <= 0:
        return
    if abs(a - v) <= tolerance:
        return
    tmp = f"{path}.align.tmp.mp4"
    cmd = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error',
           '-i', path,
           '-map', '0:v:0', '-map', '0:a:0?',
           '-c:v', 'copy',
           '-af', f'atrim=0:{v:.6f},asetpts=PTS-STARTPTS,'
                  f'apad=whole_dur={v:.6f}',
           '-c:a', 'flac',
           '-avoid_negative_ts', 'make_zero',
           # 必须有输出时长上限：atrim+apad 在部分源（48kHz AAC 段）上会把音轨
           # 做到 whole_dur 之外（实测 +0.379s），逐段累积成全局音画漂移
           # （测试者成片 40 分钟后整体错位 ~20s）。第一遍 cut 有 -t 才没这问题，
           # 这一步重封漏了。
           '-t', f'{v:.6f}',
           '-movflags', '+faststart',
           tmp]
    try:
        result = _run_ffmpeg(cmd, timeout=300)
        if result.returncode != 0 or not os.path.exists(tmp):
            raise Exception(f"rc={result.returncode} stderr="
                            f"{_sanitize_ffmpeg_detail(result.stderr)}")
        # 复核：重封结果必须真的对齐，且**不得比第一遍更差**。不达标就丢弃
        # tmp、保留第一遍结果——宁可留下几毫秒的差，也绝不让坏结果进入 concat。
        new_v = _mp4_track_duration(tmp, b'vide')
        new_a = _mp4_track_duration(tmp, b'soun')
        limit = min(0.02, abs(a - v) + 1e-3)   # +1ms：容忍 mdhd 采样刻度取整
        if new_v is None or new_a is None or abs(new_a - new_v) > limit:
            raise Exception(f"alignment did not converge "
                            f"(A={new_a} V={new_v}, before A={a} V={v})")
        os.replace(tmp, path)
        # 重封后缓存里的旧轨时长/旧探测结果作废（原路径与 tmp 路径都要清）。
        # _PROBE_CACHE 存的是 `ffmpeg -i` 文本（含 Duration），文件被原地替换后
        # 旧值会让 concat 的 total_dur 与缺音轨预检用到过期数据。
        for target in (path, tmp):
            key = os.path.normcase(os.path.normpath(target))
            _VSTREAM_CACHE.pop((key, b'soun'), None)
            _VSTREAM_CACHE.pop((key, b'vide'), None)
            _PROBE_CACHE.pop(key, None)
    except Exception as exc:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        print(f"{Fore.YELLOW}  Warning: A=V align pass failed for "
              f"{os.path.basename(path)} ({exc}); keeping the first pass."
              f"{Style.RESET_ALL}")


def cut_audio_filter(dur, normalize=False):
    """Audio filter chain for one re-encoded clip of length ``dur``.

    The clip is positioned by the output ``-ss pad`` / ``-to pad+dur`` pair, so
    the filter chain must NOT trim its start again. An extra ``atrim={pad}:``
    here shifted the audio by ``pad = min(_SEEK_PAD, clip start)`` (up to 10 s,
    i.e. every clip cut from a long local file) and, whenever the clip was
    shorter than ``pad``, removed the audio track altogether - the concat
    pre-check then padded silence, so those clips were mute. ``apad`` to the
    requested duration is what actually keeps A=V equal.
    """
    chain = 'asetpts=PTS-STARTPTS'
    if normalize:
        chain += ',loudnorm'
    return f'{chain},apad=whole_dur={dur:.6f}'


def _ffmpeg_cut(input_file, timestamps, output_file, res=None, normalize=False,
                fps=None, preserve_duration=False, progress_callback=None,
                duration=None, batch_size=6, sharpen=None, clip_parallel=1,
                merge_parallel=1):
    """切一个 source 的片段（多片段时再合并成 output_file）。

    ``clip_parallel`` 控制多片段分支里**逐段切分**的并发（互相独立，见那里的说明）；
    ``merge_parallel`` 控制那次 batched concat 的层内并发。两者都由调用方按
    "请求值 / 任务数 / 可用内存"取最小后生效。
    """
    if not timestamps:
        return False

    duration = duration or _get_video_duration(input_file)
    if duration:
        safe_end = duration if preserve_duration else max(0, duration - 0.5)
        timestamps = [(max(0, s), min(e, safe_end)) for s, e in timestamps
                       if s < safe_end and (min(e, safe_end) - max(0, s)) >= 1.0]
    else:
        timestamps = [(max(0, s), e) for s, e in timestamps if e - s >= 1.0]
    n = len(timestamps)
    if n == 0:
        return False

    video_codec = get_video_codec()
    if fps and fps > 0:
        video_codec += ['-r', str(int(fps))]
    audio_codec_tmp = ['-c:a', 'flac']      # FLAC 无编码延迟，时长精确
    mem_opts = ['-threads', '2']

    if n == 1:
        s, e = timestamps[0]
        dur = e - s
        pad = min(_SEEK_PAD, s)
        # 定位由输出端 -ss pad / -to pad+dur 负责，滤波链只管 A=V 等长：
        # 这里再加 atrim={pad}: 会把音频裁两次（实测丢 pad 秒，pad=10 时整轨消失）。
        af = cut_audio_filter(dur, normalize)

        def build_cmd(codec):
            # -t 而不是 -shortest：-shortest 会在音频 filtergraph EOF 时立即
            # 中止调度，而 NVENC lookahead 还压着 ~15 帧（实测两流各被截短
            # 恰好 500ms——切点与输入 EOF 重合时必现）。显式 -t {dur} 让
            # 编码器自然排水并精确封顶：视频 CFR 填满到 dur、音频 apad
            # 精确到 dur → A=V=dur，无截短、无漂移。
            c = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error'] + mem_opts + [
                '-accurate_seek',
                '-ss', str(s - pad),
                '-i', input_file,
                '-ss', str(pad), '-to', str(pad + dur),
                '-af', af,
                '-avoid_negative_ts', 'make_zero',
                '-vsync', 'cfr', '-t', f'{dur:.6f}',
            ] + codec + audio_codec_tmp
            if res:
                # 逐文件输出（非 combine）时缩放发生在这里，补偿规则与 concat 一致
                c.extend(['-vf', scaled_input_filter(input_file, res, sharpen)])
            c.append(output_file)
            return c

        try:
            result = _run_ffmpeg(build_cmd(video_codec), timeout=600,
                                 progress_callback=progress_callback, duration=dur,
                                 stage="Encoding clip")
        except subprocess.TimeoutExpired as exc:
            # 真超时或"进度不前进"卡死：NVENC 时回退 x264 重试一次
            # （ProgressStallTimeout 是 TimeoutExpired 子类，同样走这里）。
            # 上一次尝试已经结束，这里是任务边界：暂停在此等待，取消优先。
            if pause_or_cancel(cancel_pending):
                raise InterruptedError("Compile cancelled by user.")
            if 'h264_nvenc' not in video_codec:
                raise
            print(f"{Fore.YELLOW}Clip encode stalled ({exc}); retrying with "
                  f"libx264.{Style.RESET_ALL}")
            _fallback_to_x264()
            # 关键：把 video_codec 换成 x264，否则这次重试若也失败，下面的
            # "rc!=0 且仍是 nvenc" 分支会再跑一遍 x264（每个坏 clip 白烧 600s）。
            video_codec = list(_X264_CODEC)
            codec = list(video_codec)
            if fps and fps > 0:
                codec += ['-r', str(int(fps))]
            result = _run_ffmpeg(build_cmd(codec), timeout=600,
                                 progress_callback=progress_callback, duration=dur,
                                 stage="Encoding clip")
        except Exception as exc:
            # 无输出楔死走的是 RemoteAudioStallError（普通 Exception），它不是
            # TimeoutExpired；compile 的输入都是本地文件，"远端 URL 过期"的
            # 提示是误导，而且不重试会白扔一个 clip。这里按卡死处理。
            # 惰性导入避免模块级循环依赖。
            from sound_reader import RemoteAudioStallError
            if (not isinstance(exc, RemoteAudioStallError) or pause_or_cancel(cancel_pending)
                    or 'h264_nvenc' not in video_codec):
                raise
            print(f"{Fore.YELLOW}Clip encode produced no output ({exc}); "
                  f"retrying with libx264.{Style.RESET_ALL}")
            _fallback_to_x264()
            video_codec = list(_X264_CODEC)
            codec = list(video_codec)
            if fps and fps > 0:
                codec += ['-r', str(int(fps))]
            result = _run_ffmpeg(build_cmd(codec), timeout=600,
                                 progress_callback=progress_callback, duration=dur,
                                 stage="Encoding clip")
        if result.returncode != 0 and 'h264_nvenc' in video_codec:
            # 取消导致的 rc!=0 不是 NVENC 故障：不能触发 x264 回退重试，
            # 否则取消后编译会以 CPU 编码继续跑完（用户报告的假取消）。
            # 暂停同样在这里等（重试是一次新的编码，不该在暂停时启动）。
            if pause_or_cancel(cancel_pending):
                raise InterruptedError("Compile cancelled by user.")
            _fallback_to_x264()
            codec = list(_X264_CODEC)
            if fps and fps > 0:
                codec += ['-r', str(int(fps))]
            result = _run_ffmpeg(build_cmd(codec), timeout=600,
                                 progress_callback=progress_callback, duration=dur,
                                 stage="Encoding clip")
        if result.returncode != 0:
            raise Exception(f"FFmpeg cut failed for {os.path.basename(input_file)}"
                            f"\n  rc={result.returncode}\n  stderr: "
                            f"{_sanitize_ffmpeg_detail(result.stderr)}\n  stdout: "
                            f"{_sanitize_ffmpeg_detail(result.stdout)}")
        if preserve_duration:
            # materialized 段：第二遍把音频对齐到该文件视频轨的实际时长
            # （CFR 帧网格 + fetch 交付差都会让 -t dur 的预估差 ±1 帧，
            # 不对齐就会在 concat 逐段累积成全局 A/V 失步）。
            _align_cut_audio_to_video(output_file)
        return True

    # n > 1：多段切分——先逐段切（重基到 0 的 re-encode），再 batched concat。
    # 段循环的递归调用 n=1 → 终止于 re-encode，无递归风险。
    seg_files = []
    seg_dir = os.path.dirname(output_file)
    # 文件名带 output stem：音频模式 max_parallel=5 时多个 source 并发切分，
    # 共享目录下同名 _segN.mp4 会互相覆盖（产物静默串源）。
    seg_stem = os.path.splitext(os.path.basename(output_file))[0]
    try:
        segments = [(i, s, e) for i, (s, e) in enumerate(timestamps)]
        for _i, _s, _e in segments:
            seg_files.append(os.path.join(seg_dir, f"_{seg_stem}_seg{_i}.mp4"))
        seg_done = {"count": 0}
        seg_lock = threading.Lock()

        def cut_segment(task):
            i, s, e = task
            seg_file = os.path.join(seg_dir, f"_{seg_stem}_seg{i}.mp4")
            _ffmpeg_cut(input_file, [(s, e)], seg_file, res=None,
                        normalize=normalize, fps=fps,
                        preserve_duration=preserve_duration,
                        progress_callback=progress_callback, duration=duration)
            with seg_lock:
                seg_done["count"] += 1

        # 逐段切分可以并发：每段读同一个源的不同窗口、写自己的 _segN 文件，互不依赖。
        # 实测主要成本是解码（4 核 8 线程上 2-3 个并发约 1.5 倍吞吐），内存占用小。
        cut_failures = _run_parallel(
            segments, cut_segment, clip_parallel, _CLIP_MEMORY_PER_WORKER_MB,
            "clip-cutting",
            progress_note=lambda: format_compile_progress(
                0, None, 0, f"Cutting clips: {seg_done['count']}/{len(segments)} done"),
            progress_callback=progress_callback)
        if cut_failures:
            first_index, first_error = cut_failures[0]
            raise Exception(
                f"Cutting segment {first_index[0] + 1} of {len(segments)} failed "
                f"({len(cut_failures)} failed): {first_error}")
        # 多段合并：产物会继续进入 compile_vid 的最终 concat，必须写 FLAC
        # 音频（AAC 中间产物会让 concat 音频时间线逐边界拉伸 ~20ms）。
        # release_inputs=True：本分支是唯一漏传该标志的调用点（compile_vid 与
        # combine_vids 都传了），不传的话每一层 _batchL* 都留到整条链结束，
        # 峰值变成"层数 × 一份片段"而不是文档写的两层；seg 文件本来就在下面的
        # finally 里无条件删除，提前回收不会少任何东西。
        # total_duration 用**已裁剪片段之和**而不是源文件总长：3 小时 VOD 上
        # 20s 的片段会显示 "0:20 / 3:00:00" 并永远钉在 0%，看起来像卡死。
        clip_span = sum(e - s for s, e in timestamps)
        _ffmpeg_concat_batched(seg_files, output_file, res=res, normalize=normalize,
                               fps=fps, progress_callback=progress_callback,
                               total_duration=clip_span, batch_size=batch_size,
                               audio_out=_FLAC_AUDIO, max_parallel=merge_parallel,
                               release_inputs=True)
    finally:
        for sf in seg_files:
            try:
                os.remove(sf)
            except OSError:
                pass
    return True


def _ffmpeg_concat(file_list, output_file, res=None, normalize=False, fps=None,
                   progress_callback=None, total_duration=None, audio_out=None,
                   sharpen=None):
    """Concatenate using concat FILTER (frame-level, not demuxer)."""
    if not file_list:
        return False
    if len(file_list) == 1 and not res and not normalize:
        shutil.copy2(file_list[0], output_file)
        os.remove(file_list[0])
        return True

    if not res and len(file_list) > 1:
        res = _mixed_resolution_target(file_list)

    n = len(file_list)
    parts = []
    if res:
        for i in range(n):
            # 被放大的输入换 lanczos + 轻度锐化（见 _UPSCALE_SHARPEN_DEFAULT 的
            # 实测数字）；原生/被缩小的输入保持原样。
            parts.append(f'[{i}:v]{scaled_input_filter(file_list[i], res, sharpen)},'
                         f'setsar=1:1,setpts=PTS-STARTPTS[v{i}]')
            parts.append(f'[{i}:a]asetpts=PTS-STARTPTS[a{i}]')
    else:
        for i in range(n):
            parts.append(f'[{i}:v]setsar=1:1,setpts=PTS-STARTPTS[v{i}]')
            parts.append(f'[{i}:a]asetpts=PTS-STARTPTS[a{i}]')
    v_srcs = ''.join(f'[v{i}]' for i in range(n))
    a_srcs = ''.join(f'[a{i}]' for i in range(n))
    parts.append(f'{v_srcs}concat=n={n}:v=1:a=0[outv]')
    # aresample 嵌入 filter_complex（不能放 -af，与复杂滤波器图冲突）
    if normalize:
        parts.append(f'{a_srcs}concat=n={n}:v=0:a=1,loudnorm,aresample=async=1:first_pts=0[outa]')
    else:
        parts.append(f'{a_srcs}concat=n={n}:v=0:a=1,aresample=async=1:first_pts=0[outa]')
    filter_complex = ';'.join(parts)

    def build_cmd(codec):
        c = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '2']
        for fp in file_list:
            c += ['-i', fp]
        c += ['-filter_complex', filter_complex,
              '-map', '[outv]', '-map', '[outa]'] + codec + \
             (audio_out or _AAC_AUDIO_OUT)
        if fps and fps > 0:
            c += ['-r', str(int(fps))]
        # -t 而不是 -shortest（与切段路径同理）：-shortest 在任一 filtergraph
        # EOF 时经 sync queue 中止，NVENC lookahead 压着的尾帧会让末尾被截。
        # 输入在切段修复后 A=V 精确等长 → 输出自然在 Σdur 结束；-t 只是
        # probe 总和 +1s 的安全封顶（探测不全时退回 -shortest）。
        if probes_complete and total_dur > 0:
            c += ['-t', f'{total_dur + 1.0:.3f}']
        else:
            c += ['-shortest']
        c += ['-vsync', 'cfr', output_file]
        return c

    # 验证所有输入文件有视频+音频流；顺带累加总时长用于动态超时
    # （固定 1200s 会误杀多小时合集的健康编码）和 -t 封顶。
    # 缺音频的输入会让下方 filter_complex 绑定 [i:a] 失败——在昂贵的
    # 合并启动前点名报错，而不是让 ffmpeg 抛出难懂的 stream specifier 错误。
    total_dur = 0.0
    probes_complete = True
    for i, fp in enumerate(file_list):
        if not os.path.exists(fp):
            raise Exception(f"FFmpeg concat: file {i} missing: {fp}")
        probe = _ffprobe(fp)
        if re.search(r'Stream #0:\d+.*Video:.*?(\d{2,})x(\d{2,})', probe) is None:
            raise Exception(f"FFmpeg concat: file {i} has no video stream: {fp}")
        if re.search(r'Stream #0:\d+.*Audio:', probe) is None:
            # 源音轨短于视频/区间内音频缺失时切割会产生无音轨片段：
            # 补静音继续编译（整批失败代价太大），而不是在这里放弃。
            if not _pad_clip_audio_if_missing(fp, probe):
                raise Exception(f"FFmpeg concat: file {i} has no audio stream: {fp}")
            probe = _ffprobe(fp)
        dm = re.search(r'Duration: (\d+):(\d+):(\d+)\.(\d+)', probe)
        if dm:
            h, mi, s, ms = map(int, dm.groups())
            total_dur += h * 3600 + mi * 60 + s + ms / 100
        else:
            probes_complete = False
    concat_timeout = max(1800, int(total_dur * 2) + 600)
    # 进度显示用调用方传入的真实总长（含 padding），否则 probe 到的片段时长
    # 会低于实际输出，让 Encoded: X / Y 看起来像超时。
    progress_dur = total_duration if total_duration else total_dur

    video_codec = get_video_codec()
    try:
        result = _run_ffmpeg(build_cmd(video_codec), timeout=concat_timeout,
                             progress_callback=progress_callback, duration=progress_dur,
                             stage="Final merge")
    except subprocess.TimeoutExpired:
        if 'h264_nvenc' not in video_codec:
            raise
        # NVENC 卡死（如睡眠唤醒后驱动死锁）：永久回退 x264 重试一次
        result = None
    except Exception as exc:                                      # noqa: BLE001
        # 本地合并"一段时间没有任何输出"（磁盘/内存/杀软/驱动卡顿）以前会直接
        # 冒到批次层，把整轮编译判死——compile 没有断点续传，用户得从零重跑。
        # 它不是远端 URL 问题，也没有理由不重试：这里按"可重试的卡顿"处理。
        if not _is_no_output_stall(exc):
            raise
        if pause_or_cancel(cancel_pending):
            raise InterruptedError("Compile cancelled by user.")
        print(f"{Fore.YELLOW}Merge produced no output for a while ({exc}); "
              f"retrying this merge once.{Style.RESET_ALL}")
        video_codec = _retry_codec_after_stall(video_codec)
        result = _run_ffmpeg(build_cmd(video_codec), timeout=concat_timeout,
                             progress_callback=progress_callback, duration=progress_dur,
                             stage="Final merge")
    if result is None or (result.returncode != 0 and 'h264_nvenc' in video_codec):
        # 同上：取消导致的失败不是 NVENC 故障，禁止整段合并的 x264 重试。
        # 上一次编码已经结束，这里是任务边界，暂停在此等待。
        if pause_or_cancel(cancel_pending):
            raise InterruptedError("Compile cancelled by user.")
        _fallback_to_x264()
        result = _run_ffmpeg(build_cmd(list(_X264_CODEC)), timeout=concat_timeout,
                             progress_callback=progress_callback, duration=total_dur,
                             stage="Final merge")
    if result.returncode != 0:
        missing = [fp for fp in file_list if not os.path.exists(fp)]
        no_video = []
        for fp in file_list:
            if os.path.exists(fp):
                w, h = _get_video_size(fp)
                if w is None:
                    no_video.append(os.path.basename(fp))
        detail = f"\nFiles: {len(file_list)}, missing: {len(missing)}"
        if missing and len(missing) <= 5:
            detail += f"\nMissing: {missing}"
        if no_video and len(no_video) <= 5:
            detail += f"\nNo video stream: {no_video}"
        raise Exception(f"FFmpeg concat failed:{detail}\n[stderr]\n{_sanitize_ffmpeg_detail(result.stderr)}\n[stdout]\n{_sanitize_ffmpeg_detail(result.stdout)}{_disk_full_hint(result.stderr)}")
    return True


# 层内并行合并时每个任务预留多少可用内存（MB）。一个 concat ffmpeg 要把 batch_size 个
# 1080p 输入**同时**解码进滤镜图，所以内存随 batch_size 线性增长，不是一个固定值：实测
# （本机 NVENC、1080p30 片段、进程提交量）batch 6 = 1060 MB、batch 10 = 1398 MB、
# batch 20 = 2250 MB，混合分辨率走放大链再多约 20%（batch 20 = 2554 MB），拟合结果约
# 0.55 GB 底 + 每输入 0.085 GB。旧版写死 900 MB，在默认 batch 6 上就已经低于实测、
# batch 10 明显低估，一开并行就把整机拖进页面文件。所以预留下限之外再按公式放大：
_MERGE_MEMORY_PER_WORKER_MB = 900.0        # 任何 batch 都不低于这个值
_MERGE_MEMORY_BASE_MB = 600.0              # 单个合并进程的固定开销（解码器+滤镜+编码器）
_MERGE_MEMORY_PER_INPUT_MB = 120.0         # 每个输入的解码/缩放缓冲（按混合分辨率实测上取）
# 合并并行只允许用掉「可用内存」的这个比例：给播放器/浏览器/杀软留余量，避免刚好卡在
# 边界上把整机拖进页面文件。
_MERGE_MEMORY_HEADROOM = 0.5
# 合并并行的硬上限：这是整轮编译里最重的一段，用户设 4 也不代表机器吃得下（实测单进程
# batch 10 就要 1.4 GB）。超过这个数的请求会被压下来。
_MERGE_MAX_WORKERS = 3


def _merge_memory_per_worker_mb(batch_size) -> float:
    """一个并行合并任务要预留多少内存（MB）：随 Merge Batch Size 线性增长。"""
    try:
        batch = max(1, int(batch_size))
    except (TypeError, ValueError):
        batch = 6
    return max(_MERGE_MEMORY_PER_WORKER_MB,
               _MERGE_MEMORY_BASE_MB + _MERGE_MEMORY_PER_INPUT_MB * batch)
# 逐段切分 / 完整性校验的每个并行任务预留多少内存（MB）。这两段比合并轻得多
# （切分是单窗口解码+编码，校验是 320x180 的小解码），所以预留可以小很多；
# 主要限制是 CPU 与磁盘并发读，实测 2-3 个并发是安全区间。
_CLIP_MEMORY_PER_WORKER_MB = 400.0

# 合并中间产物的空间守卫。合并的每一层都是一次**整片重编码**，所以每层的体积≈一整支
# 成片、与该层装了多少个文件无关（1080p 工程实测：每层 16.3 GB，成片 13.2 GB）。
# 层边界用**实测**的本层体积判断剩余空间，最坏也只在第一层之后就停下，而不是跑到最后
# 一层才因为磁盘写满失败。
_DISK_SPACE_SAFETY = 1.2


def _total_size(paths) -> int:
    total = 0
    for path in paths:
        try:
            total += os.path.getsize(path)
        except OSError:
            continue
    return total


def _free_space_bytes(path):
    """path 所在卷的可用字节；路径还不存在时取其最近的已存在父目录；测不到返回 None。"""
    try:
        target = os.path.abspath(str(path))
        while target and not os.path.isdir(target):
            parent = os.path.dirname(target)
            if parent == target:
                return None
            target = parent
        return shutil.disk_usage(target).free
    except OSError:
        return None


def _same_volume(first, second) -> bool:
    try:
        return (os.path.splitdrive(os.path.abspath(str(first)))[0].lower()
                == os.path.splitdrive(os.path.abspath(str(second)))[0].lower())
    except (TypeError, ValueError):
        return False


def _merge_layers_remaining(count: int, batch_size: int) -> int:
    """从这批输入开始还要再写出多少层中间产物（每层≈一整片）。"""
    layers = 0
    current = int(count)
    while current > batch_size:
        current = -(-current // batch_size)
        layers += 1
    return layers


def _disk_full_hint(text) -> str:
    """把 ffmpeg 的磁盘写满报错翻译成一句可操作的提示。"""
    lowered = str(text or "").lower()
    for marker in ("no space left on device", "not enough space on the disk",
                   "there is not enough space", "disk full", "enospc"):
        if marker in lowered:
            return ("\nThe merge ran out of space on the scratch drive. Free space "
                    "there, raise 'Merge Batch Size' (fewer merge layers), or set "
                    "'Merge Scratch Folder' to a drive with more room, then compile "
                    "again.")
    return ""


# 合并工作目录的名字前缀：崩溃 / 任务管理器强杀 / 断电会把它连同里面的
# _batchL*/_<stem>_segN 一起留在系统 temp 或 Merge Scratch Folder 里，而
# compile_vid 开头的残留清理只看输出目录，永远扫不到它（1080p 成片的最后一层
# 通常几十 GB）。带上前缀之后，下一次编译就能认出并回收。
_MERGE_TEMP_PREFIX = 'autocomper-merge-'
# 与 utils._sweep_stale_download_temps 同量级：只删"够旧"的目录，正在跑的编译
# （目录里一直在创建/删除文件，mtime 一直新鲜）绝不会被动到。
_MERGE_TEMP_MAX_AGE_S = 24 * 3600
# 本进程正在使用的合并工作目录：即使 mtime 因为长时间没有新文件而变旧也不删。
_ACTIVE_MERGE_DIRS = set()


class _MergeTempDir(tempfile.TemporaryDirectory):
    """带可识别前缀、并登记为"本进程正在使用"的合并工作目录。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _ACTIVE_MERGE_DIRS.add(os.path.abspath(self.name))

    def cleanup(self):
        _ACTIVE_MERGE_DIRS.discard(os.path.abspath(self.name))
        super().cleanup()


def _sweep_stale_merge_dirs(*locations, max_age=_MERGE_TEMP_MAX_AGE_S):
    """删掉上次崩溃/强杀留下的合并工作目录（只删我们自己命名的、且够旧的）。

    目录 mtime 在条目创建/删除时刷新，所以"够旧"就等价于"没有活着的编译在写它"；
    本进程自己正在用的目录（``_ACTIVE_MERGE_DIRS``）额外跳过。整段逻辑只碰
    ``_MERGE_TEMP_PREFIX`` 开头的目录，用户自己的文件夹不可能被删。
    """
    cutoff = time.time() - max_age
    seen = set()
    for location in locations:
        if not location:
            continue
        try:
            root = os.path.abspath(str(location))
        except (TypeError, ValueError):
            continue
        if root in seen:
            continue
        seen.add(root)
        try:
            names = os.listdir(root)
        except OSError:                     # 不存在 / 不是目录 / 没有权限
            continue
        for name in names:
            if not name.startswith(_MERGE_TEMP_PREFIX):
                continue
            path = os.path.join(root, name)
            if os.path.abspath(path) in _ACTIVE_MERGE_DIRS:
                continue
            try:
                if not os.path.isdir(path) or os.path.getmtime(path) >= cutoff:
                    continue
            except OSError:
                continue
            shutil.rmtree(path, ignore_errors=True)


def _open_temp_dir(scratch_dir):
    """合并用的临时工作目录。

    默认仍是系统临时目录（行为与以前一致）；设置了 Merge Scratch Folder 时改到该目录，
    让合并的中间产物不再落到系统盘。目录不可用就退回系统临时目录并打印一行——绝不因为
    一个设置项让编译失败。目录名统一带 ``_MERGE_TEMP_PREFIX``，供下次编译回收残留。
    """
    requested = str(scratch_dir or "").strip()
    if requested:
        try:
            os.makedirs(requested, exist_ok=True)
            return _MergeTempDir(dir=requested, prefix=_MERGE_TEMP_PREFIX)
        except OSError as exc:
            print(f"{Fore.YELLOW}Merge scratch folder unusable ({requested}): "
                  f"{str(exc)[:200]}; using the system temp folder.{Style.RESET_ALL}")
    return _MergeTempDir(prefix=_MERGE_TEMP_PREFIX)


def _report_merge_space(file_list, temp_dir, output_file, layers_remaining,
                        release_inputs, level) -> None:
    """层边界的空间检查：不够就带着数字停下，而不是写到一半失败。"""
    temp_free = _free_space_bytes(temp_dir)
    layer_bytes = _total_size(file_list)
    if temp_free is None or layer_bytes <= 0:
        return
    if level < 1:
        # 第一层的输入是刚切好的片段，还算不出"一层"的体积，只报数字。
        print(f"  Merge scratch: {temp_dir} ({temp_free / 1e9:.1f} GB free); "
              f"clips {layer_bytes / 1e9:.1f} GB")
        return
    # 早释放时同时存在的只有"上一层的产物 + 正在写的这一层"= 两层；不早释放时，
    # 下面每一层都会留在盘上直到整条链结束。
    temp_layers = 2 if release_inputs else layers_remaining + 1
    temp_need = layer_bytes * temp_layers
    print(f"  Merge space: layer {level + 1} input {layer_bytes / 1e9:.1f} GB; "
          f"{temp_free / 1e9:.1f} GB free in {temp_dir}; still needs about "
          f"{temp_need * _DISK_SPACE_SAFETY / 1e9:.1f} GB")
    if temp_free < temp_need * _DISK_SPACE_SAFETY:
        raise Exception(
            f"Not enough free space for the merge: about "
            f"{temp_need * _DISK_SPACE_SAFETY / 1e9:.1f} GB is needed in {temp_dir} "
            f"and only {temp_free / 1e9:.1f} GB is free. Free space on that drive, "
            f"raise 'Merge Batch Size' (fewer merge layers), or set "
            f"'Merge Scratch Folder' to a drive with more room, then compile again.")
    if not _same_volume(temp_dir, output_file):
        output_free = _free_space_bytes(output_file)
        output_need = layer_bytes * _DISK_SPACE_SAFETY
        if output_free is not None and output_free < output_need:
            raise Exception(
                f"Not enough free space for the finished film: about "
                f"{output_need / 1e9:.1f} GB is needed for {output_file} and only "
                f"{output_free / 1e9:.1f} GB is free on that drive.")


def _release_merge_inputs(file_list, temp_dir, produced):
    """回收已被本层消费的合并输入，返回 (文件数, 字节数)。

    只在**本层全部批次成功**之后调用（层内是并发的，早删会打断别的批次）。只删本次
    调用收到的确切路径，且只删落在本次合并工作目录内的文件——输入始终是我们自己的
    切段/层产物，用户文件不可能被删。产物缺失或为空时一个都不删，让上层的报错照常发生。
    """
    if not produced:
        return 0, 0
    for path in produced:
        try:
            if not os.path.isfile(path) or os.path.getsize(path) <= 0:
                return 0, 0
        except OSError:
            return 0, 0
    root = os.path.abspath(str(temp_dir)) if temp_dir else None
    released = freed = 0
    for path in file_list:
        absolute = os.path.abspath(str(path))
        if root is not None:
            try:
                if os.path.normcase(os.path.commonpath([root, absolute])) != \
                        os.path.normcase(root):
                    continue
            except ValueError:
                continue
        try:
            size = os.path.getsize(absolute)
        except OSError:
            size = 0
        try:
            os.remove(absolute)
        except OSError:
            continue
        released += 1
        freed += size
    return released, freed


_INTEGRITY_MEMORY_PER_WORKER_MB = 300.0


def _available_memory_mb():
    """可用物理内存（MB）；量不到返回 None。"""
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullAvailPhys / (1024 * 1024)
    except Exception:                                              # noqa: BLE001
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024
    except Exception:                                              # noqa: BLE001
        pass
    return None


def _worker_count(requested, tasks, per_worker_mb, label, budget_fraction=1.0):
    """请求的并发数、任务数、可用内存三者取最小。

    每个并行 ffmpeg 都要解码自己的输入，所以并发数是**内存**问题而不只是 CPU 问题：
    内存不够就自动降到 1，绝不把整轮拖进页面文件（那比串行更慢）。量不到可用内存时
    保守取 2。

    ``budget_fraction`` 用来在重负载段（合并）留出余量：只按可用内存的这个比例算名额，
    默认 1.0（切分/校验这些轻量段照旧）。
    """
    try:
        workers = int(requested)
    except (TypeError, ValueError):
        workers = 1
    workers = max(1, min(workers, len(tasks)))
    if workers <= 1:
        return 1
    available_mb = _available_memory_mb()
    if available_mb is None:
        return min(workers, 2)
    try:
        fraction = float(budget_fraction)
    except (TypeError, ValueError):
        fraction = 1.0
    if not 0 < fraction <= 1:
        fraction = 1.0
    budget_mb = available_mb * fraction
    allowed = int(budget_mb // per_worker_mb)
    if allowed < workers:
        print(f"  Memory check: {available_mb:.0f} MB available"
              + (f" (using {fraction:.0%} of it as budget)" if fraction < 1 else "")
              + f", so {max(1, allowed)} parallel {label} task(s) instead of {workers} "
                f"({per_worker_mb:.0f} MB reserved per task).")
    return max(1, min(workers, allowed))


def _run_parallel(tasks, worker, requested, per_worker_mb, label, progress_note=None,
                  progress_callback=None, budget_fraction=1.0):
    """把一批互相独立的任务并发跑完；返回失败列表 [(任务, 异常)]。

    - 并发数由 ``_worker_count`` 决定（`requested` / 任务数 / 可用内存取最小）；
    - 并发数 <= 1 时**完全走原来的串行路径**，行为与不开并行时逐字节一致；
    - **本批全部收尾后才返回**（不留半跑的任务），失败聚合返回给调用方决定怎么报；
    - 进度回调在并发下加锁（否则进度条会串）；
    - ``budget_fraction`` 见 ``_worker_count``（合并段只用可用内存的一半）。
    """
    tasks = list(tasks)
    if not tasks:
        return []
    workers = _worker_count(requested, tasks, per_worker_mb, label,
                            budget_fraction=budget_fraction)
    if workers <= 1:
        failures = []
        for task in tasks:
            # 任务边界：暂停在这里等待（没有任何子进程在跑），取消优先。
            if pause_or_cancel(cancel_pending):
                raise InterruptedError("Compile cancelled by user.")
            try:
                worker(task)
            except InterruptedError:
                raise
            except Exception as exc:                                   # noqa: BLE001
                failures.append((task, exc))
        return failures
    print(f"  Running {len(tasks)} {label} task(s) with {workers} parallel worker(s) "
          f"({per_worker_mb:.0f} MB reserved each).")
    progress_lock = threading.Lock()

    def wrapped(task):
        # 每个任务开始前是任务边界：此刻没有子进程在跑，所以暂停可以安全地等在这里。
        # 绝不能在 ffmpeg 运行期间等待——30s 无输出的看门狗会把它当成卡死杀掉。
        if pause_or_cancel(cancel_pending):
            raise InterruptedError("Compile cancelled by user.")
        if progress_callback is not None and progress_note is not None:
            with progress_lock:
                progress_callback(progress_note())
        return worker(task)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(wrapped, task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            if cancel_pending():
                for pending in futures:
                    pending.cancel()
                raise InterruptedError("Compile cancelled by user.")
            try:
                future.result()
            except InterruptedError:
                raise
            except Exception as exc:                                   # noqa: BLE001
                failures.append((futures[future], exc))
    return failures


def _ffmpeg_concat_batched(file_list, output_file, res=None, normalize=False, batch_size=6,
                           fps=None, _lvl=0, progress_callback=None,
                           temp_dir=None, total_duration=None, audio_out=None,
                           sharpen=None, max_parallel=1, release_inputs=False):
    """Batched concat for large file lists. 批数仍超 batch_size 时递归分批，
    保证任意 clip 数量下单条 ffmpeg 命令行都不会爆 Windows 32767 上限。

    中间产物 _batchL* 一律写 FLAC 音频（AAC 中间件会让下一层 concat 的音频
    时间线每边界拉伸 ~20ms，逐层累积成"整体逐渐错位"）；只有产出 output_file
    的那一次编码使用 audio_out（调用方不传则为最终输出的 AAC）。

    **层内并行**：同一层的批次互不依赖（各自读自己的输入、写自己的 ``_batchL{层}_{序号}``），
    所以可以并发跑；``max_parallel`` 控制并发数（请求值、批数、可用内存三者取最小，见
    ``_worker_count``）。层级之间仍串行 —— 下一层要等本层全部产出。实测（i5-10300H /
    GTX 1650）：3 个并发编码的聚合吞吐约为单跑的 1.5 倍。

    batch_size < 2 时无法收缩工作集（单元素批次递归自身）→ 实测无限递归
    直到 RecursionError/数小时 IO 空转。入口强制钳到 ≥2。

    **层边界回收**：本层全部批次都成功之后，``release_inputs`` 为真时立刻删掉本层的
    输入——它们已经没有读者（完整性校验在合并之前跑完，编译没有断点续传，失败或取消
    时整个临时目录本来就会被删）。这样盘上任何时刻只有相邻两层，而不是所有层的中间
    产物同时存在，峰值从"层数 × 一整片"降到"两层 × 一整片"。
    """
    if not file_list:
        return False
    try:
        batch_size = int(batch_size)
    except (TypeError, ValueError):
        batch_size = 6
    if batch_size < 2:
        batch_size = 2
    if len(file_list) == 1 and not res and not normalize:
        shutil.copy2(file_list[0], output_file)
        os.remove(file_list[0])
        return True

    if not res and len(file_list) > 1:
        res = _mixed_resolution_target(file_list)

    if len(file_list) <= batch_size:
        return _ffmpeg_concat(file_list, output_file, res=res, normalize=normalize, fps=fps,
                              progress_callback=progress_callback,
                              total_duration=total_duration, audio_out=audio_out,
                              sharpen=sharpen)

    # 中间文件默认与输出同盘；调用方可传入 compile 的临时目录，避免大批量
    # 合并时 _batchL* 中间件 flood 用户输出文件夹。
    temp_dir = temp_dir or os.path.dirname(output_file) or os.path.dirname(file_list[0])
    _report_merge_space(file_list, temp_dir, output_file,
                        _merge_layers_remaining(len(file_list), batch_size),
                        release_inputs, _lvl)
    # 中间件必须带**本次调用**的标识：一次 compile 里多个源会在同一个临时目录下并发
    # 跑各自的合并（每源≥batch_size+1 段时走 _ffmpeg_cut 的多段分支），若只用
    # `_batchL{层}_{序号}` 命名，两条并发的合并线会写同一个文件——产物静默串源，
    # 且完整性校验（只比对"输出是否比源更冻结/降质"）抓不到。同 `_{seg_stem}_segN`。
    batch_ns = re.sub(r'[^0-9A-Za-z._-]', '_',
                      os.path.splitext(os.path.basename(output_file))[0])[:40] or "out"
    batches = [file_list[i:i + batch_size] for i in range(0, len(file_list), batch_size)]
    batch_files = []
    try:
        layer = [(bi, batch, os.path.join(temp_dir, f"_{batch_ns}_batchL{_lvl}_{bi}.mp4"))
                 for bi, batch in enumerate(batches)]
        batch_files = [path for _bi, _batch, path in layer]
        done = {"count": 0}
        done_lock = threading.Lock()

        def merge_one(task):
            bi, batch, batch_out = task
            print(f"  Batch {bi + 1}/{len(batches)} ({len(batch)} files)...")
            ok = _ffmpeg_concat(batch, batch_out, res=res, normalize=normalize, fps=fps,
                                progress_callback=progress_callback,
                                total_duration=total_duration,
                                audio_out=_FLAC_AUDIO, sharpen=sharpen)
            if not ok:
                raise Exception(f"Batch {bi + 1} failed")
            # 第一层 concat 偶尔会丢 ~75ms 音频（混合采样率 + filter 采样边界，
            # 实测约 14% 的批次；300 段累积 −0.5s）。超阈值才重封一次，把这一层
            # 的 A/V 差归零，避免它继续向上层累积。
            _align_cut_audio_to_video(batch_out, tolerance=_BATCH_ALIGN_TOLERANCE)
            with done_lock:
                done["count"] += 1

        def note():
            with done_lock:
                return format_compile_progress(
                    0, None, 0, f"Batch layer {_lvl + 1}: {done['count']}/{len(batches)} done")

        # 合并并行的名额：用户请求值先压到硬上限，预留值按 batch_size 缩放，并且只允许
        # 用掉可用内存的一半。三者缺一，batch 10 上开 4 个并发就能把整机拖进页面文件。
        try:
            merge_workers = int(max_parallel)
        except (TypeError, ValueError):
            merge_workers = 1
        merge_workers = max(1, min(merge_workers, _MERGE_MAX_WORKERS))
        failures = _run_parallel(layer, merge_one, merge_workers,
                                 _merge_memory_per_worker_mb(batch_size),
                                 "merge", progress_note=note,
                                 progress_callback=progress_callback,
                                 budget_fraction=_MERGE_MEMORY_HEADROOM)
        if failures and all(_is_no_output_stall(error) for _task, error in failures):
            # 本层的失败全是"本地 FFmpeg 无输出卡顿"（磁盘/内存/杀软抖动）：
            # 这些批次是健康的，只是那一刻机器给不出 CPU/IO。旧行为是整轮编译
            # 失败（用户要从零重跑），现在**串行**再试一次——不与其它批次抢资源。
            print(f"{Fore.YELLOW}  {len(failures)} batch(es) of layer {_lvl + 1} hit a "
                  f"local FFmpeg no-output stall; retrying them one at a time."
                  f"{Style.RESET_ALL}")
            remaining = []
            for task, _prior in failures:
                if pause_or_cancel(cancel_pending):
                    raise InterruptedError("Compile cancelled by user.")
                try:
                    merge_one(task)
                except InterruptedError:
                    raise
                except Exception as exc:                          # noqa: BLE001
                    remaining.append((task, exc))
            failures = remaining
        if failures:
            # 本层全部收尾后再报错：留下半跑的任务比直接抛出更糟。
            first_index, first_error = failures[0]
            raise Exception(
                f"Batch {first_index[0] + 1} of layer {_lvl + 1} failed "
                f"({len(failures)} of {len(batches)} batches failed): {first_error}")
        if release_inputs:
            released, freed = _release_merge_inputs(file_list, temp_dir, batch_files)
            if released:
                print(f"  Released {released} merged input file(s) "
                      f"({freed / 1e9:.1f} GB) from layer {_lvl + 1}")
        print(f"  Final merge ({len(batch_files)} files)...")
        if progress_callback is not None:
            progress_callback(format_compile_progress(0, None, 0, "Final merge: starting"))
        if len(batch_files) > batch_size:
            # 批数仍过多，继续递归分批（层级文件名避免覆盖同层）
            return _ffmpeg_concat_batched(batch_files, output_file, res=res,
                                          normalize=normalize, batch_size=batch_size,
                                          fps=fps, _lvl=_lvl + 1,
                                          progress_callback=progress_callback,
                                          temp_dir=temp_dir,
                                          total_duration=total_duration,
                                          audio_out=audio_out, sharpen=sharpen,
                                          max_parallel=max_parallel,
                                          release_inputs=release_inputs)
        _ffmpeg_concat(batch_files, output_file, res=res, normalize=normalize, fps=fps,
                       progress_callback=progress_callback, total_duration=total_duration,
                       audio_out=audio_out, sharpen=sharpen)
    finally:
        for bf in batch_files:
            try:
                os.remove(bf)
            except OSError:
                pass
    return True


# ═══ AUDIO cut / concat ═══════════════════════════════════════════════

def _ffmpeg_cut_audio(input_file, timestamps, output_file, normalize=False,
                      progress_callback=None, duration=None):
    if not timestamps:
        return False

    duration = duration or _get_video_duration(input_file)
    if duration:
        safe_end = max(0, duration - 0.5)
        timestamps = [(max(0, s), min(e, safe_end)) for s, e in timestamps
                       if s < safe_end and (min(e, safe_end) - max(0, s)) >= 1.0]
    else:
        timestamps = [(max(0, s), e) for s, e in timestamps if e - s >= 1.0]
    n = len(timestamps)
    if n == 0:
        return False

    audio_codec = ['-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100']

    if n == 1:
        s, e = timestamps[0]
        pad = min(_SEEK_PAD, s)
        cmd = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '2',
               '-ss', str(s - pad), '-i', input_file,
               '-ss', str(pad), '-to', str(pad + (e - s)),
               '-avoid_negative_ts', 'make_zero'] + audio_codec
        if normalize:
            cmd.extend(['-af', 'loudnorm'])
        cmd.append(output_file)
        result = _run_ffmpeg(cmd, timeout=600, progress_callback=progress_callback,
                             duration=e - s, stage="Encoding audio clip")
        if result.returncode != 0:
            raise Exception(f"FFmpeg audio cut failed for {os.path.basename(input_file)}:\n{result.stderr}")
        return True

    # 多段：用 FLAC 中间格式（无 encoder priming），避免 MP3 每段引入的
    # encoder delay 在 concat 时逐段累积（实测 20 段 +0.85s → 0）。
    seg_files = []
    seg_dir = os.path.dirname(output_file)
    # 文件名必须带 output stem 唯一化：音频模式 max_parallel=5，两个以上
    # 多段 source 并发时共享目录里同名 _asegN.flac / concat_list.txt 会互相
    # 覆盖 → 成片静默串入别的 VOD 的音频。这是审计发现的高危缺陷。
    seg_stem = os.path.splitext(os.path.basename(output_file))[0]
    try:
        for i, (s, e) in enumerate(timestamps):
            seg_file = os.path.join(seg_dir, f"_{seg_stem}_aseg{i}.flac")
            seg_files.append(seg_file)
            cmd = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '2',
                   '-ss', str(s - min(_SEEK_PAD, s)), '-i', input_file,
                   '-ss', str(min(_SEEK_PAD, s)), '-to', str(min(_SEEK_PAD, s) + (e - s)),
                   '-map', '0:a:0', '-c:a', 'flac', '-ar', '44100',
                   '-avoid_negative_ts', 'make_zero', seg_file]
            if normalize:
                cmd = cmd[:-1] + ['-af', 'loudnorm', seg_file]
            result = _run_ffmpeg(cmd, timeout=600,
                                 progress_callback=progress_callback,
                                 duration=e - s, stage="Encoding audio clip")
            if result.returncode != 0:
                raise Exception(
                    f"FFmpeg audio cut failed for {os.path.basename(input_file)}:\n{result.stderr}")
        _ffmpeg_concat_audio(seg_files, output_file, normalize=normalize,
                             progress_callback=progress_callback)
    finally:
        for sf in seg_files:
            try:
                os.remove(sf)
            except OSError:
                pass
    return True


def _ffmpeg_concat_audio(file_list, output_file, normalize=False, progress_callback=None):
    if not file_list:
        return False
    temp_dir = os.path.dirname(file_list[0])
    # 列表文件随首个输入 stem 唯一化（并发 audio cut 时共享的 concat_list.txt
    # 会被兄弟任务截断/删除，见 _ffmpeg_cut_audio 的 stem 注释）。
    first_stem = os.path.splitext(os.path.basename(file_list[0]))[0]
    list_path = os.path.join(temp_dir, f"{first_stem}_concat_list.txt")
    durations = []
    for fp in file_list:
        dur = _get_video_duration(fp)
        durations.append(dur)
    with open(list_path, 'w', encoding='utf-8') as fh:
        fh.write('ffconcat version 1.0\n')
        for i, fp in enumerate(file_list):
            fh.write(f"file '{fp}'\n")
            if durations[i]:
                fh.write(f"duration {durations[i]:.6f}\n")

    # 输入为 FLAC 中间片段（无 encoder priming），统一重编码为 mp3，
    # 否则 -c:a copy 无法把 FLAC 直接封进 .mp3。
    cmd = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error', '-threads', '2',
           '-fflags', '+genpts+igndts', '-f', 'concat', '-safe', '0', '-copytb', '0',
           '-i', list_path]
    if normalize:
        cmd += ['-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100', '-af', 'loudnorm']
    else:
        cmd += ['-c:a', 'libmp3lame', '-b:a', '192k', '-ar', '44100']
    cmd.append(output_file)

    total_duration = sum((duration or 0) for duration in durations)
    result = _run_ffmpeg(cmd, timeout=600, progress_callback=progress_callback,
                         duration=total_duration, stage="Final audio merge")
    try:
        os.remove(list_path)
    except OSError:
        pass
    if result.returncode != 0:
        missing = [fp for fp in file_list if not os.path.exists(fp)]
        detail = f"\nFiles: {len(file_list)}, missing: {len(missing)}"
        if missing and len(missing) <= 5:
            detail += f"\nMissing: {missing}"
        raise Exception(f"FFmpeg audio concat failed:{detail}\n[stderr]\n{_sanitize_ffmpeg_detail(result.stderr)}\n[stdout]\n{_sanitize_ffmpeg_detail(result.stdout)}")
    return True


# ═══ Public API ═══════════════════════════════════════════════════════

# ── 片段完整性比对：输出片段 vs 它自己的源片段 ─────────────────────────────
# 背景（2026-09-19）：测试者的一次成片在 15:22-15:25 出现约 0.67s 的画面冻结，
# 而那一处的源片段完全正常（帧数正确、帧间时间戳均匀 0.0333s、源有正常运动）。
# 逐帧比对确认输出把源的第 38 帧重复了 20 次。重跑同一批之后该问题消失，说明它是
# 概率性、由某次片段处理产生的，而且**只在成片里可见**——源片段和单片段路径都干净。
#
# 实测排除的判据（不要再走这三条路）：
#   * ffmpeg 的 dup_frames / drop_frames 在编码输出里**不报告**，拿不到"哪一段重复"；
#   * `freezedetect` 的噪声阈值在 720p 上无法使用：n=0.05 会把正常运动（1.97s、
#     3.50s）判成冻结，n<=0.01 则连**整段冻结的片段**都一个都不报；
#   * `mpdecimate` 的 drop= 计数在本版 ffmpeg 里同样不输出。
# 所以这里自己解码算：低分辨率逐帧差分的**最长"近乎相同帧"连续长度**。
# 判据必须是差分的（输出比源更冻才算故障）——只报"冻结段"会把源里本来就静止的
# 片段全部误报（实测源里有整段 145 帧、131 帧静止的片段）。
#
# 判为故障的片段用**本地源文件重切一次**（不碰网络），再测一次；仍不合格就保留
# 并按"未解决"如实计数，让它出现在编译日志里，而不是静默进成片。
_INTEGRITY_W, _INTEGRITY_H = 320, 180
# 注意：这个常数同时是 longest_still_run 解码时的**重采样目标**（下面的 `fps=` 滤镜），
# 所以"帧数 ÷ _INTEGRITY_FPS"在任何源帧率下都是真实秒数：60fps 输出被 fps 滤镜降到
# 30fps 再计数，实测 2s 全静止片段 60fps 与 30fps 都得 60 帧 → 2.0s。审计里
# "60fps 输出把冻结时长报成两倍"不成立，不要改成按实际帧率换算（那才会翻倍）。
_INTEGRITY_FPS = 30.0
_INTEGRITY_FRAME_DIFF = 1.0        # 低于此值（0-255 灰度）视为"这一帧没动"
_INTEGRITY_MIN_RUN = 8             # 连续 8 帧(0.27s)没动才算可疑，值得再量源
# 判故障的门槛刻意比"可疑"高：实测一个 15 帧 vs 源 9 帧的正常重编码
# （比值 1.67）是编码噪声，重切也不会有改善，报出来只会误导人。
# 测试者真实的故障是 20 帧 vs 源 2 帧（比值 10），所以抬高门槛不丢召回。
_INTEGRITY_FLAG_RATIO = 2.5        # 输出最长静止段 / 源最长静止段
_INTEGRITY_FLAG_MARGIN = 10        # 且绝对差要超过 10 帧
_INTEGRITY_SOURCE_SLACK_S = 1.0    # 源窗口前后各留的余量


def longest_still_run(video_file, start=None, seconds=None, timeout=300):
    """最长"连续近乎相同帧"的长度（帧数）；无法测量时返回 None。

    低分辨率（320x180）解码取灰度，逐帧算平均绝对差。这比逐帧时间戳可靠：
    时间戳在冻结时仍然均匀（实测确认），帧间差分才反映"画面真的没动"。
    """
    # 双线程解码：320x180 的灰度差分不需要多核；两个校验 worker 合计最多 4 个
    # 解码线程，UI 和系统仍有空闲核心。不要放回默认的自动线程数（2 路 ffmpeg
    # 会吃满 4C/8T，Tk 主线程饿死，测试者看到的就是整机冻住）。
    command = [FFMPEG_PATH, '-hide_banner', '-v', 'error',
               '-threads', '2', '-filter_threads', '1']
    if start is not None:
        command += ['-ss', f'{max(0.0, float(start)):.6f}']
    if seconds is not None:
        command += ['-t', f'{max(0.1, float(seconds)):.6f}']
    command += ['-i', str(video_file), '-an', '-vf',
                f'fps={_INTEGRITY_FPS:g},scale={_INTEGRITY_W}:{_INTEGRITY_H}:'
                f'flags=neighbor,format=gray',
                '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    try:
        # 必须 text=False：_run_ffmpeg 走 text=True，会把 rawvideo 按 UTF-8 解码，
        # 像素被替换字符破坏（实测把整段冻结算成 run=1）——那会变成"静默漏报"，
        # 比不检查更糟，所以这里直接调 run_tracked 拿 bytes。
        result = run_tracked(
            command, timeout=timeout, text=False,
            creationflags=((0x08000000 | 0x00004000) if sys.platform == 'win32'
                           else None))
    except Exception:
        return None
    if getattr(result, 'returncode', 0) != 0:
        return None
    raw = getattr(result, 'stdout', None)
    if not raw:
        return None
    if not isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.encode('latin-1', 'ignore')     # 兜底：text=True 的调用方
        except Exception:
            return None
    raw = bytes(raw)
    if raw.count(0xff) > len(raw) // 4:
        return None            # 明显被文本解码破坏过，宁可不报也不误判
    frame_bytes = _INTEGRITY_W * _INTEGRITY_H
    count = len(raw) // frame_bytes
    if count < 2:
        return None
    frames = np.frombuffer(raw[:count * frame_bytes], dtype=np.uint8).reshape(
        count, _INTEGRITY_H, _INTEGRITY_W).astype(np.int16)
    longest = run = 1
    for index in range(1, count):
        delta = float(np.abs(frames[index] - frames[index - 1]).mean())
        if delta < _INTEGRITY_FRAME_DIFF:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    return longest


def clip_integrity_problem(output_file, source_file, timestamps):
    """这个输出片段是否比它的源片段更"静止"？

    返回 (是否故障, 输出最长静止段, 源最长静止段)。测量不了时返回
    (False, None, None)——宁可漏报也不误报：误报会重切一个本来正常的片段。

    ``output_file`` 是**一个 entry 的所有 clip 拼起来的**文件，``timestamps``
    是这一 entry 的多个区间。必须**逐个区间**在输出文件里按累计偏移取对应
    窗口，不能拿 ``max(end) - min(start)`` 当 span：本地影片的 clips 分散在
    几小时里，那个 span 会把整个源影片解码一遍（实测 10 段分散在 4.5 小时
    → 单次校验解码 4.5 小时源，最终 timeout/unchecked，整机被拖死）。
    """
    if not timestamps:
        return False, None, None
    out_offset = 0.0
    worst_out = None
    worst_src = None
    for start, end in timestamps:
        start = float(start)
        end = float(end)
        span = max(end - start, 0.1)
        out_run = longest_still_run(output_file, out_offset, span)
        if out_run is None:
            return False, None, None
        if worst_out is None or out_run > worst_out:
            worst_out = out_run
        if out_run < _INTEGRITY_MIN_RUN:
            out_offset += span                 # 输出本来就在动，不必再量源
            continue
        src_run = longest_still_run(
            source_file,
            max(0.0, start - _INTEGRITY_SOURCE_SLACK_S),
            span + 2 * _INTEGRITY_SOURCE_SLACK_S)
        if src_run is None:
            return False, out_run, None        # 量不到源就不动它
        if worst_src is None or src_run > worst_src:
            worst_src = src_run
        problem = (out_run > src_run * _INTEGRITY_FLAG_RATIO
                   and out_run - src_run > _INTEGRITY_FLAG_MARGIN)
        if problem:
            return True, out_run, src_run
        out_offset += span
    return False, worst_out, worst_src


# ── 片段画质校验：落盘分辨率 vs 源本该交付的清晰度 ─────────────────────
# 冻结帧比对（上面）只能发现"画面不动"，发现不了"这段被降清晰度取回"。
# 远端 clip 是"下载下来的片段文件本身就是源"，所以对它做"输出 vs 源"的帧
# 差分永远相等——降级在编译侧是完全隐形的，只会表现为这段偏软（而且还会被
# 放大到目标尺寸，从输出分辨率也看不出来）。实测一次真实批次：233 个片段里
# 12 个是 480p/360p，而同源兄弟片段都是 720p/1080p，写入时间交错在同一分钟
# 内——这就是"偶尔几段糊掉"的成因。
# 这里用"本该交付的高度"（autocomper 在 materialize 时按解析结果记进
# expected_video_height）和文件实际高度比对把这类故障在编译日志里点名。
# 容差 0.85：真正的降档远低于它（B 站 720p→480p 比值 0.667），而尺寸取整
# （1088→1080 比值 0.993）绝不会被误报。
_QUALITY_DOWNSCALE_TOLERANCE = 0.85


def clip_quality_problem(clip_file, expected_height, is_source_best=False):
    """落盘片段的清晰度是否低于源本该交付的档位？

    返回 (是否降级, 交付高度, 应有高度)。拿不到预期高度或量不到文件尺寸时
    返回 (False, None, None)——宁可漏报也不误报。

    ``is_source_best`` 由取回层给出（"落盘这一档就是源里能给的最高档"）：这种
    情况下低清是源侧限制而不是降级，**不能再报成降级**，否则低清源与竖屏源会
    每次都挂着一条误导性告警（取回层已经用一行说明登记过了）。
    """
    try:
        expected = int(expected_height or 0)
    except (TypeError, ValueError):
        return False, None, None
    if expected <= 0:
        return False, None, None
    _width, delivered = _get_video_size(clip_file)
    if not delivered:
        return False, None, expected
    if is_source_best:
        return False, delivered, expected
    return delivered < expected * _QUALITY_DOWNSCALE_TOLERANCE, delivered, expected


# 音频批次在 "Parallel Clip Writes" 还没有生效时的固定并发（历史行为）。
# 只在调用方没有给出 clip_parallel（None）时回落到它，正常调用一律听设置值。
_AUDIO_SOURCE_PARALLEL_DEFAULT = 5


def compile_vid(dict_list, output, merge_clips=True, combine_vids=True,
                res=None, logger=None, normalize=False, is_video=True, padding=None,
                excluded=None, progress_callback=None, batch_size=6, upscale_sharpen=None,
                output_fps=None, max_parallel=1, clip_parallel=1, integrity_parallel=1,
                scratch_dir="", verify_clips=True):
    """Compile every clip into the output film.

    Three independent parallelism knobs, each clamped by task count and free memory at use
    time (see ``_worker_count``), and each falling back to the original serial path when the
    effective count is 1 so the old behaviour stays byte-identical:

    ``max_parallel``        batches worked on at once inside one merge layer
    ``clip_parallel``       clip writes cut at once within one source
    ``integrity_parallel``  clips checked at once by the integrity pass

    ``verify_clips=False`` skips that integrity/quality pass entirely. It decodes every
    finished clip plus its source window, so it is the slowest part of a large compile
    (2,000+ clips: tens of minutes) and it mostly confirms what the fetch stage already
    checked. The user-facing trade-off lives on the checkbox that sets it.
    """
    output_format = ".mp4" if is_video else ".mp3"
    sharpen = (_UPSCALE_SHARPEN_DEFAULT if upscale_sharpen is None
               else normalize_upscale_sharpen(upscale_sharpen))
    # 每轮编译开始时忘掉上一轮的 NVENC 失败记录：一次显存争用不该让后面的轮次全走 CPU。
    reset_nvenc_retry_state()

    # 同进程二次运行会复用旧路径的 probe 结果（如 _seg0.mp4 已重写），
    # 清空缓存避免时长/尺寸用旧值。
    _PROBE_CACHE.clear()
    _VSTREAM_CACHE.clear()

    # 清理上次崩溃/强杀残留的中间文件（只删我们自己的命名模式，不碰用户文件）。
    # 合并工作目录不在输出目录里（系统 temp 或 Merge Scratch Folder），下面这段
    # 输出目录清理永远扫不到它，所以先单独扫一次：崩溃后留在那里的
    # _batchL*/_<stem>_segN 不会被任何别的清理逻辑回收。
    _sweep_stale_merge_dirs(str(scratch_dir or "").strip(), tempfile.gettempdir())
    _out_dir = output if os.path.isdir(output) else os.path.dirname(output)
    if _out_dir and os.path.isdir(_out_dir):
        for _stale in os.listdir(_out_dir):
            # 新命名带 output stem（并发唯一化）：_<stem>_segN/_asegN/_batchLN_N；
            # 旧命名保留匹配，覆盖升级前崩溃的残留。
            if re.fullmatch(r'((?:_[^\\/]{0,120})?_batchL\d+_\d+|(?:_[^\\/]{0,120})?_seg\d+|'
                            r'(?:_[^\\/]{0,120})?_aseg\d+)\.(mp4|mp3|flac)', _stale):
                try:
                    os.remove(os.path.join(_out_dir, _stale))
                except OSError:
                    pass
        for _stale in os.listdir(_out_dir):
            if _stale == 'concat_list.txt' or (
                    _stale.startswith('_') and _stale.endswith('_concat_list.txt')):
                try:
                    os.remove(os.path.join(_out_dir, _stale))
                except OSError:
                    pass

    if is_video:
        cut_func, concat_func = _ffmpeg_cut, _ffmpeg_concat
        # 条目之间也可以并行：每个条目读自己的输入、写自己的临时文件。用同一个
        # "Parallel Clip Writes" 值（默认 1 = 与以前完全一致的串行路径）；实际并发数
        # 还会被任务数与可用内存（_worker_count，400 MB/worker）再压一次。
        # 段间并行仍由 clip_parallel 在多片段分支里负责，两者都在同一份内存守卫下。
        source_parallel = clip_parallel
    else:
        cut_func, concat_func = _ffmpeg_cut_audio, _ffmpeg_concat_audio
        # 音频批次以前硬编码 5 路并发，于是 "Parallel Clip Writes" 在音频模式完全
        # 失效（设成 1 也照样并发切 5 个源）。现在两种模式听同一个旋钮；5 只作为
        # 调用方完全没给值（None）时保留的旧默认，不再是覆盖用户设置的常量。
        source_parallel = (_AUDIO_SOURCE_PARALLEL_DEFAULT if clip_parallel is None
                           else clip_parallel)

    tempfiles = []
    try:
        with _open_temp_dir(scratch_dir) as temp_dir:
            tasks = []

            # 输出帧率必须显式给（见 _resolve_output_fps 上方的实测记录：不给的话
            # 混合帧率批次会塌到 25fps）。默认仍是 30fps；只有显式 "auto" 才会按
            # 多数片段的帧率在 30/60 之间选。
            if is_video:
                fps, fps_reason = _resolve_output_fps(
                    output_fps, [elt["filename"] for elt in dict_list])
                print(f"{Fore.CYAN}Output frame rate: {fps}fps ({fps_reason})"
                      f"{Style.RESET_ALL}")
            else:
                fps = None

            # 混合分辨率：目标尺寸只在这里定一次（下面把 res 显式传下去，
            # _ffmpeg_concat 里的同名回退只服务直接调用者），这样日志能报出
            # "每种分辨率各多少源/多少片段/多少分钟、其中多少会被放大"。
            if is_video and not res and len(dict_list) > 1:
                res = _mixed_resolution_target([elt["filename"] for elt in dict_list],
                                               quiet=True)
                if res:
                    log_mixed_resolution(dict_list, res, sharpen)

            # 并行预取容器元数据（填充 _PROBE_CACHE），避免 queuing 阶段串行
            # 探测大量片段文件导致 UI freeze。已带 duration 的 entry 直接跳过。
            probe_files = [
                elt["filename"]
                for elt in dict_list
                if not elt.get("duration")
            ]
            if probe_files:
                with ThreadPoolExecutor(max_workers=min(len(probe_files), 5)) as probe_executor:
                    list(probe_executor.map(_get_video_duration, probe_files))

            for n, elt in enumerate(dict_list):
                filename = elt["filename"]
                filename_stripped = os.path.basename(str(filename))
                timestamps = [(d["start"], d["end"]) for d in elt["timestamps"]]

                print(f"{Fore.GREEN}[{n + 1}/{len(dict_list)}]{Style.RESET_ALL} "
                      f"Queuing {filename_stripped}...")

                if padding:
                    before, after = padding
                    if before < 0 or after < 0:
                        raise Exception("Clip padding cannot be negative!")
                    for i, ts in enumerate(timestamps):
                        timestamps[i] = (ts[0] - before, ts[1] + after)

                # Review 取消勾选 / Strict FP 丢弃的片段：merge 不允许跨过这些
                # 区间桥接，否则被删片段的内容会随桥接重新出现在成片里（~1s 残影）。
                blocked = []
                if excluded:
                    blocked = [(s, e) for s, e in excluded.get(_source_key(filename, elt), []) if e > s]
                    # 与保留片段重叠的排除段不是用户删除（如 reverify 新增 clip
                    # 覆盖后被 auto-deselect 的 original），不能当禁区
                    blocked = [r for r in blocked
                               if not any(r[0] < te and r[1] > ts
                                          for ts, te in timestamps)]

                if merge_clips:
                    i = 0
                    while i < len(timestamps) - 1:
                        gap_s, gap_e = timestamps[i][1], timestamps[i + 1][0]
                        gap_blocked = (gap_e > gap_s and
                                       any(r[0] < gap_e and r[1] > gap_s
                                           for r in blocked))
                        if (gap_e - gap_s < MERGE_THRESHOLD) and not gap_blocked:
                            timestamps[i] = (timestamps[i][0],
                                             max(timestamps[i][1], timestamps[i + 1][1]))
                            del timestamps[i + 1]
                        else:
                            i += 1

                dur = elt.get('duration') or _get_video_duration(filename)
                if dur:
                    safe_end = clip_safe_end(dur, elt)
                    orig_count = len(timestamps)
                    timestamps = [(max(0, s), min(e, safe_end)) for s, e in timestamps
                                   if s < safe_end and (min(e, safe_end) - max(0, s)) >= 1.0]
                    if len(timestamps) < orig_count:
                        print(f"{Fore.YELLOW}  Warning: {orig_count - len(timestamps)} segment(s) clipped")
                else:
                    orig_count = len(timestamps)
                    timestamps = [(max(0, s), e) for s, e in timestamps if e - s >= 1.0]
                    if len(timestamps) < orig_count:
                        print(f"{Fore.YELLOW}  Warning: {orig_count - len(timestamps)} segment(s) too short")

                # ── 修剪相邻 clip 重叠（编译阶段最后防线）──
                # padding 后相邻 clip 可能重叠（紧邻 clip 各自加了 before/after）。
                # 只修剪重叠部分，而不是删除整个 clip：删除会让边界处的
                # speech/burp 整段丢失（cut off），也不该让内容重复播放。
                if len(timestamps) > 1:
                    timestamps.sort(key=lambda x: x[0])
                    trimmed = []
                    for ts in timestamps:
                        s, e = ts
                        if trimmed and s < trimmed[-1][1]:
                            # 重叠：把当前 clip 起点推到上一 clip 终点，
                            # 保留两个 clip 且恰好衔接。
                            s = trimmed[-1][1]
                        if e - s >= 1.0:
                            trimmed.append((s, e))
                    timestamps = trimmed

                if not timestamps:
                    print(f"{Fore.YELLOW}No timestamps found for this video!")
                    continue

                if combine_vids:
                    temp = os.path.join(temp_dir, f"{n}{output_format}")
                    tempfiles.append(temp)
                else:
                    base = os.path.basename(filename).rsplit('.', 1)[0]
                    temp = os.path.join(output, f"{base}_comped{output_format}")

                cut_res = res if (is_video and not combine_vids and res is not None) else None
                preserve_duration = bool(
                    (elt.get('source_metadata') or {}).get(
                        'materialized_remote_segment'))
                # 远端 clip 记录"本该交付的清晰度"（materialize 时按解析结果写入），
                # 供下面的画质校验用；本地文件没有这个字段 → None → 不检查。
                expected_height = elt.get('expected_video_height')
                # "落盘这一档就是源里能给的最高档" → 低清属于源侧限制，不报降级。
                delivered_is_source_best = bool(elt.get('delivered_is_source_best'))
                tasks.append((n, filename, filename_stripped, timestamps, temp,
                              cut_res, preserve_duration, dur, expected_height,
                              delivered_is_source_best))

            if not tasks:
                raise Exception("No timestamps found for any input media!")
            if progress_callback is not None:
                progress_callback(format_compile_progress(0, None, 0, "Compile: preparing"))

            def cut_one(task):
                """切一个片段。提取成函数是为了让完整性修复能用**完全相同**的
                参数重切一次（否则修复后的片段与其它片段的编码路径不一致）。"""
                _n, fn, _fn_stripped, ts, tmp, cr, preserve_duration, dur, _eh, _sb = task
                return cut_func(fn, ts, tmp,
                                **({'res': cr, 'fps': fps,
                                    'preserve_duration': preserve_duration,
                                    'duration': dur,
                                    'batch_size': batch_size,
                                    'sharpen': sharpen,
                                    'clip_parallel': clip_parallel,
                                    'merge_parallel': max_parallel,
                                    'progress_callback': progress_callback}
                                    if is_video else {}),
                                normalize=normalize,
                                **({'progress_callback': progress_callback}
                                   if not is_video else {}),
                                **({'duration': dur} if not is_video else {}))

            # ── 逐条写入片段 ───────────────────────────────────────────────
            # 每个任务读**自己的**输入、写**自己的**临时文件，彼此完全独立，所以条目之间
            # 也可以并行。以前这里写死 source_parallel = 1（视频串行，理由是"视频解码重"），
            # 结果是一个"每个 clip 已是独立文件"的远端批次永远只有一个 ffmpeg 在跑：
            # 段间并行（clip_parallel 的那条多片段分支）在这种批次里没有段可用。
            # 现在视频条目同样走 _run_parallel，于是用户设置的
            #   * Parallel Clip Writes=1 → 走原来的串行路径，逐字节一致；
            #   * >=2 → 多个条目同时切写，日志会打印实际 worker 数。
            # 内存守卫（_worker_count）与取消语义都由 _run_parallel 提供。
            cut_view = {id(_task): _task[2] for _task in tasks}
            cut_done = {"count": 0}
            cut_lock = threading.Lock()

            def cut_entry(task):
                cut_one(task)
                with cut_lock:
                    cut_done["count"] += 1
                    print(f"{Fore.GREEN}[{cut_done['count']}/{len(tasks)}] "
                          f"Done writing all clips for {task[2]}.{Style.RESET_ALL}")

            cut_failures_raw = _run_parallel(
                tasks, cut_entry, source_parallel, _CLIP_MEMORY_PER_WORKER_MB, "clip-write",
                progress_note=lambda: format_compile_progress(
                    0, None, 0,
                    f"Writing clips: {cut_done['count']}/{len(tasks)} done"),
                progress_callback=progress_callback)
            cut_failures = []
            for failed_task, error in cut_failures_raw:
                name = cut_view.get(id(failed_task), "?")
                print(f"{Fore.RED}Failed writing clips for {name}: {error}{Style.RESET_ALL}")
                cut_failures.append((name, error))
            if cut_failures:
                skipped = ", ".join(name for name, _ in cut_failures)
                print(f"{Fore.YELLOW}{len(cut_failures)} clip(s) failed to write "
                      f"and were skipped: {skipped}{Style.RESET_ALL}")

            # ── 片段完整性比对（输出 vs 源）────────────────────────────────
            # 逐片段比对"输出比源更冻"的情况：源里本来就静止的片段会被差分判据放行，
            # 只有编译自己产生的冻结才会被判为故障，然后用本地源重切一次修复。
            # 见 clip_integrity_problem 上方的实测记录。
            unresolved_clips = []
            downscaled_clips = []
            if is_video and tasks and not verify_clips:
                skipped_clips = sum(len(task[3]) for task in tasks)
                print(f"{Fore.CYAN}Clip verification is off (setting); skipping the "
                      f"quality/integrity check for {skipped_clips} clip(s)."
                      f"{Style.RESET_ALL}")
            if is_video and tasks and verify_clips:
                # 切片阶段只逐条打印 "Done writing all clips ..."，之后进入校验会有
                # 一段没有任何输出的时间（长批次里看着像卡住）。这里明说在干什么，
                # 并按用户要求补一句"片段多就要等"。
                # 一个 task 是一个 entry，可能包含几十个 clip；计数和日志必须按 clip，
                # 否则本地单源 100 段会显示成 "1 clips"，看起来像在校验整个成片。
                total_clips = sum(len(task[3]) for task in tasks)
                print(f"{Fore.CYAN}Verifying clip quality and integrity "
                      f"({total_clips} clips)...{Style.RESET_ALL}")
                if total_clips >= 50:
                    print(f"{Fore.CYAN}This can take a while with many clips; "
                          f"thanks for your patience.{Style.RESET_ALL}")
                verified = re_cut = unchecked = 0
                integrity_lock = threading.Lock()
                integrity_done = {"count": 0}

                def check_one(task):
                    """校验一个片段（必要时重切）。每个任务读自己的文件、写自己的临时
                    输出，互不依赖，所以可以并发；重切走 cut_one（与切片阶段同一套参数）。"""
                    nonlocal verified, re_cut, unchecked
                    (_n, fn, fn_stripped, ts, tmp, _cr, _preserve, _dur, expected_height,
                     delivered_is_source_best) = task
                    clip_count = len(ts)
                    if not os.path.exists(tmp):
                        return             # 切片失败的片段已经报过了
                    # 画质校验（落盘片段 vs 源本该交付的档位）：降级取回的片段在
                    # 输出侧完全隐形（编译只会把它放大到目标尺寸），只能在这里
                    # 用"文件实际高度 vs 预期高度"揪出来。见 clip_quality_problem。
                    try:
                        low_quality, delivered_h, expected_h = clip_quality_problem(
                            fn, expected_height, delivered_is_source_best)
                    except Exception:                               # noqa: BLE001
                        low_quality = False
                    if low_quality:
                        with integrity_lock:
                            downscaled_clips.append((fn_stripped, delivered_h, expected_h))
                        print(f"{Fore.YELLOW}  {fn_stripped}: this clip was fetched at "
                              f"{delivered_h}p while the source offers {expected_h}p "
                              f"(a lower quality variant was delivered); its "
                              f"softness is a fetch problem, not an encoding "
                              f"one{Style.RESET_ALL}")
                    try:
                        problem, out_run, src_run = clip_integrity_problem(tmp, fn, ts)
                    except Exception as exc:                            # noqa: BLE001
                        print(f"{Fore.YELLOW}  Clip integrity check skipped for "
                              f"{fn_stripped}: {_sanitize_ffmpeg_detail(exc)}"
                              f"{Style.RESET_ALL}")
                        with integrity_lock:
                            unchecked += clip_count
                            integrity_done["count"] += clip_count
                        return
                    with integrity_lock:
                        # out_run is None = 这一片段**根本没量到**（ffmpeg 超时/失败、
                        # 解码帧数 < 2）：它既不是"验证通过"，也不能据此重切。以前它
                        # 和"量过且干净"一起计入 verified，日志于是把一个冻结检查
                        # 从未跑过的片段说成已校验；现在单独计一桶（判定逻辑不变）。
                        if out_run is None:
                            unchecked += clip_count
                        elif src_run is None and out_run >= _INTEGRITY_MIN_RUN:
                            # 输出量到了、但源那一侧没量到（第二次 ffmpeg 失败/超时）：
                            # 冻结比对其实从未发生，同样不能算"已校验"。
                            unchecked += clip_count
                        else:
                            verified += clip_count
                        integrity_done["count"] += clip_count
                    if not problem:
                        return
                    print(f"{Fore.YELLOW}  {fn_stripped}: the clip held one frame for "
                          f"{out_run / _INTEGRITY_FPS:.2f}s while its source does not "
                          f"(source holds at most {src_run / _INTEGRITY_FPS:.2f}s); "
                          f"re-cutting it from the source{Style.RESET_ALL}")
                    try:
                        cut_one(task)
                    except Exception as exc:                            # noqa: BLE001
                        with integrity_lock:
                            unresolved_clips.append((fn_stripped, out_run, src_run))
                        print(f"{Fore.YELLOW}  Re-cut failed for {fn_stripped}: "
                              f"{_sanitize_ffmpeg_detail(exc)}{Style.RESET_ALL}")
                        return
                    after_problem, after_run, _ = clip_integrity_problem(tmp, fn, ts)
                    if after_problem or (after_run or 0) >= max(
                            out_run * 0.75, _INTEGRITY_MIN_RUN):
                        # 重切没有改善（同一段字节的确定性结果）：如实报告，不静默
                        with integrity_lock:
                            unresolved_clips.append((fn_stripped, after_run, src_run))
                        print(f"{Fore.YELLOW}  {fn_stripped} still holds a frame for "
                              f"{(after_run or 0) / _INTEGRITY_FPS:.2f}s after "
                              f"re-cutting{Style.RESET_ALL}")
                    else:
                        with integrity_lock:
                            re_cut += clip_count

                # 校验是"只读解码 + 必要时重切"，互相独立；并发数同样按任务数/内存取最小。
                # 每个校验 ffmpeg 已经限定 2 线程，这里再按逻辑核数封顶：8 线程机器
                # 最多 2 个，4 线程机器最多 1 个，留给 Tk 主线程和系统其余部分。
                _cpu_cap = max(1, (os.cpu_count() or 4) // 4)
                effective_integrity = max(1, min(int(integrity_parallel), _cpu_cap))
                if effective_integrity != int(integrity_parallel):
                    print(f"{Fore.CYAN}Integrity check: using {effective_integrity} "
                          f"parallel task(s) on {os.cpu_count() or 'unknown'} logical "
                          f"CPU(s).{Style.RESET_ALL}")
                integrity_failures = _run_parallel(
                    tasks, check_one, effective_integrity, _INTEGRITY_MEMORY_PER_WORKER_MB,
                    "clip-integrity",
                    progress_note=lambda: format_compile_progress(
                        0, None, 0,
                        f"Verifying clips: {integrity_done['count']}/{len(tasks)} done"),
                    progress_callback=progress_callback)
                for _task, _error in integrity_failures:
                    print(f"{Fore.YELLOW}  Clip integrity worker failed: "
                          f"{_sanitize_ffmpeg_detail(_error)}{Style.RESET_ALL}")
                print(f"Clip integrity: {verified} verified, {re_cut} re-cut, "
                      f"{len(unresolved_clips)} unresolved, {unchecked} unchecked")
                if unchecked:
                    # 量不到 ≠ 干净：这些片段的冻结检查从未跑过，成片里可能带着
                    # 一个没人看过的冻结段，只能如实提示而不是算进 verified。
                    print(f"{Fore.YELLOW}WARNING: {unchecked} clip(s) could not be "
                          f"measured by the freeze check (ffmpeg failed or timed out), "
                          f"so they are neither confirmed clean nor reported as frozen."
                          f"{Style.RESET_ALL}")
                if unresolved_clips:
                    names = ", ".join(name for name, _, _ in unresolved_clips[:5])
                    more = "" if len(unresolved_clips) <= 5 else \
                        f" (+{len(unresolved_clips) - 5} more)"
                    print(f"{Fore.YELLOW}WARNING: {len(unresolved_clips)} clip(s) still "
                          f"freeze for longer than their source after re-cutting: "
                          f"{names}{more}. Their own source has the same problem, so "
                          f"this is a source limitation, not an encoding one."
                          f"{Style.RESET_ALL}")
                if downscaled_clips:
                    names = ", ".join(
                        f"{name} ({delivered}p of {expected}p)"
                        for name, delivered, expected in downscaled_clips[:5])
                    more = "" if len(downscaled_clips) <= 5 else \
                        f" (+{len(downscaled_clips) - 5} more)"
                    print(f"{Fore.YELLOW}WARNING: {len(downscaled_clips)} clip(s) were "
                          f"delivered at a lower quality than the source offers: "
                          f"{names}{more}. They will look softer than the rest; "
                          f"delete those clips from the Remote Cache and re-run to "
                          f"fetch them again.{Style.RESET_ALL}")

            if combine_vids:
                tempfiles = [t for t in [task[4] for task in tasks] if os.path.exists(t)]
                if not tempfiles:
                    raise Exception("All clip writes failed; nothing to combine.")
                # 切片完成后、合并启动前的边界检查：此刻取消不应再开始
                # 一段可能长达数小时的整片重编码。
                if cancel_pending():
                    raise InterruptedError("Compile cancelled by user.")
                print("Combining individual media, please do not close the program...", end="")
                if is_video:
                    # 真实总长 = 所有 clip 的已裁剪时长之和（含 padding），
                    # 让进度显示 Encoded: X / X 而不是 probe 的未含 padding 估值。
                    total_duration = sum(
                        e - s for task in tasks for s, e in task[3]
                    )
                    _ffmpeg_concat_batched(
                        tempfiles, output, res=res, normalize=normalize, fps=fps,
                        progress_callback=progress_callback,
                        temp_dir=temp_dir, total_duration=total_duration,
                        batch_size=batch_size, sharpen=sharpen,
                        max_parallel=max_parallel, release_inputs=True,
                    )
                else:
                    concat_func(tempfiles, output, normalize=normalize,
                                progress_callback=progress_callback)
                print(f"{Fore.GREEN}Done combining media.")

    except Exception:
        raise
    finally:
        for f in tempfiles:
            try:
                os.remove(f)
            except (FileNotFoundError, OSError):
                continue
