import sys
import os
import hashlib
import json
import platform
import shutil
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from typing import Literal, Tuple, Dict, Any, Optional, List

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError
from yt_dlp.networking.exceptions import TransportError

_ACTIVE_PROCS = set()
_cancel_requested = False
_cancel_lock = threading.Lock()

# 心跳成因提示（"并发过高 / 线路不稳"那几行）在整个进程里只打一次。
# run_tracked_progress 是"每个 ffmpeg 进程调用一次"的，局部标志等于每个片段
# 都会重打一遍；长批次里就是刷屏。新批次/测试用 reset_heartbeat_hint_memory()。
_HEARTBEAT_HINT_PRINTED = False
_heartbeat_hint_lock = threading.Lock()


def reset_heartbeat_hint_memory() -> None:
    """Allow the heartbeat hint to be printed once again (new batch / tests)."""
    global _HEARTBEAT_HINT_PRINTED
    with _heartbeat_hint_lock:
        _HEARTBEAT_HINT_PRINTED = False


def _claim_heartbeat_hint() -> bool:
    """True the first time it is called in this process, False afterwards."""
    global _HEARTBEAT_HINT_PRINTED
    with _heartbeat_hint_lock:
        if _HEARTBEAT_HINT_PRINTED:
            return False
        _HEARTBEAT_HINT_PRINTED = True
        return True

# yt-dlp 的 Twitch extractor key 是 TwitchVod / TwitchStream / TwitchClips /
# TwitchVideos（**永远不是裸的 "twitch"**），本项目自己生成的播放列表描述符用的
# 是 "twitch-vods"；因此 `platform == "twitch"` 这类精确比较会把所有 Twitch
# 专属分支变成死代码（实测 tester 的 Twitch VOD 解析结果 platform='twitchvod'，
# 测试里却一律用 platform="twitch" 的假源，所以一直没暴露）。
# 按前缀判断可同时覆盖 yt-dlp 现有/将来新增的 Twitch extractor 与本项目的描述符。
_TWITCH_PLATFORM_PREFIX = "twitch"
_YOUTUBE_PLATFORM_PREFIX = "youtube"


def is_twitch_platform(platform) -> bool:
    """True for every Twitch platform id yt-dlp or this app can produce."""
    return str(platform or "").strip().lower().startswith(_TWITCH_PLATFORM_PREFIX)


def is_youtube_platform(platform) -> bool:
    """True for every YouTube platform id (``youtube``, ``youtube-uploads``…)."""
    return str(platform or "").strip().lower().startswith(_YOUTUBE_PLATFORM_PREFIX)


def request_cancel():
    """Set the cooperative cancellation flag; long-running loops stop spawning work."""
    global _cancel_requested
    with _cancel_lock:
        _cancel_requested = True


def cancel_clear():
    """Clear the cooperative flags for a fresh run.

    Also clears pause: a stale pause flag would hang the next run at its first task
    boundary, which is a much worse failure than a forgotten flag.
    """
    global _cancel_requested, _pause_requested, _paused_now
    with _cancel_lock:
        _cancel_requested = False
    with _pause_lock:
        _pause_requested = False
        _paused_now = False
    _resume_event.set()


def cancel_pending():
    """Whether a cancel was requested (thread-safe read)."""
    with _cancel_lock:
        return _cancel_requested


# ── Pause ─────────────────────────────────────────────────────────────────────
# A pause is cooperative and only ever takes effect at a **task boundary**: the unit of
# work in flight (one clip download, one segment cut, one merge batch, one detection
# block) finishes first, then the run blocks before starting the next one. It is never
# applied while a child process is running, so no stall watchdog can ever see a silent
# ffmpeg. Nothing is killed and no state is written differently, which is why a pause
# cannot change what a finished film contains.
#
# What it cannot do: interrupt a single long ffmpeg call. The merge's final
# concatenation is one call over the whole film, so a pause requested during it only
# takes effect when that call ends.
_pause_requested = False
_paused_now = False                 # True only while a worker is blocked in the wait
_pause_lock = threading.Lock()
_resume_event = threading.Event()
_resume_event.set()                 # set = allowed to run


def request_pause():
    """Ask the running job to stop at the next task boundary."""
    global _pause_requested
    with _pause_lock:
        _pause_requested = True
    _resume_event.clear()


def request_resume():
    """Undo a pause (or a not-yet-effective pause request) and let the run continue."""
    global _pause_requested
    with _pause_lock:
        _pause_requested = False
    _resume_event.set()


def pause_pending():
    """Whether a pause was requested (thread-safe read)."""
    with _pause_lock:
        return _pause_requested


def paused_now():
    """Whether a worker is actually blocked in the pause wait right now.

    The UI uses this to tell "pausing, waiting for the current step" from "paused".
    """
    with _pause_lock:
        return _paused_now


def pause_clear():
    """Forget the pause state (a fresh run starts unpaused)."""
    global _pause_requested, _paused_now
    with _pause_lock:
        _pause_requested = False
        _paused_now = False
    _resume_event.set()


def wait_while_paused(cancel_check=None, poll_seconds=0.25) -> bool:
    """Block while a pause is requested.

    Returns True when the run may continue, False when a cancel arrived instead (cancel
    always beats pause). Only call this at a task boundary - never while a child
    process is running.
    """
    global _paused_now
    check = cancel_check or cancel_pending
    if not pause_pending():
        return not check()
    with _pause_lock:
        _paused_now = True
    try:
        while pause_pending():
            if check():
                return False
            _resume_event.wait(poll_seconds if poll_seconds else 0.25)
        return not check()
    finally:
        with _pause_lock:
            _paused_now = False


def pause_or_cancel(cancel_check=None) -> bool:
    """Drop-in for ``cancel_pending()`` at the existing check sites.

    Waits while the run is paused, then reports whether the run must stop, so every
    caller keeps its current polarity (True = stop).
    """
    check = cancel_check or cancel_pending
    while True:
        if check():
            return True
        if not pause_pending():
            return False
        wait_while_paused(cancel_check=check)


class InsufficientDiskSpaceError(RuntimeError):
    """Raised before a download when the destination lacks safe free space."""


class ProgressStallTimeout(subprocess.TimeoutExpired):
    """FFmpeg 仍在输出进度行，但 out_time 长时间不前进（编码卡死类）。

    子类化 TimeoutExpired，让既有的"超时 → NVENC 回退 x264"分支自动接住：
    NVENC 驱动死锁、输出盘被占用、杀软扫描大文件时 ffmpeg 往往还在按 0.5s
    节奏打印 progress（因此原有的"30s 无输出"看门狗永远不触发），但编码
    时间不再前进——测试者看到的"ETA 00:00 挂着不动"就是这一类。
    """

    def __str__(self):
        # TimeoutExpired.__str__ 忽略 output（CPython 只用 cmd/timeout），
        # 不覆盖的话日志里区分不出"卡死"和"真超时"，stall 详情也会丢。
        detail = self.output if isinstance(self.output, str) else ""
        base = (f"Command {self.cmd!r} made no progress for "
                f"{self.timeout} seconds")
        return f"{base}: {detail}" if detail else base


def _size_value(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def estimate_download_size(info):
    """Estimate bytes for one media item without performing network I/O."""
    if not isinstance(info, dict):
        return None
    for key in ("filesize", "filesize_approx"):
        size = _size_value(info.get(key))
        if size is not None:
            return size

    entries = info.get("requested_formats")
    if not entries:
        entries = info.get("formats")
        if not isinstance(entries, list) or len(entries) != 2:
            entries = None
    if not isinstance(entries, list):
        return None
    sizes = [_size_value(item.get("filesize")) or _size_value(item.get("filesize_approx"))
             for item in entries if isinstance(item, dict)]
    if len(sizes) == len(entries) and all(size is not None for size in sizes):
        return sum(sizes)
    return None


def check_download_space(output_location, estimated_bytes, overhead=1.2,
                         reserve=512 * 1024 * 1024):
    """Ensure a conservative amount of free space is available."""
    if estimated_bytes is None:
        return
    try:
        free = shutil.disk_usage(output_location).free
    except (OSError, ValueError):
        return
    required = int(estimated_bytes * overhead + reserve)
    if free < required:
        raise InsufficientDiskSpaceError(
            f"Insufficient disk space: need {required:,} bytes, "
            f"but only {free:,} bytes are free at {output_location}"
        )


def check_compile_disk_space(output_location, total_seconds, max_height=None,
                             overhead=1.5, reserve=2 * 1024 * 1024 * 1024):
    """Preflight disk space before remote clip materialization + concat.

    ``total_seconds`` is the sum of every clip duration about to be downloaded.
    ``max_height`` (from the Max Download Quality setting) drives a
    conservative per-second byte estimate. Raising here - before any download
    starts - prevents a big batch from silently filling the temp disk and
    failing mid-way with Errno 28 (the entire compile then aborts with nothing).
    """
    if not total_seconds or total_seconds <= 0:
        return
    if max_height is None:
        bytes_per_sec = 600 * 1024
    elif max_height <= 480:
        bytes_per_sec = 200 * 1024
    elif max_height <= 720:
        bytes_per_sec = 350 * 1024
    elif max_height <= 1080:
        bytes_per_sec = 500 * 1024
    else:
        bytes_per_sec = 800 * 1024
    estimated_bytes = int(total_seconds * bytes_per_sec)
    check_download_space(output_location, estimated_bytes, overhead=overhead,
                         reserve=reserve)


def run_tracked(cmd, timeout=None, text=False, creationflags=None):
    """subprocess.run 等价物，注册进程以便取消时统一终止。

    输出在 daemon reader 线程上读取，主循环用 ``queue.get(timeout=...)``
    非阻塞等待，避免 FFmpeg 探测命令在 CDN 半开连接上挂起时（无输出、
    进程不退出）永久阻塞 ``read``，使 timeout 永远不触发（曾导致 Audio
    Cache 的 CDN 探测卡死整个批次）。

    ``creationflags`` 供调用方覆盖默认的 ``CREATE_NO_WINDOW``（Windows）。
    例如 clip 完整性校验用它加上 ``BELOW_NORMAL_PRIORITY_CLASS``，避免
    后台解码把前台 UI 抢到无响应。
    """
    # 热路径上顺带回收"上一次被硬杀留下的临时根"（节流到每进程每小时一次，
    # 见 sweep_stale_temp_roots_once）：这是本进程里第一个必然被调到的、又能代表
    # "一次真实运行已经开始"的位置，而 autocomper.cleanup_temp_children 只看本次
    # 会话的 TEMP_DIR，被杀会话的 remote-compile-* 片段谁也清不掉。
    sweep_stale_temp_roots_once()
    opts = {'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE}
    if sys.platform == 'win32':
        opts['creationflags'] = (0x08000000 if creationflags is None
                                 else int(creationflags))
    p = subprocess.Popen(cmd, **opts)
    _ACTIVE_PROCS.add(p)
    started_at = time.monotonic()
    if not hasattr(p, "poll"):
        # 无 poll 的测试替身（FakeProcess）：communicate 语义保持不变，
        # 避免 reader 线程消耗掉替身的有限输出流。
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print(f"WARNING: process would not die after kill (stuck in driver call?), abandoning: {cmd[0]}")
            raise
        finally:
            _ACTIVE_PROCS.discard(p)
        if text:
            out = out.decode('utf-8', errors='replace') if out is not None else None
            err = err.decode('utf-8', errors='replace') if err is not None else None
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)

    if timeout is None:
        # 快速路径（无 timeout 需求，如 reverify 本地 m4a 窗口提取）：
        # 主线程阻塞 read —— FFmpeg 退出后管道立即 EOF，read 立刻返回，
        # 无需 reader 线程 / queue 的固定开销。若走 reader 线程路径，
        # Windows 上 FFmpeg 退出后子进程继承的管道句柄会让 read 不即时
        # EOF，items.get(timeout=30) 会卡满整个 timeout（每窗口 30s 的
        # reverify 变慢根因）。
        out_buf = []
        err_buf = []
        while True:
            if cancel_pending():
                p.kill()
            try:
                chunk = p.stdout.read(65536)
            except Exception:
                chunk = b""
            if chunk:
                out_buf.append(chunk)
            else:
                try:
                    chunk_err = p.stderr.read(65536)
                except Exception:
                    chunk_err = b""
                if chunk_err:
                    err_buf.append(chunk_err)
            if p.poll() is not None:
                break
            time.sleep(0.02)
        p.wait()
        out = b"".join(out_buf)
        err = b"".join(err_buf)
        _ACTIVE_PROCS.discard(p)
        if text:
            out = out.decode('utf-8', errors='replace') if out is not None else None
            err = err.decode('utf-8', errors='replace') if err is not None else None
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)

    import queue as _queue
    import threading as _threading

    items = _queue.Queue()

    def _reader(stream, name):
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    items.put((name, None))
                    break
                items.put((name, chunk))
        except BaseException as exc:  # noqa: BLE001 - surface any read error
            items.put((name, exc))

    for stream, name in ((p.stdout, "out"), (p.stderr, "err")):
        _threading.Thread(target=_reader, args=(stream, name), daemon=True).start()

    out_parts = []
    err_parts = []
    remaining = {"out", "err"}
    try:
        while True:
            if cancel_pending():
                p.kill()
            try:
                # 短轮询（0.1s）：进程退出后立即 break，不依赖 reader 线程的 EOF。
                # 旧实现未退出时 wait = timeout（如 10s），进程快速退出但 reader
                # EOF 有延迟（Windows 管道）时 items.get 会卡满整个 timeout——
                # 每个 ffprobe 卡 10s（concat 前 595 个片段 → 99 分钟假死）。
                # 短轮询下进程退出（p.poll() 非 None）在下一次迭代立即 break。
                wait = 0.1
                if timeout is not None:
                    wait = min(wait, max(0.0, timeout - (time.monotonic() - started_at)))
                item = items.get(timeout=wait)
            except _queue.Empty:
                if p.poll() is not None:
                    # 进程已退出但 reader 未 EOF：关闭管道唤醒后收尾。
                    break
                if timeout is not None and time.monotonic() - started_at >= timeout:
                    # 真实超时：到点仍无输出且进程未退出才杀。
                    p.kill()
                    try:
                        p.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        print(f"WARNING: process would not die after kill (stuck in driver call?), abandoning: {cmd[0]}")
                    raise subprocess.TimeoutExpired(cmd, timeout)
                # 进程仍在运行且未到 timeout：继续短轮询等待。0.1s 内无输出不
                # 代表挂起——NVENC 探测等命令全程无输出且需 >0.1s 才退出，
                # 这里直接 kill 会误判超时（曾导致 NVENC 探测 0.17s 被误杀、
                # 编译回退 x264）。
                continue
            name, data = item
            if data is None:
                remaining.discard(name)
            elif isinstance(data, BaseException):
                raise data
            else:
                (out_parts if name == "out" else err_parts).append(data)
            if p.poll() is not None:
                # 进程已退出：drain 已到达的剩余输出（reader 线程可能刚 put 完
                # 数据还没到 EOF），再收尾。短超时保证卡住的 reader 不阻塞。
                break
            if timeout is not None and time.monotonic() - started_at > timeout:
                p.kill()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(f"WARNING: process would not die after kill (stuck in driver call?), abandoning: {cmd[0]}")
                raise subprocess.TimeoutExpired(cmd, timeout)
        # 进程已退出：短暂 drain 剩余输出（reader 线程可能刚 put 完数据还没
        # 到 EOF）；短超时保证卡住的 reader 永不阻塞主流程。
        while True:
            try:
                item = items.get(timeout=0.1)
            except _queue.Empty:
                break
            name, data = item
            if data is None:
                remaining.discard(name)
                if not remaining:
                    break
            elif isinstance(data, BaseException):
                raise data
            else:
                (out_parts if name == "out" else err_parts).append(data)
    finally:
        # 进程已退出：关闭管道，让仍阻塞在 read 的 reader 线程立刻返回
        # （否则 daemon reader 永久占用，且可能拖住解释器收尾）。
        if p.poll() is not None:
            try:
                p.stdout.close()
            except Exception:
                pass
            try:
                p.stderr.close()
            except Exception:
                pass
        _ACTIVE_PROCS.discard(p)
    # 正常路径也可能在进程未退出时到达这里（双流 EOF 但进程仍存活，
    # 如 FFmpeg 关闭流后卡死在驱动调用）。有界等待 + 强杀兜底，
    # 与 kill 路径的加固一致，绝不永久阻塞主流程。
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print(f"WARNING: process would not die after kill (stuck in driver call?), abandoning: {cmd[0]}")
    out = b"".join(out_parts)
    err = b"".join(err_parts)
    if text:
        out = out.decode('utf-8', errors='replace') if out is not None else None
        err = err.decode('utf-8', errors='replace') if err is not None else None
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def run_tracked_progress(cmd, duration=None, timeout=None, progress_callback=None,
                         stall_timeout=None, progress_stall_timeout=None,
                         heartbeat_label=None, heartbeat_interval=60.0,
                         heartbeat_verb="encoding", heartbeat_stall_threshold=0.0,
                         heartbeat_hint=None, first_output_timeout=None,
                         stall_message=None):
    """Run FFmpeg while forwarding its machine-readable progress output.

    ``stall_timeout`` (seconds) adds a no-data watchdog: if FFmpeg produces no
    output for that long (e.g. a half-open network read), the process is killed
    and ``RemoteAudioStallError`` is raised so callers can refresh and retry
    instead of hanging forever. Reads happen on a daemon thread so a silent
    process can never block the timeout check.

    ``first_output_timeout`` (seconds) is a **startup grace** for the phase
    before FFmpeg's first progress line. Some legitimate work is completely
    silent: a clip fetch must open the inputs, seek, and decode from the
    previous keyframe up to the clip start (measured on a real 1080p60 YouTube
    VOD: 12-13 s of silence at concurrency 1, 28-35 s at concurrency 6), and a
    local batch merge may stall on a loaded disk. With a 30 s watchdog those
    healthy jobs were killed and retried as if the URL had expired (round 57:
    31 of 36 failed clips were exactly that). Once the first line arrives the
    normal ``stall_timeout`` applies again, so a wedged process is still killed
    - only later. The queue read is the wake-up timer, so the wait stays
    bounded: no line for ``max(stall_timeout, first_output_timeout)`` seconds
    kills the process exactly like today, just after a longer, bounded grace.
    ``None`` keeps the old behaviour (grace == ``stall_timeout``).

    ``stall_message`` optionally overrides the message of the no-output error
    (``{seconds}`` is replaced with the timeout that expired). Compile passes a
    local-files wording because "remote URL likely expired" is wrong for a
    local merge.

    ``progress_stall_timeout`` (seconds) adds a second watchdog on the *content*:
    progress lines that keep arriving while ``out_time`` never advances are
    treated as a wedged encode and raise ``ProgressStallTimeout`` (a
    ``TimeoutExpired`` subclass, so NVENC→x264 fallbacks still fire).

    ``heartbeat_label``/``heartbeat_interval`` print one status line to the log
    every N seconds while a long encode runs, so "still working" is visible in
    the log instead of only in the progress card (ETA 00:00 previously looked
    identical to a hang).

    ``heartbeat_hint`` is the one-off explanation printed next to the first
    heartbeat. It is deduplicated **per process** (``_HEARTBEAT_HINT_PRINTED``)
    because this function runs once per FFmpeg invocation: a long remote batch
    would otherwise repeat the same four note lines for every single clip.
    Callers that start a new batch can call ``reset_heartbeat_hint_memory()``.
    """
    command = list(cmd)
    if "-progress" not in command:
        command.extend(["-progress", "pipe:1", "-nostats"])
    opts = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "bufsize": 1,
    }
    if sys.platform == "win32":
        opts["creationflags"] = 0x08000000
    started_at = time.monotonic()
    state = {}
    output = []
    p = subprocess.Popen(command, **opts)
    _ACTIVE_PROCS.add(p)
    try:
        # 无显式 stall_timeout 时也走 stall 看门狗：readline 在 reader 线程，
        # 主循环非阻塞等待，FFmpeg 在 CDN 半开连接上挂起时（无输出）能在
        # stall_timeout 后 kill，而不是永远阻塞 timeout 检查。
        effective_stall = stall_timeout if (stall_timeout is not None and stall_timeout > 0) else 30
        # 启动宽限：首行输出之前的合法静默（打开输入/seek/从关键帧解码到 clip 起点、
        # 本地大批次合并时的磁盘抖动）比"帧间停滞"长得多。不传就等于旧的 30s 行为。
        try:
            grace = float(first_output_timeout)
        except (TypeError, ValueError):
            grace = 0.0
        if grace <= 0:
            grace = effective_stall
        return _run_progress_with_stall(p, state, output, duration,
                                        progress_callback, started_at,
                                        timeout, effective_stall, command,
                                        progress_stall_timeout,
                                        heartbeat_label, heartbeat_interval,
                                        heartbeat_verb, heartbeat_stall_threshold,
                                        heartbeat_hint,
                                        first_output_timeout=grace,
                                        stall_message=stall_message)
    finally:
        _ACTIVE_PROCS.discard(p)


def _no_output_stall_message(template, seconds):
    """Message for the no-output watchdog; ``template`` may carry ``{seconds}``."""
    if template:
        try:
            return str(template).format(seconds=float(seconds))
        except (KeyError, IndexError, ValueError, TypeError):
            return str(template)
    return (f"No data from FFmpeg for {seconds:g}s; remote URL likely "
            f"expired or the connection hung")


def _run_progress_with_stall(p, state, output, duration, progress_callback,
                             started_at, timeout, stall_timeout, command,
                             progress_stall_timeout=None, heartbeat_label=None,
                             heartbeat_interval=60.0, heartbeat_verb="encoding",
                             heartbeat_stall_threshold=0.0, heartbeat_hint=None,
                             first_output_timeout=None, stall_message=None):
    import queue as _queue
    import threading as _threading

    items = _queue.Queue()

    def reader():
        try:
            while True:
                line = p.stdout.readline()
                if not line:
                    items.put(None)
                    break
                items.put(line)
        except BaseException as exc:  # noqa: BLE001 - surface any read error
            items.put(exc)

    thread = _threading.Thread(target=reader, name="ffmpeg-progress-reader", daemon=True)
    thread.start()
    last_advance_at = time.monotonic()
    last_progress_value = None
    last_heartbeat = time.monotonic()
    seen_output = False
    try:
        while True:
            if cancel_pending():
                p.kill()
                raise InterruptedError("Operation cancelled by user.")
            # 首个进度行之前用启动宽限（合法的静默：打开输入/seek/从关键帧解到
            # clip 起点；本地合并时是磁盘/内存抖动），首行之后回到 stall_timeout。
            # 两种情况的等待都是有界的：items.get 就是唯一的唤醒计时器。
            pending_timeout = stall_timeout
            if not seen_output and first_output_timeout and first_output_timeout > 0:
                pending_timeout = max(float(stall_timeout), float(first_output_timeout))
            try:
                item = items.get(timeout=pending_timeout)
            except _queue.Empty:
                p.kill()
                from sound_reader import RemoteAudioStallError
                raise RemoteAudioStallError(
                    _no_output_stall_message(stall_message, pending_timeout))
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            if not seen_output:
                seen_output = True
                # FFmpeg 的第一行经常是 `out_time_ms=N/A, frame=0`（还没有输出帧），
                # 它不会进下面的 out_time 推进分支。宽限期满前刚到的这一行如果不
                # 归零进度停滞计时器，就可能紧接着被 progress_stall_timeout 误判。
                last_advance_at = time.monotonic()
            text_line = item.decode("utf-8", errors="replace").strip()
            output.append(text_line)
            if "=" in text_line:
                key, value = text_line.split("=", 1)
                state[key] = value
                if key == "out_time_ms":
                    try:
                        current = float(value) / 1_000_000
                    except ValueError:
                        # ffmpeg 在还没有输出帧时会打印 `out_time_ms=N/A`
                        # （NVENC 起手 EAGAIN 空转就是这样）。这里**不能**
                        # continue：那会连下面的卡死看门狗、心跳和 timeout
                        # 检查一起跳过，进程空转永远不超时。
                        current = None
                    if current is not None:
                        if last_progress_value is None or current > last_progress_value + 1e-6:
                            last_progress_value = current
                            last_advance_at = time.monotonic()
                        if progress_callback is not None:
                            progress_callback(current, duration,
                                               time.monotonic() - started_at)
            now = time.monotonic()
            if (progress_stall_timeout and progress_stall_timeout > 0
                    and now - last_advance_at > progress_stall_timeout):
                p.kill()
                raise ProgressStallTimeout(
                    command, progress_stall_timeout,
                    f"encode made no progress for {progress_stall_timeout:g}s "
                    f"(stuck at {last_progress_value if last_progress_value is not None else 0:.1f}s)")
            if (heartbeat_label and heartbeat_interval > 0
                    and now - last_heartbeat >= heartbeat_interval
                    and now - last_advance_at >= heartbeat_stall_threshold):
                last_heartbeat = now
                elapsed = now - started_at
                encoded = last_progress_value or 0.0
                speed = f"{encoded / elapsed:.2f}x realtime" if elapsed > 0 else "--"
                total_text = f"{duration:.0f}s" if duration else "unknown"
                print(f"  [{heartbeat_label}] still {heartbeat_verb}: "
                      f"{encoded:.0f}s / {total_text} ({speed}, "
                      f"{now - last_advance_at:.0f}s since last progress change)")
                # 只在"确实卡住"时打一行成因提示：满屏心跳对用户没意义，但
                # 完全不说话又会让人以为程序挂了。**整个进程只提示一次**——
                # 这个函数每个片段都会被调用一次，按调用去重等于每个片段都重打
                # （长批次刷屏，用户反馈过）。
                if heartbeat_hint and _claim_heartbeat_hint():
                    print(f"  {heartbeat_hint}")
            if timeout is not None and time.monotonic() - started_at > timeout:
                p.kill()
                raise subprocess.TimeoutExpired(command, timeout)
    finally:
        # U1 同款兜底：EOF 后进程仍可能楔死（v1.0.9 NVENC 驱动类）。裸
        # wait(10) 会把"已完成编码"误报为失败且永不清理进程。
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
            except OSError:
                pass
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print("run_tracked_progress: wedged FFmpeg survived kill; abandoning it.")
        thread.join(timeout=1)
    return subprocess.CompletedProcess(command, p.returncode, "\n".join(output), "")


def register_proc(p):
    _ACTIVE_PROCS.add(p)


def unregister_proc(p):
    _ACTIVE_PROCS.discard(p)


def kill_tracked_procs():
    for p in list(_ACTIVE_PROCS):
        try:
            p.kill()
        except Exception:
            pass
    _ACTIVE_PROCS.clear()


DOWNLOAD_QUALITY_OPTIONS = ["No Limit", "144p", "240p", "360p",
                            "480p", "720p", "1080p", "1440p", "2160p", "4320p"]


def get_bundle_filepath(filepath: str) -> str:
    if getattr(sys, 'frozen', False):
        if hasattr(sys, '_MEIPASS'):
            return os.path.join(sys._MEIPASS, filepath)
        else:
            return os.path.join(os.path.dirname(sys.executable), filepath)
    else:
        return os.path.join(Path.cwd(), filepath)


current_platform = platform.system()
if current_platform == "Windows":
    ffmpeg_path = r".\ffmpeg\windows\ffmpeg.exe"
    is_windows = True
elif current_platform == "Darwin":  # macOS
    ffmpeg_path = r"./ffmpeg/osx/ffmpeg"
else:  # Linux
    ffmpeg_path = r"./ffmpeg/linux/ffmpeg"

FFMPEG_PATH = get_bundle_filepath(ffmpeg_path)


def _bundled_deno_path() -> str:
    """Path to the Deno runtime shipped with the package, if present.

    YouTube's authenticated formats now need yt-dlp-ejs to run its JavaScript
    challenges.  yt-dlp's default runtime is Deno, but a frozen package has no
    Deno in PATH.  The build vendors deno/deno.exe next to the executable (or
    in the source checkout); the same bundle helper already resolves ffmpeg.
    """
    name = "deno.exe" if current_platform == "Windows" else "deno"
    return get_bundle_filepath(os.path.join("deno", name))


def js_runtime_options() -> dict:
    """yt-dlp options selecting the bundled Deno runtime.

    If the runtime is missing (for example a source checkout without the
    binary), return no override so yt-dlp keeps its normal Deno-from-PATH
    lookup instead of being pointed at a nonexistent path.
    """
    deno = _bundled_deno_path()
    if os.path.isfile(deno):
        return {"js_runtimes": {"deno": {"path": deno}}}
    return {}


def _is_youtube_download_url(url: str) -> bool:
    from urllib.parse import urlsplit
    hostname = (urlsplit(str(url)).hostname or "").lower()
    return any(hostname == marker or hostname.endswith("." + marker)
               for marker in ("youtube.com", "youtu.be", "youtube-nocookie.com"))


def _youtube_client_regression(exc: Exception) -> bool:
    """True for the YouTube failure class where an anonymous retry helps.

    Lazy import: remote_media imports this module at load time, so importing it at
    module level here would be circular. The resolve path already uses the same
    predicate for its anonymous fallback (see _extract_with_cookie_policy).
    """
    from remote_media import _is_youtube_client_regression_error
    return _is_youtube_client_regression_error(exc)


def _download_ydl_options(browser_cookies: str | None = None, url: str | None = None) -> dict:
    """Return yt-dlp cookie options without ever passing an anonymous Auto value.

    注意：不预注入 youtube player_client——web_embedded 等客户端给出的媒体
    URL 需要 PO token，解析成功但下载 403（Audio Cache 卡 0 MB/s 的教训）。
    tv_downgraded 的 page-reload 错误由 resolve 层的匿名回退处理。
    """
    options = js_runtime_options()
    value = str(browser_cookies or "").strip()
    if value.casefold() == "none":
        value = ""
    if value.casefold() == "auto":
        value = "firefox"
    if value.startswith("cookiesfile:"):
        cookies_path = value[len("cookiesfile:"):].strip()
        if cookies_path:
            options["cookies"] = cookies_path
            return options
        value = ""
    lowered = value.casefold()
    if lowered not in {"", "firefox", "chrome", "edge"}:
        raise ValueError("browser_cookies must be None, firefox, chrome, edge, auto, or a cookies file")
    if lowered:
        options["cookiesfrombrowser"] = (lowered,)
    return options


def _download_cookie_candidates(browser_cookies: str | None) -> list[str | None]:
    value = str(browser_cookies or "").strip()
    if value.startswith("cookiesfile:"):
        return [value]
    if value.casefold() == "auto":
        return ["firefox", "chrome", "edge", None]
    return [browser_cookies]


def _download_transfer_options(retries):
    return {
        "continuedl": True,
        "nopart": False,
        "retries": retries,
        "fragment_retries": retries,
        "file_access_retries": retries,
    }


def _supports_parallel_fragments(info):
    if not isinstance(info, dict):
        return False
    candidates = info.get("formats") or info.get("requested_formats") or [info]
    if isinstance(candidates, dict):
        candidates = [candidates]
    segmented_protocols = {"m3u8", "m3u8_native", "http_dash_segments", "dash", "f4m"}
    return any(
        isinstance(fmt, dict)
        and (fmt.get("protocol") in segmented_protocols or fmt.get("fragments"))
        for fmt in candidates
    )


def _download_log(logger, message):
    info = getattr(logger, "info", None)
    if callable(info):
        info(message)


# ── Full Download: large-file reliability ─────────────────────────────
# Full Download fetches whole films (10 MB up to tens of GB). A hard network drop must
# not restart the transfer, and a flaky line must not exhaust the retry budget while the
# file is still growing. The budget below is progress-aware: an attempt that grew the
# .part file does not count as a failure.
FULL_DOWNLOAD_MAX_RESTARTS = 20
FULL_DOWNLOAD_ZERO_PROGRESS_LIMIT = 5
FULL_DOWNLOAD_MIN_PROGRESS_BYTES = 1024 * 1024
FULL_DOWNLOAD_RETRY_BACKOFF = (5, 10, 20, 30, 60, 120)
FULL_DOWNLOAD_YTDLP_RETRIES = 10
FULL_DOWNLOAD_FRAGMENT_CONCURRENCY_MAX = 8
FULL_DOWNLOAD_DURATION_FLOOR = 5.0
FULL_DOWNLOAD_DURATION_RATIO = 0.01
_FALLBACK_FORMAT = 'bestvideo+bestaudio/best'
_MEDIA_DURATION_RE = re.compile(r"Duration: (\d+):(\d+):(\d+)\.(\d+)")


def _download_part_bytes(output_location, stem):
    """Bytes yt-dlp already has on disk for this download (.part/.ytdl files)."""
    total = 0
    prefix = str(stem).casefold()
    try:
        names = os.listdir(output_location)
    except OSError:
        return 0
    for name in names:
        lowered = name.casefold()
        if not lowered.startswith(prefix + "."):
            continue
        if not (lowered.endswith(".part") or lowered.endswith(".ytdl")):
            continue
        try:
            total += os.path.getsize(os.path.join(output_location, name))
        except OSError:
            pass
    return total


def _download_retry_delay(restarts):
    index = min(max(0, int(restarts) - 1), len(FULL_DOWNLOAD_RETRY_BACKOFF) - 1)
    return float(FULL_DOWNLOAD_RETRY_BACKOFF[index])


class PauseRequested(Exception):
    """A pause was requested while a Full Download was in flight.

    Distinct from Cancel on purpose: the partial file (``.part`` for yt-dlp) is kept, the
    entry stays in the list, and the next run resumes instead of marking a failure.
    """


def stop_pending():
    """Whether a transfer should stop now (Cancel or Pause), for the range writer."""
    return cancel_pending() or pause_pending()


def _wait_before_download_retry(restarts):
    """Cancel/pause-aware backoff between Full Download attempts."""
    deadline = time.monotonic() + _download_retry_delay(restarts)
    while True:
        if cancel_pending():
            raise InterruptedError("Download cancelled by user.")
        if pause_pending():
            raise PauseRequested("Download paused by user.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


def _cancel_aware_hook(hook):
    """Wrap a yt-dlp progress hook so Cancel stops an in-process download.

    yt-dlp runs inside this process (it is not a tracked child), so Stop cannot kill it;
    raising from the progress hook aborts the transfer, and the .part file stays for the
    next resume. This is the only cancellation point for a multi-GB Full Download.
    """
    def wrapped(data):
        if cancel_pending():
            raise InterruptedError("Download cancelled by user.")
        if pause_pending():
            raise PauseRequested("Download paused by user.")
        if callable(hook):
            hook(data)
    return wrapped


def _fragment_concurrency(concurrency):
    try:
        value = int(concurrency) if concurrency is not None else 4
    except (TypeError, ValueError):
        value = 4
    return max(1, min(FULL_DOWNLOAD_FRAGMENT_CONCURRENCY_MAX, value))


def _format_candidates(format_str, fallback_str=_FALLBACK_FORMAT):
    """Formats to try, most specific first: user quality, best available, site default."""
    candidates = [format_str]
    for value in (fallback_str, None):
        if value != candidates[-1]:
            candidates.append(value)
    return candidates


def probe_media_container(path):
    """Return (duration_seconds|None, has_video, has_audio) from ffmpeg's header dump.

    Reads the container header only (``ffmpeg -i``); never decodes the film, so checking
    a 30 GB file stays a sub-second operation.
    """
    try:
        result = run_tracked(
            [FFMPEG_PATH, "-hide_banner", "-nostdin", "-i", str(path)],
            timeout=60, text=True)
        output = (getattr(result, "stderr", "") or "") + (getattr(result, "stdout", "") or "")
    except Exception:                                            # noqa: BLE001
        return None, False, False
    match = _MEDIA_DURATION_RE.search(output)
    duration = None
    if match:
        hours, minutes, seconds, fraction = match.groups()
        duration = (int(hours) * 3600 + int(minutes) * 60 + int(seconds)
                    + int(fraction) / (10 ** len(fraction)))
    return duration, "Video:" in output, "Audio:" in output


def verify_downloaded_media(path, expected_duration, media_type="video"):
    """Cheap post-download check: duration vs the parsed source and required audio.

    A truncated film would silently shorten the compilation, so a short file is treated
    as a failed download (the caller retries once, then skips it). Returns (ok, message).
    """
    duration, has_video, has_audio = probe_media_container(path)
    if media_type == "video":
        if not has_video:
            return False, "the downloaded file has no video track"
        if not has_audio:
            return False, ("the downloaded file has no audio track, so there is nothing "
                           "to detect (use Audio mode if this source is audio-only)")
    elif not has_audio:
        return False, "the downloaded file has no audio track"
    try:
        expected = float(expected_duration) if expected_duration is not None else None
    except (TypeError, ValueError):
        expected = None
    if expected and expected > 0 and duration is not None and duration > 0:
        tolerance = max(FULL_DOWNLOAD_DURATION_FLOOR, expected * FULL_DOWNLOAD_DURATION_RATIO)
        if duration + tolerance < expected:
            return False, (f"the downloaded file is shorter than the source "
                           f"({duration:.1f}s vs {expected:.1f}s)")
    return True, ""


def _discard_download_output(output_file, output_location, stem):
    """Remove a complete-but-invalid download so the retry really fetches it again."""
    try:
        if output_file and os.path.isfile(output_file):
            os.remove(output_file)
    except OSError:
        pass
    try:
        names = os.listdir(output_location)
    except OSError:
        return
    prefix = str(stem).casefold()
    for name in names:
        lowered = name.casefold()
        if lowered.startswith(prefix + ".") and (
                lowered.endswith(".part") or lowered.endswith(".ytdl")):
            try:
                os.remove(os.path.join(output_location, name))
            except OSError:
                pass


# ── Full Download: parallel range transport ───────────────────────────
# yt-dlp 对 Bilibili/YouTube 选中的格式是 protocol=https（没有 fragments），
# `concurrent_fragment_downloads` 对这类"整段 https"格式完全无效 → 单连接；
# 而 B 站按连接限速（本机实测同一条视频流：1 连接 0.9-1.8 MB/s，4 连接
# 20.6-23.5 MB/s）。Audio Cache / Remote Stream 早就在用并行 Range 通路
# （remote_prefetch），这里把同一条通路接到 Full Download 上：
# 只负责传输，任何不适用/失败的情形都回落到 yt-dlp 自己的断点续传下载器。
_PARALLEL_DOWNLOAD_PROTOCOLS = frozenset({"http", "https"})
# mp4 可以安全承载的编码（其余一律 mkv，与 yt-dlp 的合并规则一致：
# 例如 YouTube 的 AV1+Opus 合不进 mp4）。
_MP4_VIDEO_CODECS = ("avc1", "h264", "av01", "hvc1", "hev1", "h265", "hevc", "mp4v", "mpeg4")
_MP4_AUDIO_CODECS = ("mp4a", "aac", "mp3", "ac3", "eac3", "alac", "mp2")
_AUTOCOMPER_TEMP_PREFIX = ".autocomper-dl-"


def _chosen_streams(info):
    """The format(s) yt-dlp selected for this resolve (empty when unresolvable).

    ``requested_formats`` covers a video+audio selection; a single selected
    format (audio mode, progressive sources) is merged into the info dict with a
    top-level ``url`` instead.
    """
    if not isinstance(info, dict):
        return []
    streams = info.get("requested_formats")
    if isinstance(streams, list) and streams:
        return [item for item in streams if isinstance(item, dict)]
    if info.get("url"):
        return [info]
    return []


def _stream_size(fmt):
    if not isinstance(fmt, dict):
        return None
    return _size_value(fmt.get("filesize")) or _size_value(fmt.get("filesize_approx"))


def _is_plain_http_stream(fmt):
    """True when this stream is one whole http(s) resource (range-downloadable).

    Segmented formats (HLS/DASH fragments) are excluded on purpose: yt-dlp
    already downloads those with ``concurrent_fragment_downloads``.
    """
    if not isinstance(fmt, dict) or fmt.get("fragments"):
        return False
    protocol = str(fmt.get("protocol") or "").lower()
    if protocol and protocol not in _PARALLEL_DOWNLOAD_PROTOCOLS:
        return False
    return str(fmt.get("url") or "").startswith(("http://", "https://"))


def parallel_download_plan(info, max_speed=0):
    """Streams the parallel transfer can fetch, or None to keep using yt-dlp.

    ``max_speed`` disables the plan on purpose: the speed limit is enforced by
    yt-dlp's ``limit_rate``, and silently ignoring a user's limit would be worse
    than downloading on one connection.
    """
    if max_speed and int(max_speed) > 0:
        return None
    streams = _chosen_streams(info)
    if not streams or len(streams) > 2 or not all(_is_plain_http_stream(f) for f in streams):
        return None
    return streams


def describe_stream_plan(streams):
    """Human-readable rendition summary for the log."""
    parts = []
    for fmt in streams:
        vcodec = str(fmt.get("vcodec") or "none")
        acodec = str(fmt.get("acodec") or "none")
        size = _stream_size(fmt)
        size_text = f", {size / (1024 * 1024):.0f}MB" if size else ""
        codec = vcodec if vcodec != "none" else acodec
        if vcodec != "none":
            height = fmt.get("height")
            fps = fmt.get("fps")
            label = f"{height}p" if height else "video"
            if fps:
                label += f"{round(float(fps))}"
            parts.append(f"{label} {codec} [{fmt.get('format_id')}]{size_text}")
        else:
            parts.append(f"audio {codec} [{fmt.get('format_id')}]{size_text}")
    return " + ".join(parts)


def _best_available_height(info):
    best = 0
    for fmt in (info.get("formats") or []):
        if not isinstance(fmt, dict) or str(fmt.get("vcodec") or "none") == "none":
            continue
        try:
            height = int(fmt.get("height") or 0)
        except (TypeError, ValueError):
            continue
        best = max(best, height)
    return best


def log_download_choice(logger, info, max_height=None):
    """Log the chosen rendition, and warn when Max Download Quality capped it.

    The recurring "my compilation looks soft" report is usually a source-side
    ceiling: a 720p/480p download that the compile later upscales cannot be
    sharpened again. Saying so at download time is the only place the user can
    still act on it.
    """
    try:
        streams = _chosen_streams(info)
        if not streams:
            return
        _download_log(logger, f"Source renditions: {describe_stream_plan(streams)}")
        best = _best_available_height(info)
        if max_height and best > max_height:
            _download_log(logger, (
                f"NOTE: Max Download Quality is {max_height}p but this source offers "
                f"up to {best}p - the download (and any clip cut from it) will be "
                f"softer than the source. Set Max Download Quality to No Limit for "
                f"maximum detail."))
    except Exception:
        pass


def _merge_container(streams):
    """Container that can hold every chosen stream ('mp4' or 'mkv')."""
    video = next((str(f.get("vcodec") or "none").lower() for f in streams
                  if str(f.get("vcodec") or "none") != "none"), "none")
    audio = next((str(f.get("acodec") or "none").lower() for f in streams
                  if str(f.get("acodec") or "none") != "none"), "none")
    if video.startswith(_MP4_VIDEO_CODECS) and audio.startswith(_MP4_AUDIO_CODECS):
        return "mp4"
    return "mkv"


def _ffmpeg_stream_listing(path):
    """ffmpeg's `-i` listing for a local file ('' when unreadable)."""
    try:
        result = run_tracked([FFMPEG_PATH, '-hide_banner', '-i', path],
                             timeout=120, text=True)
    except Exception:
        return ""
    return f"{getattr(result, 'stderr', '') or ''}\n{getattr(result, 'stdout', '') or ''}"


def _sweep_stale_download_temps(output_location, max_age=24 * 3600):
    """Remove `.autocomper-dl-*` leftovers from a killed run (never fresh ones).

    A hard kill (task kill, power loss) leaves the partial stream files behind,
    and those are full-size video streams - exactly the "temp files flooded my
    folder" complaint from the compile path. Only entries older than ``max_age``
    are removed, so a concurrently running download can never lose its files.
    """
    try:
        entries = os.listdir(output_location)
    except OSError:
        return
    cutoff = time.time() - max_age
    for name in entries:
        if not name.startswith(_AUTOCOMPER_TEMP_PREFIX):
            continue
        path = os.path.join(output_location, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            continue


# ── 硬杀残留的"整个临时根"回收 ─────────────────────────────────────────
# autocomper.py 的 TEMP_DIR 是 tempfile.TemporaryDirectory()，名字形如
# %TEMP%\tmpab12cd34——前缀是 tempfile 的默认 "tmp"，不是本程序专属的名字；
# 里面装的才是本程序自己的子项（remote-compile-*/reverify-*/preview-/external-audio-）。
# 硬杀（任务管理器结束进程 / 断电 / 崩溃）会连整个 tmpXXXX 一起留下，而
# autocomper.cleanup_temp_children 只扫**本次会话**的 TEMP_DIR，永远看不到它们：
# 于是一个被杀的批次会永久留下几 GB 的 remote-compile-* 片段下载。
# 这里补上"扫系统临时目录里属于本程序的旧根目录"的那一半，判据两条：
#   * 必须真的含本程序专属子项（否则可能是别的程序的 tmpXXXX，绝不动它）；
#   * 必须比 max_age 更旧（正在跑的会话不会被误删，与 _sweep_stale_download_temps
#     用的是同一个年龄口径）。
# 根治仍建议 autocomper.py 侧把临时根建成稳定前缀
# （tempfile.mkdtemp(prefix="autocomper-run-", dir=tempfile.gettempdir())），那时
# 前缀过滤可以直接收紧成 "autocomper"；在此之前 _APP_TEMP_CHILD_PREFIXES 就是
# 唯一可靠的指纹。
_APP_TEMP_CHILD_PREFIXES = ("remote-compile-", "reverify-", "preview-", "external-audio-")
_STALE_TEMP_ROOT_PREFIXES = ("tmp", "autocomper")
_STALE_TEMP_ROOT_MAX_AGE = 24 * 3600
_STALE_TEMP_ROOT_SWEEP_INTERVAL = 3600.0
_temp_root_sweep_state = {"at": None}
_temp_root_sweep_lock = threading.Lock()


_CURRENT_TEMP_ROOT = None


def set_current_temp_root(path):
    """本次会话的临时根（autocomper 建好自己的 TEMP_DIR 后调用）。

    清扫必须知道"哪个根正在用"，否则可能把本次运行的子项一起删掉。以前这里从
    ``sys.modules["autocomper"]`` 取，但入口脚本是以 ``__main__`` 运行的
    （cx_Freeze 亦同），那个模块名根本不存在 —— 守卫等于失效（round 48 终检发现），
    所以改成由 autocomper 显式登记。
    """
    global _CURRENT_TEMP_ROOT
    _CURRENT_TEMP_ROOT = str(path) if path else None


def _current_temp_root():
    """本次会话自己的临时根；未登记时返回 None（此时只靠年龄门槛保护）。"""
    return _CURRENT_TEMP_ROOT


def looks_like_app_temp_root(path):
    """判断一个临时目录是不是本程序留下的根。

    必须**至少含一个本程序专属子项**（remote-compile-/reverify-/preview-/
    external-audio-），否则可能是别的程序的 tmpXXXX，绝不动它；同时**不允许**出现
    这两类之外的名字 —— 本程序还会在自己的根里再建 tempfile 默认前缀（tmpXXXX）的
    合并暂存目录，所以 tmp* 一并放行。判据越窄越安全：多留下几 GB 也比删错目录好。
    """
    try:
        names = [str(name) for name in os.listdir(path)]
    except OSError:
        return False
    if not any(name.startswith(_APP_TEMP_CHILD_PREFIXES) for name in names):
        return False
    return all(name.startswith(_APP_TEMP_CHILD_PREFIXES) or name.startswith("tmp")
               for name in names)


def sweep_stale_temp_roots(temp_parent=None, max_age=_STALE_TEMP_ROOT_MAX_AGE,
                           current=None, prefixes=_STALE_TEMP_ROOT_PREFIXES):
    """删掉被硬杀的上一次运行留下的临时根，返回真正删掉的路径列表。

    只认"名字像 tempfile 的临时目录 + 里面确实有本程序专属子项 + 足够旧"三条
    同时成立的目录；``current``（本次会话自己的临时根）永不删除。
    """
    parent = temp_parent or tempfile.gettempdir()
    if current is None:
        current = _current_temp_root()
    current_path = (os.path.normcase(os.path.abspath(str(current)))
                    if current else None)
    cutoff = time.time() - max_age
    removed = []
    try:
        names = os.listdir(parent)
    except OSError:
        return removed
    for name in names:
        if not str(name).startswith(tuple(prefixes)):
            continue
        path = os.path.join(parent, name)
        try:
            if not os.path.isdir(path) or os.path.islink(path):
                continue
            if current_path and os.path.normcase(os.path.abspath(path)) == current_path:
                continue
            if os.path.getmtime(path) >= cutoff:
                continue
        except OSError:
            continue
        if not looks_like_app_temp_root(path):
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            removed.append(path)
    return removed


def sweep_stale_temp_roots_once(interval=_STALE_TEMP_ROOT_SWEEP_INTERVAL, **kwargs):
    """每个进程最多每 ``interval`` 秒扫一次（run_tracked 是热路径）。

    回收残留绝不能影响真正的下载/编译：这里吞掉所有异常。
    """
    now = time.monotonic()
    with _temp_root_sweep_lock:
        last = _temp_root_sweep_state["at"]
        if last is not None and now - last < interval:
            return []
        _temp_root_sweep_state["at"] = now
    try:
        return sweep_stale_temp_roots(**kwargs)
    except Exception:                                              # noqa: BLE001
        return []


def _download_streams_with_ranges(stem, output_location, streams, logger,
                                  concurrency=None, chunk_size=None,
                                  bilibili_hosts=False):
    """Fetch every chosen stream with parallel ranges, merge, return the path.

    Raises on any problem at all: the caller then uses yt-dlp's own downloader,
    so this can only ever cost time, never a download.
    """
    from remote_prefetch import (DEFAULT_CHUNK_SIZE, DEFAULT_CONCURRENCY,
                                 download_stream_to_file)

    workers = int(concurrency or DEFAULT_CONCURRENCY)
    chunk = int(chunk_size or DEFAULT_CHUNK_SIZE)
    os.makedirs(output_location, exist_ok=True)
    _sweep_stale_download_temps(output_location)
    token = f"{_AUTOCOMPER_TEMP_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
    temporaries = []
    known_sizes = [_stream_size(fmt) for fmt in streams]
    overall = sum(known_sizes) if all(known_sizes) else None
    base = [0]

    def progress(done, total, elapsed):
        if cancel_pending():
            raise InterruptedError("Download cancelled by user.")
        if pause_pending():
            raise PauseRequested("Download paused by user.")
        current = base[0] + done
        logger_hook = getattr(logger, "hook", None)
        if callable(logger_hook):
            logger_hook({
                "status": "downloading",
                "downloaded_bytes": current,
                "total_bytes": overall or total,
                "elapsed": elapsed,
                "filename": str(stem),
            })

    def stream_url(index, fmt):
        """Signed URL to fetch, preferring a reachable CDN node on Bilibili."""
        url = str(fmt.get("url"))
        if not bilibili_hosts:
            return url
        try:
            from remote_media import select_fastest_bilibili_url
            return select_fastest_bilibili_url(
                url, headers=fmt.get("http_headers"), size=known_sizes[index],
                log_func=lambda message: _download_log(logger, message),
                cancel_check=cancel_pending)
        except Exception:
            return url

    try:
        fetched = []
        for index, fmt in enumerate(streams):
            suffix = str(fmt.get("ext") or "bin").lstrip(".") or "bin"
            target = os.path.join(output_location, f"{token}.{index}.{suffix}")
            temporaries.append(target)
            _download_log(logger, f"Parallel transfer {index + 1}/{len(streams)}"
                                  f" ({workers} connections)...")
            download_stream_to_file(
                stream_url(index, fmt), target,
                headers=fmt.get("http_headers"), size=known_sizes[index],
                chunk_size=chunk, concurrency=workers, logger=None,
                progress_callback=progress, cancel_check=stop_pending)
            fetched.append((fmt, target))
            base[0] += os.path.getsize(target)

        hook = getattr(logger, "hook", None)
        if callable(hook):
            hook({"status": "finished", "total_bytes": base[0] or None,
                  "filename": str(stem)})

        if len(fetched) == 1:
            fmt, path = fetched[0]
            ext = str(fmt.get("ext") or "mp4").lstrip(".") or "mp4"
            final = os.path.join(output_location, f"{os.path.basename(str(stem))}.{ext}")
            os.replace(path, final)
            return final

        video = next((path for fmt, path in fetched
                      if str(fmt.get("vcodec") or "none") != "none"), None)
        audio = next((path for fmt, path in fetched
                      if str(fmt.get("acodec") or "none") != "none"), None)
        if video is None or audio is None:
            raise DownloadError("the selected streams have no video+audio pair")
        container = _merge_container([fmt for fmt, _path in fetched])
        merged = os.path.join(output_location, f"{token}.merged.{container}")
        temporaries.append(merged)
        _download_log(logger, f"Merging streams (copy) into {container}...")
        command = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error',
                   '-i', video, '-i', audio, '-map', '0:v:0', '-map', '1:a:0',
                   '-c', 'copy']
        if container == "mp4":
            command += ['-movflags', '+faststart']
        command.append(merged)
        merge_timeout = max(900, int(sum(os.path.getsize(p) for _f, p in fetched)
                                     / (1024 * 1024)))
        result = run_tracked(command, timeout=merge_timeout, text=True)
        if result.returncode != 0:
            raise DownloadError(f"stream copy merge failed: {result.stderr or ''}".strip())
        listing = _ffmpeg_stream_listing(merged)
        if 'Video:' not in listing or 'Audio:' not in listing:
            raise DownloadError("merged file is missing a video or audio stream")
        final = os.path.join(output_location, f"{os.path.basename(str(stem))}.{container}")
        os.replace(merged, final)
        return final
    finally:
        for path in temporaries:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass


def _is_bilibili_info(info):
    """True when a resolved yt-dlp info dict came from a Bilibili extractor."""
    if not isinstance(info, dict):
        return False
    for key in ("extractor", "extractor_key", "webpage_url"):
        value = str(info.get(key) or "").lower()
        if value.startswith("bilibili") or "bilibili.com" in value:
            return True
    return False


def _accelerated_download(stem, output_location, info, logger,
                          concurrency=None, chunk_size=None, max_speed=0):
    """Parallel Full Download when possible; None means "use yt-dlp"."""
    streams = parallel_download_plan(info, max_speed=max_speed)
    if not streams:
        _download_log(logger, "Parallel transfer not applicable for this source; "
                              "using the standard downloader")
        return None
    _download_log(logger, f"Parallel transfer: {describe_stream_plan(streams)}")
    try:
        return _download_streams_with_ranges(
            stem, output_location, streams, logger,
            concurrency=concurrency, chunk_size=chunk_size,
            bilibili_hosts=_is_bilibili_info(info))
    except PauseRequested:
        raise
    except InterruptedError:
        raise
    except Exception as exc:
        _download_log(logger, f"Parallel transfer failed ({exc}); retrying with "
                              f"the standard downloader")
        return None


# 音频模式的目标编码 → ffmpeg 参数（yt-dlp 的 FFmpegExtractAudio 等价形式）。
_AUDIO_ENCODERS = {
    "mp3": ("libmp3lame", True),
    "m4a": ("aac", True),
    "aac": ("aac", True),
    "opus": ("libopus", True),
    "ogg": ("libvorbis", True),
    "vorbis": ("libvorbis", True),
    "flac": ("flac", False),
    "wav": ("pcm_s16le", False),
}


def _audio_postprocess_target(ydl_opts):
    for step in (ydl_opts.get('postprocessors') or []):
        if not isinstance(step, dict):
            continue
        codec = str(step.get('preferredcodec') or '').strip().lower()
        if codec:
            return codec, str(step.get('preferredquality') or '').strip()
    return None, None


def _accelerated_audio_download(stem, output_location, info, logger, ydl_opts,
                                concurrency=None, chunk_size=None, max_speed=0):
    """Audio mode: parallel transfer + the postprocessor's codec conversion.

    Falls back to the yt-dlp path whenever the target codec is not one this
    knows how to produce, so an unsupported combination can never produce a
    wrong file.
    """
    streams = parallel_download_plan(info, max_speed=max_speed)
    if not streams or len(streams) != 1:
        _download_log(logger, "Parallel transfer not applicable for this source; "
                              "using the standard downloader")
        return None
    if str(streams[0].get('acodec') or 'none') == 'none':
        return None
    codec, quality = _audio_postprocess_target(ydl_opts)
    encoder = _AUDIO_ENCODERS.get(codec) if codec else None
    if encoder is None:
        _download_log(logger, f"Parallel transfer skipped for target codec "
                              f"{codec or 'unknown'}")
        return None
    _download_log(logger, f"Parallel transfer: {describe_stream_plan(streams)}")
    downloaded = None
    final = None
    try:
        downloaded = _download_streams_with_ranges(
            stem, output_location, streams, logger,
            concurrency=concurrency, chunk_size=chunk_size,
            bilibili_hosts=_is_bilibili_info(info))
        if os.path.splitext(downloaded)[1].lstrip('.').lower() == codec:
            return downloaded
        final = os.path.join(output_location,
                             f"{os.path.basename(str(stem))}.{codec}")
        _convert_audio(downloaded, final, encoder, quality)
        return final
    except PauseRequested:
        raise
    except InterruptedError:
        raise
    except Exception as exc:
        _download_log(logger, f"Parallel transfer failed ({exc}); retrying with "
                              f"the standard downloader")
        return None
    finally:
        # 中间文件（原始编码的下载件）在转换成功后必须清掉；转换失败时它同样
        # 没有用处，一并删除，避免在下载目录里留下半个产物。
        if downloaded and final is not None and os.path.exists(downloaded):
            try:
                os.remove(downloaded)
            except OSError:
                pass


def _convert_audio(source_path, target_path, encoder, quality):
    """Transcode one audio file (the FFmpegExtractAudio equivalent)."""
    codec, uses_bitrate = encoder
    temporary = os.path.join(
        os.path.dirname(target_path) or ".",
        f"{_AUTOCOMPER_TEMP_PREFIX}{uuid.uuid4().hex[:8]}.{codec}")
    command = [FFMPEG_PATH, '-y', '-hide_banner', '-loglevel', 'error',
               '-i', source_path, '-vn', '-c:a', codec]
    if uses_bitrate:
        bitrate = quality if quality and quality.isdigit() else '192'
        command += ['-b:a', f'{bitrate}k']
    command.append(temporary)
    try:
        result = run_tracked(command, timeout=3600, text=True)
        if result.returncode != 0:
            raise DownloadError(f"audio conversion failed: {result.stderr or ''}".strip())
        listing = _ffmpeg_stream_listing(temporary)
        if 'Audio:' not in listing:
            raise DownloadError("converted audio file has no audio stream")
        os.replace(temporary, target_path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass



def convert_quality_str_to_int(quality: str) -> int:
    if not quality:
        return None

    numbers = re.findall(r'\d+', quality)

    if len(numbers) == 1:
        # Case like '720p' where there is only one number
        return int(numbers[0])
    elif len(numbers) == 2:
        # Case like '256x144' where there are two numbers; return the smaller (height) number
        return min(tuple(map(int, numbers)))
    else:
        return None


def get_single_video_details(url, max_quality: str):
    max_height = convert_quality_str_to_int(max_quality)

    format_str = \
        f'bestvideo[height<={max_height}]+bestaudio/bestvideo[height<=720][fps<=60]+bestaudio/bestvideo[height<={max_height}]/best[height<={max_height}]' \
        if max_quality in DOWNLOAD_QUALITY_OPTIONS and max_quality != DOWNLOAD_QUALITY_OPTIONS[0] else 'bestvideo+bestaudio/best'

    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'format': format_str,
        **js_runtime_options(),
    }
    with YoutubeDL(ydl_opts) as ydl:
        info_dict = ydl.extract_info(url, download=False)

    if info_dict is not None \
            and info_dict.get('title') not in [None, "[Private video]", "[Deleted video]"] \
            and (info_dict.get('uploader')) \
            and (info_dict.get('original_url') or info_dict.get('url')):
        return {
            'id': info_dict.get('id'),
            'title': info_dict.get('title'),
            'uploader': info_dict.get('uploader'),
            'url': info_dict.get('original_url') or info_dict.get('url'),
        }
    return None


def get_urls(base_url: str):
    def check_video(info_dict):
        if not info_dict.get('entries'):
            return [info_dict.get('original_url') or info_dict.get('url')]
        else:
            return [check_video(x) for x in info_dict['entries']]

    def flatten(nested_list):
        for item in nested_list:
            if isinstance(item, list):
                yield from flatten(item)
            else:
                yield item

    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'extract_flat': 'in_playlist',  # Extract only metadata, not the video itself
        **js_runtime_options(),
    }
    attempts = 0
    while True:
        try:
            with YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(base_url, download=False)
                break
        except TransportError:
            attempts += 1
            if attempts >= 3:
                raise
            time.sleep(1)

    return list(flatten(check_video(info_dict)))


def get_number_of_vids_in_playlist(playlist_url: str) -> int:
    return len(get_urls(playlist_url))


def is_valid_yt_dlp_url(base_url: str, max_quality: str = None):
    if max_quality and max_quality not in DOWNLOAD_QUALITY_OPTIONS:
        raise Exception("Invalid max quality specified")

    try:
        urls = get_urls(base_url)
    except DownloadError as e:
        cleaned_error = '.'.join(str(e).split(':')[1:])
        raise Exception(
            f"An error occured while retrieving URLs: {str(cleaned_error)}")
    except Exception as e:
        raise Exception(
            f"An unexpected error occured while retrieving URLs. Please try again.\nError: {str(e)}")

    for url in urls:
        try:
            vid_details = get_single_video_details(url, max_quality)
            if vid_details:
                yield vid_details
            else:
                yield Exception("Video is privated, deleted, or otherwise unavailable.\nIf you know the video is public, try raising your max allowed quality in settings.")
        except DownloadError as e:
            cleaned_error = '.'.join(str(e).split(':')[1:])
            if 'Requested format' in cleaned_error:
                yield Exception("No video found at or below the max allowable quality.\nTry raising your max quality in settings.")
            else:
                yield Exception(
                    f"An error occured while retrieving URLs: {str(cleaned_error)}")
        except Exception as e:
            yield Exception(
                f"An unexpected error occured while retrieving URLs. Please try again.\nError: {str(e)}")


def yt_dlp_version() -> str:
    """Bundled yt-dlp version, for the log (YouTube breakages are usually
    extractor-side and only a newer build fixes them)."""
    try:
        from yt_dlp.version import __version__
        return str(__version__)
    except Exception:
        return "unknown"


# Windows 的经典路径上限（MAX_PATH=260）。yt-dlp 的暂存文件以前是相对 outtmpl
# （写进进程工作目录），路径天然很短；一旦把 outtmpl 指到真正的下载目录，就必须自己
# 给"目录 + 文件名主干 + 扩展名 + yt-dlp 的 .part/.f137 后缀"留出余量，否则失败点
# 会推迟到最后一步 os.rename——那时几 GB 已经下完，用户只看到一个笼统的下载失败。
_MAX_PATH_LENGTH = 259
_DOWNLOAD_NAME_RESERVE = 24
_MIN_DOWNLOAD_STEM = 16


def capped_download_stem(output_location, stem, reserve=_DOWNLOAD_NAME_RESERVE):
    """把下载文件名主干截到 ``output_location`` 下的 MAX_PATH 之内。

    autocomper 传进来的 stem 是标题净化后的结果，长度不受控（长标题 + 深下载
    目录会超 MAX_PATH）。按输出目录的实际长度算预算，而不是拍一个固定长度。
    """
    name = os.path.basename(str(stem or "")) or "download"
    budget = (_MAX_PATH_LENGTH - len(os.path.abspath(str(output_location))) - 1
              - int(reserve))
    budget = max(_MIN_DOWNLOAD_STEM, budget)
    if len(name) <= budget:
        return name
    # 截断后不能再以点/空格结尾：Windows 会静默去掉，名字又变了。
    # 同时必须保持唯一：两个长标题截到同一前缀时，第二个下载会命中第一个已落盘的文件
    # （_finalize_staged_download 的同名分支会接受它）→ 静默用错视频。尾部缀上原始名字
    # 的短哈希：同一个标题每次得到同一个名字，不同标题不会撞（round 48 终检发现）。
    digest = hashlib.sha1(name.encode("utf-8", "replace")).hexdigest()[:8]
    keep = max(1, budget - len(digest) - 1)
    return (name[:keep].rstrip(". ") or "download") + "-" + digest


def _discard_staged_download(path):
    """删掉 yt-dlp 暂存件本体及其 .part/.ytdl 伴生文件（不存在就跳过）。"""
    if not path:
        return
    for candidate in (str(path), f"{path}.part", f"{path}.ytdl"):
        try:
            if os.path.isfile(candidate):
                os.remove(candidate)
        except OSError:
            pass


def _finalize_staged_download(staged, output_file):
    """把 yt-dlp 落盘的暂存件交给最终文件名；搬移失败就清掉暂存件再抛。

    两者路径相同时（outtmpl 已经带目标目录，正常情况）只确认文件真的存在——以前
    ``shutil.move`` 抛的 FileNotFoundError 是"下载其实没产出文件"的唯一信号，
    同路径不再经过 move，必须在这里补上。真的需要搬移时（yt-dlp 按自己的规则改了
    名字）失败后绝不能留下整份暂存件：调用方只会重试，而它在工作目录里谁也找不到。
    """
    same = (os.path.normcase(os.path.abspath(str(staged)))
            == os.path.normcase(os.path.abspath(str(output_file))))
    if same:
        if not os.path.isfile(output_file):
            raise DownloadError(f"download finished but {output_file} is missing")
        return
    try:
        shutil.move(staged, output_file)
    except Exception:
        _discard_staged_download(staged)
        raise


def download_video(url: str, filename: str, output_location: str, max_quality: str, max_speed: int, logger, n_retries: int = 5, browser_cookies: str | None = None, concurrency: int | None = None, chunk_size: int | None = None, allow_parallel: bool = True) -> Tuple[bool, str]:
    logger.reset_total_progress(100)
    os.makedirs(output_location, exist_ok=True)
    # 名字主干在这里统一截短：yt-dlp 现在直接下到 output_location（见 outtmpl），
    # 目录 + 名字 + 扩展名 + yt-dlp 自己的 .part/.f137 后缀必须整体留在 MAX_PATH 内，
    # 否则"下完几 GB 才在搬移/改名那一步失败"。
    stem = capped_download_stem(output_location, filename)

    max_height = convert_quality_str_to_int(max_quality)

    format_str = (
        f'bestvideo[height<={max_height}]+bestaudio/'
        f'bestvideo[height<=720][fps<=60]+bestaudio/'
        f'bestvideo[height<={max_height}]/best[height<={max_height}]'
        if max_quality in DOWNLOAD_QUALITY_OPTIONS
        and max_quality != DOWNLOAD_QUALITY_OPTIONS[0] else _FALLBACK_FORMAT)

    zero_progress_limit = max(1, int(n_retries))
    last_error = None
    verification_retried = False
    # devnull 要显式 UTF-8：yt-dlp 的输出（含视频标题）会写进这个流，用本地
    # 代码页（中文 Windows = GBK、西文 = cp1252）时，标题里只要有一个该代码页
    # 编码不了的字符（cp1252 下的西里尔字母、任何平台的 emoji）就抛
    # UnicodeEncodeError，把下载误报成失败。errors='replace' 保证永不炸。
    with open(os.devnull, 'w', encoding='utf-8', errors='replace') as devnull:
        cookie_sources = _download_cookie_candidates(browser_cookies)
        anonymous_fallback_added = None in cookie_sources
        for cookie_source in cookie_sources:
            ydl_opts = {
                # 暂存目录必须是真正的目标目录：以前是相对路径（落进进程工作目录），
                # 完整下载完再 shutil.move 过去——工作目录不可写或目标名超 MAX_PATH
                # 时搬移失败，几 GB 的完整文件留在原地且只报一个笼统的失败。
                'outtmpl': os.path.join(output_location, f"{stem}.%(ext)s"),
                'quiet': True,
                'logger': logger,
                'progress_hooks': [_cancel_aware_hook(getattr(logger, "hook", None))],
                'ffmpeg_location': FFMPEG_PATH
            }
            ydl_opts.update(_download_transfer_options(
                max(int(n_retries), FULL_DOWNLOAD_YTDLP_RETRIES)))
            ydl_opts.update(_download_ydl_options(cookie_source, url=url))
            if max_speed > 0:
                ydl_opts['limit_rate'] = f"{max_speed}K"
            restarts = 0
            zero_progress = 0
            last_part_bytes = _download_part_bytes(output_location, stem)
            while restarts < FULL_DOWNLOAD_MAX_RESTARTS:
                if restarts > 0:
                    _wait_before_download_retry(restarts)
                    ydl_opts.pop('concurrent_fragment_downloads', None)
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                sys.stdout = devnull
                sys.stderr = devnull

                try:
                    # 解析：先按用户的画质设置，选不出任何格式时才退到 best，
                    # 最后才用站点默认（有些站点没有 height/filesize 元数据）。
                    video_info = None
                    parse_error = None
                    used_format = format_str
                    for candidate in _format_candidates(format_str):
                        if candidate is None:
                            ydl_opts.pop('format', None)
                        else:
                            ydl_opts['format'] = candidate
                        try:
                            with YoutubeDL(ydl_opts) as ydl:
                                video_info = ydl.extract_info(url, download=False)
                            used_format = candidate
                            break
                        except Exception as exc:
                            parse_error = exc
                    if video_info is None:
                        raise parse_error or DownloadError("could not read the source")
                    if used_format != format_str:
                        if format_str != _FALLBACK_FORMAT and max_height:
                            _download_log(logger, (
                                f"Max Quality ({max_height}p) matched no format on "
                                f"this source; using the best available"))
                        else:
                            _download_log(logger, 'Using the site default format')
                    try:
                        estimated = estimate_download_size(video_info)
                    except Exception:
                        estimated = None
                    check_download_space(output_location, estimated)
                    if restarts == 0:
                        log_download_choice(logger, video_info, max_height)
                    parallel = _supports_parallel_fragments(video_info)
                    if parallel and restarts == 0:
                        ydl_opts['concurrent_fragment_downloads'] = _fragment_concurrency(
                            concurrency)
                        _download_log(logger, 'Download resume enabled; parallel fragments enabled')
                    elif restarts > 0 and parallel:
                        _download_log(logger, 'Parallel download failed; retrying sequentially')
                    else:
                        _download_log(logger, 'Download resume enabled; sequential transfer')
                    has_video = any(
                        (fmt.get('vcodec') != 'none' and fmt.get('acodec') != 'none')
                        or (fmt.get('video_ext') != 'none' and fmt.get('audio_ext') != 'none')
                        for fmt in video_info.get('formats', [])
                    ) or (
                        video_info.get('vcodec') and video_info.get('vcodec') != 'none'
                    )
                    if not has_video:
                        return True, None
                    expected_duration = video_info.get('duration')
                    # 并行 Range 传输（Bilibili/YouTube 的整段 https 格式）：yt-dlp
                    # 对这类格式只能单连接，而 B 站按连接限速。失败即回落 yt-dlp。
                    # generic 站点不走这条路：它的临时文件不能跨尝试续传，30 GB 的
                    # 下载在 80% 失败会白下，yt-dlp 的 .part 才能续传。
                    if max_speed and int(max_speed) > 0:
                        _download_log(logger, 'Speed limit is set; using the standard '
                                              'resumable downloader')
                    elif allow_parallel:
                        accelerated = _accelerated_download(
                            stem, output_location, video_info, logger,
                            concurrency=concurrency, chunk_size=chunk_size,
                            max_speed=max_speed)
                        if accelerated:
                            ok, reason = verify_downloaded_media(
                                accelerated, expected_duration, "video")
                            if not ok:
                                _download_log(logger, f"Download check failed: {reason}")
                                _discard_download_output(accelerated, output_location, stem)
                                raise DownloadError(f"download verification failed: {reason}")
                            return True, accelerated
                    with YoutubeDL(ydl_opts) as ydl:
                        info_dict = ydl.extract_info(url, download=True)

                    file_ext = info_dict.get('ext', 'mp4')
                    output_file = os.path.join(output_location, f"{stem}.{file_ext}")
                    # yt-dlp 已按 outtmpl 下到 output_location，正常情况下文件就在最终
                    # 位置；只有它自己额外改了名（filepath 与预期不同）时才搬一次，且
                    # 搬移失败会清掉暂存件（见 _finalize_staged_download）。
                    _finalize_staged_download(
                        str(info_dict.get('filepath') or output_file), output_file)
                    ok, reason = verify_downloaded_media(output_file, expected_duration, "video")
                    if not ok:
                        _download_log(logger, f"Download check failed: {reason}")
                        if not verification_retried:
                            # 完整但偏短/没有音轨：删掉重下一次，绝不让半成品进成片。
                            verification_retried = True
                            _discard_download_output(output_file, output_location, stem)
                            raise DownloadError(f"download verification failed: {reason}")
                        return False, f"download verification failed: {reason}"
                    return True, output_file
                except PauseRequested:
                    raise
                except InterruptedError:
                    # 用户在下载/并行传输中按了 Stop：当成取消向上抛，不要走重试。
                    # 并行 Range 的取消检查也覆盖 Pause，两者从这里分流。
                    if pause_pending():
                        raise PauseRequested("Download paused by user.") from None
                    raise
                except Exception as e:
                    last_error = e
                    restarts += 1
                    current = _download_part_bytes(output_location, stem)
                    if current >= last_part_bytes + FULL_DOWNLOAD_MIN_PROGRESS_BYTES:
                        zero_progress = 0
                        last_part_bytes = current
                        _download_log(
                            logger,
                            f"Retry {restarts}/{FULL_DOWNLOAD_MAX_RESTARTS}: resuming "
                            f"from {current / (1024 ** 2):.1f} MB")
                    else:
                        zero_progress += 1
                    # 同一个坏客户端重试也不会变好：直接跳到匿名候选（见下方 append）。
                    if (cookie_source is not None and _is_youtube_download_url(url)
                            and _youtube_client_regression(e)):
                        break
                    if zero_progress >= zero_progress_limit:
                        _download_log(
                            logger,
                            f"Giving up after {restarts} attempt(s) without progress")
                        break
                    if restarts >= FULL_DOWNLOAD_MAX_RESTARTS:
                        break
                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
            # YouTube：cookie 解析可能给出一个选不出任何视频格式的客户端结果
            # （2026.10.21 起实测：带 Firefox cookies 时只剩图片格式，报
            # "Requested format is not available"）。同一个错误在 resolve 层已经
            # 有匿名回退；下载层也要有，否则 Remote Stream/Audio Cache 能解析、
            # Full Download 却直接失败。匿名也失败时保留最后一次错误。
            if (not anonymous_fallback_added and cookie_source is not None
                    and last_error is not None and _is_youtube_download_url(url)
                    and _youtube_client_regression(last_error)):
                anonymous_fallback_added = True
                cookie_sources.append(None)
                _download_log(
                    logger,
                    "YouTube rejected the cookie-authenticated format list; "
                    "retrying the download without cookies")
    return False, str(last_error) if last_error else "download failed"


def download_audio(url: str, filename: str, output_location: str, max_speed: int, logger, n_retries: int = 5, browser_cookies: str | None = None, concurrency: int | None = None, chunk_size: int | None = None, allow_parallel: bool = True) -> Tuple[bool, str]:
    logger.reset_total_progress(100)

    os.makedirs(output_location, exist_ok=True)
    # 同 download_video：名字主干先按 MAX_PATH 截短，yt-dlp 直接下到目标目录。
    stem = capped_download_stem(output_location, filename)
    last_error = None
    zero_progress_limit = max(1, int(n_retries))
    verification_retried = False
    # 同 download_video：devnull 显式 UTF-8 + replace，标题含本地代码页编不了的
    # 字符时不能让 yt-dlp 的输出把整个下载炸掉。
    with open(os.devnull, 'w', encoding='utf-8', errors='replace') as devnull:
        cookie_sources = _download_cookie_candidates(browser_cookies)
        anonymous_fallback_added = None in cookie_sources
        for cookie_source in cookie_sources:
            ydl_opts = {
                # 同 download_video：outtmpl 落到目标目录，不再是进程工作目录。
                'outtmpl': os.path.join(output_location, f"{stem}.%(ext)s"),
                'format': 'bestaudio/best',
                'noplaylist': True,
                'quiet': True,
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'mp3',
                    'preferredquality': '192',
                }],
                'progress_hooks': [_cancel_aware_hook(getattr(logger, "hook", None))],
                'ffmpeg_location': FFMPEG_PATH
            }
            ydl_opts.update(_download_transfer_options(
                max(int(n_retries), FULL_DOWNLOAD_YTDLP_RETRIES)))
            ydl_opts.update(_download_ydl_options(cookie_source, url=url))
            if max_speed > 0:
                ydl_opts['limit_rate'] = f"{max_speed}K"
            restarts = 0
            zero_progress = 0
            last_part_bytes = _download_part_bytes(output_location, stem)
            while restarts < FULL_DOWNLOAD_MAX_RESTARTS:
                if restarts > 0:
                    _wait_before_download_retry(restarts)
                    ydl_opts.pop('concurrent_fragment_downloads', None)
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                sys.stdout = devnull
                sys.stderr = devnull

                try:
                    with YoutubeDL(ydl_opts) as ydl:
                        metadata = ydl.extract_info(url, download=False)
                        try:
                            estimated = estimate_download_size(metadata)
                        except Exception:
                            estimated = None
                        check_download_space(output_location, estimated)
                        if restarts == 0:
                            log_download_choice(logger, metadata, None)
                        parallel = _supports_parallel_fragments(metadata)
                        if parallel and restarts == 0:
                            ydl_opts['concurrent_fragment_downloads'] = _fragment_concurrency(
                                concurrency)
                            _download_log(logger, 'Download resume enabled; parallel fragments enabled')
                        elif restarts > 0:
                            _download_log(logger, 'Parallel download failed; retrying sequentially')
                        else:
                            _download_log(logger, 'Download resume enabled; sequential transfer')
                        expected_duration = metadata.get('duration')
                        if max_speed and int(max_speed) > 0:
                            _download_log(logger, 'Speed limit is set; using the standard '
                                                  'resumable downloader')
                        elif allow_parallel:
                            accelerated = _accelerated_audio_download(
                                stem, output_location, metadata, logger, ydl_opts,
                                concurrency=concurrency, chunk_size=chunk_size,
                                max_speed=max_speed)
                            if accelerated:
                                ok, reason = verify_downloaded_media(
                                    accelerated, expected_duration, "audio")
                                if not ok:
                                    _download_log(logger, f"Download check failed: {reason}")
                                    _discard_download_output(accelerated, output_location, stem)
                                    raise DownloadError(
                                        f"download verification failed: {reason}")
                                return True, accelerated
                        info_dict = ydl.extract_info(url, download=True)
                        file_ext = ydl.params['postprocessors'][0].get(
                            'preferredcodec', info_dict.get('ext', 'mp3'))
                        output_file = os.path.join(output_location, f"{stem}.{file_ext}")
                        _finalize_staged_download(
                            str(info_dict.get('filepath') or output_file), output_file)
                        ok, reason = verify_downloaded_media(
                            output_file, expected_duration, "audio")
                        if not ok:
                            _download_log(logger, f"Download check failed: {reason}")
                            if not verification_retried:
                                verification_retried = True
                                _discard_download_output(output_file, output_location, stem)
                                raise DownloadError(
                                    f"download verification failed: {reason}")
                            return False, f"download verification failed: {reason}"
                        return True, output_file
                except PauseRequested:
                    raise
                except InterruptedError:
                    # 同 download_video：下载中的 Stop 是取消，不是失败；暂停则
                    # 保留 .part 等 Resume。
                    if pause_pending():
                        raise PauseRequested("Download paused by user.") from None
                    raise
                except Exception as e:
                    last_error = e
                    restarts += 1
                    current = _download_part_bytes(output_location, stem)
                    if current >= last_part_bytes + FULL_DOWNLOAD_MIN_PROGRESS_BYTES:
                        zero_progress = 0
                        last_part_bytes = current
                        _download_log(
                            logger,
                            f"Retry {restarts}/{FULL_DOWNLOAD_MAX_RESTARTS}: resuming "
                            f"from {current / (1024 ** 2):.1f} MB")
                    else:
                        zero_progress += 1
                    # 同 download_video：坏客户端不重试，直接去匿名候选。
                    if (cookie_source is not None and _is_youtube_download_url(url)
                            and _youtube_client_regression(e)):
                        break
                    if zero_progress >= zero_progress_limit:
                        _download_log(
                            logger,
                            f"Giving up after {restarts} attempt(s) without progress")
                        break
                    if restarts >= FULL_DOWNLOAD_MAX_RESTARTS:
                        break
                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
            if (not anonymous_fallback_added and cookie_source is not None
                    and last_error is not None and _is_youtube_download_url(url)
                    and _youtube_client_regression(last_error)):
                anonymous_fallback_added = True
                cookie_sources.append(None)
                _download_log(
                    logger,
                    "YouTube rejected the cookie-authenticated audio formats; "
                    "retrying the download without cookies")
    return False, str(last_error) if last_error else "download failed"


DOWNLOAD_INDEX_FILENAME = "_autocomper_downloads.json"
_MEDIA_SUFFIXES = (
    ".mp4", ".mkv", ".webm", ".mov", ".flv", ".ts", ".avi", ".m4v",
    ".mp3", ".m4a", ".aac", ".opus", ".flac", ".wav", ".ogg",
)
VIDEO_SUFFIXES = frozenset(
    {".mp4", ".mkv", ".webm", ".mov", ".flv", ".ts", ".avi", ".m4v"})
AUDIO_SUFFIXES = frozenset(
    {".mp3", ".m4a", ".aac", ".opus", ".flac", ".wav", ".ogg"})


def suffixes_for_media_type(media_type) -> frozenset:
    """Suffix set for a MediaUpload type ("video"/"audio"/anything else)."""
    return AUDIO_SUFFIXES if str(media_type).lower() == "audio" else VIDEO_SUFFIXES
_ILLEGAL_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# Windows 保留设备名（不区分大小写，含带扩展名的形式）：CON.mp4 也建不出来
_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def sanitize_download_name(name: str) -> str:
    """Make a title safe as a Windows file name (keeps it recognisable)."""
    cleaned = _ILLEGAL_NAME_CHARS.sub("_", str(name or "")).strip()
    cleaned = cleaned.rstrip(". ")
    if cleaned.casefold() in _RESERVED_NAMES:
        cleaned += "_"
    return cleaned or "download"


def download_index_path(download_dir) -> Path:
    return Path(download_dir) / DOWNLOAD_INDEX_FILENAME


def load_download_index(download_dir) -> dict:
    """Return {"version": 1, "entries": {identity: {...}}} (empty when absent)."""
    path = download_index_path(download_dir)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {"version": 1, "entries": {}}
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        return {"version": 1, "entries": {}}
    data.setdefault("version", 1)
    return data


def save_download_index(download_dir, index) -> None:
    path = download_index_path(download_dir)
    try:
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except OSError:
        # 索引只是"省一次下载"的优化，写不进去不能影响下载本身
        pass


def lookup_downloaded_file(download_dir, identity, media_type=None) -> Optional[str]:
    """Path of an already-downloaded file for this source identity, if present.

    ``media_type`` ("video"/"audio") must match the recorded entry: audio and
    video mode share one download folder, and an audio-only file must never be
    reused as a video input (or vice versa).
    """
    if not identity:
        return None
    index = load_download_index(download_dir)
    entry = (index.get("entries") or {}).get(str(identity))
    if not isinstance(entry, dict):
        return None
    name = str(entry.get("file") or "")
    if not name:
        return None
    recorded_type = str(entry.get("media_type") or "").lower()
    if media_type and recorded_type and recorded_type != str(media_type).lower():
        return None
    suffix = os.path.splitext(name)[1].casefold()
    if media_type and suffix and suffix not in suffixes_for_media_type(media_type):
        return None
    candidate = Path(download_dir) / name
    if candidate.is_file():
        return str(candidate)
    return None


def register_download(download_dir, identity, filename, media_type=None,
                      **metadata) -> None:
    """Record identity -> file so the same source is never downloaded twice."""
    if not identity:
        return
    index = load_download_index(download_dir)
    entry = {"file": os.path.basename(str(filename))}
    if media_type:
        entry["media_type"] = str(media_type).lower()
    entry.update({key: value for key, value in metadata.items()
                  if value is not None})
    index.setdefault("entries", {})[str(identity)] = entry
    save_download_index(download_dir, index)


def media_file_for_stem(download_dir, stem: str, media_type=None) -> Optional[str]:
    """Existing media file whose name is exactly ``stem`` (any media suffix).

    ``media_type`` narrows the accepted suffixes so a video download is not
    blocked by (or mistaken for) an audio file with the same stem.
    """
    try:
        names = os.listdir(download_dir)
    except OSError:
        return None
    allowed = suffixes_for_media_type(media_type) if media_type else _MEDIA_SUFFIXES
    wanted = str(stem).casefold()
    for name in names:
        path = Path(download_dir) / name
        if not path.is_file() or path.stem.casefold() != wanted:
            continue
        if path.suffix.casefold() in allowed:
            return str(path)
    return None


def unique_download_stem(download_dir, title: str) -> str:
    """Free stem for a new download: ``title``, then ``title (2)``, ``title (3)``…

    Uploaders often reuse an identical title for different videos, so a name
    clash must never mean "the same file": identity is tracked separately by
    the download index, and a clash with a *different* source gets the Windows
    style `` (n)`` suffix instead of overwriting or silently reusing.
    """
    base = sanitize_download_name(title)
    index = load_download_index(download_dir)
    entries = index.get("entries") or {}
    if media_file_for_stem(download_dir, base) is None:
        return base
    # 索引里的文件名要按"去扩展名的 stem"比较：索引存的是 "Title.mp4"，
    # 直接拿它跟候选 stem 比会永远不相等（曾经的死判断）。
    taken = {os.path.splitext(str(item.get("file") or ""))[0].casefold()
             for item in entries.values() if isinstance(item, dict)}
    suffix = 2
    while suffix < 1000:
        candidate = f"{base} ({suffix})"
        if (media_file_for_stem(download_dir, candidate) is None
                and candidate.casefold() not in taken):
            return candidate
        suffix += 1
    return f"{base} ({os.getpid()})"


class MediaUpload:
    def __init__(self, path: str, type: Literal['video', 'audio'], is_url: bool = False,
                 url: Optional[str] = None, source: Any = None):
        self.path = path
        self.type = type
        self.is_url = is_url
        self.url = url
        self.source = source

    def get_path(self) -> str:
        return self.path

    def set_path(self, path: str):
        self.path = path

    def get_type(self) -> Literal['video', 'audio']:
        return self.type

    def set_type(self, type: Literal['video', 'audio']):
        self.type = type

    def get_is_url(self) -> bool:
        return self.is_url

    def set_is_url(self, is_url: bool):
        self.is_url = is_url

    def get_url(self) -> Optional[str]:
        return self.url

    def get_source(self) -> Any:
        return self.source

    def set_source(self, source: Any):
        self.source = source
