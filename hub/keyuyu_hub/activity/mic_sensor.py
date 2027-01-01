"""PipeWire / ALSA 麦克风占用检测器（精准判断主人是否在开会/语音通话）。

会主动忽略刻鱼鱼自身的 `keyuyu-wake-mic` / `keyuyu-ptt-mic` 录音流，避免唤醒监听误触发开会免打扰。
"""
from __future__ import annotations

import asyncio
import glob
import re

_SELF_STREAM_MARKERS = ("keyuyu-wake-mic", "keyuyu-ptt-mic")
_STREAM_HEADER_RE = re.compile(r"^\s*\d+\.\s+(.+?)\s*$")


def parse_wpctl_external_mic_active(text: str) -> bool:
    """解析 `wpctl status` 输出，判断是否存在非刻鱼鱼自身的活跃音频采集流。"""
    in_streams = False
    current_stream = ""
    for line in text.splitlines():
        if "Streams:" in line:
            in_streams = True
            current_stream = ""
            continue
        if not in_streams:
            continue
        stripped = line.strip()
        if stripped == "" or line.startswith("Video") or line.startswith("Settings"):
            break
        # 端口行包含 `<` 或 `>`，或缩进更深（>=10 空格）
        if "<" in line or ">" in line:
            if "<" in line and "[active]" in line:
                if not any(m in current_stream for m in _SELF_STREAM_MARKERS):
                    return True
            continue
        m = _STREAM_HEADER_RE.match(line)
        if m and (len(line) - len(line.lstrip(" "))) <= 10:
            current_stream = m.group(1).strip()
    return False


class MicSensor:
    async def is_mic_active(self) -> bool:
        # 1. 优先检查 PipeWire Streams 是否有非刻鱼鱼自身的活跃音频采集流
        wpctl_ok = False
        try:
            proc = await asyncio.create_subprocess_exec(
                "wpctl",
                "status",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=1.0)
            if proc.returncode == 0:
                wpctl_ok = True
                text = out.decode("utf-8", errors="replace")
                if parse_wpctl_external_mic_active(text):
                    return True
        except Exception:
            pass

        if wpctl_ok:
            return False

        # 2. 仅当 PipeWire CLI 不可用时，兜底检查 ALSA capture 硬件状态
        for path in glob.glob("/proc/asound/card*/pcm*c/sub*/status"):
            try:
                with open(path, encoding="utf-8", errors="ignore") as f:
                    if "state: RUNNING" in f.read():
                        return True
            except OSError:
                continue
        return False
