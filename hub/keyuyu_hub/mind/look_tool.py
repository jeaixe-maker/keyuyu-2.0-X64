"""显式按需触发的「刻鱼鱼，你看这个」视觉工具（绝不后台偷拍，仅在主人明确口令时抓这一帧）。

支持两种触发：
- `"screen"`：「看看屏幕」「看我屏幕」「帮我看看这个报错」「看看代码」→ 仅截取主屏 1920×1080 一帧，用完即删；
- `"camera"`：「看镜头」「看我手里」「你看这个」「看看我」→ 仅抓取主摄/A200 当前一帧高清原图（内存编码，不落盘）。
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("keyuyu.look")

_SCREEN_TRIGGERS: tuple[str, ...] = (
    "看屏幕", "看看屏幕", "看下屏幕", "看我屏幕", "屏幕上是", "屏幕上写",
    "看看这个报错", "看下报错", "看看报错", "帮我看看代码", "看下代码", "你看屏幕",
)

_CAMERA_TRIGGERS: tuple[str, ...] = (
    "看镜头", "看摄像头", "看我手里", "手里拿", "你看这个", "帮我看看这个",
    "看看我手里", "我拿着", "我穿的", "看看我今天",
)


def detect_look_intent(text: str) -> str:
    """仅当用户显式发出「看屏/看镜头」口令时返回 'screen' | 'camera'，否则返回 ''。"""
    t = (text or "").strip()
    if not t:
        return ""
    if any(k in t for k in _SCREEN_TRIGGERS):
        return "screen"
    if any(k in t for k in _CAMERA_TRIGGERS):
        return "camera"
    return ""


async def capture_primary_screen_jpeg(tmp_dir: Path) -> bytes | None:
    """仅截取主屏（1920x1080 @ 0,0）单帧并缩放至 1280px 宽 JPEG，读完立即删除临时文件。"""
    display = os.environ.get("DISPLAY", ":0")
    tmp_path = tmp_dir / f"look-screen-{int(time.time() * 1000)}.jpg"
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "x11grab", "-video_size", "1920x1080", "-i", f"{display}.0+0,0",
        "-frames:v", "1", "-vf", "scale=1280:-1", "-q:v", "4",
        str(tmp_path),
    ]
    try:
        res = await asyncio.to_thread(
            subprocess.run, cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=5.0
        )
        if res.returncode == 0 and tmp_path.is_file():
            return tmp_path.read_bytes()
        log.debug("主屏单帧抓取失败: %s", res.stderr.decode("utf-8", errors="replace")[:160])
    except Exception as exc:
        log.debug("主屏抓取异常: %s", exc)
    finally:
        tmp_path.unlink(missing_ok=True)
    return None


async def capture_camera_jpeg(vision_provider: Any) -> bytes | None:
    """从视觉 Provider 抓取当前一帧无标注高清原图 JPEG（纯内存，不落盘）。"""
    if vision_provider is None or not hasattr(vision_provider, "get_latest_camera_jpeg"):
        return None
    res = await asyncio.to_thread(vision_provider.get_latest_camera_jpeg)
    if isinstance(res, tuple):
        return res[0]
    return res


def encode_jpeg_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
