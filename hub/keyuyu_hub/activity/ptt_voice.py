"""主屏全局热键按住说话（Push-to-Talk）USB 麦克风语音互动引擎。

原理：
- 通过系统自带 `libX11.so.6` (`XQueryKeymap`) 轮询指定热键（默认 `F9`）的按下与松开，
  零第三方键鼠钩子依赖、绝不抢占其他窗口焦点、不与 KDE 快捷键冲突；
- 按住 `F9`：调用本机 `arecord` 录制 16kHz 单声道 WAV，同时点亮 ESP32-S3 星云紫提示灯、
  并在竖屏副屏展示「正在听你说话…」动态提示；
- 松开 `F9`：音频直传本机 Tesla T10 Paraformer ASR → 刻鱼鱼心智（复用 DSH 模型）→
  Tesla T10 刻鱼鱼 GPT-SoVITS 合成语音，在副屏同步张嘴回应。
"""
from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..config import ConfigManager
from ..event_bus import EventBus
from .wake_word import detect_usb_mic_target

log = logging.getLogger("keyuyu.ptt")

# 常用功能键 X11 KeySym 映射（无需依赖 xlib Python 包）
KEYSYM_MAP: dict[str, int] = {
    "F8": 0xFFC5,
    "F9": 0xFFC6,
    "F10": 0xFFC7,
    "F11": 0xFFC8,
    "F12": 0xFFC9,
    "Scroll_Lock": 0xFF14,
    "Pause": 0xFF13,
}


class _X11KeyPoller:
    def __init__(self, key_name: str = "F9") -> None:
        self.key_name = key_name
        self._x11 = None
        self._dpy = None
        self._keycode = 0
        self.available = False
        if not os.environ.get("DISPLAY"):
            return
        try:
            self._x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
            self._x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            self._x11.XOpenDisplay.restype = ctypes.c_void_p
            self._x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            self._x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            self._x11.XKeysymToKeycode.restype = ctypes.c_ubyte
            self._x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self._dpy = self._x11.XOpenDisplay(None)
            if not self._dpy:
                return
            keysym = KEYSYM_MAP.get(key_name, KEYSYM_MAP["F9"])
            kc = int(self._x11.XKeysymToKeycode(self._dpy, keysym))
            if kc > 0:
                self._keycode = kc
                self.available = True
        except Exception as exc:
            log.debug("X11 PTT 初始化降级: %s", exc)

    def is_pressed(self) -> bool:
        if not self.available or not self._dpy or self._keycode <= 0:
            return False
        buf = (ctypes.c_char * 32)()
        self._x11.XQueryKeymap(self._dpy, buf)  # type: ignore[union-attr]
        byte_idx = self._keycode // 8
        bit_mask = 1 << (self._keycode % 8)
        return bool(buf[byte_idx][0] & bit_mask)

    def close(self) -> None:
        if self._dpy and self._x11:
            try:
                self._x11.XCloseDisplay(self._dpy)
            except Exception:
                pass
            self._dpy = None
            self.available = False


class PushToTalkService:
    def __init__(
        self,
        *,
        config: ConfigManager,
        bus: EventBus,
        transcribe_fn: Callable[[Path], Awaitable[str]],
        chat_fn: Callable[[str], Awaitable[dict[str, Any]]],
        led_notify_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.transcribe_fn = transcribe_fn
        self.chat_fn = chat_fn
        self.led_notify_fn = led_notify_fn

        self.key_name = str(config.get("pet", "ptt_key", "F9") or "F9")
        self._poller: _X11KeyPoller | None = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._recording_proc: subprocess.Popen[Any] | None = None
        self._wav_path: Path | None = None
        self._started_at: float = 0.0
        self._busy = False

    def start(self) -> None:
        if self._running or not self.config.get("pet", "ptt_enabled", True):
            return
        self._poller = _X11KeyPoller(self.key_name)
        if not self._poller.available:
            log.info("全局按住说话未启用（无 X11 DISPLAY 或键码不可用）")
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="keyuyu-ptt")
        log.info("全局按住说话已就绪：在主屏任意窗口按住 [%s] 即可直接跟刻鱼鱼语音对话", self.key_name)

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._abort_recording()
        if self._poller:
            self._poller.close()

    def is_active(self) -> bool:
        return self._busy or (self._recording_proc is not None and self._recording_proc.poll() is None)

    def _start_recording(self) -> None:
        self._wav_path = self.config.data_dir / "tmp" / f"ptt-{int(time.time() * 1000)}.wav"
        self._started_at = time.monotonic()
        if shutil.which("pw-record"):
            cmd = [
                "pw-record",
                "-P", '{ node.name = "keyuyu-ptt-mic" application.name = "keyuyu-ptt-mic" }',
                "--rate", "16000",
                "--channels", "1",
                "--format", "s16",
            ]
            target = detect_usb_mic_target()
            if target:
                cmd.extend(["--target", target])
            cmd.append(str(self._wav_path))
        else:
            cmd = ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", str(self._wav_path)]
        self._recording_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _abort_recording(self) -> None:
        if self._recording_proc is not None and self._recording_proc.poll() is None:
            self._recording_proc.terminate()
            try:
                self._recording_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._recording_proc.kill()
        self._recording_proc = None

    async def _finish_and_reply(self, wav_path: Path, dur_s: float) -> None:
        self._busy = True
        try:
            if dur_s < 0.35 or not wav_path.is_file() or wav_path.stat().st_size < 4000:
                await self.bus.publish("pet.voice_state", {"state": "idle", "key": self.key_name})
                if self.led_notify_fn:
                    self.led_notify_fn("clear")
                return

            await self.bus.publish("pet.voice_state", {"state": "thinking", "key": self.key_name})
            if self.led_notify_fn:
                self.led_notify_fn("thinking")

            text = await self.transcribe_fn(wav_path)
            if not text.strip():
                await self.bus.publish("pet.voice_state", {"state": "idle", "key": self.key_name})
                return

            await self.bus.publish("pet.voice_state", {"state": "speaking", "transcript": text, "key": self.key_name})
            await self.chat_fn(text)
        except Exception as exc:
            log.warning("全局按住说话处理失败: %s", exc)
            await self.bus.publish("pet.speak", {
                "track": "fast",
                "text": f"没听清，语音转写出了点状况（{str(exc)[:40]}）。",
                "expression": "惊讶",
                "motion": "Shake",
                "audio_url": "",
            })
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass
            if self.led_notify_fn:
                self.led_notify_fn("clear")
            await self.bus.publish("pet.voice_state", {"state": "idle", "key": self.key_name})
            self._busy = False

    async def _loop(self) -> None:
        was_down = False
        while self._running and self._poller is not None:
            try:
                down = self._poller.is_pressed()
                if down and not was_down and not self._busy:
                    self._start_recording()
                    if self.led_notify_fn:
                        self.led_notify_fn("listening")
                    await self.bus.publish("pet.voice_state", {"state": "listening", "key": self.key_name, "barge_in": True})
                elif not down and was_down and self._recording_proc is not None:
                    dur_s = time.monotonic() - self._started_at
                    wav = self._wav_path
                    self._abort_recording()
                    if wav is not None:
                        asyncio.create_task(self._finish_and_reply(wav, dur_s))
                was_down = down
            except Exception as exc:
                log.debug("PTT 轮询异常: %s", exc)
            await asyncio.sleep(0.045)
