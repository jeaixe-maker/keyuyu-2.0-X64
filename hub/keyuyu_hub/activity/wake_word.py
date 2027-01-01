"""免按键中文关键词唤醒引擎（USB 麦自适应 VAD + 本地 Tesla T10 Paraformer ASR）。

设计特点：
1. **零额外模型依赖**：平时仅在 CPU 以极低占用运行 16kHz PCM 自适应底噪门控 VAD（0 GPU 占用），
   只在检测到主人真正开口并停顿 ~0.7s 后，才把该段短语音送往本机 Tesla T10 Paraformer（~100ms）；
2. **双模式自然交互**：
   - 一句直达：「刻鱼鱼，今天 B 站有什么新视频？」→ 剥离唤醒词后直接进入刻鱼鱼心智回答；
   - 先唤后说：只喊「刻鱼鱼」或「刻鱼鱼」→ 亮星云紫灯、快轨应答，同时开启 12 秒免重复唤醒连续对话窗口；
3. **防回声自触发 & 开会避让**：
   - 订阅 `pet.speak` 事件，刻鱼鱼自己说话期间及随后 0.9s 自动静音监听，绝不自己唤醒自己；
   - 检测到外部应用占麦（开会/语音通话）或按住 F9 时自动暂停，不抢麦不打扰；
4. **PipeWire 原生共享采集**：
   - 自动发现 USB 麦克风 PipeWire 节点并使用独立流名 `keyuyu-wake-mic`（已被 MicSensor 豁免）。
"""
from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np

from ..config import ConfigManager
from ..event_bus import Event, EventBus

log = logging.getLogger("keyuyu.wake")

DEFAULT_WAKE_KEYWORDS: tuple[str, ...] = ("刻鱼鱼", "小鱼", "鱼鱼")

# 针对 Paraformer-zh 中文语音识别常见同音字的容错映射表
HOMOPHONE_ALIASES: dict[str, tuple[str, ...]] = {
    "刻鱼鱼": ("刻鱼鱼", "可鱼鱼", "科鱼鱼", "克鱼鱼", "刻雨雨", "刻玉玉", "客鱼鱼", "刻余余", "柯鱼鱼", "刻于于"),
    "小鱼": ("小鱼", "小雨", "小羽", "小玉"),
    "鱼鱼": ("鱼鱼", "雨雨", "玉玉"),
}

_STOP_FOLLOWUP_WORDS: tuple[str, ...] = ("好了", "没事了", "先忙吧", "拜拜", "再见", "闭嘴", "安静", "退下", "不用了")
_LEAD_FILLER_RE = re.compile(r"^[啊哎唉喂嘿哈嗯哦诶你好小请,\s，。！？!?.]+")
_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’~～·\-]+")


def detect_usb_mic_target() -> str | None:
    """从 PipeWire (`wpctl status` + `wpctl inspect`) 自动发现 USB 麦克风 node.name。"""
    if not shutil.which("wpctl"):
        return None
    try:
        status = subprocess.check_output(["wpctl", "status"], text=True, timeout=2.0)
    except Exception:
        return None

    in_audio = False
    in_sources = False
    usb_source_id: str | None = None
    default_source_id: str | None = None
    for line in status.splitlines():
        if line.startswith("Audio"):
            in_audio = True
            continue
        if in_audio and line.startswith("Video"):
            break
        if not in_audio:
            continue
        if "Sources:" in line:
            in_sources = True
            continue
        if in_sources and ("Source endpoints:" in line or "Streams:" in line):
            in_sources = False
            continue
        if in_sources:
            m = re.search(r"(\*)?\s*(\d+)\.\s+(.+)", line)
            if not m:
                continue
            is_def, sid, desc = bool(m.group(1)), m.group(2), m.group(3)
            if is_def:
                default_source_id = sid
            low = desc.lower()
            if any(k in low for k in ("usb", "mic", "timesintelli", "array", "fifine", "blue", "rode")):
                usb_source_id = sid
                break

    target_id = usb_source_id or default_source_id
    if not target_id:
        return None
    try:
        insp = subprocess.check_output(["wpctl", "inspect", target_id], text=True, timeout=2.0)
        m = re.search(r'node\.name\s*=\s*"([^"]+)"', insp)
        if m:
            return m.group(1)
    except Exception:
        return None
    return None


def match_wake_word(transcript: str, keywords: list[str] | tuple[str, ...]) -> tuple[bool, str, str]:
    """检测转写文本中是否命中唤醒词。

    返回 `(matched, matched_keyword, remainder_command)`：
    - 若句子仅为唤醒词（如「刻鱼鱼」），`remainder_command == ""`；
    - 若为一句话唤醒加指令（如「嘿刻鱼鱼，帮我总结一下B站」），`remainder_command` 为剥离唤醒词后的指令。
    """
    raw = (transcript or "").strip()
    if not raw:
        return False, "", ""

    # 展开同音别名，按长度降序优先匹配更长词（如优先匹配「刻鱼鱼」再匹配「刻鱼鱼」）
    candidates: list[tuple[str, str]] = []
    for kw in keywords:
        kw_clean = kw.strip()
        if not kw_clean:
            continue
        aliases = HOMOPHONE_ALIASES.get(kw_clean, (kw_clean,))
        for alias in aliases:
            candidates.append((alias, kw_clean))
        if kw_clean not in aliases:
            candidates.append((kw_clean, kw_clean))
    candidates.sort(key=lambda pair: len(pair[0]), reverse=True)

    # 先在原文中定位（保留标点切分），再尝试去标点后匹配
    for alias, canonical in candidates:
        idx = raw.find(alias)
        if idx != -1:
            after = raw[idx + len(alias) :].strip()
            after = re.sub(r"^[，,。！？!?.、\s:：]+", "", after).strip()
            before = _LEAD_FILLER_RE.sub("", raw[:idx]).strip()
            # 唤醒词在前部（常见情况）直接取后半句；若在句尾（如「帮我看看，刻鱼鱼」）则取前半句
            remainder = after if after else (before if len(before) >= 2 else "")
            return True, canonical, remainder

    compact = _PUNCT_RE.sub("", raw)
    for alias, canonical in candidates:
        idx = compact.find(alias)
        if idx != -1:
            after = compact[idx + len(alias) :].strip()
            before = _LEAD_FILLER_RE.sub("", compact[:idx]).strip()
            remainder = after if after else (before if len(before) >= 2 else "")
            return True, canonical, remainder

    return False, "", ""


def _write_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _estimate_wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            if sr > 0:
                return frames / float(sr)
    except Exception:
        pass
    return None


class WakeWordService:
    """后台 USB 麦克风自适应 VAD + 本地 Paraformer 中文唤醒词服务。"""

    def __init__(
        self,
        *,
        config: ConfigManager,
        bus: EventBus,
        transcribe_fn: Callable[[Path], Awaitable[str]],
        chat_fn: Callable[[str], Awaitable[dict[str, Any]]],
        wake_ack_fn: Callable[[], Awaitable[Any]] | None = None,
        get_activity: Callable[[], dict[str, Any]] | None = None,
        is_ptt_busy: Callable[[], bool] | None = None,
        is_visitor_locked: Callable[[], bool] | None = None,
        voiceprint_verify_fn: Callable[[Path], dict[str, Any]] | None = None,
        on_owner_voice_fn: Callable[[], None] | None = None,
        on_visitor_voice_fn: Callable[[], Awaitable[Any]] | None = None,
        led_notify_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.transcribe_fn = transcribe_fn
        self.chat_fn = chat_fn
        self.wake_ack_fn = wake_ack_fn
        self.get_activity = get_activity
        self.is_ptt_busy = is_ptt_busy
        self.is_visitor_locked = is_visitor_locked
        self.voiceprint_verify_fn = voiceprint_verify_fn
        self.on_owner_voice_fn = on_owner_voice_fn
        self.on_visitor_voice_fn = on_visitor_voice_fn
        self.led_notify_fn = led_notify_fn
        self._ext_paused: bool = False

        self.enabled: bool = bool(config.get("pet", "wake_enabled", True))
        raw_kws = config.get("pet", "wake_keywords", list(DEFAULT_WAKE_KEYWORDS))
        self.keywords: list[str] = [str(k).strip() for k in (raw_kws or DEFAULT_WAKE_KEYWORDS) if str(k).strip()] or list(DEFAULT_WAKE_KEYWORDS)
        self.rms_threshold: float = float(config.get("pet", "wake_rms_threshold", 95.0))
        self.followup_sec: float = float(config.get("pet", "wake_followup_sec", 12.0))

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_ev = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._unsub_speak: Callable[[], None] | None = None

        self._running = False
        self._busy = False
        self._mic_target: str | None = None
        self._live_rms: float = 0.0
        self._noise_floor: float = 15.0
        self._muted_until: float = 0.0
        self._followup_until: float = 0.0
        self._last_transcript: str = ""
        self._last_matched: str = ""
        self._error: str = ""
        self._uttr_queue: asyncio.Queue[bytes] | None = None
        self._consumer_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._running:
            return
        if not shutil.which("pw-record"):
            self._error = "未找到 pw-record，无法启用免按键关键词唤醒"
            log.warning(self._error)
            return
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        self._running = True
        self._stop_ev.clear()
        self._uttr_queue = asyncio.Queue(maxsize=4)
        self._unsub_speak = self.bus.subscribe_handler("pet.speak", self._on_pet_speak)
        self._unsub_stop = self.bus.subscribe_handler("pet.stop_audio", self._on_stop_audio)

        if self._loop is not None:
            self._consumer_task = self._loop.create_task(self._consume_loop(), name="keyuyu-wake-consumer")
        self._thread = threading.Thread(target=self._capture_loop, name="keyuyu-wake-vad", daemon=True)
        self._thread.start()
        log.info("关键词唤醒服务已启动（enabled=%s, keywords=%s, threshold=%.0f）", self.enabled, self.keywords, self.rms_threshold)

    async def stop(self) -> None:
        self._running = False
        self._stop_ev.set()
        if self._unsub_speak:
            self._unsub_speak()
            self._unsub_speak = None
        if getattr(self, "_unsub_stop", None):
            self._unsub_stop()
            self._unsub_stop = None
        self._kill_proc()
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
            self._consumer_task = None
        if self._thread and self._thread.is_alive():
            await asyncio.to_thread(self._thread.join, 2.0)

    def _kill_proc(self) -> None:
        p = self._proc
        self._proc = None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def set_options(
        self,
        *,
        enabled: bool | None = None,
        keywords: list[str] | None = None,
        rms_threshold: float | None = None,
        followup_sec: float | None = None,
    ) -> dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._followup_until = 0.0
                self._kill_proc()
        if keywords is not None:
            cleaned = [str(k).strip() for k in keywords if str(k).strip()]
            if cleaned:
                self.keywords = cleaned
        if rms_threshold is not None:
            self.rms_threshold = max(25.0, min(1500.0, float(rms_threshold)))
        if followup_sec is not None:
            self.followup_sec = max(4.0, min(30.0, float(followup_sec)))
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        followup_rem = max(0.0, round(self._followup_until - now, 1))
        return {
            "enabled": self.enabled,
            "running": self._running,
            "listening": self._running and self.enabled and (self._proc is not None and self._proc.poll() is None),
            "awake": followup_rem > 0.0,
            "followup_remaining_s": followup_rem,
            "keywords": list(self.keywords),
            "rms_threshold": round(self.rms_threshold, 1),
            "live_rms": round(self._live_rms, 1),
            "noise_floor": round(self._noise_floor, 1),
            "mic_target": self._mic_target or "default",
            "muted_by_echo": now < self._muted_until,
            "last_transcript": self._last_transcript,
            "last_matched": self._last_matched,
            "error": self._error,
        }

    async def _on_stop_audio(self, _ev: Event) -> None:
        """语音被打断或手动静音时，立即解除防回声静默保护，随时接听下一句。"""
        self._muted_until = 0.0

    async def _on_pet_speak(self, ev: Event) -> None:
        """刻鱼鱼自己开口说话期间，自动开启防回声静默保护，绝不自己唤醒自己。"""
        text = str(ev.data.get("text") or "")
        audio_url = str(ev.data.get("audio_url") or "")
        dur = 0.0
        if audio_url.startswith("/assets/"):
            p = self.config.assets_dir / audio_url[len("/assets/"):]
            dur = _estimate_wav_duration(p) or 0.0
        elif audio_url.startswith("/api/audio/"):
            p = self.config.data_dir / "audio" / audio_url[len("/api/audio/"):]
            dur = _estimate_wav_duration(p) or 0.0
        if dur <= 0.1:
            dur = max(2.2, min(14.0, len(text) * 0.24 + 1.6))
        # 加 1.1s 尾音余振保护
        mute_until = time.monotonic() + dur + 1.1
        if mute_until > self._muted_until:
            self._muted_until = mute_until
        # 如果已经在连续对话模式里，从她说完话开始重新计算 12s 追问窗口
        if self._followup_until > time.monotonic():
            self._followup_until = max(self._followup_until, mute_until + self.followup_sec)

    def _should_pause_capture(self) -> bool:
        if not self.enabled or self._busy or self._ext_paused:
            return True
        if time.monotonic() < self._muted_until:
            return True
        if self.is_ptt_busy and self.is_ptt_busy():
            return True
        # 若已录入声纹且开启声纹校验，允许先收音通过声纹判断是不是主人背身说话；否则按视觉访客锁暂停
        if self.voiceprint_verify_fn is None and self.is_visitor_locked and self.is_visitor_locked():
            return True
        if self.get_activity:
            act = self.get_activity()
            if act.get("mic_active"):
                return True
        return False

    def _spawn_pw_record(self) -> subprocess.Popen[bytes] | None:
        self._mic_target = detect_usb_mic_target()
        cmd = [
            "pw-record",
            "-P", '{ node.name = "keyuyu-wake-mic" application.name = "keyuyu-wake-mic" }',
            "--rate", "16000",
            "--channels", "1",
            "--format", "s16",
            "--latency", "50ms",
        ]
        if self._mic_target:
            cmd.extend(["--target", self._mic_target])
        cmd.append("-")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._proc = proc
            self._error = ""
            return proc
        except Exception as exc:
            self._error = f"无法启动麦克风采集: {exc}"
            log.warning(self._error)
            return None

    def _enqueue_utterance(self, pcm: bytes) -> None:
        if self._loop is None or self._loop.is_closed() or self._uttr_queue is None:
            return

        def _put() -> None:
            assert self._uttr_queue is not None
            if self._uttr_queue.full():
                try:
                    self._uttr_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._uttr_queue.put_nowait(pcm)
            except asyncio.QueueFull:
                pass

        self._loop.call_soon_threadsafe(_put)

    def _capture_loop(self) -> None:
        """16kHz 单声道 100ms 帧流式能量门控 VAD 线程（极低 CPU 占用）。"""
        chunk_bytes = 3200  # 100ms * 16000Hz * 2bytes
        pre_roll: deque[bytes] = deque(maxlen=4)  # 保留开口前 400ms，防止切掉第一个字
        recording: list[bytes] = []
        in_speech = False
        speech_onset = 0
        silence_chunks = 0
        peak_max = 0

        while not self._stop_ev.is_set():
            if not self.enabled:
                self._kill_proc()
                self._live_rms = 0.0
                self._stop_ev.wait(0.4)
                continue

            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdout is None:
                proc = self._spawn_pw_record()
                if proc is None or proc.stdout is None:
                    self._stop_ev.wait(3.0)
                    continue

            chunk = proc.stdout.read(chunk_bytes)
            if not chunk or len(chunk) < chunk_bytes:
                self._kill_proc()
                self._stop_ev.wait(1.0)
                continue

            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(arr * arr)))
            peak = int(np.max(np.abs(arr)))
            self._live_rms = rms

            if self._should_pause_capture():
                if in_speech:
                    in_speech = False
                    recording.clear()
                    speech_onset = 0
                    silence_chunks = 0
                    peak_max = 0
                pre_roll.clear()
                continue

            # 自适应底噪平滑更新（仅在非说话且有底噪时更新，兼容硬件静噪归零麦）
            if not in_speech and rms < self.rms_threshold * 1.4:
                self._noise_floor = self._noise_floor * 0.94 + rms * 0.06

            trig_thres = max(self.rms_threshold, self._noise_floor * 2.8)
            keep_thres = trig_thres * 0.65

            if not in_speech:
                pre_roll.append(chunk)
                if rms >= trig_thres:
                    speech_onset += 1
                    peak_max = max(peak_max, peak)
                    # 连续 2 帧（200ms）超过门限才开录，过滤单次键盘敲击或鼠标点击
                    if speech_onset >= 2:
                        in_speech = True
                        recording = list(pre_roll)
                        silence_chunks = 0
                else:
                    speech_onset = 0
                    peak_max = 0
            else:
                recording.append(chunk)
                peak_max = max(peak_max, peak)
                if rms < keep_thres:
                    silence_chunks += 1
                else:
                    silence_chunks = 0

                # 停顿 >= 0.7s 或最长 8s 切段送本地 Paraformer 识别
                if silence_chunks >= 7 or len(recording) >= 80:
                    pcm = b"".join(recording)
                    dur_s = len(recording) * 0.1
                    max_pk = peak_max
                    in_speech = False
                    recording = []
                    speech_onset = 0
                    silence_chunks = 0
                    peak_max = 0
                    pre_roll.clear()

                    if dur_s >= 0.55 and max_pk >= 260:
                        self._enqueue_utterance(pcm)

        self._kill_proc()

    async def _consume_loop(self) -> None:
        assert self._uttr_queue is not None
        while self._running:
            pcm = await self._uttr_queue.get()
            if not self.enabled or self._should_pause_capture():
                continue
            await self._handle_utterance(pcm)

    async def _handle_utterance(self, pcm: bytes) -> None:
        self._busy = True
        wav_path = self.config.data_dir / "tmp" / f"wake-{int(time.time() * 1000)}.wav"
        try:
            _write_wav(wav_path, pcm, sample_rate=16000)
            vp_res: dict[str, Any] = {"speaker": "unenrolled", "score": 0.0, "allowed": True}
            if self.voiceprint_verify_fn is not None:
                vp_res = await asyncio.to_thread(self.voiceprint_verify_fn, wav_path)
                if vp_res.get("speaker") == "owner" and self.on_owner_voice_fn is not None:
                    self.on_owner_voice_fn()

            text = (await self.transcribe_fn(wav_path)).strip()
            if not text:
                return
            self._last_transcript = text
            now = time.monotonic()
            in_followup = now < self._followup_until

            matched, kw, remainder = match_wake_word(text, self.keywords)

            # 结束连续对话口令
            if in_followup and not matched and any(w in text for w in _STOP_FOLLOWUP_WORDS) and len(text) <= 8:
                self._followup_until = 0.0
                await self.bus.publish("pet.voice_state", {"state": "idle", "source": "wake"})
                if self.led_notify_fn:
                    self.led_notify_fn("clear")
                return

            if not matched and not in_followup:
                log.debug("唤醒词未命中，忽略环境语音: %s", text)
                return

            # 声纹防冒充拦截（或视觉访客锁且声纹未能确认为主人）
            vis_locked = bool(self.is_visitor_locked and self.is_visitor_locked())
            if (not vp_res.get("allowed", True)) or (vis_locked and vp_res.get("speaker") != "owner"):
                log.info("声纹/访客锁拦截非主人语音唤醒: speaker=%s score=%.3f text=%r", vp_res.get("speaker"), vp_res.get("score", 0.0), text)
                await self.bus.publish("voice.speaker", {**vp_res, "transcript": text, "blocked": True})
                await self.bus.publish("pet.ambient", {"toast": f"🔒 声纹未通过 ({vp_res.get('score', 0):.2f})"})
                if self.on_visitor_voice_fn is not None:
                    await self.on_visitor_voice_fn()
                return

            if vp_res.get("speaker") == "owner":
                await self.bus.publish("voice.speaker", {**vp_res, "transcript": text, "blocked": False})

            if matched:
                self._last_matched = kw
                log.info("关键词唤醒命中 [%s]: raw=%r -> cmd=%r", kw, text, remainder)
                if not remainder:
                    # 仅唤名字：亮星云紫灯、快速应答并开启 12s 连续对话窗口
                    self._followup_until = time.monotonic() + self.followup_sec + 3.0
                    if self.led_notify_fn:
                        self.led_notify_fn("listening")
                    await self.bus.publish("pet.voice_state", {
                        "state": "awake",
                        "keyword": kw,
                        "transcript": text,
                        "source": "wake",
                        "barge_in": True,
                    })
                    if self.wake_ack_fn is not None:
                        await self.wake_ack_fn()
                    return
                query = remainder
            else:
                # 处于 12s 免重复唤醒连续对话窗口中
                if len(_PUNCT_RE.sub("", text)) < 2:
                    return
                query = text
                log.info("连续对话窗口收音: %r", query)

            # 送刻鱼鱼心智回答（带刻鱼鱼语音），完成后保持连续对话窗口
            if self.led_notify_fn:
                self.led_notify_fn("thinking")
            await self.bus.publish("pet.voice_state", {
                "state": "thinking",
                "transcript": query,
                "source": "wake",
                "barge_in": True,
            })
            # 预留足够静音缓冲避免回答生成期间误收音
            self._muted_until = max(self._muted_until, time.monotonic() + 2.0)
            await self.chat_fn(query)
            self._followup_until = max(self._followup_until, time.monotonic() + self.followup_sec)
            await self.bus.publish("pet.voice_state", {
                "state": "awake",
                "transcript": query,
                "source": "wake",
            })
        except Exception as exc:
            log.debug("关键词唤醒识别跳过: %s", exc)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass
            if self.led_notify_fn and time.monotonic() >= self._followup_until:
                self.led_notify_fn("clear")
            if time.monotonic() >= self._followup_until:
                await self.bus.publish("pet.voice_state", {"state": "idle", "source": "wake"})
            self._busy = False
