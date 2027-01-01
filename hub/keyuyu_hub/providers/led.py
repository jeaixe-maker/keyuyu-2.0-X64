"""ESP32-S3 RGB 灯带 Provider（USB 串口 PetLED 协议 / WLED HTTP / 优雅降级）。

串口协议（115200，与现有 ESP32-S3 固件 100% 兼容）：
- `RGB r g b bri\\n`
- `OFF\\n`
- `PING\\n` -> `PONG`

无串口、未加入 dialout 组或拔掉灯带时自动静默降级并在 `health()` 中给出清晰提示。
"""
from __future__ import annotations

import asyncio
import glob
import logging
import math
import os
import time
from typing import Any, Callable

try:
    import termios
except ImportError:  # pragma: no cover
    termios = None  # type: ignore[assignment]

from ..config import ConfigManager
from ..db import Database
from ..event_bus import Event, EventBus
from .base import ProviderHealth

log = logging.getLogger("keyuyu.led")

# 刻鱼鱼退出/关闭/待机时的专属常亮星云紫（温和饱满、不闪烁不刺眼）
KEYUYU_SOLID_PURPLE: tuple[int, int, int] = (155, 85, 255)
KEYUYU_SOLID_BRI: int = 160


def _disable_hupcl(ser: Any) -> None:
    """清除 POSIX 串口 HUPCL 标志，避免关闭 CH343/USB 串口时拉低 DTR/RTS 误复位 ESP32-S3。"""
    if termios is None or ser is None:
        return
    try:
        fd = ser.fileno()
        attrs = termios.tcgetattr(fd)
        attrs[2] = attrs[2] & ~termios.HUPCL
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:
        pass


def send_solid_keyuyu_purple(
    port: str = "auto",
    *,
    baudrate: int = 115200,
    swap_rb: bool = False,
    rgb: tuple[int, int, int] = KEYUYU_SOLID_PURPLE,
    bri: int = KEYUYU_SOLID_BRI,
) -> bool:
    """独立兜底函数：向 ESP32-S3 发送常亮星云紫并无复位关闭串口（供 stop.sh 与退出钩子复用）。"""
    resolved = port
    if resolved in ("", "auto"):
        cands = sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
        resolved = cands[0] if cands else ""
    if not resolved or not os.access(resolved, os.R_OK | os.W_OK):
        return False
    try:
        import serial  # pyserial

        ser = serial.Serial(resolved, int(baudrate), timeout=0.3, write_timeout=0.5)
        _disable_hupcl(ser)
        r, g, b = (rgb[1], rgb[0], rgb[2]) if swap_rb else rgb
        cmd = f"RGB {int(r)} {int(g)} {int(b)} {int(bri)}\n".encode("ascii")
        ser.write(cmd)
        ser.flush()
        time.sleep(0.08)
        ser.write(cmd)
        ser.flush()
        time.sleep(0.05)
        _disable_hupcl(ser)
        ser.close()
        return True
    except Exception as exc:
        log.debug("退出写入常亮星云紫失败 (%s): %s", resolved, exc)
        return False

ALERTS: dict[str, dict[str, Any]] = {
    "approval": {"color": (255, 0, 0), "wave": "flash", "hz": 4.0, "ttl": 180.0, "bri": 255, "prio": 50},
    "listening": {"color": (165, 90, 255), "wave": "breath", "hz": 1.4, "ttl": 30.0, "bri": 245, "prio": 45},
    "question": {"color": (0, 90, 255), "wave": "breath", "hz": 0.6, "ttl": 300.0, "bri": 255, "prio": 40},
    "error": {"color": (255, 120, 0), "wave": "flash", "hz": 2.0, "ttl": 8.0, "bri": 255, "prio": 30},
    "turn_end": {"color": (0, 255, 0), "wave": "double", "hz": 1.0, "ttl": 6.0, "bri": 255, "prio": 20},
    "air_pat": {"color": (215, 115, 255), "wave": "breath", "hz": 1.2, "ttl": 4.5, "bri": 230, "prio": 25},
    "air_swipe": {"color": (125, 195, 255), "wave": "double", "hz": 1.5, "ttl": 1.8, "bri": 210, "prio": 22},
    "air_push": {"color": (85, 115, 210), "wave": "dim", "hz": 0.0, "ttl": 2.0, "bri": 70, "prio": 26},
    "reminder": {"color": (255, 190, 60), "wave": "flash", "hz": 2.6, "ttl": 12.0, "bri": 250, "prio": 42},
    "speaking": {"color": (175, 105, 255), "wave": "rhythm", "hz": 3.2, "ttl": 6.0, "bri": 235, "prio": 18},
    "focus": {"color": (70, 145, 255), "wave": "breath", "hz": 0.25, "ttl": 0.0, "bri": 135, "prio": 14},
    "nap": {"color": (255, 130, 40), "wave": "breath", "hz": 0.14, "ttl": 0.0, "bri": 28, "prio": 28},
    "visitor": {"color": (255, 210, 120), "wave": "breath", "hz": 0.4, "ttl": 8.0, "bri": 135, "prio": 24},
    "sit": {"color": (255, 140, 0), "wave": "breath", "hz": 0.5, "ttl": 20.0, "bri": 205, "prio": 15},
    "thinking": {"color": (180, 150, 255), "wave": "dim", "hz": 0.0, "ttl": 0.0, "bri": 120, "prio": 10},
}

ACTIVITY_TINT: dict[str, tuple[tuple[int, int, int], float]] = {
    "coding": ((130, 155, 255), 0.35),
    "reading": ((60, 200, 170), 0.38),
    "watching": ((155, 95, 255), 0.40),
    "gaming": ((255, 90, 180), 0.35),
    "meeting": ((255, 165, 60), 0.45),
    "idle": ((220, 180, 255), 0.20),
}


def blend_rgb(a: tuple[int, int, int], b: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    kk = max(0.0, min(1.0, k))
    return tuple(int(a[i] * (1.0 - kk) + b[i] * kk) for i in range(3))  # type: ignore[return-value]


def mood_to_rgb(valence: float, quiet: bool = False) -> tuple[int, int, int]:
    v = max(-1.0, min(1.0, float(valence)))
    cool = (70, 140, 255)
    warm = (255, 190, 120)
    pink = (255, 120, 170)
    night = (255, 150, 60)
    base = blend_rgb(cool, warm, v + 1.0) if v < 0 else blend_rgb(warm, pink, v)
    return blend_rgb(base, night, 0.45) if quiet else base


def compute_led_frame(
    *,
    now: float,
    mind: dict[str, Any],
    activity: dict[str, Any],
    alert: dict[str, Any] | None = None,
    music_rgb: tuple[int, int, int] | None = None,
    music_playing: bool = False,
    max_bri: int = 200,
    min_bri: int = 24,
) -> dict[str, Any]:
    """纯函数：根据当前心智、桌面活动与 DSH 告警计算灯带颜色与亮度。"""
    if alert and (alert["until"] == 0 or now <= alert["until"]):
        rgb = alert["color"]
        wave = alert["wave"]
        if wave == "flash":
            k = 1.0 if math.sin(2 * math.pi * alert["hz"] * now) > 0 else 0.55
        elif wave == "breath":
            k = 0.65 + 0.35 * (0.5 + 0.5 * math.sin(2 * math.pi * alert["hz"] * now))
        elif wave == "double":
            rem = (alert["until"] - now) if alert["until"] else 0.0
            k = 1.0 if (rem % 1.2) < 0.45 else 0.5
        elif wave == "rhythm":
            # 说话声波律动：双频叠加模拟自然语音能量起伏
            k = 0.58 + 0.26 * (0.5 + 0.5 * math.sin(2 * math.pi * alert["hz"] * now)) + 0.16 * (0.5 + 0.5 * math.sin(2 * math.pi * 5.7 * now))
        else:
            k = 0.55
        bri = int(max(min_bri, min(255, alert["bri"] * k)))
        return {"color": list(rgb), "bri": bri, "mode": f"alert:{alert['kind']}"}

    quiet = activity.get("dnd_reason") == "quiet_hours"
    rgb = mood_to_rgb(float(mind.get("valence", 0.2)), quiet=quiet)
    cat = str(activity.get("category") or "idle")
    if cat in ACTIVITY_TINT:
        tint_rgb, weight = ACTIVITY_TINT[cat]
        rgb = blend_rgb(rgb, tint_rgb, weight)

    energy = max(0.0, min(1.0, float(mind.get("energy", 0.7))))
    bri_base = 110 + 95 * energy
    if activity.get("dnd_active"):
        bri_base *= 0.68  # 免打扰模式柔和降亮

    # 媒体播放（听歌/看番）时切换柔和呼吸氛围灯（低频平缓过渡，杜绝高频紫白频闪刺眼）
    if (music_playing or str(activity.get("media_status") or "") == "Playing") and not quiet:
        mix = 0.5 + 0.5 * math.sin(2 * math.pi * 0.12 * now)
        if music_rgb is not None:
            hi = blend_rgb(music_rgb, (195, 145, 255), 0.22)
            rgb = blend_rgb(music_rgb, hi, mix)
        else:
            rgb = blend_rgb((145, 78, 255), (182, 112, 255), mix)
        pulse = 0.86 + 0.14 * (0.5 + 0.5 * math.sin(2 * math.pi * 0.25 * now))
        bri = int(max(min_bri, min(max_bri, bri_base * pulse)))
        return {"color": list(rgb), "bri": bri, "mode": "ambient:music_cover" if music_rgb else "ambient:music_rhythm"}

    breath = 0.80 + 0.20 * math.sin(2 * math.pi * 0.12 * now)
    bri = int(max(min_bri, min(max_bri, bri_base * breath)))
    return {"color": list(rgb), "bri": bri, "mode": f"ambient:{cat}"}


class Esp32LedProvider:
    def __init__(
        self,
        config: ConfigManager,
        db: Database,
        bus: EventBus,
        get_activity: Callable[[], dict[str, Any]],
    ) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.get_activity = get_activity
        self._ser: Any = None
        self._port: str = ""
        self._ok: bool = False
        self._last_error: str = ""
        self._frames: int = 0
        self._alert: dict[str, Any] | None = None
        self._state: dict[str, Any] = {"color": [0, 0, 0], "bri": 0, "mode": "idle"}
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._unsub: Callable[[], None] | None = None
        self._unsub_music: Callable[[], None] | None = None
        self._music_rgb: tuple[int, int, int] | None = None
        self._music_playing: bool = False

    def _resolve_port(self) -> str:
        configured = str(self.config.get("led", "serial_port", "auto") or "auto")
        if configured not in ("", "auto"):
            return configured
        cands = sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
        return cands[0] if cands else ""

    def _open_serial(self) -> Any:
        if self._ser is not None and getattr(self._ser, "is_open", False):
            return self._ser
        port = self._resolve_port()
        self._port = port
        if not port:
            self._ok = False
            self._last_error = "未检测到串口设备（/dev/ttyUSB* 或 /dev/ttyACM*）"
            return None
        if not os.access(port, os.R_OK | os.W_OK):
            self._ok = False
            self._last_error = f"无串口访问权限 {port}：请执行 sudo usermod -aG dialout $USER 并重新登录（或配置 udev 规则）"
            return None
        try:
            import serial  # pyserial
            baud = int(self.config.get("led", "baudrate", 115200))
            ser = serial.Serial(port, baud, timeout=0.3, write_timeout=0.5)
            _disable_hupcl(ser)
            ser.reset_input_buffer()
            self._ser = ser
            self._ok = True
            self._last_error = ""
            return self._ser
        except Exception as exc:
            self._ok = False
            self._last_error = f"打开串口 {port} 失败: {exc}"
            return None

    def send_rgb(self, rgb: tuple[int, int, int], bri: int) -> bool:
        ser = self._open_serial()
        if ser is None:
            return False
        swap = bool(self.config.get("led", "swap_rb", False))
        r, g, b = (rgb[1], rgb[0], rgb[2]) if swap else rgb
        try:
            ser.write(f"RGB {int(r)} {int(g)} {int(b)} {int(bri)}\n".encode("ascii"))
            ser.flush()
            self._ok = True
            self._frames += 1
            return True
        except Exception as exc:
            self._ok = False
            self._last_error = f"串口写入失败: {exc}"
            try:
                ser.close()
            except Exception:
                pass
            self._ser = None
            return False

    def on_dsh_event(self, kind: str) -> None:
        if kind == "clear":
            self._alert = None
            return
        spec = ALERTS.get(kind)
        if not spec:
            return
        now = time.time()
        if self._alert and self._alert["prio"] > spec["prio"] and (self._alert["until"] == 0 or self._alert["until"] > now):
            return
        self._alert = {
            "kind": kind,
            "color": spec["color"],
            "wave": spec["wave"],
            "hz": spec["hz"],
            "bri": spec["bri"],
            "prio": spec["prio"],
            "until": now + spec["ttl"] if spec["ttl"] > 0 else 0.0,
        }

    def start(self) -> None:
        if self._running or str(self.config.get("led", "provider", "esp32_serial")) == "disabled":
            return
        self._running = True
        self._unsub = self.bus.subscribe_handler("activity.transition", self._on_transition)
        self._unsub_vis = self.bus.subscribe_handler("vision.event", self._on_vision_event)
        self._unsub_speak = self.bus.subscribe_handler("pet.speak", self._on_pet_speak)
        self._unsub_focus = self.bus.subscribe_handler("companion.focus", self._on_focus_event)
        self._unsub_music = self.bus.subscribe_handler("music.state", self._on_music_state)
        self._task = asyncio.create_task(self._loop(), name="keyuyu-led")

    async def stop(self) -> None:
        self._running = False
        for attr in ("_unsub", "_unsub_vis", "_unsub_speak", "_unsub_focus", "_unsub_music"):
            fn = getattr(self, attr, None)
            if fn:
                fn()
                setattr(self, attr, None)
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        # 退出/关闭前把 ESP32 灯带平稳锁定为常亮星云紫，再关闭串口（禁用 HUPCL 避免复位）
        shutdown_bri = int(self.config.get("led", "shutdown_bri", KEYUYU_SOLID_BRI) or KEYUYU_SOLID_BRI)
        if self._ser is not None and getattr(self._ser, "is_open", False):
            try:
                self.send_rgb(KEYUYU_SOLID_PURPLE, shutdown_bri)
                time.sleep(0.06)
                self.send_rgb(KEYUYU_SOLID_PURPLE, shutdown_bri)
                time.sleep(0.04)
                _disable_hupcl(self._ser)
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        else:
            send_solid_keyuyu_purple(
                str(self.config.get("led", "serial_port", "auto") or "auto"),
                baudrate=int(self.config.get("led", "baudrate", 115200)),
                swap_rb=bool(self.config.get("led", "swap_rb", False)),
                bri=shutdown_bri,
            )

    def _on_transition(self, ev: Event) -> None:
        if ev.data.get("transition") == "sedentary_due":
            self.on_dsh_event("sit")

    def _on_vision_event(self, ev: Event) -> None:
        kind = str(ev.data.get("kind") or "")
        if kind == "air_pat":
            self.on_dsh_event("air_pat")
        elif kind == "air_push":
            self.on_dsh_event("air_push")
        elif kind in ("air_swipe_left", "air_swipe_right", "air_poke"):
            self.on_dsh_event("air_swipe")
        elif kind in ("visitor_arrived", "visitor_only"):
            self.on_dsh_event("visitor")
        elif kind == "nap_started":
            self.on_dsh_event("nap")
        elif kind == "nap_ended":
            if self._alert and self._alert.get("kind") == "nap":
                self._alert = None

    def _on_pet_speak(self, ev: Event) -> None:
        text = str(ev.data.get("text") or "")
        if not text:
            return
        if self._alert and self._alert.get("kind") == "nap":
            return
        dur = max(2.2, min(12.0, len(text) * 0.22 + 1.2))
        now = time.time()
        spec = ALERTS["speaking"]
        if not self._alert or self._alert["prio"] <= spec["prio"] or (self._alert["until"] > 0 and self._alert["until"] < now):
            self._alert = {
                "kind": "speaking",
                "color": spec["color"],
                "wave": spec["wave"],
                "hz": spec["hz"],
                "bri": spec["bri"],
                "prio": spec["prio"],
                "until": now + dur,
            }

    def _on_focus_event(self, ev: Event) -> None:
        active = bool(ev.data.get("active"))
        if active:
            self.on_dsh_event("focus")
        elif self._alert and self._alert.get("kind") == "focus":
            self._alert = None

    def _on_music_state(self, ev: Event) -> None:
        d = ev.data or {}
        self._music_playing = bool(d.get("available") and d.get("playing"))
        rgb = d.get("cover_rgb")
        if self._music_playing and isinstance(rgb, list) and len(rgb) == 3:
            self._music_rgb = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        elif not self._music_playing:
            self._music_rgb = None

    async def _loop(self) -> None:
        fps = max(1.0, float(self.config.get("led", "fps", 8)))
        interval = 1.0 / fps
        while self._running:
            try:
                frame = compute_led_frame(
                    now=time.time(),
                    mind=self.db.get_mind_state(),
                    activity=self.get_activity(),
                    alert=self._alert,
                    music_rgb=self._music_rgb,
                    music_playing=self._music_playing,
                    max_bri=int(self.config.get("led", "max_bri", 200)),
                    min_bri=int(self.config.get("led", "min_bri", 24)),
                )
                self._state = frame
                ok = await asyncio.to_thread(self.send_rgb, tuple(frame["color"]), int(frame["bri"]))
                await asyncio.sleep(interval if ok else 5.0)
            except Exception as exc:
                self._last_error = str(exc)
                await asyncio.sleep(5.0)

    async def health(self) -> ProviderHealth:
        if str(self.config.get("led", "provider", "esp32_serial")) == "disabled":
            return ProviderHealth("led", ok=True, degraded=True, detail="已在配置中禁用")
        port = self._resolve_port()
        if not port:
            return ProviderHealth("led", ok=False, degraded=True, detail="未检测到 ESP32-S3 串口（已降级运行）")
        if not os.access(port, os.R_OK | os.W_OK):
            return ProviderHealth(
                "led",
                ok=False,
                degraded=True,
                detail=f"检测到 {port} 但缺少读写权限：请运行 sudo usermod -aG dialout $USER 或安装 udev 规则后重登",
                meta={"port": port},
            )
        return ProviderHealth(
            "led",
            ok=self._ok,
            degraded=not self._ok,
            detail=f"串口 {port} 已连接" if self._ok else (self._last_error or f"等待连接 {port}"),
            meta={"port": port, "frames": self._frames, "state": self._state},
        )


def create_led_provider(
    config: ConfigManager,
    db: Database,
    bus: EventBus,
    get_activity: Callable[[], dict[str, Any]],
) -> Esp32LedProvider:
    return Esp32LedProvider(config, db, bus, get_activity)
