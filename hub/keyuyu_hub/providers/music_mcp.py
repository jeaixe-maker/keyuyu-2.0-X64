"""YesPlayMusic 本地 MCP 客户端与联动服务（127.0.0.1:18888/mcp）。

核心能力：
1. 智能压音（Audio Ducking）：刻鱼鱼开口播报或语音唤醒倾听期间，自动将音乐音量平滑压低至 25%，结束后自动恢复原音量；
2. 实时同步歌词 & 专辑封面主色调：切歌时拉取带毫秒时间戳的 LRC 歌词与封面 JPEG，提取高饱和主色驱动副屏光环与 ESP32-S3 灯带；
3. 3D 红外手势控歌 & 趴桌小憩渐弱暂停；
4. 陪听上下文（歌名/歌词/热门评论）与 DSH 大模型直控音乐接口。

契约：YesPlayMusic 未打开或端口不可达时优雅静默降级，绝不阻塞主中枢也不刷屏报错。
"""
from __future__ import annotations

import asyncio
import base64
import colorsys
import io
import json
import logging
import time
import wave
from pathlib import Path
from typing import Any

import httpx

from ..config import ConfigManager
from ..event_bus import Event, EventBus
from .base import ProviderHealth

log = logging.getLogger("keyuyu.music_mcp")


def extract_dominant_rgb(jpeg_bytes: bytes) -> list[int]:
    """从专辑封面提取适合 RGB 灯带与副屏星云光晕的鲜明主色调 [R, G, B]（基于 OpenCV + NumPy）。"""
    fallback = [165, 110, 255]
    if not jpeg_bytes:
        return fallback
    try:
        pixels: list[tuple[int, int, int]] = []
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None:
                small = cv2.resize(bgr, (36, 36), interpolation=cv2.INTER_AREA)
                rgb_arr = small[:, :, ::-1].reshape(-1, 3)
                pixels = [(int(r), int(g), int(b)) for r, g, b in rgb_arr]
        except Exception:
            pixels = []

        if not pixels:
            from PIL import Image  # type: ignore

            im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB").resize((36, 36))
            pixels = list(im.getdata())

        best_score = -1.0
        best_rgb = (165, 110, 255)
        buckets: dict[int, list[tuple[float, int, int, int]]] = {}
        for r, g, b in pixels:
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            if v < 0.18 or v > 0.96:
                continue
            weight = (0.25 + s * 1.6) * (0.45 + 0.55 * (1.0 - abs(v - 0.62)))
            idx = int(h * 12) % 12
            buckets.setdefault(idx, []).append((weight, r, g, b))
        for items in buckets.values():
            score = sum(x[0] for x in items)
            if score > best_score and items:
                best_score = score
                wsum = max(1e-6, score)
                ar = int(sum(x[0] * x[1] for x in items) / wsum)
                ag = int(sum(x[0] * x[2] for x in items) / wsum)
                ab = int(sum(x[0] * x[3] for x in items) / wsum)
                best_rgb = (ar, ag, ab)
        h, s, v = colorsys.rgb_to_hsv(best_rgb[0] / 255.0, best_rgb[1] / 255.0, best_rgb[2] / 255.0)
        s = min(0.88, max(0.42, s * 1.15))
        v = min(0.92, max(0.65, v * 1.10))
        rr, gg, bb = colorsys.hsv_to_rgb(h, s, v)
        return [int(rr * 255), int(gg * 255), int(bb * 255)]
    except Exception:
        return fallback


class YesPlayMusicService:
    def __init__(self, config: ConfigManager, bus: EventBus) -> None:
        self.config = config
        self.bus = bus
        self._session_id: str = ""
        self._req_id: int = 0
        self._running: bool = False
        self._poll_task: asyncio.Task[None] | None = None
        self._unsubs: list[Any] = []
        self._rpc_lock = asyncio.Lock()

        # 当前播放状态缓存
        self._available: bool = False
        self._playing: bool = False
        self._track: dict[str, Any] = {}
        self._track_id: str = ""
        self._position: float = 0.0
        self._duration: float = 0.0
        self._volume: float = 0.7
        self._muted: bool = False
        self._liked: bool = False
        self._synced_at: float = 0.0
        self._lyrics: list[dict[str, Any]] = []
        self._cover_jpeg: bytes = b""
        self._cover_rgb: list[int] = [165, 110, 255]
        self._cover_rev: int = 0

        # 智能压音（Audio Ducking）状态
        self._duck_saved_vol: float | None = None
        self._duck_voice_active: bool = False
        self._duck_speak_until: float = 0.0
        self._duck_restore_task: asyncio.Task[None] | None = None
        self._duck_lock = asyncio.Lock()

        # 趴桌小憩渐弱暂停状态
        self._nap_saved_vol: float | None = None
        self._paused_for_nap: bool = False

    def _enabled(self) -> bool:
        return bool(self.config.get("music", "enabled", True))

    def _endpoint(self) -> str:
        return str(self.config.get("music", "mcp_endpoint", "http://127.0.0.1:18888/mcp") or "").strip()

    def _duck_ratio(self) -> float:
        return max(0.08, min(0.65, float(self.config.get("music", "duck_ratio", 0.25))))

    def is_available(self) -> bool:
        return self._available

    def is_playing(self) -> bool:
        return self._available and self._playing and bool(self._track)

    def has_track(self) -> bool:
        return self._available and bool(self._track)

    def cover_bytes(self) -> bytes:
        return self._cover_jpeg

    def snapshot(self) -> dict[str, Any]:
        pos = self._position
        if self._playing and self._synced_at > 0:
            pos = min(self._duration or 99999.0, self._position + max(0.0, time.time() - self._synced_at))
        return {
            "available": self._available,
            "playing": self._playing,
            "track": dict(self._track) if self._track else None,
            "position": round(pos, 2),
            "duration": round(self._duration, 2),
            "volume": round(self._volume, 3),
            "muted": self._muted,
            "liked": self._liked,
            "ducked": self._duck_saved_vol is not None,
            "cover_rgb": list(self._cover_rgb),
            "cover_url": f"/api/pet/music/cover.jpg?v={self._cover_rev}" if self._cover_jpeg else "",
            "lyrics": self._lyrics,
            "synced_at": round(self._synced_at, 3),
        }

    # ---------- Streamable HTTP MCP 底层调用 ----------

    async def _ensure_session(self, client: httpx.AsyncClient) -> str:
        if self._session_id:
            return self._session_id
        self._req_id += 1
        resp = await client.post(
            self._endpoint(),
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "keyuyu-hub", "version": "1.0"},
                },
            },
        )
        resp.raise_for_status()
        sid = resp.headers.get("mcp-session-id", "").strip()
        if sid:
            self._session_id = sid
        return self._session_id

    async def call_mcp_tool(self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 4.0) -> dict[str, Any] | None:
        """调用 YesPlayMusic MCP 工具，会话过期时自动重连一次。"""
        if not self._enabled() or not self._endpoint():
            return None
        async with self._rpc_lock:
            for attempt in range(2):
                try:
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        sid = await self._ensure_session(client)
                        self._req_id += 1
                        hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
                        if sid:
                            hdrs["mcp-session-id"] = sid
                        resp = await client.post(
                            self._endpoint(),
                            headers=hdrs,
                            json={
                                "jsonrpc": "2.0",
                                "id": self._req_id,
                                "method": "tools/call",
                                "params": {"name": name, "arguments": arguments or {}},
                            },
                        )
                        if resp.status_code in (400, 404, 410) and attempt == 0:
                            self._session_id = ""
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        if "error" in data and attempt == 0:
                            self._session_id = ""
                            continue
                        return data.get("result")
                except Exception:
                    self._session_id = ""
                    if attempt == 0:
                        continue
                    return None
        return None

    @staticmethod
    def _parse_text_json(result: dict[str, Any] | None) -> tuple[dict[str, Any], bytes]:
        """从 MCP content 列表中提取 JSON 文本载荷和可选 base64 封面图。"""
        parsed: dict[str, Any] = {}
        img_bytes = b""
        if not isinstance(result, dict):
            return parsed, img_bytes
        for blk in result.get("content") or []:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text" and isinstance(blk.get("text"), str) and not parsed:
                try:
                    obj = json.loads(blk["text"])
                    if isinstance(obj, dict):
                        parsed = obj
                except Exception:
                    parsed = {"raw_text": blk["text"]}
            elif btype == "image" and isinstance(blk.get("data"), str):
                try:
                    img_bytes = base64.b64decode(blk["data"])
                except Exception:
                    pass
        return parsed, img_bytes

    # ---------- 后台状态同步（歌词 + 封面主色） ----------

    def start(self) -> None:
        if self._running or not self._enabled():
            return
        self._running = True
        self._unsubs.append(self.bus.subscribe_handler("pet.speak", self._on_pet_speak))
        self._unsubs.append(self.bus.subscribe_handler("pet.speak_chunk", self._on_pet_speak_chunk))
        self._unsubs.append(self.bus.subscribe_handler("pet.stop_audio", self._on_pet_stop_audio))
        self._unsubs.append(self.bus.subscribe_handler("pet.voice_state", self._on_voice_state))
        self._poll_task = asyncio.create_task(self._poll_loop(), name="keyuyu-music-mcp")

    async def stop(self) -> None:
        self._running = False
        for fn in self._unsubs:
            fn()
        self._unsubs.clear()
        if self._duck_restore_task is not None and not self._duck_restore_task.done():
            self._duck_restore_task.cancel()
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        # 退出前若处于压音态，尽力恢复原音量
        if self._duck_saved_vol is not None:
            await self._restore_volume_now()

    async def poll_once(self) -> dict[str, Any]:
        res = await self.call_mcp_tool("get_now_playing", {"includeArtwork": False}, timeout=2.5)
        if res is None:
            was_avail = self._available
            self._available = False
            self._playing = False
            if was_avail:
                await self.bus.publish("music.state", self.snapshot())
            return self.snapshot()

        data, _ = self._parse_text_json(res)
        prev_tid = self._track_id
        prev_playing = self._playing
        prev_avail = self._available
        prev_est_pos = self._position + (max(0.0, time.time() - self._synced_at) if self._playing and self._synced_at else 0.0)

        track = data.get("track") if isinstance(data.get("track"), dict) else {}
        tid = str(track.get("id") or "")
        playing = bool(data.get("playing"))
        pos = float(data.get("position") or 0.0)
        dur = float(data.get("duration") or track.get("duration") or 0.0)
        vol = float(data.get("volume") if data.get("volume") is not None else self._volume)

        self._available = True
        self._playing = playing
        self._track = track
        self._track_id = tid
        self._position = pos
        self._duration = dur
        # 压音期间不把压低后的音量当成真实基线覆盖
        if self._duck_saved_vol is None:
            self._volume = vol
        self._muted = bool(data.get("muted"))
        self._liked = bool(data.get("liked"))
        self._synced_at = time.time()

        track_changed = bool(tid and tid != prev_tid)
        if track_changed:
            await self._refresh_track_extras(tid)
        elif not tid:
            self._lyrics = []
            self._cover_jpeg = b""

        pos_jumped = abs(pos - prev_est_pos) >= 1.8
        if track_changed or playing != prev_playing or not prev_avail or pos_jumped:
            await self.bus.publish("music.state", self.snapshot())

        return self.snapshot()

    async def _refresh_track_extras(self, track_id: str) -> None:
        # 1. 拉取封面图并提取高饱和主色调
        art_res = await self.call_mcp_tool("get_now_playing", {"includeArtwork": True}, timeout=4.0)
        _, img_bytes = self._parse_text_json(art_res)
        if img_bytes:
            self._cover_jpeg = img_bytes
            self._cover_rgb = await asyncio.to_thread(extract_dominant_rgb, img_bytes)
            self._cover_rev += 1
        else:
            self._cover_jpeg = b""

        # 2. 拉取带毫秒时间戳的 LRC 逐行歌词
        lyr_res = await self.call_mcp_tool("ypm_call_tool", {"name": "get_lyrics", "arguments": {"format": "lines"}}, timeout=4.0)
        lyr_data, _ = self._parse_text_json(lyr_res)
        raw_lines = lyr_data.get("lines") if isinstance(lyr_data.get("lines"), list) else []
        cleaned: list[dict[str, Any]] = []
        for ln in raw_lines:
            if not isinstance(ln, dict):
                continue
            txt = str(ln.get("text") or "").strip()
            if not txt:
                continue
            cleaned.append({
                "startMs": int(ln.get("startMs") or 0),
                "text": txt,
            })
        self._lyrics = cleaned
        log.debug("已同步曲目歌词与封面色: track_id=%s lines=%d rgb=%s", track_id, len(cleaned), self._cover_rgb)

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                await self.poll_once()
            except Exception as exc:
                log.debug("YesPlayMusic MCP 轮询异常（已忽略）: %s", exc)
            if not self._available:
                await asyncio.sleep(6.0)
            elif self._playing:
                await asyncio.sleep(1.8)
            else:
                await asyncio.sleep(4.0)

    # ---------- 1. 智能压音（Audio Ducking） ----------

    def _estimate_audio_duration(self, data: dict[str, Any]) -> float:
        if data.get("duration_s"):
            return max(0.8, float(data["duration_s"]))
        url = str(data.get("audio_url") or "")
        if url.startswith("/assets/voice_pool/"):
            p = self.config.assets_dir / "voice_pool" / Path(url).name
            if p.is_file():
                try:
                    with wave.open(str(p), "rb") as wf:
                        return max(0.8, wf.getnframes() / float(wf.getframerate()))
                except Exception:
                    pass
        elif url.startswith("/api/audio/"):
            rel = url[len("/api/audio/"):]
            p = self.config.data_dir / "audio" / rel
            if p.is_file():
                try:
                    with wave.open(str(p), "rb") as wf:
                        return max(0.8, wf.getnframes() / float(wf.getframerate()))
                except Exception:
                    pass
        txt = str(data.get("text") or "")
        return max(1.8, min(14.0, len(txt) * 0.21 + 1.0))

    async def _engage_duck(self, hold_sec: float = 0.0) -> None:
        if not self.config.get("music", "auto_duck", True):
            return
        async with self._duck_lock:
            now = time.monotonic()
            if hold_sec > 0:
                self._duck_speak_until = max(self._duck_speak_until, now + hold_sec)
            if not self.is_playing():
                return
            if self._duck_saved_vol is None:
                if self._muted or self._volume <= 0.14:
                    return
                saved = self._volume
                target = max(0.08, round(saved * self._duck_ratio(), 3))
                self._duck_saved_vol = saved
                await self.call_mcp_tool("control_playback", {"action": "volume", "value": target}, timeout=2.0)
                log.debug("音频智能压音: %.2f -> %.2f", saved, target)
            self._schedule_duck_restore()

    def _schedule_duck_restore(self) -> None:
        if self._duck_restore_task is not None and not self._duck_restore_task.done():
            self._duck_restore_task.cancel()

        async def _wait_and_restore() -> None:
            try:
                while True:
                    if self._duck_voice_active:
                        await asyncio.sleep(0.35)
                        continue
                    rem = self._duck_speak_until - time.monotonic()
                    if rem > 0.05:
                        await asyncio.sleep(min(rem, 1.5))
                        continue
                    break
                await self._restore_volume_now()
            except asyncio.CancelledError:
                return

        self._duck_restore_task = asyncio.create_task(_wait_and_restore(), name="keyuyu-music-unduck")

    async def _restore_volume_now(self) -> None:
        async with self._duck_lock:
            if self._duck_saved_vol is None:
                return
            restore_vol = self._duck_saved_vol
            self._duck_saved_vol = None
            self._duck_speak_until = 0.0
            await self.call_mcp_tool("control_playback", {"action": "volume", "value": round(restore_vol, 3)}, timeout=2.0)
            self._volume = restore_vol
            log.debug("音频压音恢复: -> %.2f", restore_vol)

    async def _on_pet_speak(self, ev: Event) -> None:
        if not ev.data.get("audio_url"):
            return
        dur = self._estimate_audio_duration(ev.data)
        await self._engage_duck(hold_sec=dur + 0.65)

    async def _on_pet_speak_chunk(self, ev: Event) -> None:
        dur = self._estimate_audio_duration(ev.data)
        now = time.monotonic()
        extra = max(self._duck_speak_until, now) + dur + 0.45 - now
        await self._engage_duck(hold_sec=extra)

    async def _on_pet_stop_audio(self, _ev: Event) -> None:
        self._duck_speak_until = 0.0
        if not self._duck_voice_active:
            await self._restore_volume_now()

    async def _on_voice_state(self, ev: Event) -> None:
        st = str(ev.data.get("state") or "")
        if st in ("listening", "awake", "thinking"):
            self._duck_voice_active = True
            await self._engage_duck(hold_sec=4.0)
        elif st in ("idle", ""):
            self._duck_voice_active = False
            if self._duck_saved_vol is not None:
                self._schedule_duck_restore()

    # ---------- 4. 趴桌小憩渐弱暂停 & 手势/播控 ----------

    async def fade_pause_for_nap(self) -> bool:
        if not self.is_playing():
            return False
        base_vol = self._duck_saved_vol if self._duck_saved_vol is not None else self._volume
        self._nap_saved_vol = base_vol
        self._paused_for_nap = True
        for ratio in (0.6, 0.3, 0.1):
            await self.call_mcp_tool("control_playback", {"action": "volume", "value": max(0.05, round(base_vol * ratio, 3))}, timeout=1.5)
            await asyncio.sleep(0.32)
        await self.call_mcp_tool("control_playback", {"action": "pause"}, timeout=2.0)
        self._playing = False
        await self.bus.publish("music.state", self.snapshot())
        return True

    async def restore_after_nap(self) -> None:
        if not self._paused_for_nap:
            return
        vol = self._nap_saved_vol
        self._paused_for_nap = False
        self._nap_saved_vol = None
        if vol is not None and self._available:
            await self.call_mcp_tool("control_playback", {"action": "volume", "value": round(vol, 3)}, timeout=2.0)
            self._volume = vol

    async def control(self, action: str, value: Any = None) -> dict[str, Any]:
        args: dict[str, Any] = {"action": action}
        if value is not None:
            args["value"] = value
        res = await self.call_mcp_tool("control_playback", args, timeout=4.0)
        if res is None:
            return {"ok": False, "error": "YesPlayMusic 未运行或 MCP (127.0.0.1:18888) 未开启"}
        if action == "volume" and value is not None:
            try:
                self._volume = float(value)
                self._duck_saved_vol = None
            except Exception:
                pass
        await asyncio.sleep(0.15)
        snap = await self.poll_once()
        data, _ = self._parse_text_json(res)
        return {"ok": True, "action": action, "result": data, "state": snap}

    async def play_query(self, query: str) -> dict[str, Any]:
        res = await self.call_mcp_tool("play_tracks", {"query": query}, timeout=8.0)
        if res is None:
            return {"ok": False, "error": "YesPlayMusic 未运行或 MCP 不可达"}
        data, _ = self._parse_text_json(res)
        await asyncio.sleep(0.35)
        snap = await self.poll_once()
        return {"ok": True, "result": data, "state": snap}

    async def search(self, query: str, *, kind: str = "tracks", limit: int = 8) -> dict[str, Any]:
        res = await self.call_mcp_tool("search_music", {"query": query, "kind": kind, "limit": max(1, min(20, int(limit)))}, timeout=8.0)
        if res is None:
            return {"ok": False, "error": "YesPlayMusic 未运行或 MCP 不可达"}
        data, _ = self._parse_text_json(res)
        return {"ok": True, "result": data}

    async def like_current(self, liked: bool = True) -> dict[str, Any]:
        res = await self.call_mcp_tool("ypm_call_tool", {"name": "like_track", "arguments": {"liked": bool(liked)}}, timeout=5.0)
        if res is None:
            return {"ok": False, "error": "YesPlayMusic 未运行或 MCP 不可达"}
        data, _ = self._parse_text_json(res)
        await self.poll_once()
        return {"ok": True, "result": data, "state": self.snapshot()}

    # ---------- 5. 陪听上下文（歌词 + 热评） ----------

    def current_lyrics_excerpt(self, radius: int = 4) -> list[str]:
        if not self._lyrics:
            return []
        pos_ms = int((self._position + (max(0.0, time.time() - self._synced_at) if self._playing and self._synced_at else 0.0)) * 1000)
        cur_idx = 0
        for i, ln in enumerate(self._lyrics):
            if int(ln.get("startMs") or 0) <= pos_ms:
                cur_idx = i
            else:
                break
        lo = max(0, cur_idx - radius)
        hi = min(len(self._lyrics), cur_idx + radius + 1)
        return [str(ln["text"]) for ln in self._lyrics[lo:hi]]

    async def get_hot_comments(self, limit: int = 5) -> list[str]:
        res = await self.call_mcp_tool("ypm_call_tool", {"name": "get_comments", "arguments": {"sort": "hot"}}, timeout=5.0)
        data, _ = self._parse_text_json(res)
        raw_list = data.get("comments") or data.get("hotComments") or data.get("items") or []
        out: list[str] = []
        if isinstance(raw_list, list):
            for item in raw_list[: max(1, limit)]:
                if isinstance(item, dict):
                    txt = str(item.get("content") or item.get("text") or "").strip().replace("\n", " ")
                    if txt:
                        out.append(txt[:90])
                elif isinstance(item, str) and item.strip():
                    out.append(item.strip()[:90])
        return out

    async def build_chat_context(self, *, include_comments: bool = False) -> list[str]:
        """构造给刻鱼鱼桌宠对话的音乐陪听上下文（仅在用户聊到当前歌曲时按需调用）。"""
        if not self.has_track():
            return []
        t = self._track
        status_zh = "正在播放" if self._playing else "已暂停"
        lines = [
            f"当前音乐（YesPlayMusic · {status_zh}）：《{t.get('title', '未知')}》 - {t.get('artist', '未知')}（专辑：{t.get('album', '未知')}，{'已红心收藏' if self._liked else '未收藏'}）。"
        ]
        ex = self.current_lyrics_excerpt(radius=3)
        if ex:
            lines.append("当前附近歌词：" + " / ".join(ex))
        if include_comments:
            cmts = await self.get_hot_comments(limit=4)
            if cmts:
                lines.append("网易云热门评论：" + "；".join(cmts))
        return lines

    async def health(self) -> ProviderHealth:
        if not self._enabled():
            return ProviderHealth("music", ok=True, degraded=True, detail="已在配置中禁用")
        if self._available:
            t = self._track
            desc = f"正在播放《{t.get('title')}》" if (self._playing and t.get("title")) else "已连接 YesPlayMusic MCP（待机）"
            return ProviderHealth("music", ok=True, degraded=False, detail=desc, meta={"endpoint": self._endpoint()})
        return ProviderHealth("music", ok=True, degraded=True, detail="YesPlayMusic 未打开（打开后自动联动歌词/压音/灯带）")
