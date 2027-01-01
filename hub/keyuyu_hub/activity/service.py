"""桌面活动感知后台服务：定期融合 X11 / MPRIS / PipeWire，驱动免打扰状态机并广播事件。"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from datetime import datetime
from typing import Any

from ..config import ConfigManager
from ..db import Database
from ..event_bus import EventBus
from .circadian import CircadianTracker
from .classifier import BROWSER_APPS, ActivitySnapshot, DndStateMachine, classify_local_activity, detect_app_tag
from .mic_sensor import MicSensor
from .mpris_sensor import MprisSensor
from .x11_sensor import X11Sensor

log = logging.getLogger("keyuyu.activity")


class ActivityService:
    def __init__(self, config: ConfigManager, db: Database, bus: EventBus) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.x11 = X11Sensor()
        self.mpris = MprisSensor()
        self.mic = MicSensor()
        self.circadian = CircadianTracker(
            db,
            mode=str(config.get("activity", "quiet_hours_mode", "adaptive") or "adaptive"),
            sleep_gap_hours=float(config.get("activity", "sleep_gap_hours", 4.5)),
            fatigue_awake_hours=float(config.get("activity", "fatigue_awake_hours", 15.0)),
            fallback_quiet_start=str(config.get("activity", "quiet_hours_start", "23:30")),
            fallback_quiet_end=str(config.get("activity", "quiet_hours_end", "08:00")),
        )
        self.dnd = DndStateMachine(
            deep_focus_min=int(config.get("activity", "deep_focus_min", 12)),
            sedentary_remind_min=int(config.get("activity", "sedentary_remind_min", 60)),
            quiet_start=str(config.get("activity", "quiet_hours_start", "23:30")),
            quiet_end=str(config.get("activity", "quiet_hours_end", "08:00")),
            quiet_check_fn=lambda obs, dt: self.circadian.should_quiet_dnd(
                is_active=(obs.category != "idle" and obs.idle_sec < 300),
                idle_sec=obs.idle_sec,
                now=dt.astimezone() if dt.tzinfo is None else dt,
            ),
        )
        self._latest = ActivitySnapshot("idle", "idle", False, False, "", 0)
        self._media_display: str = ""
        self._media_player: str = ""
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_logged_key: tuple[str, bool, bool, str] | None = None
        self._away_since: float | None = None
        self._gaming_started_at: float | None = None
        self._prev_app_tag: str = ""
        self._app_initialized: bool = False
        self._app_cooldowns: dict[str, float] = {}
        self._seen_app_pids: set[tuple[str, int]] = set()
        self._seen_app_wins: set[str] = set()
        self._last_browser_pid: int = 0
        self._last_nudge_at: float = time.monotonic()
        self._next_nudge_gap: float = random.uniform(2100.0, 3300.0)  # 35~55 分钟温和自然搭话一次
        self._meal_nudged_slots: set[str] = set()

    def snapshot(self) -> dict[str, Any]:
        d = self._latest.to_safe_dict()
        # 仅用于本机副屏歌词/播放条展示，绝不拼入云端 LLM 上下文
        d["media_display_local"] = self._media_display
        d["media_player"] = self._media_player
        d["circadian_phase"] = self.circadian.current_phase()
        d["awake_hours"] = round(self.circadian.awake_hours(), 1)
        return d

    def circadian_snapshot(self) -> dict[str, Any]:
        return self.circadian.snapshot()

    def set_circadian_options(self, **kwargs: Any) -> dict[str, Any]:
        snap = self.circadian.set_options(**kwargs)
        if "fallback_quiet_start" in kwargs and kwargs["fallback_quiet_start"]:
            self.dnd.quiet_start = str(kwargs["fallback_quiet_start"])
        if "fallback_quiet_end" in kwargs and kwargs["fallback_quiet_end"]:
            self.dnd.quiet_end = str(kwargs["fallback_quiet_end"])
        return snap

    def set_manual_dnd(self, enabled: bool) -> dict[str, Any]:
        self.dnd.manual_dnd = bool(enabled)
        self._latest.dnd_active = bool(enabled) or bool(self._latest.dnd_reason)
        if enabled:
            self._latest.dnd_reason = "manual"
        elif self._latest.dnd_reason == "manual":
            self._latest.dnd_reason = ""
            self._latest.dnd_active = False
        return self.snapshot()

    def start(self) -> None:
        if self._running or not self.config.get("activity", "enabled", True):
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="keyuyu-activity")

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def poll_once(self, dt_sec: float = 3.0) -> tuple[dict[str, Any], list[str]]:
        win = await self.x11.poll()
        media = await self.mpris.poll()
        mic_on = await self.mic.is_mic_active()

        obs = classify_local_activity(
            wm_class=win.wm_class,
            title_local=win.title_local,
            is_fullscreen=win.is_fullscreen,
            idle_sec=win.idle_sec,
            mic_active=mic_on,
            media_status=media.status,
            idle_threshold_sec=int(self.config.get("activity", "idle_threshold_sec", 120)),
        )
        is_active_now = obs.idle_sec < 120 or (obs.category != "idle" and obs.idle_sec < 300)
        now_mono = time.monotonic()
        away_sec = 0.0
        if not is_active_now:
            if self._away_since is None:
                self._away_since = now_mono - float(max(0, obs.idle_sec))
        else:
            if self._away_since is not None:
                away_sec = max(0.0, now_mono - self._away_since)
                self._away_since = None

        circ_ev = self.circadian.observe(is_active=is_active_now)
        evaluated, transitions = self.dnd.evaluate(obs, dt_sec=dt_sec)
        if circ_ev.get("just_woke"):
            transitions.append("woke_up")
        elif away_sec >= 18000.0:
            transitions.append("resume_long")
        elif away_sec >= 3600.0:
            transitions.append("resume_short")

        # 游戏收工检测：仅在游玩满 10 分钟后退出游戏切回桌面时轻声搭话，游戏过程中绝不打断
        if evaluated.category == "gaming":
            if self._gaming_started_at is None:
                self._gaming_started_at = now_mono
        elif self._gaming_started_at is not None:
            gaming_dur = now_mono - self._gaming_started_at
            self._gaming_started_at = None
            if (
                gaming_dur >= 600.0
                and is_active_now
                and not evaluated.dnd_active
                and not evaluated.is_fullscreen
                and not evaluated.mic_active
            ):
                transitions.append("game_exit")

        self._latest = evaluated
        if media.status == "Playing" and media.title_local:
            self._media_display = f"{media.artist_local} - {media.title_local}" if media.artist_local else media.title_local
            self._media_player = media.player
        else:
            self._media_display = ""
            self._media_player = ""
        safe = self.snapshot()

        # 梦梦奈式即时应用感知（无跨应用全局冷却）：
        # - 原生软件：冷启动（新 PID）或关闭到托盘后重新点开（新窗口 ID）立刻播报；Alt-Tab 切回同一窗口不重复打扰
        # - 浏览器网页标签（B站/淘宝/微博等）：切入新标签即触发，同网页标签 2 分钟轻防抖，重启浏览器自动清零
        app_tag = detect_app_tag(win.wm_class, win.title_local, media.player if media.status == "Playing" else "")
        cls_low = (win.wm_class or "").lower()
        is_browser = any(k in cls_low for k in BROWSER_APPS)
        prev_tag = self._prev_app_tag

        if not self._app_initialized:
            self._prev_app_tag = app_tag
            if app_tag and win.pid > 0 and not is_browser:
                self._seen_app_pids.add((app_tag, win.pid))
            if app_tag and win.win_id and not is_browser:
                self._seen_app_wins.add(win.win_id)
            if is_browser and win.pid > 0:
                self._last_browser_pid = win.pid
            self._app_initialized = True
        else:
            self._prev_app_tag = app_tag
            if app_tag and not evaluated.dnd_active and not evaluated.is_fullscreen and not evaluated.mic_active:
                should_fire = False
                if is_browser:
                    if win.pid > 0 and win.pid != self._last_browser_pid:
                        self._last_browser_pid = win.pid
                        self._app_cooldowns.pop(app_tag, None)
                    if app_tag != prev_tag and (now_mono - self._app_cooldowns.get(app_tag, float("-inf"))) >= 120.0:
                        should_fire = True
                else:
                    is_new_pid = win.pid > 0 and (app_tag, win.pid) not in self._seen_app_pids
                    is_new_win = bool(win.win_id) and win.win_id not in self._seen_app_wins
                    if is_new_pid:
                        should_fire = True
                    elif is_new_win and app_tag != prev_tag and (now_mono - self._app_cooldowns.get(app_tag, float("-inf"))) >= 5.0:
                        should_fire = True
                    elif not win.win_id and win.pid <= 0 and app_tag != prev_tag and (now_mono - self._app_cooldowns.get(app_tag, float("-inf"))) >= 120.0:
                        should_fire = True

                    if win.pid > 0:
                        self._seen_app_pids.add((app_tag, win.pid))
                        if len(self._seen_app_pids) > 200:
                            self._seen_app_pids = {(app_tag, win.pid)}
                    if win.win_id:
                        self._seen_app_wins.add(win.win_id)
                        if len(self._seen_app_wins) > 200:
                            self._seen_app_wins = {win.win_id}

                if should_fire:
                    self._app_cooldowns[app_tag] = now_mono
                    log.info("桌面应用冷启动/打开触发: app=%s pid=%s win=%s", app_tag, win.pid, win.win_id)
                    await self.bus.publish("activity.app_opened", {"app": app_tag, "activity": safe})

        # 温和自然定时陪伴（饭点提醒 + 35~55 分钟低频随机搭话，绝不打断免打扰/全屏/开会）
        if is_active_now and not evaluated.dnd_active and not evaluated.is_fullscreen and not evaluated.mic_active:
            now_dt = datetime.now()
            today_str = now_dt.strftime("%Y-%m-%d")
            hhmm = now_dt.hour * 60 + now_dt.minute
            meal_slot = ""
            if 11 * 60 + 50 <= hhmm <= 13 * 60 + 10:
                meal_slot = f"{today_str}:lunch"
            elif 17 * 60 + 50 <= hhmm <= 19 * 60 + 20:
                meal_slot = f"{today_str}:dinner"
            if meal_slot and meal_slot not in self._meal_nudged_slots and (now_mono - self._last_nudge_at) >= 600.0:
                self._meal_nudged_slots.add(meal_slot)
                if len(self._meal_nudged_slots) > 8:
                    self._meal_nudged_slots = {meal_slot}
                self._last_nudge_at = now_mono
                transitions.append("nudge:eat")
            elif (now_mono - self._last_nudge_at) >= self._next_nudge_gap:
                self._last_nudge_at = now_mono
                self._next_nudge_gap = random.uniform(2100.0, 3300.0)
                if evaluated.category == "coding":
                    nudge_kind = random.choice(["random_work", "random_work", "random_ask", "random_cute"])
                elif evaluated.category == "reading":
                    nudge_kind = random.choice(["random_homework", "random_homework", "random_ask", "random_cute"])
                else:
                    nudge_kind = random.choice(["random_ask", "random_cute", "outdoor", "buy"])
                transitions.append(f"nudge:{nudge_kind}")

        key = (evaluated.category, evaluated.dnd_active, evaluated.mic_active, self._media_display)
        if key != self._last_logged_key:
            self._last_logged_key = key
            self.db.log_activity(
                evaluated.category,
                app_group=evaluated.app_group,
                is_fullscreen=evaluated.is_fullscreen,
                mic_active=evaluated.mic_active,
                dnd_active=evaluated.dnd_active,
                idle_sec=evaluated.idle_sec,
                media_status=evaluated.media_status,
            )
            await self.bus.publish("activity.changed", safe)

        for tr in transitions:
            await self.bus.publish("activity.transition", {"transition": tr, "activity": safe})

        return safe, transitions

    async def _loop(self) -> None:
        interval = max(1.0, float(self.config.get("activity", "poll_interval_sec", 3.0)))
        while self._running:
            try:
                await self.poll_once(dt_sec=interval)
            except Exception as exc:
                log.debug("活动感知轮询异常（已忽略）: %s", exc)
            await asyncio.sleep(interval)
