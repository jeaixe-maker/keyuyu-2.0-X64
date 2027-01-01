"""自适应作息引擎（Adaptive Circadian Tracker）：专为不规律 / 夜猫子 / 轮班 / 弹性作息设计。

核心原则：
1. 绝不拿死板的「23:30-08:00」强行给清醒着的主人上静默锁（免打扰 quiet_hours）：
   - 只要主人正在活跃使用电脑或在镜头前清醒，不论凌晨 2 点还是 4 点，都判定为清醒期，正常互动与播报日报；
   - 仅在主人离开/长时间空闲且处于「学习到的睡眠窗口」或「连续清醒超标后离席」时，自动进入夜间静默免打扰。
2. 实时睡眠间隔识别（零冷启动，第 1 天即生效）：
   - 只要连续离席/静默超过 `sleep_gap_hours`（默认 4.5 小时）后重新活跃，即判定为「刚睡醒」并开启新一轮清醒周期，
     无论起床时间是早上 7 点、下午 3 点还是晚上 9 点，都会给出得体的醒来问候，不居高临下说教。
3. 近 14 天个人 24 小时节律学习（指数时间衰减）：
   - 自动从 SQLite `activity_logs` 统计加权 24 小时活跃分布，在环形 24 小时上搜索最安静的连续 7 小时作为「常态睡眠窗口」，
     并评估作息规律度（regularity）；当规律度偏低时自动标记为「弹性/不规律作息」，以实时清醒时长为主导判断疲劳段。
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from typing import Any

from ..db import Database
from .classifier import in_quiet_hours

log = logging.getLogger("keyuyu.circadian")


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.astimezone()
        return dt
    except Exception:
        return None


def _hour_in_circular_range(hour: int, start_h: int, end_h: int) -> bool:
    h = hour % 24
    s = start_h % 24
    e = end_h % 24
    if s == e:
        return False
    if s < e:
        return s <= h < e
    return h >= s or h < e


def _fmt_hour(hour: int) -> str:
    return f"{int(hour) % 24:02d}:00"


class CircadianTracker:
    """学习并实时追踪主人的弹性作息周期。"""

    def __init__(
        self,
        db: Database,
        *,
        mode: str = "adaptive",              # adaptive | fixed | off
        sleep_gap_hours: float = 4.5,        # 连续离开/空闲多久视为睡了一觉
        fatigue_awake_hours: float = 15.0,   # 单次连续清醒超过几小时视为熬夜疲劳段
        fallback_quiet_start: str = "23:30",
        fallback_quiet_end: str = "08:00",
        lookback_days: int = 14,
    ) -> None:
        self.db = db
        self.mode = mode if mode in ("adaptive", "fixed", "off") else "adaptive"
        self.sleep_gap_hours = max(2.0, min(10.0, float(sleep_gap_hours)))
        self.fatigue_awake_hours = max(8.0, min(24.0, float(fatigue_awake_hours)))
        self.fallback_quiet_start = fallback_quiet_start
        self.fallback_quiet_end = fallback_quiet_end
        self.lookback_days = max(3, min(30, int(lookback_days)))

        now = datetime.now().astimezone()
        st = self.db.get_circadian_state()
        self._session_awake_started: datetime = _parse_iso(st.get("session_awake_started_at")) or now
        self._last_active_at: datetime = _parse_iso(st.get("last_active_at")) or now
        self._last_sleep_gap_hours: float = float(st.get("last_sleep_gap_hours") or 0.0)
        self._last_wake_greet_session: str = str(st.get("last_wake_greet_session") or "")
        self._last_sleep_care_session: str = str(st.get("last_sleep_care_session") or "")

        self._last_persist_at: float = 0.0
        self._last_profile_at: float = 0.0
        self._hourly_scores: list[float] = [0.0] * 24
        self._learned_sleep_start: int | None = None
        self._learned_wake_hour: int | None = None
        self._regularity: float = 0.0
        self._pattern_label: str = "样本积累中"
        self._active_hours_observed: int = 0
        self._is_currently_active: bool = True

        self.refresh_profile(now=now, force=True)

    def set_options(
        self,
        *,
        mode: str | None = None,
        sleep_gap_hours: float | None = None,
        fatigue_awake_hours: float | None = None,
        fallback_quiet_start: str | None = None,
        fallback_quiet_end: str | None = None,
    ) -> dict[str, Any]:
        if mode in ("adaptive", "fixed", "off"):
            self.mode = mode
        if sleep_gap_hours is not None:
            self.sleep_gap_hours = max(2.0, min(10.0, float(sleep_gap_hours)))
        if fatigue_awake_hours is not None:
            self.fatigue_awake_hours = max(8.0, min(24.0, float(fatigue_awake_hours)))
        if fallback_quiet_start is not None:
            self.fallback_quiet_start = str(fallback_quiet_start)
        if fallback_quiet_end is not None:
            self.fallback_quiet_end = str(fallback_quiet_end)
        return self.snapshot()

    def refresh_profile(self, *, now: datetime | None = None, force: bool = False) -> None:
        """从最近 14 天 activity_logs 计算加权 24 小时活跃分布与常态睡眠窗口。"""
        ref = now or datetime.now().astimezone()
        now_ts = ref.timestamp()
        if not force and (now_ts - self._last_profile_at) < 300.0:
            return
        self._last_profile_at = now_ts

        since = (ref - timedelta(days=self.lookback_days)).isoformat(timespec="seconds")
        rows = self.db.list_activity_samples(since_iso=since, limit=4000)

        bins = [0.0] * 24
        # 避免同一小时内刷屏记录权重过大：按 (date, hour) 去重汇总，每天每小时最多计 1 份衰减权重
        day_hour_seen: dict[tuple[str, int], float] = {}
        for row in rows:
            cat = str(row.get("category") or "idle")
            idle_sec = int(row.get("idle_sec") or 0)
            if cat == "idle" and idle_sec >= 120:
                continue
            dt = _parse_iso(row.get("started_at"))
            if dt is None:
                continue
            age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)
            # 半衰期 4 天：若主人最近几天改了作息，2~3 天内即可迅速自适应偏移
            weight = math.exp(-math.log(2.0) * age_days / 4.0)
            key = (dt.strftime("%Y-%m-%d"), dt.hour)
            if weight > day_hour_seen.get(key, 0.0):
                day_hour_seen[key] = weight

        for (_d, h), w in day_hour_seen.items():
            bins[h] += w

        max_bin = max(bins) if bins else 0.0
        norm = [round(v / max_bin, 3) if max_bin > 0 else 0.0 for v in bins]
        self._hourly_scores = norm
        observed = sum(1 for v in bins if v > 0.01)
        self._active_hours_observed = observed

        if observed < 5 or sum(bins) < 3.0:
            self._learned_sleep_start = None
            self._learned_wake_hour = None
            self._regularity = 0.0
            self._pattern_label = "样本积累中（先按实时清醒时长自适应）"
            return

        # 在环形 24 小时上找连续 7 小时活跃总和最低的窗口作为「常态睡眠时段」
        win_len = 7
        best_start = 0
        best_sum = float("inf")
        total = sum(bins)
        for start_h in range(24):
            s = sum(bins[(start_h + i) % 24] for i in range(win_len))
            if s < best_sum:
                best_sum = s
                best_start = start_h

        self._learned_sleep_start = best_start
        self._learned_wake_hour = (best_start + win_len) % 24

        # 规律度：睡眠窗口占比越接近 0，说明作息越规律；若睡眠窗口里也有不少活跃记录，说明作息不规律/轮班
        sleep_ratio = best_sum / max(1e-6, total)
        expected_uniform = win_len / 24.0
        reg = max(0.0, min(1.0, 1.0 - (sleep_ratio / expected_uniform)))
        self._regularity = round(reg, 2)

        if reg < 0.42:
            self._pattern_label = "弹性 / 不规律作息"
        elif best_start >= 1 and best_start <= 6:
            self._pattern_label = "夜猫子作息"
        elif best_start >= 7 and best_start <= 18:
            self._pattern_label = "昼夜颠倒 / 夜班作息"
        else:
            self._pattern_label = "常规作息"

    def observe(
        self,
        *,
        is_active: bool,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """在每次活动轮询时调用，更新清醒会话与睡眠间隔状态。返回是否刚从睡眠中醒来。"""
        ref = now or datetime.now().astimezone()
        self._is_currently_active = bool(is_active)
        self.refresh_profile(now=ref, force=False)

        just_woke = False
        gap_hours = max(0.0, (ref - self._last_active_at).total_seconds() / 3600.0)

        if is_active:
            if gap_hours >= self.sleep_gap_hours:
                self._session_awake_started = ref
                self._last_sleep_gap_hours = round(gap_hours, 2)
                just_woke = True
                log.info(
                    "检测到主人刚睡醒（离席 %.1f 小时），开启新清醒周期 @ %s",
                    gap_hours,
                    ref.strftime("%H:%M"),
                )
            self._last_active_at = ref
            if just_woke or (ref.timestamp() - self._last_persist_at) >= 60.0:
                self._persist(ref)

        return {"just_woke": just_woke, "gap_hours": round(gap_hours, 2)}

    def _persist(self, ref: datetime) -> None:
        self._last_persist_at = ref.timestamp()
        self.db.update_circadian_state(
            session_awake_started_at=self._session_awake_started.isoformat(timespec="seconds"),
            last_active_at=self._last_active_at.isoformat(timespec="seconds"),
            last_sleep_gap_hours=round(self._last_sleep_gap_hours, 2),
            last_wake_greet_session=self._last_wake_greet_session,
            last_sleep_care_session=self._last_sleep_care_session,
        )

    def awake_hours(self, now: datetime | None = None) -> float:
        ref = now or datetime.now().astimezone()
        return max(0.0, (ref - self._session_awake_started).total_seconds() / 3600.0)

    def current_phase(self, *, is_active: bool | None = None, now: datetime | None = None) -> str:
        ref = now or datetime.now().astimezone()
        active = self._is_currently_active if is_active is None else bool(is_active)
        idle_hours = max(0.0, (ref - self._last_active_at).total_seconds() / 3600.0)
        if not active and idle_hours >= 0.75:
            return "sleeping_or_away"
        ah = self.awake_hours(ref)
        if ah < 1.0:
            return "just_woke"
        if ah < max(10.0, self.fatigue_awake_hours - 3.0):
            return "active_day"
        if ah < self.fatigue_awake_hours:
            return "late_session"
        return "overtime_tired"

    def in_learned_sleep_window(self, now: datetime | None = None) -> bool:
        ref = now or datetime.now().astimezone()
        if self._learned_sleep_start is not None and self._learned_wake_hour is not None and self._regularity >= 0.35:
            return _hour_in_circular_range(ref.hour, self._learned_sleep_start, self._learned_wake_hour)
        return in_quiet_hours(ref.strftime("%H:%M"), self.fallback_quiet_start, self.fallback_quiet_end)

    def should_quiet_dnd(
        self,
        *,
        is_active: bool,
        idle_sec: int,
        now: datetime | None = None,
    ) -> bool:
        """自适应夜间/睡眠静默判定：
        - off: 永不触发 quiet_hours
        - fixed: 严格按固定 quiet_start..quiet_end
        - adaptive: 只要主人当前清醒活跃，绝不强行锁免打扰；仅在主人已离席/长时间空闲且处于睡眠窗或超长清醒后才静默。
        """
        ref = now or datetime.now().astimezone()
        if self.mode == "off":
            return False
        if self.mode == "fixed":
            return in_quiet_hours(ref.strftime("%H:%M"), self.fallback_quiet_start, self.fallback_quiet_end)

        # adaptive 模式：主人正在用电脑/在场清醒，绝不误锁 quiet_hours！
        if is_active or idle_sec < 300:
            return False

        # 主人已长时间空闲（>= 10 分钟）：若处于常态睡眠窗，或已连续清醒 >= 14 小时后离席，则进入静默保护睡眠
        if idle_sec >= 600 and self.in_learned_sleep_window(ref):
            return True
        if idle_sec >= 900 and self.awake_hours(ref) >= max(12.0, self.fatigue_awake_hours - 1.0):
            return True
        return False

    def next_care_trigger(
        self,
        *,
        present: bool,
        mic_active: bool = False,
        napping: bool = False,
        deep_focus: bool = False,
        now: datetime | None = None,
    ) -> str | None:
        """决定当前是否应触发一次自适应作息关怀（每轮清醒周期各最多一次，绝不刷屏说教）。

        返回触发器键名：
        - "greet_morning" / "greet_wake_late"：刚从 >= 4.5h 睡眠中醒来首次出现
        - "sleep_care" / "midnight"：连续清醒超标（>= 15h），或固定模式下零点关怀
        """
        if not present or mic_active or napping or deep_focus:
            return None

        ref = now or datetime.now().astimezone()
        session_key = self._session_awake_started.isoformat(timespec="seconds")

        # 1. 刚睡醒首次问候（不论早上 7 点还是下午 3 点，每轮睡眠周期最多 1 次）
        if (
            self._last_sleep_gap_hours >= self.sleep_gap_hours
            and self.awake_hours(ref) <= 1.5
            and self._last_wake_greet_session != session_key
        ):
            self._last_wake_greet_session = session_key
            self._persist(ref)
            return "greet_morning" if 5 <= ref.hour < 11 else "greet_wake_late"

        # 2. 固定模式兼容：零点关怀 + 清晨早安
        if self.mode == "fixed":
            day_key = f"fixed:{ref.strftime('%Y-%m-%d')}"
            if ref.hour == 0 and ref.minute <= 4 and self._last_sleep_care_session != day_key:
                self._last_sleep_care_session = day_key
                self._persist(ref)
                return "midnight"
            if 6 <= ref.hour < 11 and self._last_wake_greet_session != day_key:
                self._last_wake_greet_session = day_key
                self._persist(ref)
                return "greet_morning"
            return None

        # 3. 自适应疲劳/睡眠提醒：单次连续清醒 >= fatigue_awake_hours（默认 15h），每轮清醒周期最多一次
        if self.awake_hours(ref) >= self.fatigue_awake_hours and self._last_sleep_care_session != session_key:
            self._last_sleep_care_session = session_key
            self._persist(ref)
            return "midnight" if 0 <= ref.hour < 5 else "sleep_care"

        return None

    def snapshot(self, now: datetime | None = None) -> dict[str, Any]:
        ref = now or datetime.now().astimezone()
        ah = round(self.awake_hours(ref), 1)
        phase = self.current_phase(now=ref)
        phase_cn = {
            "just_woke": "刚睡醒",
            "active_day": "活跃清醒期",
            "late_session": "长时清醒后期",
            "overtime_tired": "连续清醒疲劳段",
            "sleeping_or_away": "休息 / 离席",
        }.get(phase, phase)
        sleep_win = (
            f"{_fmt_hour(self._learned_sleep_start)} ~ {_fmt_hour(self._learned_wake_hour)}"
            if (self._learned_sleep_start is not None and self._learned_wake_hour is not None)
            else f"{self.fallback_quiet_start} ~ {self.fallback_quiet_end}（默认回退）"
        )
        return {
            "mode": self.mode,
            "phase": phase,
            "phase_cn": phase_cn,
            "awake_hours": ah,
            "session_awake_started_at": self._session_awake_started.isoformat(timespec="seconds"),
            "last_active_at": self._last_active_at.isoformat(timespec="seconds"),
            "last_sleep_gap_hours": round(self._last_sleep_gap_hours, 1),
            "sleep_gap_hours": self.sleep_gap_hours,
            "fatigue_awake_hours": self.fatigue_awake_hours,
            "fallback_quiet_start": self.fallback_quiet_start,
            "fallback_quiet_end": self.fallback_quiet_end,
            "learned_sleep_start_hour": self._learned_sleep_start,
            "learned_wake_hour": self._learned_wake_hour,
            "learned_sleep_window": sleep_win,
            "regularity": self._regularity,
            "pattern_label": self._pattern_label,
            "active_hours_observed": self._active_hours_observed,
            "hourly_activity": list(self._hourly_scores),
        }
