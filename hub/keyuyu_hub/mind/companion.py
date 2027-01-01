"""小鱼效率搭子：语音番茄钟专注倒计时 + SQLite 持久化中文自然语言定时备忘提醒。

支持中文自然口语指令（零延迟本地解析，不消耗 LLM Token）：
- 番茄钟：「陪我专注 25 分钟」「开启番茄钟」「专注半小时」「结束专注」「暂停番茄钟」
- 定时提醒：「20 分钟后提醒我拿外卖」「半小时后叫我关火」「明天下午三点提醒我开会」「今晚十点半叫我睡觉」「查看提醒」
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable

from ..db import Database
from ..event_bus import EventBus

log = logging.getLogger("keyuyu.companion")

_CN_NUM = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _parse_cn_number(token: str) -> int | None:
    s = token.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if "十" in s:
        parts = s.split("十", 1)
        tens = _CN_NUM.get(parts[0], 1) if parts[0] else 1
        ones = _CN_NUM.get(parts[1], 0) if parts[1] else 0
        return tens * 10 + ones
    if len(s) == 1 and s in _CN_NUM:
        return _CN_NUM[s]
    return None


def parse_focus_command(text: str) -> dict[str, Any] | None:
    """解析番茄钟/专注倒计时语音指令。"""
    t = (text or "").strip()
    if not t:
        return None
    if any(k in t for k in ("结束专注", "停止专注", "取消专注", "关闭番茄钟", "停止番茄钟", "结束番茄钟")):
        return {"action": "stop"}
    if not any(k in t for k in ("番茄钟", "专注", "倒计时")):
        return None
    if "半小时" in t or "半个小时" in t:
        return {"action": "start", "minutes": 30}
    m_hr = re.search(r"([0-9一二两三四五六七八九十]+)\s*个?小时", t)
    if m_hr:
        val = _parse_cn_number(m_hr.group(1))
        if val and 1 <= val <= 4:
            return {"action": "start", "minutes": val * 60}
    m_min = re.search(r"([0-9一二两三四五六七八九十]+)\s*分钟", t)
    if m_min:
        val = _parse_cn_number(m_min.group(1))
        if val and 1 <= val <= 180:
            return {"action": "start", "minutes": val}
    if any(k in t for k in ("开启番茄钟", "开始番茄钟", "开个番茄钟", "开始专注", "陪我专注")):
        return {"action": "start", "minutes": 25}
    return None


def parse_reminder_command(text: str, *, now: datetime | None = None) -> dict[str, Any] | None:
    """解析中文相对时间 / 绝对时间定时提醒指令。"""
    t = (text or "").strip()
    if not t:
        return None
    if any(k in t for k in ("查看提醒", "有什么提醒", "我的提醒", "查看备忘")):
        return {"action": "list"}

    if not any(k in t for k in ("提醒我", "叫我", "记一下", "提醒一下", "备忘")):
        return None

    ref = now or datetime.now().astimezone()

    # 1. 相对时间：半小时后 / N分钟后 / N小时后 / N秒后
    if "半小时后" in t or "半个小时后" in t:
        body = re.split(r"提醒我|提醒一下|叫我|记一下", t, maxsplit=1)[-1].strip(" ，。！？")
        return {"action": "add", "fire_at": ref + timedelta(minutes=30), "text": body or "时间到了"}

    m_rel = re.search(r"([0-9一二两三四五六七八九十]+)\s*(秒钟?|分钟|个?小时)之?后", t)
    if m_rel:
        n = _parse_cn_number(m_rel.group(1))
        unit = m_rel.group(2)
        if n and n > 0:
            if "小时" in unit:
                delta = timedelta(hours=min(72, n))
            elif "分钟" in unit:
                delta = timedelta(minutes=min(1440, n))
            else:
                delta = timedelta(seconds=min(3600, max(5, n)))
            body = re.split(r"提醒我|提醒一下|叫我|记一下", t, maxsplit=1)[-1].strip(" ，。！？")
            return {"action": "add", "fire_at": ref + delta, "text": body or "时间到了"}

    # 2. 绝对时间：(今天/明天/今晚/明早) + (上午/下午/晚上) + X点(Y分/半)
    m_abs = re.search(
        r"(今天|今晚|明天|明早|后天)?\s*(凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*([0-9一二两三四五六七八九十]{1,2})\s*[点时:：]\s*(半|[0-9一二两三四五六七八九十]{1,2}\s*分?)?",
        t,
    )
    if m_abs:
        day_kw, period, hr_s, min_s = m_abs.groups()
        hr = _parse_cn_number(hr_s)
        if hr is not None and 0 <= hr <= 23:
            minute = 0
            if min_s:
                ms = min_s.strip().rstrip("分")
                minute = 30 if ms == "半" else (_parse_cn_number(ms) or 0)
            minute = max(0, min(59, minute))
            if period in ("下午", "傍晚", "晚上") or day_kw == "今晚":
                if 1 <= hr <= 11:
                    hr += 12
            elif period == "中午" and 1 <= hr <= 5:
                hr += 12

            days_add = 0
            if day_kw in ("明天", "明早"):
                days_add = 1
            elif day_kw == "后天":
                days_add = 2
            target = (ref + timedelta(days=days_add)).replace(hour=hr, minute=minute, second=0, microsecond=0)
            if days_add == 0 and target <= ref:
                target += timedelta(days=1)
            body = re.split(r"提醒我|提醒一下|叫我|记一下", t, maxsplit=1)[-1].strip(" ，。！？")
            # 去掉正文里重复的时间前缀
            body = re.sub(r"^(今天|今晚|明天|明早|后天)?\s*(凌晨|早上|上午|中午|下午|傍晚|晚上)?\s*[0-9一二两三四五六七八九十]{1,2}[点时:：](半|[0-9一二两三四五六七八九十]{1,2}分?)?", "", body).strip(" ，。！？")
            return {"action": "add", "fire_at": target, "text": body or "预定的时间到了"}

    return None


class CompanionService:
    """后台运行番茄钟倒计时与 SQLite 定时备忘提醒触发器。"""

    def __init__(
        self,
        *,
        db: Database,
        bus: EventBus,
        on_focus_done: Callable[[], Awaitable[Any]] | None = None,
        on_reminder_fire: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
        on_time_care: Callable[[str], Awaitable[Any]] | None = None,
        get_presence: Callable[[], dict[str, Any]] | None = None,
        get_circadian_trigger: Callable[[dict[str, Any]], str | None] | None = None,
        toggle_dnd: Callable[[bool], dict[str, Any]] | None = None,
        led_notify_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.db = db
        self.bus = bus
        self.on_focus_done = on_focus_done
        self.on_reminder_fire = on_reminder_fire
        self.on_time_care = on_time_care
        self.get_presence = get_presence
        self.get_circadian_trigger = get_circadian_trigger
        self.toggle_dnd = toggle_dnd
        self.led_notify_fn = led_notify_fn

        self._focus_active = False
        self._focus_label = "专注中"
        self._focus_total_sec = 0
        self._focus_end_mono = 0.0
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._last_midnight_date: str = ""
        self._last_morning_date: str = ""

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="keyuyu-companion")

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def focus_snapshot(self) -> dict[str, Any]:
        rem = max(0, int(round(self._focus_end_mono - time.monotonic()))) if self._focus_active else 0
        return {
            "active": self._focus_active,
            "label": self._focus_label,
            "total_sec": self._focus_total_sec,
            "remaining_sec": rem,
        }

    async def start_focus(self, minutes: int = 25, label: str = "小鱼专注") -> dict[str, Any]:
        mins = max(1, min(180, int(minutes)))
        self._focus_active = True
        self._focus_label = label
        self._focus_total_sec = mins * 60
        self._focus_end_mono = time.monotonic() + self._focus_total_sec
        if self.toggle_dnd:
            snap = self.toggle_dnd(True)
            await self.bus.publish("activity.changed", snap)
        state = self.focus_snapshot()
        await self.bus.publish("companion.focus", state)
        return state

    async def stop_focus(self) -> dict[str, Any]:
        was = self._focus_active
        self._focus_active = False
        self._focus_total_sec = 0
        self._focus_end_mono = 0.0
        if was and self.toggle_dnd:
            snap = self.toggle_dnd(False)
            await self.bus.publish("activity.changed", snap)
        state = self.focus_snapshot()
        await self.bus.publish("companion.focus", state)
        return state

    def add_reminder(self, text: str, fire_at: datetime) -> dict[str, Any]:
        return self.db.add_reminder(text, fire_at.isoformat(timespec="seconds"))

    def list_reminders(self) -> list[dict[str, Any]]:
        return self.db.list_reminders(status="pending", limit=20)

    def delete_reminder(self, reminder_id: int) -> bool:
        return self.db.mark_reminder_status(reminder_id, status="cancelled")

    async def _loop(self) -> None:
        while self._running:
            try:
                now_mono = time.monotonic()
                if self._focus_active:
                    rem = self._focus_end_mono - now_mono
                    if rem <= 0:
                        self._focus_active = False
                        self._focus_end_mono = 0.0
                        if self.toggle_dnd:
                            snap = self.toggle_dnd(False)
                            await self.bus.publish("activity.changed", snap)
                        await self.bus.publish("companion.focus", self.focus_snapshot())
                        if self.led_notify_fn:
                            self.led_notify_fn("turn_end")
                        if self.on_focus_done:
                            await self.on_focus_done()
                    else:
                        await self.bus.publish("companion.focus", self.focus_snapshot())

                # 检查到期 SQLite 定时备忘提醒
                now_dt = datetime.now().astimezone()
                now_iso = now_dt.isoformat(timespec="seconds")
                for item in self.db.list_due_reminders(now_iso):
                    self.db.mark_reminder_status(int(item["id"]), status="fired")
                    if self.led_notify_fn:
                        self.led_notify_fn("reminder")
                    if self.on_reminder_fire:
                        await self.on_reminder_fire(item)

                # 自适应作息关怀（按清醒周期与真实睡眠间隔触发，兼容不规律/夜猫子作息）
                if self.on_time_care is not None and self.get_presence is not None:
                    pres = self.get_presence() or {}
                    if self.get_circadian_trigger is not None:
                        trig = self.get_circadian_trigger(pres)
                        if trig:
                            await self.on_time_care(trig)
                    elif pres.get("present") and not pres.get("mic_active") and not pres.get("napping"):
                        today_str = now_dt.strftime("%Y-%m-%d")
                        if now_dt.hour == 0 and now_dt.minute <= 4 and self._last_midnight_date != today_str:
                            self._last_midnight_date = today_str
                            await self.on_time_care("midnight")
                        elif 6 <= now_dt.hour < 11 and self._last_morning_date != today_str:
                            self._last_morning_date = today_str
                            await self.on_time_care("greet_morning")
            except Exception as exc:
                log.debug("Companion 循环异常: %s", exc)
            await asyncio.sleep(1.0)
