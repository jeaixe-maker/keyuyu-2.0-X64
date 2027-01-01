"""自适应作息引擎（CircadianTracker）单元测试：验证不规律作息、夜猫子免误锁、醒来问候与疲劳关怀。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from keyuyu_hub.activity.circadian import CircadianTracker
from keyuyu_hub.activity.classifier import ActivitySnapshot, DndStateMachine
from keyuyu_hub.bilibili.prompts import describe_time_and_scene
from keyuyu_hub.db import Database


def _dt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    tz = timezone(timedelta(hours=8))
    return datetime(year, month, day, hour, minute, 0, tzinfo=tz)


def test_adaptive_never_locks_awake_night_owl(tmp_path):
    """凌晨 04:01 正在清醒写代码时，自适应模式绝不能误锁 quiet_hours 免打扰。"""
    db = Database(tmp_path / "circ.db")
    circ = CircadianTracker(db, mode="adaptive", fallback_quiet_start="23:30", fallback_quiet_end="08:00")
    dnd = DndStateMachine(
        deep_focus_min=12,
        quiet_start="23:30",
        quiet_end="08:00",
        quiet_check_fn=lambda obs, dt: circ.should_quiet_dnd(
            is_active=(obs.category != "idle" and obs.idle_sec < 300),
            idle_sec=obs.idle_sec,
            now=dt,
        ),
    )

    at_4am = _dt(2026, 12, 17, 4, 1)
    circ.observe(is_active=True, now=at_4am)
    obs = ActivitySnapshot("coding", "ide", False, False, "", idle_sec=5)
    res, _ = dnd.evaluate(obs, dt_sec=3.0, now_dt=at_4am)
    assert res.dnd_active is False
    assert res.dnd_reason == ""

    # 当主人在凌晨 04:30 离开电脑 15 分钟（空闲 900s），应自动进入 quiet_hours 保护睡眠
    obs_away = ActivitySnapshot("idle", "idle", False, False, "", idle_sec=900)
    res_away, _ = dnd.evaluate(obs_away, dt_sec=3.0, now_dt=_dt(2026, 12, 17, 4, 30))
    assert res_away.dnd_active is True
    assert res_away.dnd_reason == "quiet_hours"


def test_irregular_afternoon_wake_and_fatigue_care(tmp_path):
    """不规律作息：离席 6 小时后在下午 15:00 醒来 -> 触发 greet_wake_late；连续清醒 15.5 小时 -> 触发 sleep_care。"""
    db = Database(tmp_path / "circ2.db")
    circ = CircadianTracker(db, mode="adaptive", sleep_gap_hours=4.5, fatigue_awake_hours=15.0)

    # 先模拟在上午 08:30 活跃后去睡觉
    t_before_sleep = _dt(2026, 12, 17, 8, 30)
    circ._last_active_at = t_before_sleep
    circ._session_awake_started = _dt(2026, 12, 16, 20, 0)

    # 下午 15:00（离席 6.5 小时）重新坐回电脑前
    t_wake = _dt(2026, 12, 17, 15, 0)
    ev = circ.observe(is_active=True, now=t_wake)
    assert ev["just_woke"] is True
    assert ev["gap_hours"] >= 6.0

    # 首次触发醒来问候应为 greet_wake_late（不按早安硬套，也不重复触发）
    trig1 = circ.next_care_trigger(present=True, now=t_wake)
    assert trig1 == "greet_wake_late"
    trig2 = circ.next_care_trigger(present=True, now=_dt(2026, 12, 17, 15, 10))
    assert trig2 is None

    # 模拟持续清醒（每 3 小时保持活跃）直到次日早上 06:30（连续清醒 15.5 小时）-> 触发 sleep_care（且仅一次）
    for step_h in (3, 6, 9, 12, 15.5):
        circ.observe(is_active=True, now=t_wake + timedelta(hours=step_h))
    t_tired = t_wake + timedelta(hours=15.5)
    assert circ.current_phase(is_active=True, now=t_tired) == "overtime_tired"
    trig_tired = circ.next_care_trigger(present=True, now=t_tired)
    assert trig_tired == "sleep_care"
    assert circ.next_care_trigger(present=True, now=_dt(2026, 12, 18, 6, 40)) is None


def test_learns_night_owl_sleep_window_from_history(tmp_path):
    """连续多天在 13:00-04:00 活跃、05:00-11:59 睡觉 -> 应自动学习出夜猫子睡眠窗口。"""
    db = Database(tmp_path / "circ3.db")
    base = _dt(2026, 12, 17, 22, 0)
    with db.tx() as conn:
        for d_off in range(5):
            day = base - timedelta(days=d_off)
            for hr in list(range(13, 24)) + [0, 1, 2, 3, 4]:
                ts = day.replace(hour=hr, minute=10).isoformat(timespec="seconds")
                conn.execute(
                    "INSERT INTO activity_logs (category, app_group, is_fullscreen, mic_active, dnd_active, idle_sec, media_status, started_at) VALUES (?, 'ide', 0, 0, 0, 5, '', ?)",
                    ("coding", ts),
                )

    circ = CircadianTracker(db, mode="adaptive")
    circ.refresh_profile(now=base, force=True)
    snap = circ.snapshot(now=base)
    assert snap["learned_sleep_start_hour"] == 5
    assert snap["learned_wake_hour"] == 12
    assert "夜猫子" in snap["pattern_label"]

    # 提示词注入应包含自适应作息线索，且在凌晨清醒时不贴「熬夜时段」死标签
    lines = describe_time_and_scene(
        activity={"category": "coding", "sedentary_sec": 600},
        circadian=snap,
        now_dt=_dt(2026, 12, 18, 2, 30),
    )
    joined = "\n".join(lines)
    assert "主人自适应作息" in joined
    assert "凌晨熬夜时段" not in joined


def test_add_memory_normalizes_source_without_constraint_error(tmp_path):
    """确保 reminder / vision_identity 等来源不会触发 SQLite CHECK 约束崩溃。"""
    db = Database(tmp_path / "mem.db")
    m1 = db.add_memory("reminder", "主人定了提醒：15:30 开会", importance=6, tags=["reminder"])
    m2 = db.add_memory("vision_identity", "主人离开期间有访客", importance=7, tags=["visitor"])
    assert m1["source"] == "pet_chat"
    assert m2["source"] == "activity"
