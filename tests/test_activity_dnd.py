"""桌面活动分类（6 类 + 隐私不外泄）、智能免打扰状态机与缓冲播报自动化测试。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from keyuyu_hub.activity.classifier import DndStateMachine, classify_local_activity, in_quiet_hours
from keyuyu_hub.config import ConfigManager
from keyuyu_hub.db import Database
from keyuyu_hub.event_bus import EventBus
from keyuyu_hub.mind.orchestrator import MindOrchestrator
from keyuyu_hub.providers.llm import LLMProvider, LLMResult


class DummyLLM(LLMProvider):
    async def complete(self, system: str, user: str, *, max_tokens: int | None = None, disable_reasoning: bool = True) -> LLMResult:
        return LLMResult(text="写代码别太拼了，记得喝口水。", model="dummy", provider="dummy")


class DummyTTS:
    async def synthesize_to_file(self, text: str, output_rel_path: str):
        raise RuntimeError("TTS offline")


def test_local_activity_six_categories_and_privacy():
    secret_title = "绝密合同-工资表-2026.pdf - Firefox"
    s_read = classify_local_activity(
        wm_class="firefox", title_local=secret_title, is_fullscreen=False, idle_sec=5, mic_active=False, media_status=""
    )
    assert s_read.category == "reading"
    # 隐私红线：脱敏输出中绝不能包含原始窗口标题
    safe = s_read.to_safe_dict()
    assert secret_title not in str(safe)

    assert classify_local_activity(
        wm_class="code", title_local="main.py", is_fullscreen=False, idle_sec=2, mic_active=False, media_status=""
    ).category == "coding"
    assert classify_local_activity(
        wm_class="firefox", title_local="哔哩哔哩 - 某视频", is_fullscreen=True, idle_sec=10, mic_active=False, media_status="Playing"
    ).category == "watching"
    assert classify_local_activity(
        wm_class="steam_app_1234", title_local="Game", is_fullscreen=True, idle_sec=1, mic_active=False, media_status=""
    ).category == "gaming"
    assert classify_local_activity(
        wm_class="code", title_local="main.py", is_fullscreen=False, idle_sec=1, mic_active=True, media_status=""
    ).category == "meeting"
    assert classify_local_activity(
        wm_class="code", title_local="main.py", is_fullscreen=False, idle_sec=300, mic_active=False, media_status=""
    ).category == "idle"


def test_quiet_hours_wrap_midnight():
    assert in_quiet_hours("23:45", "23:30", "08:00") is True
    assert in_quiet_hours("03:10", "23:30", "08:00") is True
    assert in_quiet_hours("10:00", "23:30", "08:00") is False


def test_dnd_state_machine_and_transitions():
    sm = DndStateMachine(deep_focus_min=1, sedentary_remind_min=5, quiet_start="23:30", quiet_end="08:00")
    daytime = datetime(2026, 12, 17, 14, 0, 0)

    # 1. 全屏看视频 → 自动进入 DND
    obs_watch = classify_local_activity(
        wm_class="mpv", title_local="movie", is_fullscreen=True, idle_sec=5, mic_active=False, media_status="Playing"
    )
    ev1, _ = sm.evaluate(obs_watch, dt_sec=3.0, now_dt=daytime)
    assert ev1.dnd_active is True and ev1.dnd_reason == "fullscreen_watching"

    # 2. 退出全屏切回空闲 → 触发 dnd_ended 跃迁
    obs_idle = classify_local_activity(
        wm_class="plasmashell", title_local="", is_fullscreen=False, idle_sec=10, mic_active=False, media_status=""
    )
    ev2, tr2 = sm.evaluate(obs_idle, dt_sec=3.0, now_dt=daytime)
    assert ev2.dnd_active is False
    assert "dnd_ended" in tr2


@pytest.mark.asyncio
async def test_dnd_buffers_digest_and_releases_when_free(tmp_path: Path):
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "keyuyu.example.toml").write_text(
        '[hub]\ndata_dir = "data"\nassets_dir = "assets"\n[tts]\nprovider = "disabled"\n',
        encoding="utf-8",
    )
    cfg = ConfigManager(home=tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()

    current_act = {"category": "meeting", "dnd_active": True, "dnd_reason": "meeting_or_mic"}
    spoken: list[dict] = []
    bus.subscribe_handler("pet.speak", lambda ev: spoken.append(ev.data))

    mind = MindOrchestrator(
        config=cfg,
        db=db,
        bus=bus,
        llm=DummyLLM(),
        tts=DummyTTS(),  # type: ignore[arg-type]
        get_activity=lambda: current_act,
    )
    mind.start()

    # DND 期间日报入队 + 触发事件：必须静默缓冲，绝不打断开会
    db.enqueue_notification("daily_digest", "今日日报已出炉", "今天 3 条科技视频值得一看", payload={"digest_date": "2026-12-17"})
    await bus.publish("digest.ready", {"digest_date": "2026-12-17"})
    assert len(spoken) == 0
    assert len(db.list_pending_notifications()) == 1

    # 开会结束切回空闲 → 自动释放播报！
    current_act["category"] = "idle"
    current_act["dnd_active"] = False
    current_act["dnd_reason"] = ""
    await bus.publish("activity.transition", {"transition": "dnd_ended", "activity": current_act})
    assert len(spoken) == 1
    assert "今日日报" in spoken[0]["text"]
    assert len(db.list_pending_notifications()) == 0

    # 验证桌宠直接对话写入共享记忆（与 DSH 共用同一张表）
    reply = await mind.chat("今天有什么新视频？", with_tts=False)
    assert reply["track"] == "slow"
    mems = db.list_memories(limit=5)
    assert any(m["source"] == "pet_chat" for m in mems)
    await mind.stop()
