"""番茄钟、定时备忘提醒、显式看屏/看镜头意图、趴桌打盹检测与音乐律动灯效单元测试。"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

from keyuyu_hub.db import Database
from keyuyu_hub.mind.companion import parse_focus_command, parse_reminder_command
from keyuyu_hub.mind.look_tool import detect_look_intent
from keyuyu_hub.providers.a200_depth import NapDetector
from keyuyu_hub.providers.led import compute_led_frame


def test_parse_focus_commands() -> None:
    assert parse_focus_command("刻鱼鱼，陪我专注 25 分钟") == {"action": "start", "minutes": 25}
    assert parse_focus_command("帮我专注半小时") == {"action": "start", "minutes": 30}
    assert parse_focus_command("开启番茄钟") == {"action": "start", "minutes": 25}
    assert parse_focus_command("专注两小时") == {"action": "start", "minutes": 120}
    assert parse_focus_command("结束专注吧") == {"action": "stop"}
    assert parse_focus_command("今天天气真不错") is None


def test_parse_reminder_commands() -> None:
    tz = timezone(timedelta(hours=8))
    ref = datetime(2026, 12, 17, 22, 0, 0, tzinfo=tz)

    r1 = parse_reminder_command("20分钟后提醒我拿外卖", now=ref)
    assert r1 is not None and r1["action"] == "add"
    assert r1["fire_at"] == datetime(2026, 12, 17, 22, 20, 0, tzinfo=tz)
    assert "拿外卖" in r1["text"]

    r2 = parse_reminder_command("半小时后叫我关火", now=ref)
    assert r2 is not None and r2["fire_at"] == datetime(2026, 12, 17, 22, 30, 0, tzinfo=tz)

    r3 = parse_reminder_command("明天下午三点半提醒我开会", now=ref)
    assert r3 is not None and r3["fire_at"] == datetime(2026, 12, 18, 15, 30, 0, tzinfo=tz)
    assert "开会" in r3["text"]

    r4 = parse_reminder_command("查看提醒", now=ref)
    assert r4 == {"action": "list"}


def test_detect_look_intent() -> None:
    assert detect_look_intent("刻鱼鱼，帮我看看屏幕上这个报错") == "screen"
    assert detect_look_intent("你看我手里拿的是什么") == "camera"
    assert detect_look_intent("今天晚饭吃什么") == ""


def test_nap_detector_transitions() -> None:
    det = NapDetector(nap_sec=5.0)
    upright = np.full((120, 120), 680, dtype=np.uint16)
    slouched = np.full((120, 120), 620, dtype=np.uint16)

    # 正常坐姿活动
    assert det.update(upright, present=True, fg_y_norm=-0.08, now=1.0) == ""
    # 趴桌低头且静止超过 5s（首帧 10.0 为俯身动作，11.0 起进入静止）-> nap_started
    ev = ""
    for t in (10.0, 11.0, 13.0, 16.5):
        ev = det.update(slouched, present=True, fg_y_norm=0.35, now=t)
    assert ev == "nap_started" and det.napping is True

    # 抬头起身连续 3 帧 -> nap_ended
    ev2 = ""
    for t in (20.0, 20.5, 21.0):
        ev2 = det.update(upright, present=True, fg_y_norm=-0.05, now=t)
    assert ev2 == "nap_ended" and det.napping is False


def test_db_reminders_and_music_led(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    it = db.add_reminder("拿外卖", "2026-12-17T22:20:00+08:00")
    assert it["status"] == "pending"
    assert len(db.list_due_reminders("2026-12-17T22:19:59+08:00")) == 0
    due = db.list_due_reminders("2026-12-17T22:20:01+08:00")
    assert len(due) == 1 and due[0]["text"] == "拿外卖"
    assert db.mark_reminder_status(it["id"], "fired") is True
    assert len(db.list_due_reminders("2026-12-17T22:25:00+08:00")) == 0

    frame = compute_led_frame(
        now=1.25,
        mind={"valence": 0.5, "energy": 0.7},
        activity={"category": "coding", "media_status": "Playing", "dnd_active": False, "dnd_reason": ""},
    )
    assert frame["mode"] == "ambient:music_rhythm"


def test_describe_time_and_scene() -> None:
    from keyuyu_hub.bilibili.prompts import describe_time_and_scene

    tz = timezone(timedelta(hours=8))
    dt = datetime(2026, 12, 18, 1, 35, 0, tzinfo=tz)
    lines = describe_time_and_scene(
        activity={"category": "coding", "dnd_active": True, "sedentary_sec": 2400},
        environment={
            "ambient_light": "dark",
            "facing_mode": "facing",
            "distance_cm": 46.0,
            "napping": False,
            "identity_state": "owner",
        },
        now_dt=dt,
    )
    joined = "\n".join(lines)
    assert "01:35" in joined and "（凌晨）" in joined and "40 分钟" in joined
    assert "关灯/极暗" in joined and "46cm" in joined and "主人本人独处" in joined


def test_infer_expression_and_motion() -> None:
    from keyuyu_hub.mind.orchestrator import infer_expression_and_motion

    assert infer_expression_and_motion("别乱说，才不是因为担心你呢。")[0] == "害羞"
    assert infer_expression_and_motion("又在偷懒磨洋工？哼。")[0] == "鼓腮"
    assert infer_expression_and_motion("咦？居然一次跑通了？")[0] == "惊讶"
    assert infer_expression_and_motion("……你确定要这么改吗，无语。")[0] == "无语"
    assert infer_expression_and_motion("今天效率不错，太好了！")[0] == "开心"
    assert infer_expression_and_motion("抱歉，这个确实可惜。")[0] == "悲伤"
    assert infer_expression_and_motion("容我分析一下这里的依赖逻辑。")[0] == "思考"


def test_detect_app_tag_and_keyuyu_pool() -> None:
    from keyuyu_hub.activity.classifier import detect_app_tag
    from keyuyu_hub.mind.orchestrator import FAST_TRACK_MAP, DEFAULT_FAST_LINES, KEY_EXPRESSIONS

    assert detect_app_tag("firefox", "哔哩哔哩 (゜-゜)つロ 干杯~-bilibili") == "bilibili"
    assert detect_app_tag("linuxqq", "好友聊天") == "qq"
    assert detect_app_tag("wechat", "微信") == "weixin"
    assert detect_app_tag("google-chrome", "淘宝网 - 淘！我喜欢") == "taobao"
    assert detect_app_tag("firefox", "微博 – 随时随地发现新鲜事") == "weibo"
    assert detect_app_tag("yesplaymusic", "正在播放") == "yunyinyue"
    assert detect_app_tag("firefox", "随便网页", media_player="netease-cloud-music") == "yunyinyue"
    assert detect_app_tag("chromium", "饿了么外卖") == "eleme"
    assert detect_app_tag("chromium", "美团外卖") == "meituan"
    assert detect_app_tag("code", "main.py - VS Code") == "ide"
    assert detect_app_tag("konsole", "bash") == "terminal"
    assert detect_app_tag("firefox", "FastAPI Documentation - GitHub") == "docs"
    assert detect_app_tag("dolphin", "Home") == ""

    for trig in (
        "resume_short", "resume_long", "morning_resume", "awake",
        "random_ask", "random_cute", "random_homework", "random_work",
        "outdoor", "eat", "buy",
        "app_bilibili", "app_qq", "app_weixin", "app_taobao",
        "app_weibo", "app_yunyinyue", "app_eleme", "app_meituan",
        "app_ide", "app_terminal", "app_docs", "game_exit", "think",
    ):
        assert trig in FAST_TRACK_MAP
        keys = FAST_TRACK_MAP[trig][0]
        assert len(keys) >= 2
        for k in keys:
            assert k in DEFAULT_FAST_LINES and len(DEFAULT_FAST_LINES[k]) >= 4
            assert k in KEY_EXPRESSIONS

    for trig in ("digest_ready", "cookie_expired", "reminder_due"):
        assert trig in FAST_TRACK_MAP
        for k in FAST_TRACK_MAP[trig][0]:
            assert k in DEFAULT_FAST_LINES and k in KEY_EXPRESSIONS


def test_emotion_profile_routing(tmp_path) -> None:
    import json
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.providers.tts import LocalTTSProvider

    ref_dir = tmp_path / "assets" / "gptsovits" / "default" / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("calm-ref.wav", "happy-ref.wav", "shy-ref.wav", "angry-ref.wav", "sleepy-ref.wav"):
        (ref_dir / fn).write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    emo_cfg = {
        "default": "calm",
        "expression_map": {"生气": "angry", "严肃": "angry", "开心": "happy", "害羞": "shy", "悲伤": "sleepy", "默认": "calm"},
        "profiles": {
            "calm": {"ref_audio": "assets/gptsovits/default/ref/calm-ref.wav", "ref_text": "平静参考。"},
            "angry": {"ref_audio": "assets/gptsovits/default/ref/angry-ref.wav", "ref_text": "严肃参考。"},
            "happy": {"ref_audio": "assets/gptsovits/default/ref/happy-ref.wav", "ref_text": "开心参考。"},
            "shy": {"ref_audio": "assets/gptsovits/default/ref/shy-ref.wav", "ref_text": "害羞参考。"},
            "sleepy": {"ref_audio": "assets/gptsovits/default/ref/sleepy-ref.wav", "ref_text": "困倦参考。"},
        },
    }
    (ref_dir / "emotions.json").write_text(json.dumps(emo_cfg, ensure_ascii=False), encoding="utf-8")

    cfg = ConfigManager(tmp_path)
    tts = LocalTTSProvider(cfg)
    angry = tts.resolve_emotion_profile("生气")
    serious = tts.resolve_emotion_profile("严肃")
    happy = tts.resolve_emotion_profile("开心")
    shy = tts.resolve_emotion_profile("害羞")
    sleepy = tts.resolve_emotion_profile("悲伤")
    calm = tts.resolve_emotion_profile("默认")
    assert angry["emotion"] == "angry" and angry["ref_audio"].endswith("angry-ref.wav")
    assert serious["emotion"] == "angry" and serious["ref_audio"].endswith("angry-ref.wav")
    assert happy["emotion"] == "happy" and happy["ref_audio"].endswith("happy-ref.wav")
    assert shy["emotion"] == "shy" and shy["ref_audio"].endswith("shy-ref.wav")
    assert sleepy["emotion"] == "sleepy" and sleepy["ref_audio"].endswith("sleepy-ref.wav")
    assert calm["emotion"] == "calm" and calm["ref_audio"].endswith("calm-ref.wav")


def test_streaming_tts_chunks_published(tmp_path) -> None:
    import asyncio
    from types import SimpleNamespace
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import EventBus
    from keyuyu_hub.mind.orchestrator import MindOrchestrator

    cfg = ConfigManager(tmp_path)
    cfg.raw.setdefault("tts", {})["provider"] = "gptsovits_local"
    db = Database(cfg.db_path)
    bus = EventBus()
    events: list[tuple[str, dict]] = []

    async def _cap(ev):
        events.append((ev.type, dict(ev.data)))

    bus.subscribe_handler("pet.speak", _cap)
    bus.subscribe_handler("pet.speak_chunk", _cap)

    class _FakeLLM:
        async def complete(self, system, user, **kwargs):
            return SimpleNamespace(text="第一句收好了。第二句马上到。")

    class _FakeStreamTTS:
        async def synthesize_stream_chunks(self, text, file_prefix, *, emotion="默认"):
            assert emotion in ("默认", "微笑", "开心", "思考", "严肃", "眨眼", "害羞", "鼓腮", "生气", "惊讶", "无语", "悲伤")
            yield {"chunk_index": 0, "chunk_total": 2, "text": "第一句收好了。", "audio_path": "c0.wav", "audio_url": "/api/audio/c0.wav", "duration_s": 1.1}
            yield {"chunk_index": 1, "chunk_total": 2, "text": "第二句马上到。", "audio_path": "c1.wav", "audio_url": "/api/audio/c1.wav", "duration_s": 1.2}

    mind = MindOrchestrator(
        config=cfg,
        db=db,
        bus=bus,
        llm=_FakeLLM(),
        tts=_FakeStreamTTS(),
        get_activity=lambda: {"category": "idle", "dnd_active": False},
    )

    async def _run():
        res = await mind.chat("测试流式语音", with_tts=True)
        await asyncio.sleep(0.05)
        return res

    res = asyncio.run(_run())
    assert res["chunk_index"] == 0 and res["chunk_total"] == 2
    assert res["audio_url"] == "/api/audio/c0.wav"
    chunk_evs = [d for t, d in events if t == "pet.speak_chunk"]
    assert len(chunk_evs) == 1
    assert chunk_evs[0]["utterance_id"] == res["utterance_id"]
    assert chunk_evs[0]["chunk_index"] == 1
    assert chunk_evs[0]["audio_url"] == "/api/audio/c1.wav"


def test_audition_blocks_all_gestures(tmp_path) -> None:
    import asyncio
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import Event, EventBus
    from keyuyu_hub.mind.orchestrator import MindOrchestrator

    cfg = ConfigManager(tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()
    spoken: list[dict] = []
    stopped: list[dict] = []

    async def _cap_speak(ev):
        spoken.append(dict(ev.data))

    async def _cap_stop(ev):
        stopped.append(dict(ev.data))

    bus.subscribe_handler("pet.speak", _cap_speak)
    bus.subscribe_handler("pet.stop_audio", _cap_stop)

    mind = MindOrchestrator(
        config=cfg,
        db=db,
        bus=bus,
        llm=None,  # type: ignore[arg-type]
        tts=None,  # type: ignore[arg-type]
        get_activity=lambda: {"category": "idle", "dnd_active": False},
    )

    async def _run():
        await mind.start_audition(emotion="all", gap_sec=0.2)
        assert mind.is_auditioning() is True
        await asyncio.sleep(0.05)
        cnt_before = len(spoken)
        # 试播期间所有手势（隔空前推静音、轻拍、摸头、挥手、趴睡）与外部快轨必须全部被无视
        for g in ("air_push", "air_poke", "air_pat", "wave", "nap_started"):
            await mind._on_vision_event(Event(type="vision.event", data={"kind": g}))
        res = await mind.emit_fast_track("wake_ack", force=True)
        assert res is None
        assert len(stopped) == 0
        assert len(spoken) == cnt_before
        await mind.stop_audition()
        assert mind.is_auditioning() is False
        # 停止试播后手势与快轨恢复正常
        res2 = await mind.emit_fast_track("wake_ack", force=True)
        assert res2 is not None and res2["voice_key"] == "wake_ack"

    asyncio.run(_run())


def test_app_opened_fires_immediately_after_boot(tmp_path, monkeypatch) -> None:
    import asyncio
    from keyuyu_hub.activity.mpris_sensor import MediaInfo
    from keyuyu_hub.activity.service import ActivityService
    from keyuyu_hub.activity.x11_sensor import X11WindowInfo
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import EventBus

    cfg = ConfigManager(tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()
    fired: list[str] = []

    async def _cap(ev):
        fired.append(str(ev.data.get("app") or ""))

    bus.subscribe_handler("activity.app_opened", _cap)
    svc = ActivityService(cfg, db, bus)
    # 模拟刚开机仅 15 秒（time.monotonic() 远小于 5400 秒）
    now_t = [15.0]
    monkeypatch.setattr("keyuyu_hub.activity.service.time.monotonic", lambda: now_t[0])

    wins = iter([
        X11WindowInfo("antigravity", "IDE", False, 1, True, win_id="0x1001", pid=1001),
        X11WindowInfo("com._0xtangerine.yesplaymusic", "YesPlayMusic", False, 1, True, win_id="0x2001", pid=2001),
        X11WindowInfo("antigravity", "IDE", False, 1, True, win_id="0x1001", pid=1001),
        X11WindowInfo("com._0xtangerine.yesplaymusic", "YesPlayMusic", False, 1, True, win_id="0x2001", pid=2001),
        X11WindowInfo("com._0xtangerine.yesplaymusic", "YesPlayMusic", False, 1, True, win_id="0x2002", pid=2002),
        X11WindowInfo("linuxqq", "QQ", False, 1, True, win_id="0x3001", pid=3001),
    ])

    async def _poll_x11():
        return next(wins)

    async def _poll_mpris():
        return MediaInfo()

    async def _poll_mic():
        return False

    svc.x11.poll = _poll_x11  # type: ignore[method-assign]
    svc.mpris.poll = _poll_mpris  # type: ignore[method-assign]
    svc.mic.is_mic_active = _poll_mic  # type: ignore[method-assign]

    async def _run():
        await svc.poll_once()  # 首帧基线 (antigravity)
        await svc.poll_once()  # 首次冷启动 YesPlayMusic (pid=2001) -> 立刻触发
        await svc.poll_once()  # 切回 Antigravity (已见 pid/win) -> 静默
        await svc.poll_once()  # Alt-Tab 切回同一个 YesPlayMusic (pid=2001) -> 静默不烦人
        now_t[0] = 20.0
        await svc.poll_once()  # 退出后重新冷启动 YesPlayMusic (新 pid=2002) -> 立刻再触发！
        now_t[0] = 22.0
        await svc.poll_once()  # 2 秒后紧接着冷启动 QQ (新 pid=3001，无跨应用冷却) -> 立刻触发！

    asyncio.run(_run())
    assert fired == ["yunyinyue", "yunyinyue", "qq"]


def test_music_mcp_ducking_cover_color_and_gestures(tmp_path) -> None:
    import asyncio
    import cv2
    import numpy as np
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import Event, EventBus
    from keyuyu_hub.mind.orchestrator import MindOrchestrator
    from keyuyu_hub.providers.led import compute_led_frame
    from keyuyu_hub.providers.music_mcp import YesPlayMusicService, extract_dominant_rgb

    # 1. 封面主色提取 + LED 封面呼吸色（BGR: 蓝色通道 240、绿色 170、红色 30）
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, :] = (240, 170, 30)
    ok_enc, enc = cv2.imencode(".jpg", img)
    assert ok_enc
    rgb = extract_dominant_rgb(enc.tobytes())
    assert rgb[2] > rgb[0] and len(rgb) == 3
    frame = compute_led_frame(
        now=1.0,
        mind={"valence": 0.2, "energy": 0.7},
        activity={"category": "coding", "dnd_active": False},
        music_rgb=tuple(rgb),
        music_playing=True,
    )
    assert frame["mode"] == "ambient:music_cover"

    # 2. 智能压音 & 恢复 + 3D 手势切歌/暂停 + 趴桌渐弱暂停
    cfg = ConfigManager(tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()
    ms = YesPlayMusicService(cfg, bus)
    ms._available = True
    ms._playing = True
    ms._volume = 0.8
    ms._track = {"id": "123", "title": "测试歌", "artist": "测试歌手", "album": "测试专辑"}
    calls: list[tuple[str, dict]] = []

    async def _fake_call(name, arguments=None, *, timeout=4.0):
        calls.append((name, dict(arguments or {})))
        if name == "get_now_playing":
            return {"content": [{"type": "text", "text": '{"playing": true, "volume": 0.8, "position": 12.0, "duration": 200, "track": {"id": "123", "title": "测试歌", "artist": "测试歌手", "album": "测试专辑"}}'}]}
        return {"content": [{"type": "text", "text": '{"ok": true}'}]}

    ms.call_mcp_tool = _fake_call  # type: ignore[method-assign]
    mind = MindOrchestrator(
        config=cfg,
        db=db,
        bus=bus,
        llm=None,  # type: ignore[arg-type]
        tts=None,  # type: ignore[arg-type]
        get_activity=lambda: {"category": "idle", "dnd_active": False},
        music_service=ms,
    )

    async def _run():
        # 说话压音到 0.25x，停止播报立即恢复 0.8
        await ms._on_pet_speak(Event(type="pet.speak", data={"audio_url": "/assets/voice_pool/wake_ack.wav", "text": "我在"}))
        assert ms._duck_saved_vol == 0.8
        assert calls[-1] == ("control_playback", {"action": "volume", "value": 0.2})
        await ms._on_pet_stop_audio(Event(type="pet.stop_audio", data={}))
        assert ms._duck_saved_vol is None
        assert calls[-1] == ("control_playback", {"action": "volume", "value": 0.8})

        # 听歌期间 3D 左滑切下一首
        await mind._on_vision_event(Event(type="vision.event", data={"kind": "air_swipe_left"}))
        assert ("control_playback", {"action": "next"}) in calls

        # 趴桌小憩渐弱暂停
        ok_nap = await ms.fade_pause_for_nap()
        assert ok_nap is True
        assert ("control_playback", {"action": "pause"}) in calls

    asyncio.run(_run())


def test_fast_track_utterances_synced_to_llm_and_barge_in(tmp_path) -> None:
    import asyncio
    from types import SimpleNamespace
    from keyuyu_hub.bilibili.prompts import build_shared_context
    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import Event, EventBus
    from keyuyu_hub.mind.orchestrator import MindOrchestrator

    cfg = ConfigManager(tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()
    captured_systems: list[str] = []
    stop_events: list[dict] = []

    async def _cap_stop(ev):
        stop_events.append(dict(ev.data))

    bus.subscribe_handler("pet.stop_audio", _cap_stop)

    class _CapLLM:
        async def complete(self, system, user, **kwargs):
            captured_systems.append(system)
            return SimpleNamespace(text="这首古典戏腔编排得很有章法，确实值得听。")

    mind = MindOrchestrator(
        config=cfg,
        db=db,
        bus=bus,
        llm=_CapLLM(),
        tts=None,  # type: ignore[arg-type]
        get_activity=lambda: {"category": "idle", "dnd_active": False},
    )
    mind.start()

    async def _run():
        # 1. 快轨播放网易云音乐台词 -> 实时写入 15 分钟短期记忆环
        await mind.emit_fast_track("app_yunyinyue", force=True, key="app_yunyinyue_2")
        # 试播测试台词不应污染记忆环
        await mind.emit_fast_track("app_ide", force=True, key="app_ide_1", _from_audition=True)
        lines = mind.recent_utterances_lines()
        assert len(lines) == 1
        assert "主人打开网易云音乐" in lines[0] and "古典戏腔" in lines[0]

        # 2. 紧接着用户顺着话茬追问（哪怕只说「真的假的」不含关键词）-> 副屏 chat() 联合命中音乐/桌搭 Lorebook！
        await mind.chat("真的假的，你平时还听戏曲？", with_tts=False)
        assert captured_systems and "古典戏腔" in captured_systems[-1]
        assert "摇滚" in captured_systems[-1] and "电子乐" in captured_systems[-1]

        await mind.emit_fast_track("random_cute", force=True, key="random_cute_1")
        await mind.chat("真的假的啊？", with_tts=False)
        assert "机械键盘" in captured_systems[-1]

        # 3. DSH 共享上下文同样包含刚才桌宠随口说过的话与 keyuyu_music 指引
        dsh_ctx = build_shared_context(
            subscriptions=[],
            recent_videos=[],
            today_digest=None,
            mind=db.get_mind_state(),
            memories=[],
            recent_utterances=lines,
        )
        assert "古典戏腔" in dsh_ctx and "keyuyu_music" in dsh_ctx

        # 4. 开口即淡出打断（Barge-in）：barge_in=True 发 150ms 淡出，非 barge_in 的普通 awake 不误伤
        await bus.publish("pet.voice_state", {"state": "listening", "barge_in": True})
        assert len(stop_events) == 1
        assert stop_events[0]["reason"] == "barge_in" and stop_events[0]["fade_ms"] == 150
        await bus.publish("pet.voice_state", {"state": "awake", "source": "wake"})
        assert len(stop_events) == 1

    asyncio.run(_run())


def test_llm_stream_to_tts_stream_parallel_pipeline(tmp_path: Path) -> None:
    """验证 LLM-Stream -> TTS-Stream 并行管线：首句落地即立刻触发首音播报，不必等整段 LLM 生成结束。"""
    import asyncio
    import io
    import wave

    from keyuyu_hub.config import ConfigManager
    from keyuyu_hub.db import Database
    from keyuyu_hub.event_bus import DshBridge, EventBus
    from keyuyu_hub.mind.orchestrator import MindOrchestrator
    from keyuyu_hub.providers.tts import LocalTTSProvider

    cfg = ConfigManager(tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()

    def _make_wav(duration_s: float = 0.25) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00\x00" * int(16000 * duration_s))
        return buf.getvalue()

    async def _run():
        timeline: list[str] = []
        sent_two_gate = asyncio.Event()

        class _StreamingLLM:
            async def complete_stream(self, system, user, **_kw):
                timeline.append("llm:sent0")
                yield "首句已经到了。"
                # 模拟大模型仍在慢速生成第二句：此时首句 TTS 应已抢先播报 pet.speak！
                await asyncio.wait_for(sent_two_gate.wait(), timeout=2.0)
                timeline.append("llm:sent1")
                yield "第二句紧接着跟上。"

        class _FastTTS:
            async def synthesize_one(self, text: str, *, emotion: str = "") -> bytes:
                timeline.append(f"tts:{text}")
                return _make_wav(0.25)

        speak_events: list[dict] = []
        chunk_events: list[dict] = []

        async def _on_speak(ev):
            speak_events.append(ev.data)
            timeline.append("bus:pet.speak")
            # 收到首音播报后再放行 LLM 第二句，证明首音确实不等 LLM 收尾！
            sent_two_gate.set()

        async def _on_chunk(ev):
            chunk_events.append(ev.data)

        bus.subscribe_handler("pet.speak", _on_speak)
        bus.subscribe_handler("pet.speak_chunk", _on_chunk)

        mind = MindOrchestrator(
            config=cfg,
            db=db,
            bus=bus,
            llm=_StreamingLLM(),
            tts=_FastTTS(),
            get_activity=lambda: {"category": "idle", "dnd_active": False},
        )
        mind.start()

        res = await mind.chat("随便聊聊", with_tts=True)
        # 等后台第 2 句 TTS 跑完
        if mind._stream_tts_task is not None:
            await mind._stream_tts_task
        assert res["text"] == "首句已经到了。第二句紧接着跟上。"
        assert res["audio_url"].endswith("-c0.wav")
        assert len(speak_events) == 1
        assert timeline.index("bus:pet.speak") < timeline.index("llm:sent1")
        audio_chunks = [c for c in chunk_events if c.get("audio_url")]
        assert len(audio_chunks) == 1
        assert audio_chunks[0]["text"] == "第二句紧接着跟上。"

        # 顺带验证 DshBridge.rpc_stream 接收 rpc.chunk + rpc.response
        bridge = DshBridge()

        class _FakeWs:
            async def send_json(self, msg):
                rid = msg["id"]
                assert msg["params"].get("stream") is True
                bridge.push_rpc_chunk(rid, "剑光")
                bridge.push_rpc_chunk(rid, "如我。")
                bridge.resolve_rpc(rid, result={"text": "剑光如我。"})

        bridge.attach(_FakeWs(), {"test": True})
        got = [d async for d in bridge.rpc_stream("llm.complete", {"user": "hi"})]
        assert got == ["剑光", "如我。"]

        # 验证 LocalTTSProvider.synthesize_to_file 启用 4 句批量合成并保持零漂移句段时间戳
        tts_prov = LocalTTSProvider(cfg)
        batch_calls: list[list[str]] = []

        async def _fake_batch(sents: list[str], *, emotion: str = "") -> bytes:
            batch_calls.append(list(sents))
            return _make_wav(1.0)

        tts_prov.synthesize_batch = _fake_batch  # type: ignore[method-assign]
        t_res = await tts_prov.synthesize_to_file(
            "第一句测试。第二句测试。第三句测试。第四句测试。",
            "batch-test.wav",
            emotion="平静",
        )
        assert len(batch_calls) == 1 and len(batch_calls[0]) == 4
        assert len(t_res.segments) == 4
        assert abs(t_res.segments[-1]["end_s"] - t_res.duration_s) < 0.01

    asyncio.run(_run())
