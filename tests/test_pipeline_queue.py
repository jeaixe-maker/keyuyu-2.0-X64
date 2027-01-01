"""流水线断点续传、单步降级、每日配额、跨天去重、Cookie 过期提醒与日报聚合测试。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from keyuyu_hub.bilibili.digest import DailyDigestService
from keyuyu_hub.bilibili.pipeline import VideoPipeline
from keyuyu_hub.bilibili.scheduler import FishingScheduler
from keyuyu_hub.config import ConfigManager
from keyuyu_hub.db import Database, local_today_str
from keyuyu_hub.event_bus import EventBus
from keyuyu_hub.providers.llm import LLMProvider, LLMResult
from keyuyu_hub.providers.tts import TTSResult


class FakeLLM(LLMProvider):
    def __init__(self, fail_kinds: set[str] | None = None) -> None:
        self.calls: list[str] = []
        self.fail_kinds = fail_kinds or set()

    async def complete(self, system: str, user: str, *, max_tokens: int | None = None, disable_reasoning: bool = True) -> LLMResult:
        for k in self.fail_kinds:
            if k in system:
                raise RuntimeError(f"模拟 {k} 失败")
        self.calls.append(system[:40])
        if "今日总览日报" in system:
            return LLMResult(text="今天 1 条硬核科技视频值得先看。\n\n完整日报内容：重点覆盖 Tesla T10 推理优化。", model="fake", provider="fake")
        return LLMResult(text="这是符合刻鱼鱼口吻的测试总结内容。", model="fake", provider="fake")


class FakeASR:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def transcribe(self, wav_path: Path) -> str:
        if self.fail:
            raise RuntimeError("ASR 服务离线")
        return "测试转写文本：使用 Tesla T10 进行推理。"


class FakeTTS:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def synthesize_to_file(self, text: str, output_rel_path: str) -> TTSResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("TTS 服务离线")
        return TTSResult(
            audio_path=output_rel_path,
            duration_s=2.4,
            segments=[{"text": text, "start_s": 0.0, "end_s": 2.4}],
        )


class FakeBili:
    def __init__(self, *, cookie_ok: bool = True, fail_dm: bool = False) -> None:
        self.cookie_ok = cookie_ok
        self.fail_dm = fail_dm

    async def check_cookie(self) -> dict[str, Any]:
        return {"ok": self.cookie_ok, "is_login": self.cookie_ok, "message": "ok" if self.cookie_ok else "expired"}

    async def zone_videos(self, rid: int, limit: int = 5):
        return (
            [
                {"bvid": "BV1aaa111111", "title": "视频一", "owner_mid": "1", "owner_name": "UP1", "duration_s": 300},
                {"bvid": "BV1bbb222222", "title": "视频二", "owner_mid": "2", "owner_name": "UP2", "duration_s": 300},
            ][:limit],
            [],
        )

    async def view(self, bvid: str) -> dict[str, Any]:
        return {
            "bvid": bvid,
            "aid": 1001,
            "cid": 2001,
            "title": f"测试标题-{bvid}",
            "desc_text": "视频简介",
            "duration_s": 300,
            "cover_url": "",
            "zone_rid": 36,
            "zone_name": "知识",
            "owner_mid": "1",
            "owner_name": "测试UP",
            "pubdate": 1700000000,
        }

    async def danmaku(self, cid: int) -> list[str]:
        if self.fail_dm:
            raise RuntimeError("弹幕 404")
        return ["厉害", "厉害！", "学到了"]

    async def comments(self, aid: int, *, pages: int = 3, page_size: int = 20):
        return [{"user": "观众A", "text": "写得非常清楚", "like": 99}]

    async def audio_url(self, bvid: str, cid: int) -> dict[str, Any]:
        raise RuntimeError("测试环境跳过真实音轨下载")


def _setup_env(tmp_path: Path) -> tuple[ConfigManager, Database, EventBus]:
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "keyuyu.example.toml").write_text(
        '[hub]\ndata_dir = "data"\n'
        '[bilibili]\nsessdata = "s"\nmax_video_minutes = 60\n'
        '[schedule]\ndaily_max_videos = 1\ndaily_max_minutes = 60\nauto_digest = true\ntts_kinds = "review"\n'
        '[asr]\nprovider = "paraformer_local"\n'
        '[tts]\nprovider = "gptsovits_local"\n',
        encoding="utf-8",
    )
    cfg = ConfigManager(home=tmp_path)
    db = Database(cfg.db_path)
    bus = EventBus()
    return cfg, db, bus


@pytest.mark.asyncio
async def test_pipeline_graceful_degradation_and_resume(tmp_path: Path):
    cfg, db, bus = _setup_env(tmp_path)
    llm = FakeLLM()
    tts = FakeTTS(fail=True)  # 故意让 TTS 失败，验证文字保留
    pipe = VideoPipeline(
        config=cfg,
        db=db,
        bus=bus,
        bili_factory=lambda: FakeBili(fail_dm=True),  # 故意让弹幕 + 音轨都失败
        llm=llm,
        asr=FakeASR(fail=True),  # type: ignore[arg-type]
        tts=tts,  # type: ignore[arg-type]
    )

    rec = await pipe.process("BV1aaa111111")
    assert rec["status"] == "done"
    assert set(rec["summaries"].keys()) == {"review", "video", "highlight", "danmaku", "comment"}
    assert len(rec["warnings"]) >= 3  # 弹幕、音轨、TTS 均降级记录告警

    # 再次调用（非 force）应直接命中已完成记录，不再重复调 LLM
    prev_calls = len(llm.calls)
    rec2 = await pipe.process("BV1aaa111111")
    assert rec2["bvid"] == "BV1aaa111111"
    assert len(llm.calls) == prev_calls


@pytest.mark.asyncio
async def test_scheduler_quota_dedup_cookie_alert_and_digest(tmp_path: Path):
    cfg, db, bus = _setup_env(tmp_path)
    db.upsert_subscription("zone", "36", "知识", max_per_run=2)

    events: list[str] = []
    bus.subscribe_handler("*", lambda ev: events.append(ev.type))

    llm = FakeLLM()
    tts = FakeTTS(fail=False)
    pipe = VideoPipeline(
        config=cfg, db=db, bus=bus,
        bili_factory=lambda: FakeBili(cookie_ok=False),
        llm=llm, asr=FakeASR(fail=True), tts=tts,  # type: ignore[arg-type]
    )
    digest_svc = DailyDigestService(config=cfg, db=db, bus=bus, llm=llm, tts=tts)  # type: ignore[arg-type]
    sched = FishingScheduler(
        config=cfg, db=db, bus=bus,
        bili_factory=lambda: FakeBili(cookie_ok=False),
        pipeline=pipe, digest_service=digest_svc,
    )

    # 每日配额 daily_max_videos = 1
    res = await sched.run_fish_round()
    assert res["count"] == 1
    assert res["digest_ready"] is True
    assert "bili.cookie_expired" in events
    assert "digest.ready" in events

    digest = db.get_digest(local_today_str())
    assert digest is not None and digest["video_count"] == 1
    assert "Tesla T10" in digest["content"]

    # 再次跑一轮：已达今日配额上限，不会重复抓
    res2 = await sched.run_fish_round()
    assert res2["count"] == 0
    assert "配额上限" in res2.get("skipped_reason", "")

    # 验证持久化任务断点恢复
    job = db.enqueue_job("watch_video", {"bvid": "BV1bbb222222"})
    claimed = db.claim_next_job()
    assert claimed is not None and claimed["id"] == job["id"]
    recovered = db.recover_interrupted_jobs()
    assert recovered == 1
