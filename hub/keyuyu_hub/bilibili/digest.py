"""「今日总览日报」聚合器。

将当天已处理的多条 B 站视频浓缩成一份每日简报，可选合成刻鱼鱼播报语音，
完成后通过事件总线推送给桌宠与待播报队列（DND 期间暂存，空闲时主动播报）。
"""
from __future__ import annotations

import logging
from typing import Any

from ..config import ConfigManager
from ..db import Database, local_today_str
from ..event_bus import EventBus
from ..providers.llm import LLMProvider
from ..providers.tts import LocalTTSProvider
from .prompts import daily_digest_request

log = logging.getLogger("keyuyu.digest")


class DailyDigestService:
    def __init__(
        self,
        *,
        config: ConfigManager,
        db: Database,
        bus: EventBus,
        llm: LLMProvider,
        tts: LocalTTSProvider,
    ) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.llm = llm
        self.tts = tts

    async def generate(self, date_str: str | None = None) -> dict[str, Any] | None:
        day = date_str or local_today_str()
        videos = [
            v for v in self.db.list_videos(limit=50, date=day)
            if v["status"] in ("summarized", "done")
        ]
        if not videos:
            return None

        items: list[dict[str, Any]] = []
        bvids: list[str] = []
        for brief in videos:
            full = self.db.get_video(brief["bvid"])
            if not full:
                continue
            bvids.append(full["bvid"])
            sums = full.get("summaries") or {}
            items.append({
                "bvid": full["bvid"],
                "title": full["title"],
                "owner_name": full["owner_name"],
                "review": (sums.get("review") or {}).get("content", ""),
                "highlight": (sums.get("highlight") or {}).get("content", ""),
            })

        sys_p, usr_p = daily_digest_request(day, items)
        res = await self.llm.complete(sys_p, usr_p, disable_reasoning=True)
        raw_text = res.text.strip()

        parts = [p.strip() for p in raw_text.split("\n", 1)]
        headline = parts[0][:60] if parts else f"{day} 共整理了 {len(items)} 条 B 站内容。"
        content = parts[1].strip() if len(parts) > 1 and parts[1].strip() else raw_text

        audio_path = ""
        segments: list[dict[str, Any]] = []
        tts_mode = str(self.config.get("schedule", "tts_kinds", "review") or "review")
        tts_provider = str(self.config.get("tts", "provider", "gptsovits_local") or "disabled")
        if tts_mode != "none" and tts_provider != "disabled":
            try:
                tts_res = await self.tts.synthesize_to_file(f"{headline}\n{content}", f"digest-{day}.wav")
                audio_path = tts_res.audio_path
                segments = tts_res.segments
            except Exception as exc:
                log.warning("日报语音合成降级跳过: %s", exc)

        digest = self.db.save_digest(
            day, bvids, headline, content, audio_path=audio_path, segments=segments
        )
        self.db.add_memory(
            "bilibili",
            f"生成了 {day} 的今日 B 站总览日报（{len(bvids)} 条视频）：{headline}",
            importance=7,
            tags=["digest", day],
        )
        self.db.enqueue_notification(
            kind="daily_digest",
            priority=80,
            title=f"{day} 今日 B 站日报已出炉",
            body=headline,
            payload={"digest_date": day, "video_count": len(bvids), "audio_path": audio_path},
        )
        await self.bus.publish("digest.ready", {
            "digest_date": day,
            "video_count": len(bvids),
            "headline": headline,
            "audio_path": audio_path,
        })
        return digest
