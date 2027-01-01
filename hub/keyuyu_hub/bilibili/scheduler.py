"""每日定时调度器（Cron）与 SQLite 持久化任务队列执行器。

补齐老项目欠缺的关键生产能力：
- 持久化任务队列 + 服务重启后自动断点续传；
- 每日条数配额与总时长配额保护；
- 跨天 BV 去重（已看过的视频永不重复抓）；
- 每日定时开渔 + 自动聚合「今日总览日报」；
- Cookie 过期主动检测并推送事件与通知提醒。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Callable

from ..config import ConfigManager
from ..db import Database, local_today_str
from ..event_bus import EventBus
from .client import BiliClient
from .digest import DailyDigestService
from .pipeline import VideoPipeline

log = logging.getLogger("keyuyu.scheduler")


class FishingScheduler:
    def __init__(
        self,
        *,
        config: ConfigManager,
        db: Database,
        bus: EventBus,
        bili_factory: Callable[[], BiliClient],
        pipeline: VideoPipeline,
        digest_service: DailyDigestService,
    ) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.bili_factory = bili_factory
        self.pipeline = pipeline
        self.digest_service = digest_service
        self._running = False
        self._worker_task: asyncio.Task[None] | None = None
        self._cron_task: asyncio.Task[None] | None = None
        self._last_cron_date: str = ""
        self.current_job: dict[str, Any] | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        recovered = self.db.recover_interrupted_jobs()
        if recovered:
            log.info("已恢复 %d 个上次中断的任务（断点续传）", recovered)
        self._worker_task = asyncio.create_task(self._worker_loop(), name="keyuyu-job-worker")
        self._cron_task = asyncio.create_task(self._cron_loop(), name="keyuyu-daily-cron")

    async def stop(self) -> None:
        self._running = False
        for t in (self._worker_task, self._cron_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass

    async def _cron_loop(self) -> None:
        while self._running:
            try:
                if self.config.get("schedule", "enabled", True):
                    target_hhmm = str(self.config.get("schedule", "daily_time", "08:00") or "08:00")
                    now = datetime.now()
                    today = now.strftime("%Y-%m-%d")
                    hhmm = now.strftime("%H:%M")
                    if hhmm == target_hhmm and self._last_cron_date != today:
                        self._last_cron_date = today
                        log.info("每日定时开渔触发 (%s %s)", today, target_hhmm)
                        self.db.enqueue_job(
                            "fish_round",
                            {"trigger": "daily_cron", "date": today},
                            dedup_key=f"cron:{today}",
                        )
            except Exception as exc:
                log.warning("Cron 检查异常: %s", exc)
            await asyncio.sleep(20)

    async def _worker_loop(self) -> None:
        while self._running:
            job = self.db.claim_next_job()
            if job is None:
                self.current_job = None
                await asyncio.sleep(1.5)
                continue
            self.current_job = job
            await self._execute_job(job)
            self.current_job = None

    async def _execute_job(self, job: dict[str, Any]) -> None:
        job_id = int(job["id"])
        jtype = job["job_type"]
        payload = job.get("payload") or {}
        try:
            if jtype == "watch_video":
                bvid = str(payload["bvid"])
                force = bool(payload.get("force", False))
                self.db.update_job(job_id, stage=f"processing:{bvid}")
                await self.pipeline.process(bvid, force=force)
                self.db.update_job(job_id, status="done", stage="done")
            elif jtype == "fish_round":
                limit = payload.get("limit")
                await self.run_fish_round(limit=int(limit) if limit else None, job_id=job_id)
                self.db.update_job(job_id, status="done", stage="done")
            elif jtype == "daily_digest":
                day = payload.get("date") or local_today_str()
                self.db.update_job(job_id, stage=f"digest:{day}")
                await self.digest_service.generate(day)
                self.db.update_job(job_id, status="done", stage="done")
            else:
                self.db.update_job(job_id, status="skipped", error_msg=f"未知任务类型: {jtype}")
        except Exception as exc:
            log.error("任务 #%d (%s) 失败: %s", job_id, jtype, exc)
            retryable = job["attempts"] < job["max_attempts"]
            self.db.update_job(
                job_id,
                status="pending" if retryable else "failed",
                error_msg=str(exc)[:400],
            )
            await self.bus.publish("bili.job_error", {"job_id": job_id, "job_type": jtype, "error": str(exc)})

    async def run_fish_round(self, *, limit: int | None = None, job_id: int | None = None) -> dict[str, Any]:
        """执行一轮开渔：检测 Cookie → 收集订阅候选 → 跨天去重 + 每日配额筛选 → 逐条处理 → 自动生成日报。"""
        bili = self.bili_factory()
        today = local_today_str()

        # 1. Cookie 过期主动检测
        sess = str(self.config.get("bilibili", "sessdata", "") or "").strip()
        if sess:
            ck = await bili.check_cookie()
            if not ck.get("is_login"):
                msg = f"B 站 Cookie 可能已过期（{ck.get('message')}），请到设置页更新 SESSDATA。"
                self.db.enqueue_notification(
                    kind="cookie_expired",
                    priority=95,
                    title="B 站登录态已过期",
                    body=msg,
                )
                await self.bus.publish("bili.cookie_expired", {"message": msg})

        # 2. 计算今日剩余配额
        usage = self.db.daily_usage(today)
        daily_max_videos = int(self.config.get("schedule", "daily_max_videos", 6))
        daily_max_min = int(self.config.get("schedule", "daily_max_minutes", 180))
        remain_count = max(0, daily_max_videos - usage["count"])
        remain_sec = max(0, daily_max_min * 60 - usage["total_duration_s"])
        if limit is not None:
            remain_count = min(remain_count, max(1, int(limit)))

        if remain_count <= 0:
            return {"count": 0, "items": [], "skipped_reason": f"已达今日条数配额上限 ({daily_max_videos})"}

        # 3. 收集订阅候选（单源失败只记告警不阻断整轮）
        subs = self.db.list_subscriptions(enabled_only=True)
        candidates: list[dict[str, Any]] = []
        seen_bvid: set[str] = set()
        warnings: list[str] = []

        for sub in subs:
            try:
                per_run = max(1, int(sub.get("max_per_run") or 2))
                if sub["kind"] == "zone":
                    vids, w = await bili.zone_videos(int(sub["target_id"]), limit=per_run)
                    warnings.extend(w)
                else:
                    vids = await bili.up_videos(str(sub["target_id"]), limit=per_run * 2)
                    min_dur = int(sub.get("min_duration_s") or 0)
                    if min_dur > 0:
                        vids = [v for v in vids if int(v.get("duration_s") or 0) >= min_dur]
                    vids = vids[:per_run]

                for v in vids:
                    bv = v["bvid"]
                    if not bv or bv in seen_bvid:
                        continue
                    # 跨天去重：历史上已成功看过的视频不重复处理
                    if self.db.has_video(bv, include_failed=False):
                        continue
                    seen_bvid.add(bv)
                    candidates.append(v)
            except Exception as exc:
                warnings.append(f"拉取订阅 {sub['name']}({sub['target_id']}) 失败：{exc}")

        # 4. 按剩余条数与时长配额逐条处理
        processed: list[dict[str, Any]] = []
        used_sec = 0
        for cand in candidates:
            if len(processed) >= remain_count:
                break
            dur = int(cand.get("duration_s") or 0)
            if remain_sec > 0 and dur > 0 and (used_sec + dur) > remain_sec and len(processed) > 0:
                continue
            if job_id is not None:
                self.db.update_job(job_id, stage=f"video:{cand['bvid']}")
            try:
                rec = await self.pipeline.process(cand["bvid"])
                processed.append({"bvid": rec["bvid"], "title": rec["title"], "status": rec["status"]})
                used_sec += int(rec.get("duration_s") or dur)
            except Exception as exc:
                warnings.append(f"处理 {cand['bvid']} 失败：{exc}")

        # 5. 自动聚合「今日总览日报」
        digest = None
        if processed and self.config.get("schedule", "auto_digest", True):
            try:
                digest = await self.digest_service.generate(today)
            except Exception as exc:
                warnings.append(f"生成今日日报失败：{exc}")

        result = {"count": len(processed), "items": processed, "warnings": warnings, "digest_ready": digest is not None}
        await self.bus.publish("bili.round_done", result)
        return result
