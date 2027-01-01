"""鱼塘、单视频详情、开渔、看指定 BV、今日日报与音频 Range 流路由。"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..bilibili.cleaner import extract_bvid
from ..bilibili.zones import ZONE_PRESETS, resolve_zone
from ..db import SUMMARY_DISPLAY_ORDER, SUMMARY_LABELS, local_today_str

router = APIRouter(prefix="/api", tags=["pond"])


class WatchReq(BaseModel):
    bvid: str
    force: bool = False
    sync: bool = False


class FishReq(BaseModel):
    limit: int | None = None
    sync: bool = False


class SubscriptionReq(BaseModel):
    kind: str
    target_id: str
    name: str = ""
    enabled: bool = True
    max_per_run: int = 2
    min_duration_s: int = 0


class DigestReq(BaseModel):
    date: str | None = None


@router.get("/state")
async def get_state(request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    subs = app.db.list_subscriptions()
    videos = app.db.list_videos(limit=60)
    today_digest = app.db.get_digest(local_today_str()) or app.db.get_digest()
    mind = app.db.get_mind_state()
    memories = app.db.list_memories(limit=8)
    usage = app.db.daily_usage()
    jobs = app.db.list_jobs(limit=12)
    activity = app.get_activity_snapshot()

    # 按日期分组供鱼塘界面直接渲染
    grouped: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for v in videos:
        grouped.setdefault(v["fetched_date"], []).append(v)

    return {
        "running": app.scheduler.current_job is not None,
        "current_job": app.scheduler.current_job,
        "subscriptions": subs,
        "zone_presets": list(ZONE_PRESETS),
        "videos": videos,
        "days": [{"date": d, "count": len(items), "items": items} for d, items in grouped.items()],
        "today_digest": today_digest,
        "daily_usage": usage,
        "jobs": jobs,
        "mind": mind,
        "memories": memories,
        "activity": activity,
        "dsh_connected": app.dsh_bridge.connected,
        "events": app.bus.recent(25),
        "summary_order": list(SUMMARY_DISPLAY_ORDER),
        "summary_labels": SUMMARY_LABELS,
    }


@router.get("/context")
async def get_shared_context(request: Request) -> dict[str, Any]:
    """供 DSH 插件同步读取的刻鱼鱼人设与实时共享上下文。"""
    app = request.app.state.hub
    return app.build_dsh_context_payload()


@router.get("/videos/{bvid}")
async def get_video(bvid: str, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    clean = extract_bvid(bvid) or bvid
    rec = app.db.get_video(clean)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"鱼塘里还没有 {clean}")
    return rec


@router.post("/watch")
async def watch_video(req: WatchReq, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    bvid = extract_bvid(req.bvid)
    if not bvid:
        raise HTTPException(status_code=400, detail="未能从输入中识别合法 BV 号（形如 BV1xx411c7mD）")
    if req.sync:
        rec = await app.pipeline.process(bvid, force=req.force)
        return {"ok": True, "mode": "sync", "video": rec}
    job = app.db.enqueue_job(
        "watch_video",
        {"bvid": bvid, "force": req.force},
        dedup_key=f"watch:{bvid}" if not req.force else None,
    )
    return {"ok": True, "mode": "queued", "bvid": bvid, "job": job}


@router.post("/fish")
async def trigger_fish(req: FishReq, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    if req.sync:
        res = await app.scheduler.run_fish_round(limit=req.limit)
        return {"ok": True, "mode": "sync", "result": res}
    job = app.db.enqueue_job(
        "fish_round",
        {"limit": req.limit, "trigger": "manual"},
        dedup_key="fish:manual",
    )
    return {"ok": True, "mode": "queued", "job": job}


@router.get("/subscriptions")
async def list_subscriptions(request: Request) -> list[dict[str, Any]]:
    return request.app.state.hub.db.list_subscriptions()


@router.post("/subscriptions")
async def upsert_subscription(req: SubscriptionReq, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    if req.kind not in ("zone", "up"):
        raise HTTPException(status_code=400, detail="kind 仅支持 zone 或 up")
    name = req.name.strip()
    if req.kind == "zone":
        try:
            resolved = resolve_zone(int(req.target_id))
            if not name:
                name = resolved.label
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    else:
        if not req.target_id.strip().isdigit():
            raise HTTPException(status_code=400, detail="UP 主 mid 必须为数字")
        if not name:
            name = f"UP {req.target_id.strip()}"

    sub = app.db.upsert_subscription(
        req.kind,
        req.target_id.strip(),
        name,
        enabled=req.enabled,
        max_per_run=req.max_per_run,
        min_duration_s=req.min_duration_s,
    )
    await app.push_dsh_context()
    return sub


@router.delete("/subscriptions/{sub_id}")
async def delete_subscription(sub_id: int, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    ok = app.db.delete_subscription(sub_id)
    if not ok:
        raise HTTPException(status_code=404, detail="订阅项不存在")
    await app.push_dsh_context()
    return {"ok": True}


@router.get("/digests")
async def list_digests(request: Request) -> list[dict[str, Any]]:
    return request.app.state.hub.db.list_digests(limit=14)


@router.get("/digests/latest")
async def latest_digest(request: Request, date: str | None = None) -> dict[str, Any]:
    d = request.app.state.hub.db.get_digest(date)
    if d is None:
        return {"exists": False, "digest": None}
    return {"exists": True, "digest": d}


@router.post("/digests/generate")
async def generate_digest(req: DigestReq, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    digest = await app.digest_service.generate(req.date or local_today_str())
    if digest is None:
        raise HTTPException(status_code=400, detail="当天还没有已总结的视频，无法生成日报")
    await app.push_dsh_context()
    return {"ok": True, "digest": digest}


@router.get("/audio/{filename:path}")
async def serve_audio(filename: str, request: Request) -> FileResponse:
    """流式返回合成音频（Starlette FileResponse 原生支持 HTTP Range 拖拽播放）。"""
    app = request.app.state.hub
    audio_root = (app.config.data_dir / "audio").resolve()
    target = (audio_root / filename).resolve()
    if not str(target).startswith(str(audio_root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    media_type = "audio/wav" if target.suffix.lower() == ".wav" else "audio/mpeg"
    return FileResponse(target, media_type=media_type)
