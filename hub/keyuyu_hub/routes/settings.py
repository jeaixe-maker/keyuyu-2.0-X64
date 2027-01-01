"""脱敏配置读写、Provider 健康自检与外设诊断路由。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["settings"])


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    return request.app.state.hub.config.masked()


@router.post("/settings")
async def update_settings(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    updated = app.config.update(payload)
    await app.bus.publish("settings.updated", {"sections": list(payload.keys())})
    await app.push_dsh_context()
    return {"ok": True, "settings": updated}


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    return await app.full_health()


@router.post("/test/{target}")
async def test_component(target: str, request: Request) -> dict[str, Any]:
    app = request.app.state.hub
    if target == "bili":
        bili = app.create_bili_client()
        return await bili.check_cookie()
    if target == "llm":
        h = await app.llm.health()
        if not h.ok:
            return {"ok": False, "message": h.detail}
        try:
            res = await app.llm.complete("你是刻鱼鱼。", "用不超过 15 字打个招呼。", max_tokens=64)
            return {"ok": True, "provider": res.provider, "model": res.model, "reply": res.text}
        except Exception as exc:
            return {"ok": False, "message": str(exc)}
    if target == "asr":
        return (await app.asr.health()).to_dict()
    if target == "tts":
        return (await app.tts.health()).to_dict()
    if target == "led":
        return (await app.led_health()).to_dict()
    return {"ok": False, "message": f"未知检测项: {target}"}
