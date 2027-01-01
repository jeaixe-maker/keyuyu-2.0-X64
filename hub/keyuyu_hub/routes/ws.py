"""WebSocket 与 SSE 事件总线端点（前端/桌宠实时推送 + DSH 官方插件双向桥）。"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

router = APIRouter(tags=["ws"])
log = logging.getLogger("keyuyu.ws")


@router.websocket("/ws/events")
async def ws_events(ws: WebSocket) -> None:
    await ws.accept()
    hub = ws.app.state.hub
    q = hub.bus.subscribe_queue()
    try:
        # 首次连接推送当前快照，前端立即同步状态
        await ws.send_json({
            "type": "snapshot",
            "data": {
                "mind": hub.db.get_mind_state(),
                "activity": hub.get_activity_snapshot(),
                "music": hub.music_service.snapshot() if getattr(hub, "music_service", None) else None,
                "dsh_connected": hub.dsh_bridge.connected,
                "pending_notifications": hub.db.list_pending_notifications(5),
            },
        })

        async def sender() -> None:
            while True:
                ev = await q.get()
                await ws.send_json(ev.to_dict())

        send_task = asyncio.create_task(sender())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if msg.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
        finally:
            send_task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        hub.bus.unsubscribe_queue(q)


@router.get("/api/events/stream")
async def sse_events(request: Request) -> StreamingResponse:
    """SSE 备选事件流（供轻量客户端或 curl 监控）。"""
    hub = request.app.state.hub
    q = hub.bus.subscribe_queue()

    async def gen():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"event: {ev.type}\ndata: {json.dumps(ev.to_dict(), ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            hub.bus.unsubscribe_queue(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.websocket("/ws/dsh")
async def ws_dsh_bridge(ws: WebSocket) -> None:
    """DeepSeek Harness 官方插件专用双向 WebSocket 通道。

    协议消息：
    - DSH -> Hub:
      - {"type": "hello", "meta": {...}}
      - {"type": "rpc.response", "id": "...", "result": ..., "error": ...}
      - {"type": "dsh.session_event", "event": {"kind": "turn_start|turn_end|approval|question", ...}}
      - {"type": "memory.record", "summary": "...", "importance": 6, "tags": [...]}
    - Hub -> DSH:
      - {"type": "context.update", "payload": {"personaEnabled": bool, "persona": str, "context": str}}
      - {"type": "rpc.request", "id": "...", "method": "llm.complete", "params": {...}}
    """
    await ws.accept()
    hub = ws.app.state.hub
    hub.dsh_bridge.attach(ws, {"connected": True})
    await hub.bus.publish("dsh.connected", {"connected": True})
    await hub.push_dsh_context()

    try:
        while True:
            msg: dict[str, Any] = await ws.receive_json()
            mtype = msg.get("type")
            if mtype == "hello":
                hub.dsh_bridge.meta.update(msg.get("meta") or {})
                await hub.push_dsh_context()
            elif mtype == "rpc.chunk":
                hub.dsh_bridge.push_rpc_chunk(
                    str(msg.get("id") or ""),
                    str(msg.get("text") or ""),
                )
            elif mtype == "rpc.response":
                hub.dsh_bridge.resolve_rpc(
                    str(msg.get("id") or ""),
                    result=msg.get("result"),
                    error=msg.get("error"),
                )
            elif mtype == "dsh.session_event":
                ev_data = msg.get("event") or {}
                await hub.handle_dsh_session_event(ev_data)
            elif mtype == "memory.record":
                summary = str(msg.get("summary") or "").strip()
                if summary:
                    hub.db.add_memory(
                        "dsh_chat",
                        summary,
                        importance=int(msg.get("importance") or 6),
                        tags=msg.get("tags") or ["dsh"],
                    )
                    await hub.push_dsh_context()
            elif mtype == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("DSH WS 异常断开: %s", exc)
    finally:
        hub.dsh_bridge.detach(ws)
        await hub.bus.publish("dsh.disconnected", {"connected": False})
