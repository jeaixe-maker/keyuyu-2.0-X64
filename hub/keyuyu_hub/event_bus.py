"""异步事件总线与 DSH 双向 RPC 桥接器。

彻底取代老项目的轮询 JSON 文件：
- 所有模块通过 `publish(event_type, data)` 广播事件；
- Web 控制台、虚拟伴侣桌宠、ESP32 灯带、SSE 订阅者实时接收事件；
- 官方 DSH 插件通过 `/ws/dsh` 接入，支持上下文实时推送与 `llm.complete` RPC。
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable

log = logging.getLogger("keyuyu.bus")


@dataclass
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": self.data, "ts": self.ts}


EventHandler = Callable[[Event], Awaitable[None] | None]


class EventBus:
    def __init__(self, history_size: int = 80) -> None:
        self._handlers: dict[str, list[EventHandler]] = {}
        self._queues: set[asyncio.Queue[Event]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)

    def subscribe_handler(self, event_type: str, handler: EventHandler) -> Callable[[], None]:
        """订阅指定事件类型（'*' 表示订阅全部事件）。"""
        self._handlers.setdefault(event_type, []).append(handler)

        def unsubscribe() -> None:
            lst = self._handlers.get(event_type)
            if lst and handler in lst:
                lst.remove(handler)

        return unsubscribe

    def subscribe_queue(self, maxsize: int = 128) -> asyncio.Queue[Event]:
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self._queues.add(q)
        return q

    def unsubscribe_queue(self, q: asyncio.Queue[Event]) -> None:
        self._queues.discard(q)

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        items = list(self._history)
        return items[-limit:]

    async def publish(self, event_type: str, data: dict[str, Any] | None = None) -> Event:
        ev = Event(type=event_type, data=data or {})
        self._history.append(ev.to_dict())

        for q in list(self._queues):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass

        handlers = list(self._handlers.get(event_type, [])) + list(self._handlers.get("*", []))
        for h in handlers:
            try:
                res = h(ev)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                log.warning("事件处理器异常 (%s): %s", event_type, exc)
        return ev


class DshBridge:
    """管理 DeepSeek Harness 官方插件的 WebSocket 连接与双向 RPC。"""

    def __init__(self) -> None:
        self._ws: Any | None = None
        self._pending_rpc: dict[str, asyncio.Future[Any]] = {}
        self._stream_queues: dict[str, asyncio.Queue[tuple[str, Any]]] = {}
        self.meta: dict[str, Any] = {}

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def attach(self, ws: Any, meta: dict[str, Any] | None = None) -> None:
        self._ws = ws
        self.meta = meta or {}
        log.info("DSH 插件已连接: %s", self.meta)

    def detach(self, ws: Any) -> None:
        if self._ws is ws:
            self._ws = None
            for req_id, fut in list(self._pending_rpc.items()):
                if not fut.done():
                    fut.set_exception(ConnectionError("DSH 插件已断开连接"))
                self._pending_rpc.pop(req_id, None)
            for req_id, q in list(self._stream_queues.items()):
                q.put_nowait(("error", "DSH 插件已断开连接"))
                self._stream_queues.pop(req_id, None)
            log.info("DSH 插件已断开")

    async def push(self, msg_type: str, payload: dict[str, Any]) -> bool:
        if self._ws is None:
            return False
        try:
            await self._ws.send_json({"type": msg_type, "payload": payload})
            return True
        except Exception as exc:
            log.warning("向 DSH 推送消息失败: %s", exc)
            return False

    async def rpc(self, method: str, params: dict[str, Any], timeout: float = 180.0) -> Any:
        if self._ws is None:
            raise ConnectionError("DeepSeek Harness 插件未连接，无法复用登录模型")
        req_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending_rpc[req_id] = fut
        try:
            await self._ws.send_json({
                "type": "rpc.request",
                "id": req_id,
                "method": method,
                "params": params,
            })
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_rpc.pop(req_id, None)

    async def rpc_stream(self, method: str, params: dict[str, Any], timeout: float = 180.0) -> AsyncIterator[str]:
        """向 DSH 发起流式 RPC，边收 `rpc.chunk` 增量文本边产出给下游 TTS 管线。"""
        if self._ws is None:
            raise ConnectionError("DeepSeek Harness 插件未连接，无法复用登录模型")
        req_id = uuid.uuid4().hex
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._stream_queues[req_id] = q
        stream_params = {**params, "stream": True}
        yielded = False
        deadline = asyncio.get_running_loop().time() + timeout
        try:
            await self._ws.send_json({
                "type": "rpc.request",
                "id": req_id,
                "method": method,
                "params": stream_params,
            })
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError("DSH 流式 RPC 超时")
                kind, val = await asyncio.wait_for(q.get(), timeout=remaining)
                if kind == "chunk":
                    if val:
                        yielded = True
                        yield str(val)
                elif kind == "done":
                    if not yielded and isinstance(val, dict) and val.get("text"):
                        yield str(val["text"])
                    break
                elif kind == "error":
                    raise RuntimeError(str(val))
        finally:
            self._stream_queues.pop(req_id, None)

    def push_rpc_chunk(self, req_id: str, text: str) -> None:
        q = self._stream_queues.get(req_id)
        if q is not None and text:
            q.put_nowait(("chunk", text))

    def resolve_rpc(self, req_id: str, *, result: Any = None, error: str | None = None) -> None:
        q = self._stream_queues.get(req_id)
        if q is not None:
            if error is not None:
                q.put_nowait(("error", error))
            else:
                q.put_nowait(("done", result))
        fut = self._pending_rpc.get(req_id)
        if fut is None or fut.done():
            return
        if error is not None:
            fut.set_exception(RuntimeError(error))
        else:
            fut.set_result(result)
