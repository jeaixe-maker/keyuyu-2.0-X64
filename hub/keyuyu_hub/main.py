"""Keyuyu Hub 统一中枢应用装配与启动入口。"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .bilibili.client import BiliClient
from .bilibili.digest import DailyDigestService
from .bilibili.pipeline import VideoPipeline
from .bilibili.prompts import DEFAULT_PERSONA, build_shared_context
from .bilibili.scheduler import FishingScheduler
from .config import ConfigManager
from .db import Database, local_today_str
from .event_bus import DshBridge, EventBus
from .providers.asr import LocalASRProvider
from .providers.base import ProviderHealth
from .providers.llm import HybridLLMProvider
from .providers.tts import LocalTTSProvider
from .routes import pond, settings, ws

log = logging.getLogger("keyuyu.hub")


class KeyuyuHub:
    """中枢运行时容器，统一持有数据库、事件总线、Provider 与业务引擎。"""

    def __init__(self, home: str | Path | None = None) -> None:
        self.config = ConfigManager(home)
        self.db = Database(self.config.db_path)
        self.bus = EventBus()
        self.dsh_bridge = DshBridge()

        self.llm = HybridLLMProvider(self.config, self.dsh_bridge)
        self.asr = LocalASRProvider(self.config)
        self.tts = LocalTTSProvider(self.config)

        self.pipeline = VideoPipeline(
            config=self.config,
            db=self.db,
            bus=self.bus,
            bili_factory=self.create_bili_client,
            llm=self.llm,
            asr=self.asr,
            tts=self.tts,
        )
        self.digest_service = DailyDigestService(
            config=self.config,
            db=self.db,
            bus=self.bus,
            llm=self.llm,
            tts=self.tts,
        )
        self.scheduler = FishingScheduler(
            config=self.config,
            db=self.db,
            bus=self.bus,
            bili_factory=self.create_bili_client,
            pipeline=self.pipeline,
            digest_service=self.digest_service,
        )

        # Phase 2 / 3 可插拔子系统挂载点（未挂载时自动优雅降级）
        self.activity_service: Any | None = None
        self.mind_orchestrator: Any | None = None
        self.led_provider: Any | None = None
        self.vision_provider: Any | None = None
        self.ptt_service: Any | None = None
        self.wake_service: Any | None = None
        self.voiceprint: Any | None = None
        self.companion_service: Any | None = None
        self.music_service: Any | None = None

    def create_bili_client(self) -> BiliClient:
        return BiliClient(
            sessdata=str(self.config.get("bilibili", "sessdata", "") or ""),
            bili_jct=str(self.config.get("bilibili", "bili_jct", "") or ""),
            buvid3=str(self.config.get("bilibili", "buvid3", "") or ""),
            request_interval_ms=int(self.config.get("bilibili", "request_interval_ms", 1200)),
        )

    def get_activity_snapshot(self) -> dict[str, Any]:
        if self.activity_service is not None:
            return self.activity_service.snapshot()
        return {
            "category": "idle",
            "app_group": "",
            "is_fullscreen": False,
            "mic_active": False,
            "dnd_active": False,
            "dnd_reason": "",
            "idle_sec": 0,
            "media_status": "",
            "media_title": "",
            "present": True,
        }

    def build_dsh_context_payload(self) -> dict[str, Any]:
        subs = self.db.list_subscriptions(enabled_only=True)
        videos = self.db.list_videos(limit=8)
        digest = self.db.get_digest(local_today_str()) or self.db.get_digest()
        mind = self.db.get_mind_state()
        memories = self.db.list_memories(limit=8)
        activity = self.get_activity_snapshot()
        env = self.vision_provider.environment_snapshot() if (self.vision_provider and hasattr(self.vision_provider, "environment_snapshot")) else None
        circ = self.activity_service.circadian_snapshot() if (self.activity_service and hasattr(self.activity_service, "circadian_snapshot")) else None
        recent_utts = (
            self.mind_orchestrator.recent_utterances_lines(max_items=5, max_age_sec=900.0)
            if (self.mind_orchestrator and hasattr(self.mind_orchestrator, "recent_utterances_lines"))
            else None
        )
        ctx_text = build_shared_context(
            subscriptions=subs,
            recent_videos=videos,
            today_digest=digest,
            mind=mind,
            memories=memories,
            activity=activity,
            environment=env,
            circadian=circ,
            recent_utterances=recent_utts,
        )
        return {
            "personaEnabled": bool(self.config.get("persona", "enabled", True)),
            "persona": DEFAULT_PERSONA,
            "context": ctx_text,
            "mind": mind,
            "activity": activity,
        }

    async def push_dsh_context(self) -> None:
        if self.dsh_bridge.connected:
            await self.dsh_bridge.push("context.update", self.build_dsh_context_payload())

    async def handle_dsh_session_event(self, event: dict[str, Any]) -> None:
        kind = str(event.get("kind") or "")
        await self.bus.publish("dsh.session_event", event)
        if self.mind_orchestrator is not None:
            await self.mind_orchestrator.on_dsh_event(event)
        if self.led_provider is not None and hasattr(self.led_provider, "on_dsh_event"):
            self.led_provider.on_dsh_event(kind)

    async def led_health(self) -> ProviderHealth:
        if self.led_provider is not None:
            return await self.led_provider.health()
        return ProviderHealth("led", ok=True, degraded=True, detail="LED Provider 未启用")

    async def vision_health(self) -> ProviderHealth:
        if self.vision_provider is not None:
            return await self.vision_provider.health()
        return ProviderHealth("vision", ok=True, degraded=True, detail="无摄像头，已自动降级为桌面感知模式")

    async def music_health(self) -> ProviderHealth:
        if self.music_service is not None:
            return await self.music_service.health()
        return ProviderHealth("music", ok=True, degraded=True, detail="YesPlayMusic MCP 模块未启用")

    async def full_health(self) -> dict[str, Any]:
        llm_h = await self.llm.health()
        asr_h = await self.asr.health()
        tts_h = await self.tts.health()
        led_h = await self.led_health()
        vis_h = await self.vision_health()
        mus_h = await self.music_health()
        return {
            "ok": True,
            "hub": {"ok": True, "db": str(self.config.db_path), "dsh_connected": self.dsh_bridge.connected},
            "providers": {
                "llm": llm_h.to_dict(),
                "asr": asr_h.to_dict(),
                "tts": tts_h.to_dict(),
                "led": led_h.to_dict(),
                "vision": vis_h.to_dict(),
                "music": mus_h.to_dict(),
            },
        }

    async def startup(self) -> None:
        # 尝试挂载可选子系统（Phase 2 & Phase 3）
        try:
            from .activity.service import ActivityService
            self.activity_service = ActivityService(self.config, self.db, self.bus)
        except ImportError:
            pass
        try:
            from .providers.vision import create_vision_provider
            self.vision_provider = create_vision_provider(self.config, self.bus)
        except ImportError:
            pass
        try:
            from .providers.led import create_led_provider
            self.led_provider = create_led_provider(self.config, self.db, self.bus, self.get_activity_snapshot)
        except ImportError:
            pass
        try:
            from .providers.music_mcp import YesPlayMusicService
            self.music_service = YesPlayMusicService(self.config, self.bus)
        except ImportError:
            pass
        try:
            from .mind.companion import CompanionService
            self.companion_service = CompanionService(
                db=self.db,
                bus=self.bus,
                toggle_dnd=(lambda en: self.activity_service.set_manual_dnd(en)) if self.activity_service else None,
                led_notify_fn=(lambda k: self.led_provider.on_dsh_event(k)) if self.led_provider else None,
            )
        except ImportError:
            pass
        try:
            from .mind.orchestrator import MindOrchestrator
            self.mind_orchestrator = MindOrchestrator(
                config=self.config,
                db=self.db,
                bus=self.bus,
                llm=self.llm,
                tts=self.tts,
                get_activity=self.get_activity_snapshot,
                on_state_change=self.push_dsh_context,
                toggle_dnd=(lambda en: self.activity_service.set_manual_dnd(en)) if self.activity_service else None,
                get_identity=(lambda: self.vision_provider.identity_status()) if (self.vision_provider and hasattr(self.vision_provider, "identity_status")) else None,
                is_visitor_locked=(lambda: self.vision_provider.is_visitor_locked()) if (self.vision_provider and hasattr(self.vision_provider, "is_visitor_locked")) else None,
                get_circadian=(lambda: self.activity_service.circadian_snapshot()) if (self.activity_service and hasattr(self.activity_service, "circadian_snapshot")) else None,
                vision_provider=self.vision_provider,
                companion_service=self.companion_service,
                music_service=self.music_service,
            )
            if self.companion_service is not None:
                self.companion_service.on_focus_done = lambda: self.mind_orchestrator.emit_fast_track("focus_done", force=True)
                self.companion_service.on_reminder_fire = lambda item: self.mind_orchestrator.speak_direct(
                    f"时间到了，记得{item['text']}。",
                    with_tts=True,
                    expression="惊讶",
                    motion="Nod",
                    toast=f"⏰ 提醒：{item['text'][:18]}",
                )
                self.companion_service.get_presence = lambda: {
                    "present": bool(
                        self.get_activity_snapshot().get("present")
                        or (self.vision_provider.environment_snapshot().get("present") if (self.vision_provider and hasattr(self.vision_provider, "environment_snapshot")) else False)
                    ),
                    "mic_active": bool(self.get_activity_snapshot().get("mic_active")),
                    "napping": bool(self.vision_provider.environment_snapshot().get("napping")) if (self.vision_provider and hasattr(self.vision_provider, "environment_snapshot")) else False,
                    "deep_focus": self.get_activity_snapshot().get("dnd_reason") == "deep_focus",
                }
                if self.activity_service is not None and hasattr(self.activity_service, "circadian"):
                    self.companion_service.get_circadian_trigger = lambda pres: self.activity_service.circadian.next_care_trigger(
                        present=bool(pres.get("present")),
                        mic_active=bool(pres.get("mic_active")),
                        napping=bool(pres.get("napping")),
                        deep_focus=bool(pres.get("deep_focus")),
                    )
                self.companion_service.on_time_care = lambda trigger: self.mind_orchestrator.emit_fast_track(
                    trigger, force=(trigger in ("midnight", "sleep_care"))
                )
        except ImportError:
            pass
        try:
            from .activity.ptt_voice import PushToTalkService
            if self.mind_orchestrator is not None:
                self.ptt_service = PushToTalkService(
                    config=self.config,
                    bus=self.bus,
                    transcribe_fn=self.asr.transcribe,
                    chat_fn=lambda text: self.mind_orchestrator.chat(text, with_tts=True),
                    led_notify_fn=(lambda k: self.led_provider.on_dsh_event(k)) if self.led_provider else None,
                )
        except ImportError:
            pass
        try:
            from .providers.voiceprint import VoiceprintEngine
            self.voiceprint = VoiceprintEngine(
                self.config.assets_dir,
                self.config.data_dir / "voiceprint_gallery.json",
                threshold=float(self.config.get("pet", "voiceprint_threshold", 0.48)),
                enforce_owner_only=bool(self.config.get("pet", "voiceprint_owner_only", False)),
            )
        except ImportError:
            pass
        try:
            from .activity.wake_word import WakeWordService
            if self.mind_orchestrator is not None:
                self.wake_service = WakeWordService(
                    config=self.config,
                    bus=self.bus,
                    transcribe_fn=self.asr.transcribe,
                    chat_fn=lambda text: self.mind_orchestrator.chat(text, with_tts=True),
                    wake_ack_fn=lambda: self.mind_orchestrator.emit_fast_track("wake_ack", force=True),
                    get_activity=self.get_activity_snapshot,
                    is_ptt_busy=(lambda: self.ptt_service.is_active()) if self.ptt_service else None,
                    is_visitor_locked=(lambda: self.vision_provider.is_visitor_locked()) if (self.vision_provider and hasattr(self.vision_provider, "is_visitor_locked")) else None,
                    voiceprint_verify_fn=(self.voiceprint.verify_wav if self.voiceprint else None),
                    on_owner_voice_fn=(self.vision_provider.confirm_owner_by_voice if (self.vision_provider and hasattr(self.vision_provider, "confirm_owner_by_voice")) else None),
                    on_visitor_voice_fn=lambda: self.mind_orchestrator.emit_fast_track("visitor_only", force=True),
                    led_notify_fn=(lambda k: self.led_provider.on_dsh_event(k)) if self.led_provider else None,
                )
        except ImportError:
            pass

        self.scheduler.start()
        if self.activity_service is not None:
            self.activity_service.start()
        if self.mind_orchestrator is not None:
            self.mind_orchestrator.start()
        if self.led_provider is not None:
            self.led_provider.start()
        if self.music_service is not None:
            self.music_service.start()
        if self.vision_provider is not None:
            self.vision_provider.start()
        if self.ptt_service is not None:
            self.ptt_service.start()
        if self.wake_service is not None:
            self.wake_service.start()
        if self.companion_service is not None:
            self.companion_service.start()
        log.info("Keyuyu Hub 已启动，数据目录: %s", self.config.data_dir)

    async def shutdown(self) -> None:
        await self.scheduler.stop()
        for svc in (self.companion_service, self.wake_service, self.ptt_service, self.activity_service, self.music_service, self.mind_orchestrator, self.led_provider, self.vision_provider):
            if svc is not None and hasattr(svc, "stop"):
                res = svc.stop()
                if hasattr(res, "__await__"):
                    await res


def create_app(home: str | Path | None = None) -> FastAPI:
    hub = KeyuyuHub(home=home)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await hub.startup()
        try:
            yield
        finally:
            await hub.shutdown()

    app = FastAPI(title="刻鱼鱼 Keyuyu Hub", version="0.1.0", lifespan=lifespan)
    app.state.hub = hub

    app.include_router(pond.router)
    app.include_router(settings.router)
    app.include_router(ws.router)

    # 动态挂载 Phase 2 桌宠路由（若已存在）
    try:
        from .routes import pet
        app.include_router(pet.router)
    except ImportError:
        pass

    # 静态资源挂载（Web 控制台、虚拟伴侣桌宠前端、固定资产）
    web_root = hub.config.home / "web"
    assets_root = hub.config.assets_dir
    if assets_root.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_root)), name="assets")
    if (web_root / "console").is_dir():
        app.mount("/console", StaticFiles(directory=str(web_root / "console"), html=True), name="console")
    if (web_root / "pet").is_dir():
        app.mount("/pet", StaticFiles(directory=str(web_root / "pet"), html=True), name="pet")

    @app.get("/")
    async def root():
        idx = web_root / "console" / "index.html"
        if idx.is_file():
            return FileResponse(idx)
        return RedirectResponse("/docs")

    return app


def main() -> None:
    cfg = ConfigManager()
    logging.basicConfig(
        level=getattr(logging, str(cfg.get("hub", "log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # 静默高频局部轮询日志（如 3 秒一次的唤醒词 ASR 调用），保持 journal 整洁
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    app = create_app()
    uvicorn.run(
        app,
        host=str(cfg.get("hub", "host", "127.0.0.1")),
        port=int(cfg.get("hub", "port", 18790)),
        log_level="info",
    )


if __name__ == "__main__":
    main()
