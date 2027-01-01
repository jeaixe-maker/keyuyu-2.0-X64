"""虚拟伴侣桌宠互动、共享记忆、免打扰控制与 USB 麦语音输入路由。"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter(prefix="/api/pet", tags=["pet"])


class InteractReq(BaseModel):
    trigger: str = "pet_click"
    force: bool = True
    key: str = ""
    toast: str = ""


class ExpressionReq(BaseModel):
    expression: str = "默认"
    motion: str = ""
    toast: str = ""


class AuditionStartReq(BaseModel):
    emotion: str = "all"     # all | new3 | calm | happy | shy | angry | sleepy
    gap_sec: float = 0.65


class MusicControlReq(BaseModel):
    action: str = "status"   # status | play | pause | toggle | next | prev | volume | mute | shuffle | repeat | play_query | search | like
    value: Any = None
    query: str = ""
    kind: str = "tracks"
    limit: int = 8
    include_lyrics: bool = False
    include_comments: bool = False


class ChatReq(BaseModel):
    text: str
    with_tts: bool = True


class DndReq(BaseModel):
    enabled: bool


class PtzMoveReq(BaseModel):
    direction: str
    speed: int = 4
    duration_s: float = 0.35


class VisionOptsReq(BaseModel):
    gaze_enabled: bool | None = None
    ptz_auto_track: bool | None = None
    ptz_auto_zoom: bool | None = None
    mirror_x: bool | None = None
    source_mode: str | None = None
    rotate: int | None = None
    ptz_invert_x: bool | None = None
    ptz_invert_y: bool | None = None
    a200_aux_enabled: bool | None = None
    a200_depth_enabled: bool | None = None


class WakeOptsReq(BaseModel):
    enabled: bool | None = None
    keywords: list[str] | None = None
    rms_threshold: float | None = None
    followup_sec: float | None = None


class IdentityEnrollReq(BaseModel):
    burst: int = 8
    force_single: bool = False


class IdentityOptsReq(BaseModel):
    owner_threshold: float | None = None
    visitor_privacy_lock: bool | None = None
    ptz_owner_only: bool | None = None
    auto_enrich_faces: bool | None = None


class VoiceprintEnrollReq(BaseModel):
    duration_s: float = 3.5


class VoiceprintOptsReq(BaseModel):
    threshold: float | None = None
    enforce_owner_only: bool | None = None


class CircadianOptsReq(BaseModel):
    mode: str | None = None                  # adaptive | fixed | off
    sleep_gap_hours: float | None = None
    fatigue_awake_hours: float | None = None
    fallback_quiet_start: str | None = None
    fallback_quiet_end: str | None = None


class VisitorPolicyReq(BaseModel):
    attitude: str | None = None              # warm | polite | aloof | tsundere | silent
    note: str | None = None
    greeting: str | None = None
    allow_interact: bool | None = None


class VisitorCreateReq(BaseModel):
    name: str
    attitude: str = "polite"
    note: str = ""
    greeting: str = ""
    allow_interact: bool | None = None


class VisitorUpdateReq(BaseModel):
    name: str | None = None
    attitude: str | None = None
    note: str | None = None
    greeting: str | None = None
    allow_interact: bool | None = None


class VisitorEnrollReq(BaseModel):
    burst: int = 6
    force_single: bool = False


class ClaimUnknownReq(BaseModel):
    target_visitor_id: str | None = None
    name: str = ""
    attitude: str = "polite"
    note: str = ""
    greeting: str = ""
    allow_interact: bool | None = None


class CameraInspectReq(BaseModel):
    action: str = "look"             # look | zoom_in | zoom_out | left | right | up | down | home
    duration_s: float = 0.55
    speed: int = 6
    pause_tracking_sec: float = 25.0
    crop_center: bool = False
    source: str = "ptz"              # ptz | a200


@router.get("/state")
async def get_pet_state(request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    return {
        "mind": hub.db.get_mind_state(),
        "activity": hub.get_activity_snapshot(),
        "circadian": hub.activity_service.circadian_snapshot() if (hub.activity_service and hasattr(hub.activity_service, "circadian_snapshot")) else None,
        "vision": hub.vision_provider.snapshot() if hub.vision_provider else None,
        "identity": hub.vision_provider.identity_status() if (hub.vision_provider and hasattr(hub.vision_provider, "identity_status")) else None,
        "voiceprint": hub.voiceprint.status() if hub.voiceprint else None,
        "focus": hub.companion_service.focus_snapshot() if hub.companion_service else None,
        "reminders": hub.companion_service.list_reminders() if hub.companion_service else [],
        "wake": hub.wake_service.snapshot() if hub.wake_service else None,
        "memories": hub.db.list_memories(limit=10),
        "pending_notifications": hub.db.list_pending_notifications(limit=5),
        "voice_pool": hub.mind_orchestrator.voice_pool_keys() if hub.mind_orchestrator else [],
        "pet_config": hub.config.raw.get("pet", {}),
    }


@router.post("/interact")
async def pet_interact(req: InteractReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.mind_orchestrator is None:
        raise HTTPException(status_code=503, detail="心智引擎未就绪")
    res = await hub.mind_orchestrator.emit_fast_track(req.trigger, force=req.force, key=req.key, toast=req.toast)
    return {"ok": True, "response": res}


@router.post("/expression")
async def pet_set_expression(req: ExpressionReq, request: Request) -> dict[str, Any]:
    """实时切换副屏 2D 虚拟伴侣 刻鱼鱼表情与动作（12 套表情一键试演）。"""
    hub = request.app.state.hub
    await hub.bus.publish("pet.ambient", {
        "expression": req.expression,
        "motion": req.motion,
        "toast": req.toast or f"🎭 表情：{req.expression}",
    })
    return {"ok": True, "expression": req.expression, "motion": req.motion}


@router.post("/chat")
async def pet_chat(req: ChatReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.mind_orchestrator is None:
        raise HTTPException(status_code=503, detail="心智引擎未就绪")
    try:
        res = await hub.mind_orchestrator.chat(req.text, with_tts=req.with_tts)
        return {"ok": True, "response": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/voice")
async def pet_voice_chat(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    """接收 USB 麦录制的 WAV 音频 → 本机 Paraformer ASR 转文字 → 桌宠慢轨回复 + 刻鱼鱼语音。"""
    hub = request.app.state.hub
    if hub.mind_orchestrator is None:
        raise HTTPException(status_code=503, detail="心智引擎未就绪")
    tmp_wav = hub.config.data_dir / "tmp" / f"mic-{int(time.time() * 1000)}.wav"
    try:
        tmp_wav.write_bytes(await file.read())
        text = await hub.asr.transcribe(tmp_wav)
        res = await hub.mind_orchestrator.chat(text, with_tts=True)
        return {"ok": True, "transcript": text, "response": res}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"语音互动失败：{exc}")
    finally:
        tmp_wav.unlink(missing_ok=True)


@router.post("/dnd")
async def toggle_dnd(req: DndReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.activity_service is None:
        raise HTTPException(status_code=503, detail="活动感知服务未就绪")
    snap = hub.activity_service.set_manual_dnd(req.enabled)
    await hub.bus.publish("activity.changed", snap)
    return {"ok": True, "activity": snap}


@router.post("/deliver")
async def deliver_pending(request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.mind_orchestrator is None:
        raise HTTPException(status_code=503, detail="心智引擎未就绪")
    res = await hub.mind_orchestrator.deliver_pending_notifications()
    return {"ok": True, "delivered": res}


@router.post("/ptz")
async def control_ptz(req: PtzMoveReq, request: Request) -> dict[str, Any]:
    """控制 192.168.100.88 VISCA 云台旋转、变焦与回中。"""
    import asyncio

    hub = request.app.state.hub
    ptz = getattr(hub.vision_provider, "ptz", None)
    if ptz is None:
        raise HTTPException(status_code=503, detail="PTZ 云台控制器未启用")
    ok = await asyncio.to_thread(ptz.move, req.direction, speed=req.speed, duration_s=req.duration_s)
    return {"ok": ok, "ptz": ptz.status()}


@router.post("/vision/options")
async def update_vision_options(req: VisionOptsReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.vision_provider is None:
        raise HTTPException(status_code=503, detail="视觉模块未启用")
    opts = {k: v for k, v in req.model_dump().items() if v is not None}
    snap = hub.vision_provider.set_options(**opts)
    # 持久化到 keyuyu.local.toml，重启后不丢开关状态
    if opts:
        hub.config.update({"vision": opts})
    await hub.bus.publish("vision.options", snap)
    return {"ok": True, "vision": snap}


@router.post("/ptz/scan")
async def scan_ptz_for_person(request: Request) -> dict[str, Any]:
    """让云台自动左右缓慢巡视寻找主人，发现后自动停稳并开启追人。"""
    import asyncio

    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "scan_for_person"):
        raise HTTPException(status_code=503, detail="云台视觉巡视不可用")
    res = await asyncio.to_thread(hub.vision_provider.scan_for_person)
    if res.get("found"):
        hub.config.update({"vision": {"ptz_auto_track": True}})
    return res


@router.get("/vision/preview.jpg")
async def vision_preview_jpeg(request: Request) -> Response:
    """实时返回带 YOLOv8n-Pose 骨架与死区标注的主摄监控预览图，便于校准镜头方向。"""
    hub = request.app.state.hub
    if hub.vision_provider is None:
        raise HTTPException(status_code=503, detail="视觉模块未启用")
    jpg = hub.vision_provider.get_preview_jpeg()
    if not jpg:
        raise HTTPException(status_code=503, detail="等待摄像头第一帧画面…")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/vision/aux_preview.jpg")
async def vision_aux_preview_jpeg(request: Request) -> Response:
    """实时返回 A200 桌面近景并行副摄预览图。"""
    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "get_aux_preview_jpeg"):
        raise HTTPException(status_code=503, detail="A200 并行副摄未启用")
    jpg = hub.vision_provider.get_aux_preview_jpeg()
    if not jpg:
        raise HTTPException(status_code=503, detail="A200 副摄暂无画面（可能正在作为主画面使用或未连接）")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/vision/depth_preview.jpg")
async def vision_depth_preview_jpeg(request: Request) -> Response:
    """实时返回华捷艾米 A200 红外结构光 3D 深度热力图。"""
    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "get_depth_preview_jpeg"):
        raise HTTPException(status_code=503, detail="A200 红外结构光未启用")
    jpg = hub.vision_provider.get_depth_preview_jpeg()
    if not jpg:
        raise HTTPException(status_code=503, detail="等待 A200 红外结构光深度帧（请确认已安装 USB udev 规则）")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/vision/preview.mjpg")
async def vision_preview_mjpeg(request: Request) -> StreamingResponse:
    """24fps 实时 MJPEG 主摄预览流（叠加最新 YOLO 骨架、身份框与云台死区，断开即停零空闲占用）。"""
    hub = request.app.state.hub
    if hub.vision_provider is None:
        raise HTTPException(status_code=503, detail="视觉模块未启用")
    vp = hub.vision_provider

    async def gen():
        last_seq = -1
        while not await request.is_disconnected():
            t0 = time.monotonic()
            if hasattr(vp, "get_live_preview_jpeg_with_seq"):
                jpg, seq = await asyncio.to_thread(vp.get_live_preview_jpeg_with_seq, last_seq)
                if jpg:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
            else:
                jpg = vp.get_preview_jpeg()
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
            dt = time.monotonic() - t0
            await asyncio.sleep(max(0.008, 0.040 - dt))

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"},
    )


@router.get("/vision/depth_preview.mjpg")
async def vision_depth_preview_mjpeg(request: Request) -> StreamingResponse:
    """24fps 实时 MJPEG A200 红外结构光 3D 深度热力图流（断开即自动降频省 CPU）。"""
    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "get_depth_preview_jpeg"):
        raise HTTPException(status_code=503, detail="A200 红外结构光未启用")
    vp = hub.vision_provider

    async def gen():
        last_seq = -1
        while not await request.is_disconnected():
            t0 = time.monotonic()
            if hasattr(vp, "get_depth_preview_jpeg_with_seq"):
                jpg, seq = vp.get_depth_preview_jpeg_with_seq()
                if jpg and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
                    await asyncio.sleep(0.005)
                    continue
                await asyncio.sleep(0.015)
                continue
            else:
                jpg = vp.get_depth_preview_jpeg()
                if jpg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n"
                    )
            dt = time.monotonic() - t0
            await asyncio.sleep(max(0.008, 0.040 - dt))

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Accel-Buffering": "no"},
    )


@router.post("/wake/options")
async def update_wake_options(req: WakeOptsReq, request: Request) -> dict[str, Any]:
    """在线开关/自定义免按键中文关键词唤醒，并持久化到 keyuyu.local.toml。"""
    hub = request.app.state.hub
    if hub.wake_service is None:
        raise HTTPException(status_code=503, detail="关键词唤醒服务未启用")
    snap = hub.wake_service.set_options(
        enabled=req.enabled,
        keywords=req.keywords,
        rms_threshold=req.rms_threshold,
        followup_sec=req.followup_sec,
    )
    pet_patch: dict[str, Any] = {}
    if req.enabled is not None:
        pet_patch["wake_enabled"] = bool(req.enabled)
    if req.keywords is not None and snap.get("keywords"):
        pet_patch["wake_keywords"] = snap["keywords"]
    if req.rms_threshold is not None:
        pet_patch["wake_rms_threshold"] = snap["rms_threshold"]
    if req.followup_sec is not None:
        pet_patch["wake_followup_sec"] = float(req.followup_sec)
    if pet_patch:
        hub.config.update({"pet": pet_patch})
    return {"ok": True, "wake": snap}


@router.post("/identity/enroll")
async def enroll_owner_face(req: IdentityEnrollReq, request: Request) -> dict[str, Any]:
    """连拍/单拍录入高精度主人 ArcFace 512D 特征向量（仅存本机 data/face_gallery.json）。"""
    import asyncio

    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "enroll_owner"):
        raise HTTPException(status_code=503, detail="视觉身份识别模块未启用")
    return await asyncio.to_thread(
        hub.vision_provider.enroll_owner,
        burst=req.burst,
        force_single=req.force_single,
    )


@router.post("/identity/clear")
async def clear_owner_face(request: Request) -> dict[str, Any]:
    """清空本地主人人脸特征库。"""
    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "clear_owner_gallery"):
        raise HTTPException(status_code=503, detail="视觉身份识别模块未启用")
    return hub.vision_provider.clear_owner_gallery()


@router.post("/identity/options")
async def update_identity_options(req: IdentityOptsReq, request: Request) -> dict[str, Any]:
    """调整主人识别阈值与访客隐私保护开关，并持久化到 keyuyu.local.toml。"""
    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "identity_status"):
        raise HTTPException(status_code=503, detail="视觉身份识别模块未启用")
    opts = {k: v for k, v in req.model_dump().items() if v is not None}
    if opts:
        hub.vision_provider.set_options(**opts)
        hub.config.update({"vision": opts})
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "identity": st}


@router.post("/voiceprint/enroll_live")
async def enroll_owner_voiceprint(req: VoiceprintEnrollReq, request: Request) -> dict[str, Any]:
    """从 USB 麦实时录制 3.5 秒语音并录入 CAM++ 192D 主人声纹库（录音期间自动暂停唤醒监听）。"""
    import asyncio
    import shutil
    import subprocess
    from ..activity.wake_word import detect_usb_mic_target

    hub = request.app.state.hub
    if hub.voiceprint is None or not hub.voiceprint.ready:
        raise HTTPException(status_code=503, detail="中文声纹识别模型未就绪")

    dur = max(1.5, min(6.0, float(req.duration_s)))
    wav_path = hub.config.data_dir / "tmp" / f"vp-enroll-{int(time.time() * 1000)}.wav"
    if hub.wake_service is not None:
        hub.wake_service._ext_paused = True
    try:
        if hub.led_provider is not None and hasattr(hub.led_provider, "on_dsh_event"):
            hub.led_provider.on_dsh_event("listening")
        if shutil.which("pw-record"):
            cmd = [
                "pw-record",
                "-P", '{ node.name = "keyuyu-ptt-mic" application.name = "keyuyu-ptt-mic" }',
                "--rate", "16000", "--channels", "1", "--format", "s16",
            ]
            target = detect_usb_mic_target()
            if target:
                cmd.extend(["--target", target])
            cmd.append(str(wav_path))
        else:
            cmd = ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", str(wav_path)]

        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        await asyncio.sleep(dur)
        if proc.poll() is None:
            proc.terminate()
            try:
                await asyncio.to_thread(proc.wait, 2.0)
            except Exception:
                proc.kill()

        transcript = ""
        try:
            transcript = (await hub.asr.transcribe(wav_path)).strip()
        except Exception:
            pass

        ok, msg, meta = await asyncio.to_thread(hub.voiceprint.enroll_wav, wav_path, note=transcript[:40])
        return {
            "ok": ok,
            "message": msg,
            "transcript": transcript,
            "meta": meta,
            "voiceprint": hub.voiceprint.status(),
        }
    finally:
        wav_path.unlink(missing_ok=True)
        if hub.wake_service is not None:
            hub.wake_service._ext_paused = False
        if hub.led_provider is not None and hasattr(hub.led_provider, "on_dsh_event"):
            hub.led_provider.on_dsh_event("clear")


@router.post("/voiceprint/clear")
async def clear_owner_voiceprint(request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.voiceprint is None:
        raise HTTPException(status_code=503, detail="声纹识别模块未启用")
    return hub.voiceprint.clear_gallery()


@router.post("/voiceprint/options")
async def update_voiceprint_options(req: VoiceprintOptsReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.voiceprint is None:
        raise HTTPException(status_code=503, detail="声纹识别模块未启用")
    snap = hub.voiceprint.set_options(threshold=req.threshold, enforce_owner_only=req.enforce_owner_only)
    pet_patch: dict[str, Any] = {}
    if req.threshold is not None:
        pet_patch["voiceprint_threshold"] = snap["threshold"]
    if req.enforce_owner_only is not None:
        pet_patch["voiceprint_owner_only"] = snap["enforce_owner_only"]
    if pet_patch:
        hub.config.update({"pet": pet_patch})
    return {"ok": True, "voiceprint": snap}


class FocusReq(BaseModel):
    action: str = "start"  # start | stop
    minutes: int = 25


class ReminderReq(BaseModel):
    text: str
    minutes_from_now: int = 20


@router.post("/focus")
async def control_focus(req: FocusReq, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.companion_service is None:
        raise HTTPException(status_code=503, detail="专注番茄钟服务未就绪")
    if req.action == "stop":
        st = await hub.companion_service.stop_focus()
    else:
        st = await hub.companion_service.start_focus(req.minutes)
    return {"ok": True, "focus": st}


@router.post("/reminders")
async def add_reminder_api(req: ReminderReq, request: Request) -> dict[str, Any]:
    from datetime import datetime, timedelta
    hub = request.app.state.hub
    if hub.companion_service is None:
        raise HTTPException(status_code=503, detail="提醒服务未就绪")
    fire_at = datetime.now().astimezone() + timedelta(minutes=max(1, min(1440, req.minutes_from_now)))
    item = hub.companion_service.add_reminder(req.text, fire_at)
    return {"ok": True, "reminder": item}


@router.delete("/reminders/{reminder_id}")
async def delete_reminder_api(reminder_id: int, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    if hub.companion_service is None:
        raise HTTPException(status_code=503, detail="提醒服务未就绪")
    ok = hub.companion_service.delete_reminder(reminder_id)
    return {"ok": ok}


@router.post("/circadian/options")
async def update_circadian_options(req: CircadianOptsReq, request: Request) -> dict[str, Any]:
    """调整自适应作息模式（adaptive / fixed / off）、睡眠间隔阈值与疲劳清醒时长。"""
    hub = request.app.state.hub
    if hub.activity_service is None or not hasattr(hub.activity_service, "set_circadian_options"):
        raise HTTPException(status_code=503, detail="自适应作息服务未就绪")
    opts = {k: v for k, v in req.model_dump().items() if v is not None}
    snap = hub.activity_service.set_circadian_options(**opts)
    act_patch: dict[str, Any] = {}
    if req.mode is not None:
        act_patch["quiet_hours_mode"] = snap["mode"]
    if req.sleep_gap_hours is not None:
        act_patch["sleep_gap_hours"] = snap["sleep_gap_hours"]
    if req.fatigue_awake_hours is not None:
        act_patch["fatigue_awake_hours"] = snap["fatigue_awake_hours"]
    if req.fallback_quiet_start is not None:
        act_patch["quiet_hours_start"] = snap["fallback_quiet_start"]
    if req.fallback_quiet_end is not None:
        act_patch["quiet_hours_end"] = snap["fallback_quiet_end"]
    if act_patch:
        hub.config.update({"activity": act_patch})
    return {"ok": True, "circadian": snap}


def _get_face_id(hub: Any) -> Any:
    vis = hub.vision_provider
    if vis is None or not hasattr(vis, "face_id"):
        raise HTTPException(status_code=503, detail="视觉身份识别模块未启用")
    return vis.face_id


@router.get("/visitors")
async def list_visitors_api(request: Request) -> dict[str, Any]:
    """获取所有陌生访客默认态度 + 已登记的具名访客列表。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    from ..providers.face_id import VISITOR_ATTITUDES
    return {
        "ok": True,
        "default_policy": fid.visitors.get_default_policy(),
        "visitors": fid.visitors.list_visitors(),
        "unknown_visitors": fid.visitors.list_unknowns(),
        "attitudes": {k: v["label"] for k, v in VISITOR_ATTITUDES.items()},
    }


@router.post("/visitors/default")
async def update_default_visitor_policy_api(req: VisitorPolicyReq, request: Request) -> dict[str, Any]:
    """更新对所有陌生访客的全局默认态度与互动权限。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    pol = fid.visitors.update_default_policy(
        attitude=req.attitude,
        note=req.note,
        greeting=req.greeting,
        allow_interact=req.allow_interact,
    )
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "default_policy": pol, "identity": st}


@router.post("/visitors")
async def create_visitor_api(req: VisitorCreateReq, request: Request) -> dict[str, Any]:
    """新增一名具名访客并设定其专属态度与称呼。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    v = fid.visitors.create_visitor(
        req.name,
        attitude=req.attitude,
        note=req.note,
        greeting=req.greeting,
        allow_interact=req.allow_interact,
    )
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "visitor": v, "identity": st}


@router.put("/visitors/{visitor_id}")
async def update_visitor_api(visitor_id: str, req: VisitorUpdateReq, request: Request) -> dict[str, Any]:
    """修改指定访客的称呼、态度、特别叮嘱、专属招呼词或互动权限。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    v = fid.visitors.update_visitor(
        visitor_id,
        name=req.name,
        attitude=req.attitude,
        note=req.note,
        greeting=req.greeting,
        allow_interact=req.allow_interact,
    )
    if v is None:
        raise HTTPException(status_code=404, detail="未找到该访客档案")
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "visitor": v, "identity": st}


@router.delete("/visitors/{visitor_id}")
async def delete_visitor_api(visitor_id: str, request: Request) -> dict[str, Any]:
    """删除指定访客档案及其人脸特征。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    ok = fid.visitors.delete_visitor(visitor_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该访客档案")
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "identity": st}


@router.post("/visitors/{visitor_id}/enroll")
async def enroll_visitor_face_api(visitor_id: str, req: VisitorEnrollReq, request: Request) -> dict[str, Any]:
    """为指定访客连拍录入高精度 ArcFace 512D 人脸特征（同框时自动排除主人人脸）。"""
    import asyncio

    hub = request.app.state.hub
    if hub.vision_provider is None or not hasattr(hub.vision_provider, "enroll_visitor"):
        raise HTTPException(status_code=503, detail="视觉访客录入模块未启用")
    return await asyncio.to_thread(
        hub.vision_provider.enroll_visitor,
        visitor_id,
        burst=req.burst,
        force_single=req.force_single,
    )


@router.post("/visitors/{visitor_id}/clear_face")
async def clear_visitor_face_api(visitor_id: str, request: Request) -> dict[str, Any]:
    """清空指定访客的人脸特征（保留档案和态度设定，方便重录）。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    ok = fid.visitors.clear_visitor_samples(visitor_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到该访客档案")
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "identity": st}


@router.post("/visitors/{visitor_id}/upload_photo")
async def upload_visitor_photo_api(visitor_id: str, request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    """上传一张现成生活照/合照，在内存中提取 ArcFace 512D 特征后立刻丢弃原图（无需访客配合录制）。"""
    import asyncio

    hub = request.app.state.hub
    fid = _get_face_id(hub)
    try:
        import cv2  # type: ignore
    except ImportError:
        raise HTTPException(status_code=503, detail="未安装 OpenCV")

    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="图片为空或超过 15MB")
    ok, msg, meta = await asyncio.to_thread(
        fid.enroll_visitor_from_image_bytes, visitor_id, raw, cv2
    )
    st = hub.vision_provider.identity_status()
    if ok:
        await hub.bus.publish("vision.identity", st)
    return {"ok": ok, "message": msg, "meta": meta, "visitor": fid.visitors.get_visitor(visitor_id), "identity": st}


@router.post("/visitors/unknowns/{unknown_id}/claim")
async def claim_unknown_visitor_api(unknown_id: str, req: ClaimUnknownReq, request: Request) -> dict[str, Any]:
    """将镜头无感抓拍到的未知来客一键认领为具名访客，或合并到已有访客档案。"""
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    ok, msg, v = fid.visitors.claim_unknown(
        unknown_id,
        target_visitor_id=req.target_visitor_id,
        name=req.name,
        attitude=req.attitude,
        note=req.note,
        greeting=req.greeting,
        allow_interact=req.allow_interact,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    st = hub.vision_provider.identity_status()
    await hub.bus.publish("vision.identity", st)
    return {"ok": True, "message": msg, "visitor": v, "identity": st}


@router.delete("/visitors/unknowns/{unknown_id}")
async def dismiss_unknown_visitor_api(unknown_id: str, request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    fid.visitors.dismiss_unknown(unknown_id)
    st = hub.vision_provider.identity_status()
    return {"ok": True, "identity": st}


@router.post("/visitors/unknowns/clear")
async def clear_unknown_visitors_api(request: Request) -> dict[str, Any]:
    hub = request.app.state.hub
    fid = _get_face_id(hub)
    n = fid.visitors.clear_unknowns()
    st = hub.vision_provider.identity_status()
    return {"ok": True, "cleared": n, "identity": st}


@router.post("/camera/inspect")
async def camera_inspect_api(req: CameraInspectReq, request: Request) -> dict[str, Any]:
    """供 DSH 大模型调用：控制 1080p VISCA 云台光学变焦/转动并抓一帧高清画面返回。"""
    import asyncio
    import base64

    hub = request.app.state.hub
    vis = hub.vision_provider
    if vis is None or not hasattr(vis, "inspect_with_ptz"):
        raise HTTPException(status_code=503, detail="视觉云台模块未启用")
    res = await asyncio.to_thread(
        vis.inspect_with_ptz,
        action=req.action,
        duration_s=req.duration_s,
        speed=req.speed,
        pause_tracking_sec=req.pause_tracking_sec,
        crop_center=req.crop_center,
        source=req.source,
    )
    jpg = res.pop("jpeg_bytes", None)
    if not jpg:
        raise HTTPException(status_code=503, detail="摄像头暂无可用高清画面，请确认 1080p 云台在线")
    res["image_b64"] = base64.b64encode(jpg).decode("ascii")
    res["mime"] = "image/jpeg"
    return res


@router.get("/voice_pool/audition")
async def voice_pool_audition_status_api(request: Request) -> dict[str, Any]:
    """查询全语音合成效果测试的当前状态与各情绪条数。"""
    hub = request.app.state.hub
    return {"ok": True, "audition": hub.mind_orchestrator.audition_status()}


@router.post("/voice_pool/audition/start")
async def voice_pool_audition_start_api(req: AuditionStartReq, request: Request) -> dict[str, Any]:
    """一键在副屏逐条播放预渲染刻鱼鱼语音（播放期间自动无视全部手势与环境打断）。"""
    hub = request.app.state.hub
    st = await hub.mind_orchestrator.start_audition(emotion=req.emotion, gap_sec=req.gap_sec)
    return {"ok": True, "audition": st}


@router.post("/voice_pool/audition/stop")
async def voice_pool_audition_stop_api(request: Request) -> dict[str, Any]:
    """立即停止全语音效果测试并恢复手势交互。"""
    hub = request.app.state.hub
    st = await hub.mind_orchestrator.stop_audition()
    return {"ok": True, "audition": st}


@router.get("/music/state")
async def music_state_api(request: Request, comments: bool = False) -> dict[str, Any]:
    """读取本机 YesPlayMusic MCP 当前播放状态、实时歌词与封面主色调。"""
    hub = request.app.state.hub
    ms = getattr(hub, "music_service", None)
    if ms is None:
        return {"ok": True, "music": {"available": False, "playing": False}}
    snap = ms.snapshot()
    if comments and snap.get("available"):
        snap["hot_comments"] = await ms.get_hot_comments(limit=6)
    return {"ok": True, "music": snap}


@router.get("/music/cover.jpg")
async def music_cover_api(request: Request) -> Response:
    """返回当前正在播放歌曲的专辑封面 JPEG（用于副屏歌词卡片）。"""
    hub = request.app.state.hub
    ms = getattr(hub, "music_service", None)
    raw = ms.cover_bytes() if ms is not None else b""
    if not raw:
        return Response(status_code=204)
    return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=300"})


@router.post("/music/control")
async def music_control_api(req: MusicControlReq, request: Request) -> dict[str, Any]:
    """通过本机 YesPlayMusic MCP 查看状态/歌词/热评或控制播放、切歌、调音量与搜歌。"""
    hub = request.app.state.hub
    ms = getattr(hub, "music_service", None)
    if ms is None:
        raise HTTPException(status_code=503, detail="YesPlayMusic MCP 服务未启用")
    act = (req.action or "status").strip().lower()
    if act == "status":
        snap = await ms.poll_once()
        out: dict[str, Any] = {"ok": bool(snap.get("available")), "state": snap}
        if req.include_lyrics and snap.get("available"):
            out["lyrics_excerpt"] = ms.current_lyrics_excerpt(radius=6)
        if req.include_comments and snap.get("available"):
            out["hot_comments"] = await ms.get_hot_comments(limit=6)
        return out
    if act == "play_query":
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="请提供歌曲或歌手关键词 query")
        return await ms.play_query(req.query.strip())
    if act == "search":
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="请提供搜索关键词 query")
        return await ms.search(req.query.strip(), kind=req.kind, limit=req.limit)
    if act == "like":
        liked = True if req.value is None else bool(req.value)
        return await ms.like_current(liked=liked)
    if act in ("play", "pause", "toggle", "next", "prev", "seek", "seek_by", "volume", "mute", "shuffle", "repeat"):
        return await ms.control(act, req.value)
    raise HTTPException(status_code=400, detail=f"不支持的音乐控制动作: {act}")
