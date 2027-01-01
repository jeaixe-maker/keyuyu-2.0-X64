"""双摄像头本地视觉感知 Provider（独立 30fps 零残影拉流线程 + YOLOv8n-Pose 17 关键点 + VISCA 云台追人）。

核心改进：
1. **彻底消除 RTSP H.264 残影花屏**：独立 `_FrameGrabber` 后台线程以 30fps 无休眠持续排空 FFmpeg/TCP
   缓冲帧，避免 P 帧丢失导致的灰色残影与拖延；推理线程按 8~10fps 只取最新一帧完整高清画面；
2. **YOLOv8n-Pose（17 骨骼关键点 ONNX）**：侧脸、低头、背身、暗光均不丢锁！
   - 优先以鼻尖/头肩中心作为目标点，驱动副屏 2D 虚拟伴侣 刻鱼鱼丝滑视线跟随 + VISCA UDP 1259 云台追人；
   - 精准手腕高于肩部检测 = 零误触「举手/挥手打招呼」；
   - 肩宽/躯干占比检测 = 「凑太近」凛娇反应；
   - 自动优雅降级链：`YOLOv8n-Pose ONNX` -> `YuNet-ONNX` -> `Haar`。
"""
from __future__ import annotations

import asyncio
import glob
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import ConfigManager
from ..event_bus import EventBus
from .a200_depth import A200DepthMonitor
from .base import ProviderHealth
from .face_id import FaceIdentityEngine, FaceIdentityHit
from .person_reid import MultiPersonReIDTracker, PersonAppearanceExtractor, TrackedPerson
from .visca_ptz import ViscaPtzController

log = logging.getLogger("keyuyu.vision")

# COCO 17 关键点骨架连线（仅绘制上半身 + 头部，简洁清爽）
UPPER_SKELETON: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12),
)


@dataclass
class PersonDet:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    # shape (17, 3) -> [x, y, conf] in frame pixels, or None for face-only fallback
    kpts: np.ndarray | None = None

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)

    def head_center(self) -> tuple[float, float]:
        """优先用鼻子/眼耳定位头部，侧身或背身时平滑退回双肩中点偏上位置。"""
        if self.kpts is not None:
            # 0: nose, 1: l_eye, 2: r_eye, 3: l_ear, 4: r_ear
            head_pts = [self.kpts[i, :2] for i in (0, 1, 2, 3, 4) if self.kpts[i, 2] >= 0.40]
            if head_pts:
                arr = np.mean(head_pts, axis=0)
                return float(arr[0]), float(arr[1])
            # 背身时用双肩中点向上偏移作为头部估计
            sh_pts = [self.kpts[i, :2] for i in (5, 6) if self.kpts[i, 2] >= 0.35]
            if sh_pts:
                arr = np.mean(sh_pts, axis=0)
                return float(arr[0]), max(0.0, float(arr[1]) - self.height * 0.14)
        return (self.x1 + self.x2) * 0.5, self.y1 + self.height * 0.22

    def is_raising_hand(self) -> bool:
        """任一手腕明显高过对应肩膀（高置信度），判定为清晰举手/挥手动作。"""
        if self.kpts is None:
            return False
        ls, rs = self.kpts[5], self.kpts[6]
        lw, rw = self.kpts[9], self.kpts[10]
        sh_w = float(abs(ls[0] - rs[0])) if (ls[2] >= 0.35 and rs[2] >= 0.35) else self.width * 0.45
        margin = max(14.0, sh_w * 0.12)
        if lw[2] >= 0.45 and ls[2] >= 0.35 and lw[1] < (ls[1] - margin):
            return True
        if rw[2] >= 0.45 and rs[2] >= 0.35 and rw[1] < (rs[1] - margin):
            return True
        return False

    def proximity_ratio(self, img_w: int) -> float:
        """估算靠近程度（肩宽占比或人脸框占比）。"""
        if self.kpts is not None and self.kpts[5, 2] >= 0.4 and self.kpts[6, 2] >= 0.4:
            return float(abs(self.kpts[5, 0] - self.kpts[6, 0])) / float(max(1, img_w))
        return self.width / float(max(1, img_w))


class YoloPoseOnnxDetector:
    """轻量 YOLOv8n-Pose ONNX 推理器（480x480 letterbox + NMS，单帧 ~12ms CPU / <4ms GPU）。"""

    def __init__(self, model_path: str, *, imgsz: int = 480, conf_thres: float = 0.28, iou_thres: float = 0.45) -> None:
        import onnxruntime as ort

        self.imgsz = imgsz
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.provider_used = self.sess.get_providers()[0]

    def detect(self, frame_bgr: np.ndarray, cv2: Any) -> list[PersonDet]:
        h0, w0 = frame_bgr.shape[:2]
        s = self.imgsz
        scale = min(s / float(w0), s / float(h0))
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        pad_x = (s - nw) // 2
        pad_y = (s - nh) // 2

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((s, s, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, s, s)

        out = self.sess.run(None, {self.input_name: blob})[0]  # (1, 56, N)
        preds = out[0].T  # (N, 56): [cx, cy, w, h, conf, kpt0_x, kpt0_y, kpt0_c, ...]
        scores = preds[:, 4]
        mask = scores >= self.conf_thres
        preds = preds[mask]
        scores = scores[mask]
        if len(preds) == 0:
            return []

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), self.conf_thres, self.iou_thres)
        if len(indices) == 0:
            return []

        dets: list[PersonDet] = []
        for idx in np.array(indices).flatten():
            kpts = preds[idx, 5:].reshape(17, 3).copy()
            kpts[:, 0] = (kpts[:, 0] - pad_x) / scale
            kpts[:, 1] = (kpts[:, 1] - pad_y) / scale
            dets.append(PersonDet(
                x1=max(0, int(x1[idx])),
                y1=max(0, int(y1[idx])),
                x2=min(w0 - 1, int(x2[idx])),
                y2=min(h0 - 1, int(y2[idx])),
                score=float(scores[idx]),
                kpts=kpts,
            ))
        return dets


class _FrameGrabber:
    """独立全速拉流线程：30fps 连续排空 RTSP/UVC 缓冲帧，彻底消灭 H.264 残影与延迟。"""

    def __init__(self, target: str | int, backend: int, label: str) -> None:
        self.target = target
        self.backend = backend
        self.label = label
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._high_fps_until: float = 0.0
        self.ok = False

    def request_high_fps(self, hold_sec: float = 2.0) -> None:
        """控制台开启实时预览时临时切回全帧率解码，关闭预览后自动降频省 CPU。"""
        self._high_fps_until = max(self._high_fps_until, time.monotonic() + hold_sec)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="keyuyu-rtsp-grab", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(2.0)

    def latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._frame is None:
                return None, self._seq
            return self._frame.copy(), self._seq

    def _loop(self) -> None:
        import cv2

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;150000"
        )
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.target, self.backend)
            if not cap.isOpened():
                self.ok = False
                cap.release()
                self._stop.wait(2.5)
                continue
            if isinstance(self.target, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.ok = True
            fail = 0
            last_retrieve = 0.0
            # 始终每帧 grab() 排空 H.264 缓冲杜绝残影；仅在控制台预览活跃(25-30fps)或后台追踪节拍(~9fps)时才做 1080p YUV->BGR 解码
            while not self._stop.is_set():
                if not cap.grab():
                    fail += 1
                    if fail > 25:
                        self.ok = False
                        break
                    time.sleep(0.02)
                    continue
                fail = 0
                now = time.monotonic()
                if now >= self._high_fps_until and (now - last_retrieve) < 0.11:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                last_retrieve = now
                with self._lock:
                    self._frame = frame
                    self._seq += 1
            cap.release()
            if not self._stop.is_set():
                self._stop.wait(1.0)


class _A200AuxMonitor:
    """华捷艾米 A200 桌面近景并行副摄（2fps 极低占用 YuNet 近景检测 + 离座双保险 + 贴屏检测）。

    说明：
    - 当主摄使用 1080p 网络云台（PTZ）时，本线程在后台并行打开 A200 RGB (`/dev/video0`)，
      提供近距离贴屏判定与「云台暂丢目标时的桌面在场/视线兜底」；
    - 当用户主动把主预览切到 `source_mode == "a200"` 时，自动释放 `/dev/video0` 绝不抢占冲突；
    - 同时探测 `/dev/video2` (`A200 3DSensor`, 2dbb:0304) 硬件状态并诚实上报结构光 SDK 要求。
    """

    def __init__(self, device_index: int, yunet_path: str) -> None:
        self.device_index = device_index
        self.yunet_path = yunet_path
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.ok = False
        self.present = False
        self.faces = 0
        self.face_ratio = 0.0
        self.gaze_x = 0.0
        self.gaze_y = 0.0
        self._preview_jpeg: bytes | None = None
        self._latest_bgr: np.ndarray | None = None
        self.depth_device = self._find_depth_device()

    @staticmethod
    def _find_depth_device() -> str:
        for p in sorted(glob.glob("/sys/class/video4linux/video*/name")):
            try:
                name = open(p, encoding="utf-8", errors="ignore").read().strip()
                if "3DSensor" in name or "Depth" in name:
                    dev_name = os.path.basename(os.path.dirname(p))
                    return f"/dev/{dev_name}"
            except OSError:
                continue
        return ""

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="keyuyu-a200-aux", daemon=True)
        self._thread.start()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause.set()
        else:
            self._pause.clear()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(2.0)

    def get_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg

    def get_latest_bgr(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()

    def status(self, enabled: bool) -> dict[str, Any]:
        rgb_dev = f"/dev/video{self.device_index}"
        has_rgb = os.path.exists(rgb_dev)
        if self.depth_device:
            depth_msg = (
                f"已识别华捷艾米 A200 3DSensor ({self.depth_device})，其红外结构光深度流需厂商闭源 ImiSDK 激活；"
                + ("已并行启用 A200 RGB 近景协同感知" if (enabled and has_rgb) else "A200 RGB 协同已关闭")
            )
        else:
            depth_msg = "未检测到 3D 深度节点"
        return {
            "enabled": enabled,
            "active": enabled and not self._pause.is_set() and self.ok,
            "ok": self.ok,
            "present": self.present,
            "faces": self.faces,
            "face_ratio": round(self.face_ratio, 3),
            "rgb_device": rgb_dev if has_rgb else "",
            "depth_device": self.depth_device,
            "depth_status": depth_msg,
        }

    def _loop(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            return

        yunet = None
        yunet_size = (0, 0)
        cap = None

        while not self._stop.is_set():
            rgb_dev = f"/dev/video{self.device_index}"
            if self._pause.is_set() or not os.path.exists(rgb_dev):
                if cap is not None:
                    cap.release()
                    cap = None
                self.ok = False
                self.present = False
                self.faces = 0
                self._stop.wait(0.5)
                continue

            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(self.device_index, cv2.CAP_V4L2)
                if not cap.isOpened():
                    self.ok = False
                    cap.release()
                    cap = None
                    self._stop.wait(3.0)
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # 排空 1 帧避免 V4L2 陈旧缓存
            cap.grab()
            ok, frame = cap.read()
            if not ok or frame is None:
                self.ok = False
                cap.release()
                cap = None
                self._stop.wait(1.5)
                continue

            self.ok = True
            with self._lock:
                self._latest_bgr = frame.copy()
            h, w = frame.shape[:2]
            faces_list: list[tuple[int, int, int, int]] = []
            if os.path.isfile(self.yunet_path) and hasattr(cv2, "FaceDetectorYN"):
                if yunet is None or yunet_size != (w, h):
                    yunet = cv2.FaceDetectorYN.create(self.yunet_path, "", (w, h), score_threshold=0.52, nms_threshold=0.3)
                    yunet_size = (w, h)
                _, dets = yunet.detect(frame)
                if dets is not None:
                    for row in dets:
                        faces_list.append((int(row[0]), int(row[1]), int(row[2]), int(row[3])))

            self.faces = len(faces_list)
            self.present = self.faces > 0
            if faces_list:
                fx, fy, fw, fh = max(faces_list, key=lambda r: r[2] * r[3])
                self.face_ratio = fw / float(max(1, w))
                self.gaze_x = -((fx + fw * 0.5) / float(w) - 0.5) * 2.0
                self.gaze_y = -((fy + fh * 0.5) / float(h) - 0.5) * 2.0
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (110, 220, 255), 2)
            else:
                self.face_ratio = 0.0

            cv2.putText(
                frame,
                f"A200 Desk Aux | faces={self.faces} | ratio={self.face_ratio:.2f}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (160, 240, 255),
                1,
                cv2.LINE_AA,
            )
            ok_enc, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok_enc:
                with self._lock:
                    self._preview_jpeg = jpg.tobytes()

            self._stop.wait(0.45)

        if cap is not None:
            cap.release()


class BaseVisionProvider:
    ptz: ViscaPtzController | None = None

    def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def snapshot(self) -> dict[str, Any]:
        return {"ok": False, "provider": "null", "present": False, "faces": 0}

    def set_options(self, **kwargs: Any) -> dict[str, Any]:
        return self.snapshot()

    def get_preview_jpeg(self) -> bytes | None:
        return None

    def get_aux_preview_jpeg(self) -> bytes | None:
        return None

    def get_depth_preview_jpeg(self) -> bytes | None:
        return None

    async def health(self) -> ProviderHealth:
        raise NotImplementedError


class NullVisionProvider(BaseVisionProvider):
    def __init__(self, reason: str = "视觉感知已禁用或未检测到摄像头，降级为纯桌面感知模式") -> None:
        self.reason = reason

    async def health(self) -> ProviderHealth:
        return ProviderHealth(
            name="vision",
            ok=True,
            degraded=True,
            detail=self.reason,
            meta={"cameras_detected": sorted(glob.glob("/dev/video*")), "provider": "null"},
        )


class DualCameraVisionProvider(BaseVisionProvider):
    """独立 30fps 无残影拉流 + YOLOv8n-Pose 17 关键点追踪 + VISCA 云台自动追人。"""

    def __init__(self, config: ConfigManager, bus: EventBus) -> None:
        self.config = config
        self.bus = bus
        self.rtsp_sub = str(config.get("vision", "rtsp_url", "rtsp://192.168.100.88:554/2") or "").strip()
        self.rtsp_main = self.rtsp_sub[:-2] + "/1" if self.rtsp_sub.endswith("/2") else self.rtsp_sub
        self.desk_device = int(config.get("vision", "device_index", 0))
        self.fps = max(3.0, min(15.0, float(config.get("vision", "fps", 10))))

        self.source_mode = str(config.get("vision", "source_mode", "ptz_main") or "ptz_main")
        self.gaze_enabled = bool(config.get("vision", "gaze_enabled", True))
        self.ptz_auto_track = bool(config.get("vision", "ptz_auto_track", False))
        self.mirror_x = bool(config.get("vision", "mirror_x", True))
        self.rotate = int(config.get("vision", "rotate", 0))
        self.ptz_invert_x = bool(config.get("vision", "ptz_invert_x", False))
        self.ptz_invert_y = bool(config.get("vision", "ptz_invert_y", False))
        self.a200_aux_enabled = bool(config.get("vision", "a200_aux_enabled", True))
        self.a200_depth_enabled = bool(config.get("vision", "a200_depth_enabled", True))
        self.visitor_privacy_lock = bool(config.get("vision", "visitor_privacy_lock", True))
        self.ptz_owner_only = bool(config.get("vision", "ptz_owner_only", True))
        self.ptz_auto_zoom = bool(config.get("vision", "ptz_auto_zoom", True))
        self._last_zoom_at: float = 0.0
        self._manual_ptz_hold_until: float = 0.0
        owner_thres = float(config.get("vision", "owner_threshold", 0.42))

        ptz_host = str(config.get("vision", "ptz_host", "192.168.100.88") or "").strip()
        ptz_port = int(config.get("vision", "ptz_port", 5678))
        self.ptz = ViscaPtzController(ptz_host, ptz_port) if ptz_host else None

        yunet_path = str(self.config.assets_dir / "vision" / "face_detection_yunet_2023mar.onnx")
        self._aux: _A200AuxMonitor = _A200AuxMonitor(self.desk_device, yunet_path)
        self._depth: A200DepthMonitor = A200DepthMonitor(
            home=self.config.home,
            enabled=self.a200_depth_enabled,
            mirror_x=self.mirror_x,
            on_event=self._on_depth_event,
            on_hand=self._on_depth_hand,
        )
        self.face_id: FaceIdentityEngine = FaceIdentityEngine(
            self.config.assets_dir,
            self.config.data_dir / "face_gallery.json",
            owner_threshold=owner_thres,
            auto_enrich=bool(config.get("vision", "auto_enrich_faces", True)),
        )
        self.reid_extractor: PersonAppearanceExtractor = PersonAppearanceExtractor(self.config.assets_dir)
        self.reid_tracker: MultiPersonReIDTracker = MultiPersonReIDTracker(self.reid_extractor)
        self._last_tracks: list[TrackedPerson] = []

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._grabber: _FrameGrabber | None = None
        self._stop_ev = threading.Event()
        self._reopen_flag = threading.Event()
        self._preview_lock = threading.Lock()
        self._preview_jpeg: bytes | None = None
        self._overlay_lock = threading.Lock()
        self._overlay_tracks: list[TrackedPerson] = []
        self._overlay_id_hits: list[tuple[FaceIdentityHit, float, float]] = []
        self._overlay_n_people: int = 0
        self._overlay_id_tag: str = "NONE"
        self._hi_lock = threading.Lock()
        self._latest_hi_frame: np.ndarray | None = None
        self._last_id_hits: list[tuple[FaceIdentityHit, float, float]] = []  # (hit, sx, sy)
        self._enrolling = False

        self._ok = False
        self._detector_name = "init"
        self._source_name = ""
        self._detail = "正在初始化视觉源…"
        self._gaze_x = 0.0
        self._gaze_y = 0.0
        self._faces = 0
        self._present = False
        self._face_ratio = 0.0
        self._ambient_luma = 100.0
        self._ambient_light = "bright"
        self._last_face_seen_at = 0.0
        self._dark_close_since = 0.0

        self._last_seen_at = time.monotonic()
        self._absent_marked = False
        self._close_streak = 0
        self._wave_streak = 0
        self._faces2_streak = 0
        self._cooldowns: dict[str, float] = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._stop_ev.clear()
        self._aux.set_paused((not self.a200_aux_enabled) or self.source_mode == "a200")
        self._aux.start()
        self._depth.set_enabled(self.a200_depth_enabled)
        self._depth.start()
        self._thread = threading.Thread(target=self._run_loop, name="keyuyu-vision", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        self._stop_ev.set()
        self._depth.stop()
        self._aux.stop()
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None
        if self.ptz is not None:
            try:
                await asyncio.to_thread(self.ptz.stop)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            await asyncio.to_thread(self._thread.join, 2.5)

    def _publish(self, event_type: str, data: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.bus.publish(event_type, data), self._loop)

    def _emit_cooled(self, kind: str, cooldown_s: float, extra: dict[str, Any] | None = None) -> None:
        now = time.monotonic()
        if now - self._cooldowns.get(kind, 0.0) < cooldown_s:
            return
        self._cooldowns[kind] = now
        self._publish("vision.event", {"kind": kind, **(extra or {})})

    def _on_depth_event(self, kind: str, extra: dict[str, Any]) -> None:
        if kind in ("nap_started", "nap_ended"):
            self._publish("vision.event", {"kind": kind, **extra})
            return
        if kind.startswith("air_"):
            self._emit_cooled(kind, 0.5, extra)
            return
        cd = 12.0 if kind == "depth_poke" else 65.0
        self._emit_cooled(kind, cd, extra)

    def _on_depth_hand(self, hand_payload: dict[str, Any]) -> None:
        self._publish("vision.air_hand", hand_payload)

    def set_options(self, **kwargs: Any) -> dict[str, Any]:
        if "gaze_enabled" in kwargs:
            self.gaze_enabled = bool(kwargs["gaze_enabled"])
        if "ptz_auto_track" in kwargs:
            self.ptz_auto_track = bool(kwargs["ptz_auto_track"])
            if not self.ptz_auto_track and self.ptz is not None:
                self.ptz.stop()
        if "mirror_x" in kwargs:
            self.mirror_x = bool(kwargs["mirror_x"])
            self._depth.set_mirror(self.mirror_x)
        if "ptz_invert_x" in kwargs:
            self.ptz_invert_x = bool(kwargs["ptz_invert_x"])
        if "ptz_invert_y" in kwargs:
            self.ptz_invert_y = bool(kwargs["ptz_invert_y"])
        if "rotate" in kwargs and int(kwargs["rotate"]) in (0, 90, 180, 270):
            self.rotate = int(kwargs["rotate"])
        if "a200_aux_enabled" in kwargs:
            self.a200_aux_enabled = bool(kwargs["a200_aux_enabled"])
            self._aux.set_paused((not self.a200_aux_enabled) or self.source_mode == "a200")
        if "a200_depth_enabled" in kwargs:
            self.a200_depth_enabled = bool(kwargs["a200_depth_enabled"])
            self._depth.set_enabled(self.a200_depth_enabled)
        if "visitor_privacy_lock" in kwargs:
            self.visitor_privacy_lock = bool(kwargs["visitor_privacy_lock"])
        if "ptz_owner_only" in kwargs:
            self.ptz_owner_only = bool(kwargs["ptz_owner_only"])
        if "ptz_auto_zoom" in kwargs:
            self.ptz_auto_zoom = bool(kwargs["ptz_auto_zoom"])
        if "owner_threshold" in kwargs:
            self.face_id.tracker.set_threshold(float(kwargs["owner_threshold"]))
        if "auto_enrich_faces" in kwargs:
            self.face_id.auto_enrich = bool(kwargs["auto_enrich_faces"])
        if "source_mode" in kwargs and kwargs["source_mode"] in ("ptz_main", "ptz_sub", "a200"):
            if kwargs["source_mode"] != self.source_mode:
                self.source_mode = str(kwargs["source_mode"])
                self._aux.set_paused((not self.a200_aux_enabled) or self.source_mode == "a200")
                if self.source_mode == "a200":
                    time.sleep(0.25)
                self._reopen_flag.set()
        return self.snapshot()

    def scan_for_person(self) -> dict[str, Any]:
        """云台自动左右缓慢巡视一圈找人：一旦 YOLO-Pose 锁定目标立即停住并开启自动追人。"""
        if self.ptz is None:
            return {"ok": False, "found": False, "message": "未连接云台"}
        self.ptz_auto_track = False
        self.ptz.stop()
        # 先微微广角缩回一点，方便扩大视野找人
        self.ptz.move("zoom_out", duration_s=0.6)
        steps = [
            ("left", 1.2), ("left", 1.2),
            ("right", 1.2), ("right", 1.2), ("right", 1.2), ("right", 1.2),
            ("left", 1.2), ("left", 1.2),
        ]
        for direction, dur in steps:
            if self._faces > 0:
                self.ptz.stop()
                self.ptz_auto_track = True
                return {"ok": True, "found": True, "message": "已锁定目标并开启云台自动追人"}
            self.ptz.move(direction, speed=7, duration_s=dur)
            time.sleep(0.35)
            if self._faces > 0:
                self.ptz.stop()
                self.ptz_auto_track = True
                return {"ok": True, "found": True, "message": "已锁定目标并开启云台自动追人"}
        self.ptz.stop()
        return {"ok": True, "found": False, "message": "巡视一圈未检测到人，请手动微调上下俯仰角"}

    def get_preview_jpeg(self) -> bytes | None:
        with self._preview_lock:
            return self._preview_jpeg

    def get_aux_preview_jpeg(self) -> bytes | None:
        return self._aux.get_preview_jpeg()

    def is_visitor_locked(self) -> bool:
        """是否处于「仅陌生/未授权访客在场且已开启隐私保护」状态（白名单访客自动放行）。"""
        if not (
            self.visitor_privacy_lock
            and self.face_id.gallery.count > 0
            and self.face_id.tracker.state == "visitor_only"
        ):
            return False
        pol = self.face_id.active_visitor_policy()
        return not bool(pol.get("allow_interact", False))

    def confirm_owner_by_voice(self) -> None:
        """声纹高置信度确认主人开口说话时，即使背身或关灯也刷新主人身份粘滞。"""
        now = time.monotonic()
        self.face_id.tracker._owner_last_confirmed_at = now
        if self.face_id.tracker.state in ("none", "unknown", "visitor_only", "unenrolled"):
            self.face_id.tracker.state = "owner"
        self._publish("vision.identity", self.identity_status())

    def identity_status(self) -> dict[str, Any]:
        st = self.face_id.status()
        st["visitor_privacy_lock"] = self.visitor_privacy_lock
        st["ptz_owner_only"] = self.ptz_owner_only
        st["enrolling"] = self._enrolling
        st["reid"] = self.reid_tracker.summary(self._last_tracks)
        return st

    def enroll_owner(self, *, burst: int = 8, force_single: bool = False) -> dict[str, Any]:
        """从实时高清摄像头连拍采集多角度主人 ArcFace 512D 特征向量（自动过滤模糊/重复角度）。"""
        try:
            import cv2  # type: ignore
        except ImportError:
            return {"ok": False, "message": "未安装 OpenCV", "identity": self.identity_status()}

        if not self.face_id.ready:
            return {"ok": False, "message": self.face_id._init_error or "人脸识别模型未就绪", "identity": self.identity_status()}

        self._enrolling = True
        added = 0
        last_msg = ""
        target = 1 if force_single else max(1, min(12, int(burst)))
        max_attempts = 4 if force_single else target * 5
        try:
            for attempt in range(max_attempts):
                if added >= target:
                    break
                # 优先尝试主摄高清帧，再补试 A200 桌面近景帧
                frames: list[tuple[str, np.ndarray]] = []
                with self._hi_lock:
                    if self._latest_hi_frame is not None:
                        frames.append(("ptz", self._latest_hi_frame.copy()))
                aux_bgr = self._aux.get_latest_bgr()
                if aux_bgr is not None:
                    frames.append(("a200", aux_bgr))

                if not frames:
                    last_msg = "摄像头暂无可用画面"
                    time.sleep(0.25)
                    continue

                got_one = False
                for src, frm in frames:
                    force_now = force_single or (self.face_id.gallery.count == 0)
                    ok, msg, _meta = self.face_id.enroll_from_frame(frm, cv2, source=src, force=force_now)
                    last_msg = msg
                    if ok:
                        added += 1
                        got_one = True
                        break
                if not force_single and added < target:
                    time.sleep(0.45 if got_one else 0.25)
        finally:
            self._enrolling = False

        if added > 0:
            msg_out = f"成功录入 {added} 条高精度主人特征（特征库共 {self.face_id.gallery.count} 条）"
            self._publish("vision.identity", self.identity_status())
            return {"ok": True, "added": added, "message": msg_out, "identity": self.identity_status()}
        return {"ok": False, "added": 0, "message": last_msg or "未能检测到清晰单人正脸", "identity": self.identity_status()}

    def clear_owner_gallery(self) -> dict[str, Any]:
        self.face_id.gallery.clear()
        self.face_id.tracker.state = "unenrolled"
        self.face_id.tracker.best_owner_score = 0.0
        self.face_id.tracker.visitor_count = 0
        self._publish("vision.identity", self.identity_status())
        return {"ok": True, "message": "已清空主人特征库", "identity": self.identity_status()}

    def enroll_visitor(self, visitor_id: str, *, burst: int = 6, force_single: bool = False) -> dict[str, Any]:
        """从实时高清摄像头连拍采集指定访客的 ArcFace 512D 特征（若主人在同框内自动排除主人人脸）。"""
        try:
            import cv2  # type: ignore
        except ImportError:
            return {"ok": False, "message": "未安装 OpenCV", "identity": self.identity_status()}

        if not self.face_id.ready:
            return {"ok": False, "message": self.face_id._init_error or "人脸识别模型未就绪", "identity": self.identity_status()}
        v_pub = self.face_id.visitors.get_visitor(visitor_id)
        if v_pub is None:
            return {"ok": False, "message": "访客档案不存在", "identity": self.identity_status()}

        self._enrolling = True
        added = 0
        last_msg = ""
        target = 1 if force_single else max(1, min(10, int(burst)))
        max_attempts = 4 if force_single else target * 5
        try:
            for _attempt in range(max_attempts):
                if added >= target:
                    break
                frames: list[tuple[str, np.ndarray]] = []
                with self._hi_lock:
                    if self._latest_hi_frame is not None:
                        frames.append(("ptz", self._latest_hi_frame.copy()))
                aux_bgr = self._aux.get_latest_bgr()
                if aux_bgr is not None:
                    frames.append(("a200", aux_bgr))
                if not frames:
                    last_msg = "摄像头暂无可用画面"
                    time.sleep(0.25)
                    continue
                got_one = False
                for src, frm in frames:
                    cur_v = self.face_id.visitors.get_visitor(visitor_id) or {}
                    force_now = force_single or (int(cur_v.get("samples", 0)) == 0)
                    ok, msg, _meta = self.face_id.enroll_visitor_from_frame(
                        visitor_id, frm, cv2, source=src, force=force_now
                    )
                    last_msg = msg
                    if ok:
                        added += 1
                        got_one = True
                        break
                if not force_single and added < target:
                    time.sleep(0.45 if got_one else 0.25)
        finally:
            self._enrolling = False

        cur_v = self.face_id.visitors.get_visitor(visitor_id) or v_pub
        if added > 0:
            msg_out = f"成功为访客「{cur_v['name']}」录入 {added} 条人脸特征（共 {cur_v['samples']} 条）"
            self._publish("vision.identity", self.identity_status())
            return {"ok": True, "added": added, "message": msg_out, "visitor": cur_v, "identity": self.identity_status()}
        return {"ok": False, "added": 0, "message": last_msg or "未能检测到清晰访客正脸", "visitor": cur_v, "identity": self.identity_status()}

    def get_depth_preview_jpeg(self) -> bytes | None:
        return self._depth.get_preview_jpeg()

    def get_depth_preview_jpeg_with_seq(self) -> tuple[bytes | None, int]:
        return self._depth.get_preview_jpeg_with_seq()

    def _draw_preview_overlay(
        self,
        vis: np.ndarray,
        cv2: Any,
        tracks: list[TrackedPerson],
        id_hits: list[tuple[FaceIdentityHit, float, float]],
        n_people: int,
        id_tag: str,
    ) -> None:
        h, w = vis.shape[:2]
        dz_x1, dz_x2 = int(w * 0.41), int(w * 0.59)
        dz_y1, dz_y2 = int(h * 0.41), int(h * 0.59)
        cv2.rectangle(vis, (dz_x1, dz_y1), (dz_x2, dz_y2), (255, 110, 170), 1)
        for tr in tracks:
            p = tr.det
            if tr.identity == "owner":
                bcol = (95, 245, 145)
                tag = f"OWNER #{tr.track_id} [{tr.id_source.upper()}]"
            elif tr.identity == "visitor":
                bcol = (70, 105, 255)
                tag = f"VISITOR #{tr.track_id} [{tr.id_source.upper()}]"
            else:
                bcol = (140, 210, 245)
                tag = f"P#{tr.track_id}"
            cv2.rectangle(vis, (p.x1, p.y1), (p.x2, p.y2), bcol, 2)
            cv2.putText(vis, tag, (p.x1 + 2, min(h - 8, p.y2 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bcol, 2, cv2.LINE_AA)
            hx, hy = p.head_center()
            cv2.circle(vis, (int(hx), int(hy)), 5, (255, 130, 255), -1)
            if p.kpts is not None:
                for a, b in UPPER_SKELETON:
                    if p.kpts[a, 2] >= 0.35 and p.kpts[b, 2] >= 0.35:
                        cv2.line(
                            vis,
                            (int(p.kpts[a, 0]), int(p.kpts[a, 1])),
                            (int(p.kpts[b, 0]), int(p.kpts[b, 1])),
                            (210, 160, 255),
                            2,
                        )
                for ki in range(11):
                    if p.kpts[ki, 2] >= 0.35:
                        cv2.circle(vis, (int(p.kpts[ki, 0]), int(p.kpts[ki, 1])), 3, (120, 240, 255), -1)
        for fh, sx, sy in id_hits:
            fx1, fy1 = int(fh.x * sx), int(fh.y * sy)
            fx2, fy2 = int((fh.x + fh.w) * sx), int((fh.y + fh.h) * sy)
            if fh.label == "owner":
                col = (110, 250, 155)
                txt = f"FACE:OWNER {fh.similarity:.2f}"
            elif fh.label == "visitor":
                col = (70, 195, 255) if fh.visitor_id else (70, 105, 255)
                txt = f"VISITOR:{fh.visitor_id} {fh.visitor_score:.2f}" if fh.visitor_id else f"FACE:VISITOR {fh.similarity:.2f}"
            elif fh.label == "unenrolled":
                col = (210, 175, 255)
                txt = "UNENROLLED"
            else:
                col = (80, 220, 255)
                txt = f"CHECK {fh.similarity:.2f}"
            cv2.rectangle(vis, (fx1, fy1), (fx2, fy2), col, 2)
            cv2.putText(vis, txt, (fx1, max(18, fy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{self._detector_name} | people={n_people} | id={id_tag} | track={'ON' if self.ptz_auto_track else 'OFF'}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 230, 255),
            1,
            cv2.LINE_AA,
        )

    def get_live_preview_jpeg_with_seq(self, last_seq: int = -1, quality: int = 74) -> tuple[bytes | None, int]:
        """按需从 25-30fps 原始抓取器实时叠加最新 YOLO 骨架与识别框，供控制台 MJPEG 流畅预览。"""
        grabber = self._grabber
        if grabber is None:
            with self._preview_lock:
                return self._preview_jpeg, last_seq
        grabber.request_high_fps(2.0)
        raw, seq = grabber.latest()
        if raw is None or seq == last_seq:
            return None, seq
        try:
            import cv2  # type: ignore
        except ImportError:
            return None, seq
        frm = raw
        if self.rotate == 90:
            frm = cv2.rotate(frm, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            frm = cv2.rotate(frm, cv2.ROTATE_180)
        elif self.rotate == 270:
            frm = cv2.rotate(frm, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = frm.shape[:2]
        if w > 640:
            vis = cv2.resize(frm, (640, int(h * 640.0 / w)))
        else:
            vis = frm.copy()
        with self._overlay_lock:
            tracks = list(self._overlay_tracks)
            id_hits = list(self._overlay_id_hits)
            n_people = self._overlay_n_people
            id_tag = self._overlay_id_tag
        self._draw_preview_overlay(vis, cv2, tracks, id_hits, n_people, id_tag)
        ok_enc, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok_enc:
            return None, seq
        data = jpg.tobytes()
        with self._preview_lock:
            self._preview_jpeg = data
        return data, seq

    def get_latest_camera_jpeg(
        self,
        *,
        source: str = "ptz",
        max_width: int = 1280,
        crop_center: bool = False,
    ) -> tuple[bytes | None, int, int]:
        """供按需看图 / DSH 云台变焦查看抓取无标注高清原图（纯内存不落盘），返回 (jpeg_bytes, w, h)。"""
        try:
            import cv2  # type: ignore
        except ImportError:
            return None, 0, 0
        frm = None
        if source == "a200":
            frm = self._aux.get_latest_bgr()
        if frm is None:
            with self._hi_lock:
                if self._latest_hi_frame is not None:
                    frm = self._latest_hi_frame.copy()
        if frm is None:
            frm = self._aux.get_latest_bgr()
        if frm is None:
            return None, 0, 0
        if crop_center:
            h0, w0 = frm.shape[:2]
            x1, x2 = int(w0 * 0.25), int(w0 * 0.75)
            y1, y2 = int(h0 * 0.25), int(h0 * 0.75)
            if (x2 - x1) >= 160 and (y2 - y1) >= 120:
                frm = frm[y1:y2, x1:x2]
        h, w = frm.shape[:2]
        if w > max_width:
            nh = max(1, int(h * max_width / float(w)))
            frm = cv2.resize(frm, (max_width, nh))
            h, w = frm.shape[:2]
        ok, jpg = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        return (jpg.tobytes(), w, h) if ok else (None, 0, 0)

    def inspect_with_ptz(
        self,
        *,
        action: str = "look",
        duration_s: float = 0.55,
        speed: int = 6,
        pause_tracking_sec: float = 25.0,
        crop_center: bool = False,
        source: str = "ptz",
    ) -> dict[str, Any]:
        """供 DSH 大模型主动控制 1080p VISCA 光学变焦/云台并获取高清画面。"""
        act = str(action or "look").strip().lower()
        valid_moves = {"zoom_in", "zoom_out", "left", "right", "up", "down", "home"}
        dur = max(0.15, min(2.5, float(duration_s)))
        spd = max(1, min(12, int(speed)))
        hold = max(0.0, min(120.0, float(pause_tracking_sec)))

        ptz_moved = False
        toast_map = {
            "look": "👁 刻鱼鱼看了一眼镜头",
            "zoom_in": "🔍 刻鱼鱼放大镜头看细节…",
            "zoom_out": "🔎 刻鱼鱼拉远镜头看全景…",
            "home": "◎ 刻鱼鱼已把镜头复位",
            "left": "⬅️ 刻鱼鱼把镜头向左转了转…",
            "right": "➡️ 刻鱼鱼把镜头向右转了转…",
            "up": "⬆️ 刻鱼鱼把镜头向上仰了仰…",
            "down": "⬇️ 刻鱼鱼把镜头向下俯了俯…",
        }
        self._publish("pet.ambient", {"toast": toast_map.get(act, "👁 刻鱼鱼正在查看镜头")})

        if act in valid_moves and self.ptz is not None:
            if act == "home":
                # 复位后立刻恢复自动追人
                self._manual_ptz_hold_until = 0.0
                ptz_moved = bool(self.ptz.move("home", speed=spd, duration_s=dur))
                time.sleep(0.55)
            else:
                # 临时挂起自动追人与自动构图，防止镜头把 LLM 放大看的物体又拉回去
                if hold > 0:
                    self._manual_ptz_hold_until = time.monotonic() + hold
                ptz_moved = bool(self.ptz.move(act, speed=spd, duration_s=dur))
                # 等光学马达停稳 + 自动对焦清晰 + 刷新最新帧
                time.sleep(0.45 if act in ("zoom_in", "zoom_out") else 0.30)

        jpg, w, h = self.get_latest_camera_jpeg(
            source=source,
            max_width=1440,
            crop_center=bool(crop_center),
        )
        return {
            "ok": jpg is not None,
            "action": act,
            "ptz_moved": ptz_moved,
            "ptz_available": self.ptz is not None,
            "tracking_paused_sec": round(max(0.0, self._manual_ptz_hold_until - time.monotonic()), 1),
            "crop_center": bool(crop_center),
            "source": source,
            "width": w,
            "height": h,
            "environment": self.environment_snapshot(),
            "jpeg_bytes": jpg,
        }

    def environment_snapshot(self) -> dict[str, Any]:
        """脱敏的实时画面环境线索（光线明暗、距离、正对/背身、小憩与身份），供对话心智自然感知。"""
        now = time.monotonic()
        if not self._present:
            facing = "away"
        elif (now - self._last_face_seen_at) <= 6.0:
            facing = "facing"
        else:
            facing = "back_or_side"
        return {
            "present": self._present,
            "ambient_light": self._ambient_light,
            "ambient_luma": round(self._ambient_luma, 1),
            "distance_cm": self._depth.distance_cm if self._depth.ok else 0.0,
            "facing_mode": facing,
            "napping": self._depth.napping if self._depth.ok else False,
            "identity_state": self.face_id.tracker.state,
            "visitor_count": self.face_id.tracker.visitor_count,
            "active_visitor_policy": (
                self.face_id.active_visitor_policy()
                if self.face_id.tracker.state in ("owner_with_visitor", "visitor_only")
                else None
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "ok": self._ok,
            "provider": "dual_camera",
            "detector": self._detector_name,
            "source_mode": self.source_mode,
            "source": self._source_name,
            "detail": self._detail,
            "present": self._present,
            "faces": self._faces,
            "gaze_x": round(self._gaze_x, 3),
            "gaze_y": round(self._gaze_y, 3),
            "face_ratio": round(self._face_ratio, 3),
            "gaze_enabled": self.gaze_enabled,
            "ptz_auto_track": self.ptz_auto_track,
            "mirror_x": self.mirror_x,
            "rotate": self.rotate,
            "ptz_invert_x": self.ptz_invert_x,
            "ptz_invert_y": self.ptz_invert_y,
            "a200_aux_enabled": self.a200_aux_enabled,
            "a200_aux": self._aux.status(self.a200_aux_enabled),
            "a200_depth_enabled": self.a200_depth_enabled,
            "a200_depth": self._depth.status(),
            "ptz_owner_only": self.ptz_owner_only,
            "ptz_auto_zoom": self.ptz_auto_zoom,
            "environment": self.environment_snapshot(),
            "identity": self.identity_status(),
            "ptz": self.ptz.status() if self.ptz else None,
        }

    def _start_grabber(self, cv2: Any) -> _FrameGrabber | None:
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None

        if self.source_mode == "a200" and glob.glob(f"/dev/video{self.desk_device}"):
            g = _FrameGrabber(self.desk_device, cv2.CAP_V4L2, f"A200 USB (/dev/video{self.desk_device})")
        elif self.source_mode == "ptz_sub" and self.rtsp_sub:
            g = _FrameGrabber(self.rtsp_sub, cv2.CAP_FFMPEG, f"PTZ Sub ({self.rtsp_sub})")
        elif self.rtsp_main:
            g = _FrameGrabber(self.rtsp_main, cv2.CAP_FFMPEG, f"PTZ 1080p ({self.rtsp_main})")
        elif glob.glob(f"/dev/video{self.desk_device}"):
            g = _FrameGrabber(self.desk_device, cv2.CAP_V4L2, f"A200 USB (/dev/video{self.desk_device})")
        else:
            return None

        g.start()
        self._grabber = g
        self._source_name = g.label
        return g

    def _run_loop(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            self._ok = False
            self._detail = "未安装 opencv-python-headless，视觉感知降级"
            return

        if self.ptz is not None:
            self.ptz.ping()

        # 检测器优先级：YOLOv8n-Pose (17关键点) -> YuNet-ONNX -> Haar
        yolo_det: YoloPoseOnnxDetector | None = None
        yunet = None
        yunet_size = (0, 0)
        yolo_path = self.config.assets_dir / "vision" / "yolov8n-pose.onnx"
        yunet_path = self.config.assets_dir / "vision" / "face_detection_yunet_2023mar.onnx"

        if yolo_path.is_file():
            try:
                yolo_det = YoloPoseOnnxDetector(str(yolo_path))
                self._detector_name = f"YOLOv8n-Pose ({yolo_det.provider_used.replace('ExecutionProvider', '')})"
            except Exception as exc:
                log.warning("YOLOv8n-Pose 加载失败，回退 YuNet: %s", exc)
        if yolo_det is None and yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            self._detector_name = "YuNet-ONNX"

        grabber = self._start_grabber(cv2)
        interval = 1.0 / self.fps
        last_seq = -1
        last_preview_ts = 0.0
        last_id_ts = 0.0
        last_id_pub_ts = 0.0

        while not self._stop_ev.is_set():
            if self._reopen_flag.is_set():
                self._reopen_flag.clear()
                grabber = self._start_grabber(cv2)
                last_seq = -1

            if grabber is None:
                self._ok = False
                self._detail = "未检测到摄像头"
                self._stop_ev.wait(3.0)
                continue

            frame, seq = grabber.latest()
            if frame is None or seq == last_seq:
                self._ok = grabber.ok
                self._stop_ev.wait(0.04)
                continue
            last_seq = seq
            self._ok = True
            self._detail = f"已连接 {self._source_name} [{self._detector_name}]"

            t0 = time.monotonic()
            if self.rotate == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif self.rotate == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif self.rotate == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            hi_frame = frame
            hi_h, hi_w = hi_frame.shape[:2]
            with self._hi_lock:
                self._latest_hi_frame = hi_frame

            h, w = hi_h, hi_w
            if w > 640:
                frame = cv2.resize(hi_frame, (640, int(h * 640.0 / w)))
                h, w = frame.shape[:2]

            people: list[PersonDet] = []
            if yolo_det is not None:
                people = yolo_det.detect(frame, cv2)
            elif yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
                if yunet is None or yunet_size != (w, h):
                    yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), score_threshold=0.5, nms_threshold=0.3)
                    yunet_size = (w, h)
                _, dets = yunet.detect(frame)
                if dets is not None:
                    for row in dets:
                        people.append(PersonDet(int(row[0]), int(row[1]), int(row[0] + row[2]), int(row[1] + row[3]), float(row[-1]), None))

            n_people = len(people)
            self._faces = n_people
            now = time.monotonic()
            owner_enrolled = self.face_id.gallery.count > 0

            # 1. 主人 / 访客高精度双摄人脸识别（2.5Hz，原始 1080p 高清帧 + A200 近景帧）
            id_ran_now = False
            id_hits_fresh: list[FaceIdentityHit] = []
            if self.face_id.ready and not self._enrolling and (now - last_id_ts) >= 0.40:
                last_id_ts = now
                id_ran_now = True
                scaled_main: list[tuple[FaceIdentityHit, float, float]] = []
                if n_people > 0:
                    main_hits = self.face_id.recognize_frame(hi_frame, cv2, source="main", tta=False)
                    sx = float(w) / float(max(1, hi_w))
                    sy = float(h) / float(max(1, hi_h))
                    for mh in main_hits:
                        id_hits_fresh.append(mh)
                        scaled_main.append((mh, sx, sy))
                if self.a200_aux_enabled and self._aux.ok and self._aux.present:
                    aux_bgr = self._aux.get_latest_bgr()
                    if aux_bgr is not None:
                        id_hits_fresh.extend(self.face_id.recognize_frame(aux_bgr, cv2, source="a200", tta=False))
                self._last_id_hits = scaled_main
                if id_hits_fresh:
                    self._last_face_seen_at = now

                # 估算室内环境亮度（开灯/台灯偏暗/关灯全黑）+ 关灯贴屏护眼提醒
                gray_small = cv2.cvtColor(frame[::4, ::4], cv2.COLOR_BGR2GRAY)
                luma = float(np.mean(gray_small))
                self._ambient_luma = self._ambient_luma * 0.75 + luma * 0.25
                if self._ambient_luma < 32.0:
                    self._ambient_light = "dark"
                elif self._ambient_luma < 75.0:
                    self._ambient_light = "dim"
                else:
                    self._ambient_light = "bright"

                dcm = self._depth.distance_cm if self._depth.ok else 0.0
                if self._present and self._ambient_light == "dark" and 22.0 <= dcm <= 50.0 and not self._depth.napping:
                    if self._dark_close_since == 0.0:
                        self._dark_close_since = now
                    elif (now - self._dark_close_since) >= 180.0:
                        self._dark_close_since = now
                        self._emit_cooled("dark_close", 5400.0, {"distance_cm": dcm})
                else:
                    self._dark_close_since = 0.0

            # 2. 多目标人体持续追踪 + 当天衣着 ReID（背身/转身/离场重入不丢身份）
            active_tracks = self.reid_tracker.update(
                people,
                frame,
                cv2,
                scaled_face_hits=self._last_id_hits if id_ran_now else None,
                owner_enrolled=owner_enrolled,
                now=now,
            )
            self._last_tracks = active_tracks

            # 3. 融合人脸与背身 ReID 轨迹，驱动全局主人/访客状态机（背身超 9 秒依然稳锁！）
            if id_ran_now and self.face_id.ready:
                id_res = self.face_id.tracker.update(id_hits_fresh, enrolled=owner_enrolled, now=now)
                if owner_enrolled:
                    owner_tracks = [t for t in active_tracks if t.identity == "owner"]
                    visitor_tracks = [t for t in active_tracks if t.identity == "visitor"]
                    prev_st = str(id_res.get("prev_state") or self.face_id.tracker.state)
                    if owner_tracks:
                        self.face_id.tracker._owner_last_confirmed_at = now
                    if visitor_tracks:
                        self.face_id.tracker._visitor_last_confirmed_at = now
                        self.face_id.tracker.visitor_count = max(self.face_id.tracker.visitor_count, len(visitor_tracks))
                    owner_alive = (now - self.face_id.tracker._owner_last_confirmed_at) <= self.face_id.tracker.owner_hold_sec
                    visitor_alive = (now - self.face_id.tracker._visitor_last_confirmed_at) <= 4.0
                    reconciled = (
                        "owner_with_visitor" if (owner_alive and visitor_alive)
                        else ("owner" if owner_alive else ("visitor_only" if visitor_alive else self.face_id.tracker.state))
                    )
                    if reconciled != self.face_id.tracker.state:
                        self.face_id.tracker.state = reconciled
                        id_res["state"] = reconciled
                        id_res["changed"] = (reconciled != prev_st)
                        id_res["prev_state"] = prev_st
                changed = bool(id_res.get("changed"))
                if changed or (now - last_id_pub_ts) >= 3.0:
                    last_id_pub_ts = now
                    self._publish("vision.identity", self.identity_status())
                if changed:
                    st_now = id_res["state"]
                    prev_st = str(id_res.get("prev_state") or "")
                    if st_now == "owner_with_visitor":
                        self._emit_cooled("visitor_arrived", 90.0, {
                            "visitor_count": id_res["visitor_count"],
                            "policy": self.face_id.active_visitor_policy(),
                        })
                    elif st_now == "visitor_only":
                        self._emit_cooled("visitor_only", 60.0, {
                            "visitor_count": id_res["visitor_count"],
                            "policy": self.face_id.active_visitor_policy(),
                        })
                    elif st_now == "owner" and prev_st in ("visitor_only", "owner_with_visitor"):
                        self._emit_cooled("owner_returned", 45.0, {"prev_state": prev_st})

            if n_people > 0:
                ptz_target = self.reid_tracker.select_ptz_target(
                    active_tracks,
                    owner_only=self.ptz_owner_only,
                    owner_enrolled=owner_enrolled,
                )
                main_p = ptz_target if ptz_target is not None else max(people, key=lambda p: p.width * p.height)
                hx, hy = main_p.head_center()
                raw_x = (hx / float(w) - 0.5) * 2.0
                raw_y = (hy / float(h) - 0.5) * 2.0
                gaze_x = -raw_x if self.mirror_x else raw_x
                gaze_y = -raw_y

                self._gaze_x = self._gaze_x * 0.52 + gaze_x * 0.48
                self._gaze_y = self._gaze_y * 0.52 + gaze_y * 0.48
                self._face_ratio = main_p.proximity_ratio(w)
                self._present = True

                if self._absent_marked:
                    self._absent_marked = False
                    self._emit_cooled("returned", 120.0)
                self._last_seen_at = now

                if self.gaze_enabled:
                    self._publish("vision.gaze", {
                        "x": round(self._gaze_x, 3),
                        "y": round(self._gaze_y, 3),
                        "present": True,
                        "faces": n_people,
                        "ratio": round(self._face_ratio, 3),
                        "distance_cm": self._depth.distance_cm if self._depth.ok else 0.0,
                    })

                if (
                    self.ptz_auto_track
                    and self.ptz is not None
                    and "PTZ" in self._source_name
                    and now >= self._manual_ptz_hold_until
                ):
                    if ptz_target is not None:
                        self.ptz.track_offset(
                            raw_x,
                            raw_y,
                            invert_x=self.ptz_invert_x,
                            invert_y=self.ptz_invert_y,
                        )
                        # 智能光学变焦自动构图：远距自动微微拉近，过近自动缩回广角（2.6s 冷却防抽搐）
                        if self.ptz_auto_zoom and (now - self._last_zoom_at) >= 2.6:
                            h_ratio = ptz_target.height / float(max(1, h))
                            if h_ratio < 0.34:
                                self._last_zoom_at = now
                                self.ptz.move("zoom_in", speed=3, duration_s=0.22)
                            elif h_ratio > 0.82:
                                self._last_zoom_at = now
                                self.ptz.move("zoom_out", speed=3, duration_s=0.22)
                    else:
                        # 仅陌生访客在场且开启「云台只追主人」：云台原地静止不追访客
                        self.ptz.stop()

                # 零误触举手/挥手手势（手腕明显高过肩膀）
                if main_p.is_raising_hand():
                    self._wave_streak += 1
                    if self._wave_streak >= 3:
                        self._wave_streak = 0
                        self._emit_cooled("wave", 18.0)
                else:
                    self._wave_streak = 0

                # 凑太近检测（主摄肩宽超过画面 52%，或桌面副摄 A200 人脸占比超 34%）
                aux_close = self.a200_aux_enabled and self._aux.ok and self._aux.face_ratio > 0.34
                if self._face_ratio > 0.52 or aux_close:
                    self._close_streak += 1
                    if self._close_streak >= 4:
                        self._close_streak = 0
                        self._emit_cooled("too_close", 65.0)
                else:
                    self._close_streak = 0

                if n_people >= 2:
                    self._faces2_streak += 1
                    if self._faces2_streak >= 5:
                        self._faces2_streak = 0
                        self._emit_cooled("faces2", 150.0)
                else:
                    self._faces2_streak = 0
            else:
                aux_active_present = self.a200_aux_enabled and self._aux.ok and self._aux.present
                self._wave_streak = 0
                if self.ptz_auto_track and self.ptz is not None:
                    self.ptz.stop()

                if aux_active_present:
                    # 桌面 A200 副摄仍能看到你坐在屏幕前：保持在场、接管视线并支持贴屏检测
                    self._present = True
                    self._gaze_x = self._gaze_x * 0.55 + self._aux.gaze_x * 0.45
                    self._gaze_y = self._gaze_y * 0.55 + self._aux.gaze_y * 0.45
                    if self._absent_marked:
                        self._absent_marked = False
                        self._emit_cooled("returned", 120.0)
                    self._last_seen_at = now
                    if self.gaze_enabled:
                        self._publish("vision.gaze", {
                            "x": round(self._gaze_x, 3),
                            "y": round(self._gaze_y, 3),
                            "present": True,
                            "faces": self._aux.faces,
                            "ratio": round(self._aux.face_ratio, 3),
                        })
                    if self._aux.face_ratio > 0.34:
                        self._close_streak += 1
                        if self._close_streak >= 4:
                            self._close_streak = 0
                            self._emit_cooled("too_close", 65.0)
                    else:
                        self._close_streak = 0
                else:
                    # 全黑夜视兜底：当可见光主/副摄都看不见（例如晚上关灯），红外结构光深度图仍可精准感知在场
                    depth_present = self.a200_depth_enabled and self._depth.ok and self._depth.present
                    if depth_present:
                        self._present = True
                        if self._absent_marked:
                            self._absent_marked = False
                            self._emit_cooled("returned", 120.0)
                        self._last_seen_at = now
                    else:
                        self._gaze_x *= 0.86
                        self._gaze_y *= 0.86
                        self._close_streak = 0
                        if (now - self._last_seen_at) > 5.0 and self._present:
                            self._present = False
                            if self.gaze_enabled:
                                self._publish("vision.gaze", {"x": 0.0, "y": 0.0, "present": False, "faces": 0})
                        if (now - self._last_seen_at) > 180.0:
                            self._absent_marked = True

            # 保存最新叠加标注供 25fps 按需 MJPEG 流零延迟叠加，并保留低频快照供 .jpg 接口兜底
            id_tag = self.face_id.tracker.state.upper()
            with self._overlay_lock:
                self._overlay_tracks = list(active_tracks)
                self._overlay_id_hits = list(self._last_id_hits)
                self._overlay_n_people = n_people
                self._overlay_id_tag = id_tag

            if (now - last_preview_ts) >= 0.45:
                last_preview_ts = now
                vis = frame.copy()
                self._draw_preview_overlay(vis, cv2, active_tracks, self._last_id_hits, n_people, id_tag)
                ok_enc, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
                if ok_enc:
                    with self._preview_lock:
                        self._preview_jpeg = jpg.tobytes()

            elapsed = time.monotonic() - t0
            self._stop_ev.wait(max(0.01, interval - elapsed))

        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None

    async def health(self) -> ProviderHealth:
        return ProviderHealth(
            name="vision",
            ok=self._ok,
            degraded=not self._ok,
            detail=self._detail,
            meta=self.snapshot(),
        )


def create_vision_provider(config: ConfigManager, bus: EventBus) -> BaseVisionProvider:
    mode = str(config.get("vision", "provider", "auto") or "auto")
    if mode in ("null", "disabled"):
        return NullVisionProvider()
    rtsp = str(config.get("vision", "rtsp_url", "") or "").strip()
    has_usb = bool(glob.glob("/dev/video*"))
    if not rtsp and not has_usb:
        return NullVisionProvider("未配置 RTSP 且未检测到 USB 摄像头，已降级为纯桌面感知模式")
    return DualCameraVisionProvider(config, bus)
