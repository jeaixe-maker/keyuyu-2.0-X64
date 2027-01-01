"""多目标人体持续追踪 + 当天衣着外貌 ReID（YoutuReID 768D ONNX + 骨骼躯干色特征）+ 云台只追主人。

解决「主人和访客都背对镜头」的持续身份识别问题：
1. **先认脸、再锁人**：ArcFace 512D 认出正脸后，立刻把 `owner` / `visitor` 身份绑定到对应的
   YOLOv8n-Pose 人体追踪框 (`track_id`)，并把该人当天的全身/躯干外观特征存入内存 `SameDayOutfitMemory`；
2. **背身持续不丢锁**：之后哪怕主人和访客同时背身走动、转身、低头，连续人体追踪器依然死死记住每个人的身份；
3. **离场后背身重入 ReID**：走开几分钟再背身走进镜头时，用 `YoutuReID 768D + 躯干3区颜色直方图`
   比对当天衣着特征库，依然能重新认出谁是主人、谁是访客（6 小时或跨天自动清空，次日换衣服绝不认错）；
4. **云台只追主人 (`ptz_owner_only`)**：当主人与访客同框时，云台只锁定主人，绝不被路过的访客拐跑。
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .face_id import FaceIdentityHit

log = logging.getLogger("keyuyu.reid")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-8 else arr


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


@dataclass
class AppearanceFeat:
    neural: np.ndarray | None
    color: np.ndarray
    created_at: float = field(default_factory=time.monotonic)


def appearance_similarity(a: AppearanceFeat | None, b: AppearanceFeat | None) -> float:
    if a is None or b is None:
        return 0.0
    color_sim = float(np.dot(a.color, b.color))
    if a.neural is not None and b.neural is not None and a.neural.shape == b.neural.shape:
        neural_sim = float(np.dot(a.neural, b.neural))
        return 0.72 * neural_sim + 0.28 * color_sim
    return color_sim


class PersonAppearanceExtractor:
    """结合 Tencent YoutuReID 768D 神经网络 + 骨骼引导 3 分区躯干颜色特征的人体外观提取器。"""

    def __init__(self, assets_dir: Path) -> None:
        self._lock = threading.Lock()
        self._sess: Any = None
        self._input_name: str = ""
        self.model_name: str = "Torso-Color"
        model_path = assets_dir / "vision" / "osnet_reid.onnx"
        if model_path.is_file() and model_path.stat().st_size > 1_000_000:
            try:
                import onnxruntime as ort

                avail = ort.get_available_providers()
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
                self._input_name = self._sess.get_inputs()[0].name
                prov = self._sess.get_providers()[0].replace("ExecutionProvider", "")
                self.model_name = f"YoutuReID-768D ({prov})"
                log.info("人体 ReID 模型已加载: %s", self.model_name)
            except Exception as exc:
                log.warning("人体 ReID ONNX 加载失败，退回躯干颜色特征: %s", exc)
                self._sess = None

    @property
    def neural_ready(self) -> bool:
        return self._sess is not None

    def _torso_color_feature(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int], kpts: np.ndarray | None, cv2: Any) -> np.ndarray:
        """优先用肩-髋关键点定位上身衣着（避免背景干扰），提取 3 条带 HSV+Lab 归一化直方图。"""
        h0, w0 = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box
        # 优先使用 5(左肩), 6(右肩), 11(左髋), 12(右髋)
        if kpts is not None and kpts[5, 2] >= 0.35 and kpts[6, 2] >= 0.35:
            sx_min = int(min(kpts[5, 0], kpts[6, 0]))
            sx_max = int(max(kpts[5, 0], kpts[6, 0]))
            sy_top = int(min(kpts[5, 1], kpts[6, 1]))
            if kpts[11, 2] >= 0.30 and kpts[12, 2] >= 0.30:
                sy_bot = int(max(kpts[11, 1], kpts[12, 1]))
            else:
                sy_bot = min(y2, sy_top + int(max(40, (sx_max - sx_min) * 1.35)))
            pad = max(6, int((sx_max - sx_min) * 0.12))
            tx1 = max(0, sx_min - pad)
            tx2 = min(w0, sx_max + pad)
            ty1 = max(0, sy_top)
            ty2 = min(h0, sy_bot)
            if (tx2 - tx1) >= 16 and (ty2 - ty1) >= 20:
                crop = frame_bgr[ty1:ty2, tx1:tx2]
            else:
                crop = frame_bgr[max(0, y1) : min(h0, y2), max(0, x1) : min(w0, x2)]
        else:
            # 无骨骼时取人体框中部 20%~75%（避开头顶背景与底部阴影）
            bh = max(1, y2 - y1)
            bw = max(1, x2 - x1)
            crop = frame_bgr[
                max(0, y1 + int(bh * 0.18)) : min(h0, y1 + int(bh * 0.78)),
                max(0, x1 + int(bw * 0.16)) : min(w0, x2 - int(bw * 0.16)),
            ]

        if crop.size < 64:
            return np.zeros(96, dtype=np.float32)

        crop = cv2.resize(crop, (48, 96), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

        parts: list[np.ndarray] = []
        for s_idx in range(3):
            ys = s_idx * 32
            ye = ys + 32
            h_hist = cv2.calcHist([hsv[ys:ye]], [0], None, [12], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv[ys:ye]], [1], None, [6], [0, 256]).flatten()
            a_hist = cv2.calcHist([lab[ys:ye]], [1], None, [7], [60, 200]).flatten()
            b_hist = cv2.calcHist([lab[ys:ye]], [2], None, [7], [60, 200]).flatten()
            parts.extend([h_hist, s_hist, a_hist, b_hist])
        return _l2_norm(np.concatenate(parts).astype(np.float32))

    def extract(
        self,
        frame_bgr: np.ndarray,
        box: tuple[int, int, int, int],
        kpts: np.ndarray | None,
        cv2: Any,
        *,
        with_neural: bool = True,
    ) -> AppearanceFeat:
        color = self._torso_color_feature(frame_bgr, box, kpts, cv2)
        neural: np.ndarray | None = None
        if with_neural and self._sess is not None:
            h0, w0 = frame_bgr.shape[:2]
            x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w0, box[2]), min(h0, box[3])
            if (x2 - x1) >= 24 and (y2 - y1) >= 40:
                crop = frame_bgr[y1:y2, x1:x2]
                resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
                blob = np.transpose(norm, (2, 0, 1))[None, ...]
                with self._lock:
                    out = self._sess.run(None, {self._input_name: blob})[0]
                neural = _l2_norm(out.reshape(-1))
        return AppearanceFeat(neural=neural, color=color)


class SameDayOutfitMemory:
    """当天内存外观特征库（6 小时或跨日自动清空，绝不跨天错认衣着）。"""

    def __init__(self, max_owner: int = 12, max_visitor: int = 10, owner_ttl_s: float = 21600.0, visitor_ttl_s: float = 900.0) -> None:
        self.max_owner = max_owner
        self.max_visitor = max_visitor
        self.owner_ttl_s = owner_ttl_s
        self.visitor_ttl_s = visitor_ttl_s
        self._day = datetime.now().strftime("%Y-%m-%d")
        self._owner: list[AppearanceFeat] = []
        self._visitor: list[AppearanceFeat] = []

    def _prune(self, now: float) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._day:
            self._day = today
            self._owner.clear()
            self._visitor.clear()
            return
        self._owner = [f for f in self._owner if (now - f.created_at) <= self.owner_ttl_s]
        self._visitor = [f for f in self._visitor if (now - f.created_at) <= self.visitor_ttl_s]

    def remember_owner(self, feat: AppearanceFeat, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        feat.created_at = ts
        if self._owner and max(appearance_similarity(feat, x) for x in self._owner) > 0.96:
            return
        self._owner.append(feat)
        if len(self._owner) > self.max_owner:
            self._owner = self._owner[-self.max_owner :]

    def remember_visitor(self, feat: AppearanceFeat, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        feat.created_at = ts
        if self._visitor and max(appearance_similarity(feat, x) for x in self._visitor) > 0.96:
            return
        self._visitor.append(feat)
        if len(self._visitor) > self.max_visitor:
            self._visitor = self._visitor[-self.max_visitor :]

    def match(self, feat: AppearanceFeat, now: float | None = None) -> tuple[float, float]:
        """返回 (owner_reid_score, visitor_reid_score)。"""
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        o_sim = max((appearance_similarity(feat, x) for x in self._owner), default=0.0)
        v_sim = max((appearance_similarity(feat, x) for x in self._visitor), default=0.0)
        return round(o_sim, 3), round(v_sim, 3)

    @property
    def owner_count(self) -> int:
        return len(self._owner)

    @property
    def visitor_count(self) -> int:
        return len(self._visitor)


@dataclass
class TrackedPerson:
    track_id: int
    box: tuple[int, int, int, int]
    det: Any
    identity: str = "unknown"    # "owner" | "visitor" | "unknown"
    id_source: str = ""          # "face" | "track" | "reid" | ""
    id_score: float = 0.0
    last_seen: float = 0.0
    face_verified_at: float = 0.0
    last_reid_at: float = 0.0
    appearance: AppearanceFeat | None = None


class MultiPersonReIDTracker:
    """跨背身多目标追踪器：结合 ArcFace 正脸绑定 + 连续框跟踪 + 当天衣着 ReID。"""

    def __init__(self, extractor: PersonAppearanceExtractor, *, reid_threshold: float = 0.68) -> None:
        self.extractor = extractor
        self.outfit_mem = SameDayOutfitMemory()
        self.reid_threshold = float(reid_threshold)
        self._next_id = 1
        self.tracks: dict[int, TrackedPerson] = {}

    def _associate(self, people: list[Any], img_w: int, img_h: int, now: float) -> list[TrackedPerson]:
        # 清理超过 3 秒未见的过期轨迹
        stale = [tid for tid, tr in self.tracks.items() if (now - tr.last_seen) > 3.0]
        for tid in stale:
            del self.tracks[tid]

        if not people:
            return []

        diag = float(max(1.0, (img_w * img_w + img_h * img_h) ** 0.5))
        cand_pairs: list[tuple[float, int, int]] = []  # (score, track_id, det_idx)
        for tid, tr in self.tracks.items():
            tx = (tr.box[0] + tr.box[2]) * 0.5
            ty = (tr.box[1] + tr.box[3]) * 0.5
            for di, p in enumerate(people):
                pbox = (p.x1, p.y1, p.x2, p.y2)
                iou = _box_iou(tr.box, pbox)
                px = (p.x1 + p.x2) * 0.5
                py = (p.y1 + p.y2) * 0.5
                dist_n = ((px - tx) ** 2 + (py - ty) ** 2) ** 0.5 / diag
                prox = max(0.0, 1.0 - dist_n * 3.2)
                score = 0.65 * iou + 0.35 * prox
                if iou >= 0.12 or dist_n <= 0.18:
                    cand_pairs.append((score, tid, di))

        cand_pairs.sort(key=lambda x: x[0], reverse=True)
        matched_tids: set[int] = set()
        matched_dets: set[int] = set()
        active: list[TrackedPerson] = []

        for _sc, tid, di in cand_pairs:
            if tid in matched_tids or di in matched_dets:
                continue
            matched_tids.add(tid)
            matched_dets.add(di)
            tr = self.tracks[tid]
            p = people[di]
            tr.box = (p.x1, p.y1, p.x2, p.y2)
            tr.det = p
            tr.last_seen = now
            # 若已靠连续追踪保持身份且超过 5 秒没看到正脸，标记来源为 track（背身追踪中）
            if tr.identity in ("owner", "visitor") and tr.id_source == "face" and (now - tr.face_verified_at) > 5.0:
                tr.id_source = "track"
            active.append(tr)

        for di, p in enumerate(people):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = TrackedPerson(
                track_id=tid,
                box=(p.x1, p.y1, p.x2, p.y2),
                det=p,
                last_seen=now,
            )
            self.tracks[tid] = tr
            active.append(tr)

        return active

    def update(
        self,
        people: list[Any],
        frame_bgr: np.ndarray,
        cv2: Any,
        *,
        scaled_face_hits: list[tuple[FaceIdentityHit, float, float]] | None = None,
        owner_enrolled: bool = False,
        now: float | None = None,
    ) -> list[TrackedPerson]:
        """更新人体追踪框、绑定正脸身份、并在背身/重入时通过当天衣着 ReID 恢复身份。"""
        ts = time.monotonic() if now is None else now
        h, w = frame_bgr.shape[:2]
        active = self._associate(people, w, h, ts)
        if not active:
            return []

        # 1. 将本帧 ArcFace 正脸身份精确绑定到包含该人脸中心的人体追踪框上
        for fh, sx, sy in (scaled_face_hits or []):
            if fh.label not in ("owner", "visitor"):
                continue
            fcx = (fh.x + fh.w * 0.5) * sx
            fcy = (fh.y + fh.h * 0.5) * sy
            best_tr: TrackedPerson | None = None
            best_dist = 1e9
            for tr in active:
                x1, y1, x2, y2 = tr.box
                # 人脸一般位于人体框上半部（允许少许边界裕度）
                if (x1 - 24) <= fcx <= (x2 + 24) and (y1 - 24) <= fcy <= (y1 + (y2 - y1) * 0.65 + 24):
                    tcx = (x1 + x2) * 0.5
                    dist = abs(fcx - tcx)
                    if dist < best_dist:
                        best_dist = dist
                        best_tr = tr
            if best_tr is not None:
                # 访客绑定需满足清晰正脸门控，防止侧脸低分把已确认的主人覆写
                if fh.label == "visitor" and (fh.det_score < 0.72 or fh.sharpness < 18.0):
                    continue
                best_tr.identity = fh.label
                best_tr.id_source = "face"
                best_tr.id_score = fh.similarity
                best_tr.face_verified_at = ts
                # 趁正脸确认时立刻抽取/刷新当天衣着外观特征（供背身与离场重入使用）
                if (ts - best_tr.last_reid_at) >= 1.2 or best_tr.appearance is None:
                    feat = self.extractor.extract(frame_bgr, best_tr.box, getattr(best_tr.det, "kpts", None), cv2, with_neural=True)
                    best_tr.appearance = feat
                    best_tr.last_reid_at = ts
                    if fh.label == "owner":
                        self.outfit_mem.remember_owner(feat, now=ts)
                    else:
                        self.outfit_mem.remember_visitor(feat, now=ts)

        # 2. 对尚未认出脸的新轨迹（例如背身走进镜头），用当天衣着 ReID 自动恢复身份
        if owner_enrolled and (self.outfit_mem.owner_count > 0 or self.outfit_mem.visitor_count > 0):
            for tr in active:
                if tr.identity != "unknown":
                    continue
                if (ts - tr.last_reid_at) < 0.8:
                    continue
                feat = self.extractor.extract(frame_bgr, tr.box, getattr(tr.det, "kpts", None), cv2, with_neural=True)
                tr.appearance = feat
                tr.last_reid_at = ts
                o_sim, v_sim = self.outfit_mem.match(feat, now=ts)
                if o_sim >= self.reid_threshold and o_sim >= (v_sim + 0.06):
                    tr.identity = "owner"
                    tr.id_source = "reid"
                    tr.id_score = o_sim
                elif v_sim >= self.reid_threshold and v_sim >= (o_sim + 0.06):
                    tr.identity = "visitor"
                    tr.id_source = "reid"
                    tr.id_score = v_sim

        return active

    def select_ptz_target(self, active: list[TrackedPerson], *, owner_only: bool = True, owner_enrolled: bool = False) -> Any | None:
        """为云台挑选追踪目标：开启 `owner_only` 且主人已录入时，只追主人、绝不被访客拐跑。"""
        if not active:
            return None
        if owner_only and owner_enrolled:
            owners = [tr for tr in active if tr.identity == "owner"]
            if owners:
                return max(owners, key=lambda t: t.det.width * t.det.height).det
            # 若画面中全部是已确认的访客，云台保持静止不追陌生人
            if all(tr.identity == "visitor" for tr in active):
                return None
        return max(active, key=lambda t: t.det.width * t.det.height).det

    def summary(self, active: list[TrackedPerson]) -> dict[str, Any]:
        owners = [t for t in active if t.identity == "owner"]
        visitors = [t for t in active if t.identity == "visitor"]
        return {
            "model": self.extractor.model_name,
            "active_tracks": len(active),
            "owner_tracks": len(owners),
            "visitor_tracks": len(visitors),
            "owner_outfit_samples": self.outfit_mem.owner_count,
            "visitor_outfit_samples": self.outfit_mem.visitor_count,
            "owner_back_tracking": any(t.id_source in ("track", "reid") for t in owners),
        }
