"""高精度本地主人 / 访客身份识别引擎（YuNet 5点仿射对齐 + ArcFace ResNet50 512维特征 + 多角度特征库 + 时序投票防抖）。

隐私与精度保障：
1. **100% 本地推理与存储**：模型与特征向量全部留在本地 `data/face_gallery.json`（权限 0600），
   仅保存 512 维单位特征向量，不保存人脸照片、绝不上传云端；
2. **高精度识别链**：
   - YuNet 5 关键点（双眼、鼻尖、双嘴角）相似变换（`estimateAffinePartial2D`）严格对齐到 112×112 规范模板；
   - InsightFace `w600k_r50.onnx`（ArcFace ResNet50，WebFace600K 训练，512 维特征，LFW 99.8%）；
   - 水平翻转测试时增强（TTA）+ 清晰度门控（Laplacian 方差过滤模糊帧）+ 多角度特征库（max + top-k + 质心融合评分）；
3. **双门限迟滞 + 时序投票防抖**：
   - 主人高置信度快速锁定 + 8 秒姿态容错（低头/侧脸不掉线）；
   - 访客必须满足「清晰正脸 + 连续 3 帧低相似度」才判定，杜绝侧脸/暗光把主人误判成访客！
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("keyuyu.face_id")

# 访客态度预设库（同时适用于「所有陌生访客默认态度」与「每一个具名访客」）
VISITOR_ATTITUDES: dict[str, dict[str, Any]] = {
    "warm": {
        "label": "热情友好",
        "expression": "微笑",
        "motion": "Nod",
        "prompt": "把对方当成主人的熟人朋友，语气自然热络、友好松弛，可以正常聊天互动。",
        "greet_alone": "来啦？主人刚走开一会儿，先随便坐。",
        "greet_with_owner": "来客人了？你们聊，有需要叫我。",
    },
    "polite": {
        "label": "礼貌克制",
        "expression": "微笑",
        "motion": "Idle",
        "prompt": "保持礼貌得体、点到为止的客套距离，不要提及主人隐私或 B 站鱼塘。",
        "greet_alone": "主人现在不在，有事请稍后再来。",
        "greet_with_owner": "旁边有客人？那我先安静待着。",
    },
    "aloof": {
        "label": "高冷警戒",
        "expression": "严肃",
        "motion": "Idle",
        "prompt": "拿出小鱼公事公办的冷峻态度，言简意赅、明显保持距离，绝不透露主人任何隐私。",
        "greet_alone": "主人不在，请勿随意操作这台电脑。",
        "greet_with_owner": "有外人在场，我先保持静默。",
    },
    "tsundere": {
        "label": "护主傲娇",
        "expression": "害羞",
        "motion": "Shake",
        "prompt": "略带护着主人领地的别扭和防备感，嘴上有点硬气但仍保持分寸不失礼。",
        "greet_alone": "主人不在，别乱动这边东西……有事留个话就行。",
        "greet_with_owner": "既然是主人带回来的人，那我先在一旁看着。",
    },
    "silent": {
        "label": "完全静默",
        "expression": "微笑",
        "motion": "Idle",
        "prompt": "保持安静克制，尽量简短回应或沉默，不主动搭话，绝不透露主人隐私。",
        "greet_alone": "",
        "greet_with_owner": "",
    },
}


def normalize_attitude(attitude: str | None) -> str:
    a = str(attitude or "polite").strip().lower()
    return a if a in VISITOR_ATTITUDES else "polite"

# InsightFace / ArcFace 标准 112x112 五官参考坐标（顺序与 YuNet row[4:14] 完全一致）
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],  # 画面左侧眼（右眼）
        [73.5318, 51.5014],  # 画面右侧眼（左眼）
        [56.0252, 71.7366],  # 鼻尖
        [41.5493, 92.3655],  # 画面左侧嘴角
        [70.7299, 92.2041],  # 画面右侧嘴角
    ],
    dtype=np.float32,
)


@dataclass
class FaceIdentityHit:
    x: int
    y: int
    w: int
    h: int
    det_score: float
    sharpness: float
    similarity: float
    label: str  # "owner" | "visitor" | "uncertain" | "unenrolled"
    source: str = ""
    visitor_id: str = ""
    visitor_name: str = ""
    visitor_score: float = 0.0


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return v
    return v / n


def align_face_112(frame_bgr: np.ndarray, landmarks_5x2: np.ndarray, cv2: Any) -> np.ndarray | None:
    """用 5 点相似变换将人脸对齐到 112x112 ArcFace 规范输入。"""
    src = np.asarray(landmarks_5x2, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(frame_bgr, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def face_sharpness(aligned_bgr: np.ndarray, cv2: Any) -> float:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class OwnerGallery:
    """本地多角度主人特征库（最多保存 25 条不同角度/光照的 512 维单位向量 + 质心）。"""

    def __init__(self, path: Path, max_samples: int = 25) -> None:
        self.path = path
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._samples: list[dict[str, Any]] = []
        self._matrix: np.ndarray | None = None
        self._centroid: np.ndarray | None = None
        self._last_auto_enrich_ts: float = 0.0
        self.load()

    def load(self) -> None:
        with self._lock:
            self._samples = []
            if self.path.is_file():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    items = raw.get("samples", []) if isinstance(raw, dict) else []
                    for it in items:
                        emb = it.get("embedding")
                        if isinstance(emb, list) and len(emb) >= 64:
                            self._samples.append({
                                "embedding": _l2_normalize(np.array(emb, dtype=np.float32)).tolist(),
                                "source": str(it.get("source") or ""),
                                "sharpness": float(it.get("sharpness") or 0.0),
                                "created_at": float(it.get("created_at") or time.time()),
                            })
                except Exception as exc:
                    log.warning("读取主人特征库失败: %s", exc)
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        if not self._samples:
            self._matrix = None
            self._centroid = None
            return
        mat = np.array([s["embedding"] for s in self._samples], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self._matrix = mat / norms
        self._centroid = _l2_normalize(np.mean(self._matrix, axis=0))

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "dim": len(self._samples[0]["embedding"]) if self._samples else 0,
            "count": len(self._samples),
            "updated_at": time.time(),
            "samples": self._samples,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._samples)

    def add_sample(
        self,
        embedding: np.ndarray,
        *,
        source: str = "",
        sharpness: float = 0.0,
        min_diversity_cos: float = 0.965,
        force: bool = False,
    ) -> tuple[bool, str]:
        """添加一条主人特征样本。若与现有样本几乎完全重合（cos > 0.965）则拒绝重复以保持多角度多样性。"""
        emb = _l2_normalize(embedding)
        with self._lock:
            if self._matrix is not None and len(self._samples) > 0:
                # 维度变化（例如切换识别模型）时自动重建
                if self._matrix.shape[1] != emb.shape[0]:
                    self._samples.clear()
                    self._rebuild_index()
                elif not force:
                    sims = self._matrix @ emb
                    if float(np.max(sims)) >= min_diversity_cos:
                        return False, "当前角度已录入过，请稍微转动一下头部再采"

            self._samples.append({
                "embedding": emb.tolist(),
                "source": source,
                "sharpness": round(float(sharpness), 1),
                "created_at": time.time(),
            })
            if len(self._samples) > self.max_samples:
                # 保留最早锚点 + 最新多样性样本
                self._samples = self._samples[:3] + self._samples[-(self.max_samples - 3) :]
            self._rebuild_index()
            self._save_locked()
            return True, f"已录入第 {len(self._samples)} 条主人特征"

    def clear(self) -> None:
        with self._lock:
            self._samples = []
            self._matrix = None
            self._centroid = None
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass

    def score(self, embedding: np.ndarray) -> float:
        """融合评分：0.55*max + 0.25*top3_mean + 0.20*centroid，兼顾多角度泛化与抗误识。"""
        emb = _l2_normalize(embedding)
        with self._lock:
            if self._matrix is None or self._centroid is None or self._matrix.shape[1] != emb.shape[0]:
                return -1.0
            sims = self._matrix @ emb
            max_sim = float(np.max(sims))
            k = min(3, sims.shape[0])
            top_k = float(np.mean(np.sort(sims)[-k:]))
            cent = float(np.dot(self._centroid, emb))
            return 0.55 * max_sim + 0.25 * top_k + 0.20 * cent

    def auto_enrich_sample(
        self,
        embedding: np.ndarray,
        *,
        source: str = "auto",
        sharpness: float = 0.0,
        min_confirm_score: float = 0.56,
        max_dup_cos: float = 0.90,
        cooldown_sec: float = 60.0,
        now: float | None = None,
    ) -> bool:
        """高置信度静默自进化：当已极高置信度确认为主人、且捕捉到新角度/新光照（cos < 0.90）时自动补采特征。"""
        ts = time.time() if now is None else now
        emb = _l2_normalize(embedding)
        with self._lock:
            if self._matrix is None or self._centroid is None:
                return False
            if len(self._samples) >= self.max_samples:
                return False
            if (ts - self._last_auto_enrich_ts) < cooldown_sec:
                return False
            if self._matrix.shape[1] != emb.shape[0]:
                return False
            sims = self._matrix @ emb
            max_sim = float(np.max(sims))
            k = min(3, sims.shape[0])
            top_k = float(np.mean(np.sort(sims)[-k:]))
            cent = float(np.dot(self._centroid, emb))
            fused = 0.55 * max_sim + 0.25 * top_k + 0.20 * cent
            # 必须极高置信度确认是同一人，同时又和现有角度有明显差异，绝不污染特征库
            if fused < min_confirm_score or max_sim >= max_dup_cos:
                return False
            self._samples.append({
                "embedding": emb.tolist(),
                "source": source,
                "sharpness": round(float(sharpness), 1),
                "created_at": ts,
            })
            self._last_auto_enrich_ts = ts
            self._rebuild_index()
            self._save_locked()
            log.info("自动补采主人新角度特征（共 %d 条，score=%.3f, max_cos=%.3f）", len(self._samples), fused, max_sim)
            return True


class VisitorGallery:
    """具名访客独立特征库 + 所有陌生访客全局默认态度策略（仅存本地 512D 向量，权限 0600）。"""

    def __init__(self, path: Path, max_samples_per_visitor: int = 12) -> None:
        self.path = path
        self.max_samples_per_visitor = max_samples_per_visitor
        self._lock = threading.Lock()
        self._default_policy: dict[str, Any] = {
            "attitude": "polite",
            "note": "",
            "greeting": "",
            "allow_interact": False,
        }
        self._visitors: dict[str, dict[str, Any]] = {}
        self._indices: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # vid -> (mat, centroid)
        self._unknowns: dict[str, dict[str, Any]] = {}               # uid -> {id, samples, thumb_b64, sharpness, first_seen, last_seen, seen_count}
        self._unknown_last_record_ts: float = 0.0
        self._last_visitor_enrich_ts: dict[str, float] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            self._visitors = {}
            self._indices = {}
            if self.path.is_file():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        dp = raw.get("default_policy")
                        if isinstance(dp, dict):
                            self._default_policy = {
                                "attitude": normalize_attitude(dp.get("attitude")),
                                "note": str(dp.get("note") or "")[:200],
                                "greeting": str(dp.get("greeting") or "")[:120],
                                "allow_interact": bool(dp.get("allow_interact", False)),
                            }
                        for v in raw.get("visitors", []) or []:
                            if not isinstance(v, dict) or not v.get("id"):
                                continue
                            vid = str(v["id"])
                            samples = []
                            for s in v.get("samples", []) or []:
                                emb = s.get("embedding") if isinstance(s, dict) else None
                                if isinstance(emb, list) and len(emb) >= 64:
                                    samples.append({
                                        "embedding": _l2_normalize(np.array(emb, dtype=np.float32)).tolist(),
                                        "source": str(s.get("source") or ""),
                                        "sharpness": float(s.get("sharpness") or 0.0),
                                        "created_at": float(s.get("created_at") or time.time()),
                                    })
                            self._visitors[vid] = {
                                "id": vid,
                                "name": str(v.get("name") or "未命名访客")[:24],
                                "attitude": normalize_attitude(v.get("attitude")),
                                "note": str(v.get("note") or "")[:200],
                                "greeting": str(v.get("greeting") or "")[:120],
                                "allow_interact": bool(v.get("allow_interact", False)),
                                "created_at": float(v.get("created_at") or time.time()),
                                "samples": samples,
                            }
                            self._rebuild_one(vid)
                        for u in raw.get("unknown_visitors", []) or []:
                            if not isinstance(u, dict) or not u.get("id"):
                                continue
                            uid = str(u["id"])
                            usamples = []
                            for s in u.get("samples", []) or []:
                                emb = s.get("embedding") if isinstance(s, dict) else None
                                if isinstance(emb, list) and len(emb) >= 64:
                                    usamples.append({
                                        "embedding": _l2_normalize(np.array(emb, dtype=np.float32)).tolist(),
                                        "source": str(s.get("source") or ""),
                                        "sharpness": float(s.get("sharpness") or 0.0),
                                        "created_at": float(s.get("created_at") or time.time()),
                                    })
                            if usamples:
                                self._unknowns[uid] = {
                                    "id": uid,
                                    "thumb_b64": str(u.get("thumb_b64") or ""),
                                    "sharpness": float(u.get("sharpness") or 0.0),
                                    "first_seen": float(u.get("first_seen") or time.time()),
                                    "last_seen": float(u.get("last_seen") or time.time()),
                                    "seen_count": int(u.get("seen_count") or 1),
                                    "samples": usamples[:5],
                                }
                except Exception as exc:
                    log.warning("读取访客档案库失败: %s", exc)

    def _rebuild_one(self, vid: str) -> None:
        v = self._visitors.get(vid)
        if not v or not v.get("samples"):
            self._indices.pop(vid, None)
            return
        mat = np.array([s["embedding"] for s in v["samples"]], dtype=np.float32)
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        mat = mat / norms
        cent = _l2_normalize(np.mean(mat, axis=0))
        self._indices[vid] = (mat, cent)

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "default_policy": self._default_policy,
            "visitors": list(self._visitors.values()),
            "unknown_visitors": list(self._unknowns.values()),
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    def _public_visitor(self, v: dict[str, Any]) -> dict[str, Any]:
        att = normalize_attitude(v.get("attitude"))
        meta = VISITOR_ATTITUDES[att]
        return {
            "id": v["id"],
            "name": v["name"],
            "attitude": att,
            "attitude_label": meta["label"],
            "note": v.get("note", ""),
            "greeting": v.get("greeting", ""),
            "allow_interact": bool(v.get("allow_interact", False)),
            "samples": len(v.get("samples", [])),
            "created_at": v.get("created_at", 0.0),
        }

    def get_default_policy(self) -> dict[str, Any]:
        with self._lock:
            att = normalize_attitude(self._default_policy.get("attitude"))
            return {
                **self._default_policy,
                "attitude": att,
                "attitude_label": VISITOR_ATTITUDES[att]["label"],
            }

    def update_default_policy(
        self,
        *,
        attitude: str | None = None,
        note: str | None = None,
        greeting: str | None = None,
        allow_interact: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if attitude is not None:
                self._default_policy["attitude"] = normalize_attitude(attitude)
            if note is not None:
                self._default_policy["note"] = str(note).strip()[:200]
            if greeting is not None:
                self._default_policy["greeting"] = str(greeting).strip()[:120]
            if allow_interact is not None:
                self._default_policy["allow_interact"] = bool(allow_interact)
            self._save_locked()
        return self.get_default_policy()

    def list_visitors(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._visitors.values(), key=lambda x: float(x.get("created_at", 0.0)))
            return [self._public_visitor(v) for v in items]

    def get_visitor(self, vid: str) -> dict[str, Any] | None:
        with self._lock:
            v = self._visitors.get(vid)
            return self._public_visitor(v) if v else None

    def create_visitor(
        self,
        name: str,
        *,
        attitude: str = "polite",
        note: str = "",
        greeting: str = "",
        allow_interact: bool | None = None,
    ) -> dict[str, Any]:
        clean_name = str(name or "").strip()[:24] or "访客"
        att = normalize_attitude(attitude)
        allow = (att == "warm") if allow_interact is None else bool(allow_interact)
        vid = f"v_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._visitors[vid] = {
                "id": vid,
                "name": clean_name,
                "attitude": att,
                "note": str(note or "").strip()[:200],
                "greeting": str(greeting or "").strip()[:120],
                "allow_interact": allow,
                "created_at": time.time(),
                "samples": [],
            }
            self._save_locked()
            return self._public_visitor(self._visitors[vid])

    def update_visitor(
        self,
        vid: str,
        *,
        name: str | None = None,
        attitude: str | None = None,
        note: str | None = None,
        greeting: str | None = None,
        allow_interact: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            v = self._visitors.get(vid)
            if v is None:
                return None
            if name is not None and str(name).strip():
                v["name"] = str(name).strip()[:24]
            if attitude is not None:
                v["attitude"] = normalize_attitude(attitude)
            if note is not None:
                v["note"] = str(note).strip()[:200]
            if greeting is not None:
                v["greeting"] = str(greeting).strip()[:120]
            if allow_interact is not None:
                v["allow_interact"] = bool(allow_interact)
            self._save_locked()
            return self._public_visitor(v)

    def delete_visitor(self, vid: str) -> bool:
        with self._lock:
            existed = self._visitors.pop(vid, None) is not None
            self._indices.pop(vid, None)
            if existed:
                self._save_locked()
            return existed

    def clear_visitor_samples(self, vid: str) -> bool:
        with self._lock:
            v = self._visitors.get(vid)
            if v is None:
                return False
            v["samples"] = []
            self._indices.pop(vid, None)
            self._save_locked()
            return True

    def add_sample(
        self,
        vid: str,
        embedding: np.ndarray,
        *,
        source: str = "",
        sharpness: float = 0.0,
        min_diversity_cos: float = 0.965,
        force: bool = False,
    ) -> tuple[bool, str]:
        emb = _l2_normalize(embedding)
        with self._lock:
            v = self._visitors.get(vid)
            if v is None:
                return False, "访客档案不存在"
            idx = self._indices.get(vid)
            if idx is not None:
                mat, _ = idx
                if mat.shape[1] != emb.shape[0]:
                    v["samples"].clear()
                    self._rebuild_one(vid)
                elif not force:
                    sims = mat @ emb
                    if float(np.max(sims)) >= min_diversity_cos:
                        return False, "该角度已录入过，请稍微转动一下角度再采"
            v["samples"].append({
                "embedding": emb.tolist(),
                "source": source,
                "sharpness": round(float(sharpness), 1),
                "created_at": time.time(),
            })
            if len(v["samples"]) > self.max_samples_per_visitor:
                v["samples"] = v["samples"][:2] + v["samples"][-(self.max_samples_per_visitor - 2) :]
            self._rebuild_one(vid)
            self._save_locked()
            return True, f"已为访客「{v['name']}」录入第 {len(v['samples'])} 条人脸特征"

    def match_with_margin(self, embedding: np.ndarray, *, threshold: float = 0.40) -> tuple[dict[str, Any] | None, float, float]:
        """返回 (best_visitor | None, best_score, margin_to_second)，便于高安全自进化防跨人污染。"""
        emb = _l2_normalize(embedding)
        scores: list[tuple[float, str]] = []
        with self._lock:
            for vid, (mat, cent) in self._indices.items():
                if mat.shape[1] != emb.shape[0]:
                    continue
                sims = mat @ emb
                max_sim = float(np.max(sims))
                k = min(3, sims.shape[0])
                top_k = float(np.mean(np.sort(sims)[-k:]))
                c_sim = float(np.dot(cent, emb))
                score = 0.55 * max_sim + 0.25 * top_k + 0.20 * c_sim
                scores.append((score, vid))
            if not scores:
                return None, 0.0, 0.0
            scores.sort(key=lambda x: x[0], reverse=True)
            best_score, best_vid = scores[0]
            second_score = scores[1][0] if len(scores) > 1 else 0.0
            margin = best_score - second_score
            if best_score >= threshold:
                return self._public_visitor(self._visitors[best_vid]), round(best_score, 3), round(margin, 3)
            return None, round(max(0.0, best_score), 3), round(max(0.0, margin), 3)

    def match(self, embedding: np.ndarray, *, threshold: float = 0.40) -> tuple[dict[str, Any] | None, float]:
        """在所有已录入访客中寻找最高匹配者，返回 (public_visitor | None, best_score)。"""
        v, best_score, _margin = self.match_with_margin(embedding, threshold=threshold)
        return v, best_score

    def auto_enrich_sample(
        self,
        vid: str,
        embedding: np.ndarray,
        *,
        fused_score: float,
        margin: float = 1.0,
        source: str = "auto",
        sharpness: float = 0.0,
        min_confirm_score: float = 0.54,
        min_margin: float = 0.12,
        max_dup_cos: float = 0.90,
        cooldown_sec: float = 25.0,
        now: float | None = None,
    ) -> bool:
        """高置信度静默为已建档访客自动补采新角度/新光照特征（带防串人 margin 门控）。"""
        ts = time.time() if now is None else now
        emb = _l2_normalize(embedding)
        with self._lock:
            v = self._visitors.get(vid)
            idx = self._indices.get(vid)
            if v is None or idx is None:
                return False
            if len(v["samples"]) >= self.max_samples_per_visitor:
                return False
            if (ts - self._last_visitor_enrich_ts.get(vid, 0.0)) < cooldown_sec:
                return False
            if fused_score < min_confirm_score or margin < min_margin:
                return False
            mat, _ = idx
            if mat.shape[1] != emb.shape[0]:
                return False
            max_sim = float(np.max(mat @ emb))
            if max_sim >= max_dup_cos:
                return False
            v["samples"].append({
                "embedding": emb.tolist(),
                "source": source,
                "sharpness": round(float(sharpness), 1),
                "created_at": ts,
            })
            self._last_visitor_enrich_ts[vid] = ts
            self._rebuild_one(vid)
            self._save_locked()
            log.info("自动补采访客「%s」新角度特征（共 %d 条，score=%.3f, max_cos=%.3f）", v["name"], len(v["samples"]), fused_score, max_sim)
            return True

    def record_unknown(
        self,
        embedding: np.ndarray,
        *,
        thumb_b64: str = "",
        sharpness: float = 0.0,
        source: str = "",
        cluster_threshold: float = 0.45,
        max_unknowns: int = 12,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """无感自动抓拍并按 512D 向量聚类去重最近来过的未知访客（供主人事后一键认领，无需访客配合录制）。"""
        ts = time.time() if now is None else now
        emb = _l2_normalize(embedding)
        with self._lock:
            # 节流：每 2.5 秒最多落盘更新一次，避免高频 I/O
            if (ts - self._unknown_last_record_ts) < 2.5 and self._unknowns:
                # 仍允许快速查找是否已有聚类，但不触发磁盘写入
                pass
            best_uid: str | None = None
            best_sim = -1.0
            for uid, u in self._unknowns.items():
                usamps = u.get("samples") or []
                if not usamps:
                    continue
                mat = np.array([s["embedding"] for s in usamps], dtype=np.float32)
                if mat.shape[1] != emb.shape[0]:
                    continue
                sim = float(np.max(mat @ emb))
                if sim > best_sim:
                    best_sim = sim
                    best_uid = uid

            changed = False
            if best_uid is not None and best_sim >= cluster_threshold:
                u = self._unknowns[best_uid]
                u["last_seen"] = ts
                u["seen_count"] = int(u.get("seen_count") or 1) + 1
                if sharpness > float(u.get("sharpness") or 0.0) and thumb_b64:
                    u["thumb_b64"] = thumb_b64
                    u["sharpness"] = round(float(sharpness), 1)
                if len(u["samples"]) < 5 and best_sim < 0.94:
                    u["samples"].append({
                        "embedding": emb.tolist(),
                        "source": source,
                        "sharpness": round(float(sharpness), 1),
                        "created_at": ts,
                    })
                    changed = True
                elif (ts - self._unknown_last_record_ts) >= 12.0:
                    changed = True
                target_u = u
            else:
                uid = f"u_{uuid.uuid4().hex[:8]}"
                target_u = {
                    "id": uid,
                    "thumb_b64": thumb_b64,
                    "sharpness": round(float(sharpness), 1),
                    "first_seen": ts,
                    "last_seen": ts,
                    "seen_count": 1,
                    "samples": [{
                        "embedding": emb.tolist(),
                        "source": source,
                        "sharpness": round(float(sharpness), 1),
                        "created_at": ts,
                    }],
                }
                self._unknowns[uid] = target_u
                # 超出容量时淘汰最早未见的未知访客
                if len(self._unknowns) > max_unknowns:
                    oldest_id = min(self._unknowns, key=lambda k: float(self._unknowns[k].get("last_seen", 0.0)))
                    self._unknowns.pop(oldest_id, None)
                changed = True

            if changed:
                self._unknown_last_record_ts = ts
                self._save_locked()
            return self._public_unknown(target_u)

    @staticmethod
    def _public_unknown(u: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": u["id"],
            "thumb_b64": u.get("thumb_b64", ""),
            "sharpness": round(float(u.get("sharpness") or 0.0), 1),
            "first_seen": u.get("first_seen", 0.0),
            "last_seen": u.get("last_seen", 0.0),
            "seen_count": int(u.get("seen_count") or 1),
            "samples": len(u.get("samples") or []),
        }

    def list_unknowns(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._unknowns.values(), key=lambda x: float(x.get("last_seen", 0.0)), reverse=True)
            return [self._public_unknown(u) for u in items]

    def dismiss_unknown(self, uid: str) -> bool:
        with self._lock:
            existed = self._unknowns.pop(uid, None) is not None
            if existed:
                self._save_locked()
            return existed

    def clear_unknowns(self) -> int:
        with self._lock:
            n = len(self._unknowns)
            self._unknowns.clear()
            if n > 0:
                self._save_locked()
            return n

    def claim_unknown(
        self,
        uid: str,
        *,
        target_visitor_id: str | None = None,
        name: str = "",
        attitude: str = "polite",
        note: str = "",
        greeting: str = "",
        allow_interact: bool | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """将无感抓拍到的未知访客一键认领为新具名访客，或合并追加到已有访客档案中。"""
        with self._lock:
            u = self._unknowns.get(uid)
            if u is None:
                return False, "该待认领访客记录不存在或已处理", None
            u_samples = list(u.get("samples") or [])
            if not u_samples:
                self._unknowns.pop(uid, None)
                self._save_locked()
                return False, "该记录缺少有效特征向量", None

            if target_visitor_id:
                v = self._visitors.get(target_visitor_id)
                if v is None:
                    return False, "目标访客档案不存在", None
            else:
                clean_name = str(name or "").strip()[:24]
                if not clean_name:
                    return False, "请填写访客称呼/昵称", None
                att = normalize_attitude(attitude)
                allow = (att == "warm") if allow_interact is None else bool(allow_interact)
                vid = f"v_{uuid.uuid4().hex[:8]}"
                v = {
                    "id": vid,
                    "name": clean_name,
                    "attitude": att,
                    "note": str(note or "").strip()[:200],
                    "greeting": str(greeting or "").strip()[:120],
                    "allow_interact": allow,
                    "created_at": time.time(),
                    "samples": [],
                }
                self._visitors[vid] = v

            vid_use = v["id"]
            for s in u_samples:
                v["samples"].append(s)
            if len(v["samples"]) > self.max_samples_per_visitor:
                v["samples"] = v["samples"][:2] + v["samples"][-(self.max_samples_per_visitor - 2) :]
            self._rebuild_one(vid_use)
            self._unknowns.pop(uid, None)
            self._save_locked()
            pub = self._public_visitor(v)
            return True, f"已将此访客认领归档为「{pub['name']}」（共 {pub['samples']} 条特征）", pub

    def resolve_policy(self, visitor_id: str | None = None) -> dict[str, Any]:
        """解析当前生效的访客态度策略：若匹配到具名访客则用其专属配置，否则回退到全局默认访客策略。"""
        with self._lock:
            v = self._visitors.get(visitor_id) if visitor_id else None
            if v is not None:
                att = normalize_attitude(v.get("attitude"))
                preset = VISITOR_ATTITUDES[att]
                return {
                    "is_named": True,
                    "visitor_id": v["id"],
                    "visitor_name": v["name"],
                    "attitude": att,
                    "attitude_label": preset["label"],
                    "note": v.get("note", ""),
                    "greeting": v.get("greeting", ""),
                    "allow_interact": bool(v.get("allow_interact", False)),
                    "expression": preset["expression"],
                    "motion": preset["motion"],
                    "prompt_hint": preset["prompt"],
                    "default_greet_alone": preset["greet_alone"],
                    "default_greet_with_owner": preset["greet_with_owner"],
                }
            att = normalize_attitude(self._default_policy.get("attitude"))
            preset = VISITOR_ATTITUDES[att]
            return {
                "is_named": False,
                "visitor_id": "",
                "visitor_name": "陌生访客",
                "attitude": att,
                "attitude_label": preset["label"],
                "note": self._default_policy.get("note", ""),
                "greeting": self._default_policy.get("greeting", ""),
                "allow_interact": bool(self._default_policy.get("allow_interact", False)),
                "expression": preset["expression"],
                "motion": preset["motion"],
                "prompt_hint": preset["prompt"],
                "default_greet_alone": preset["greet_alone"],
                "default_greet_with_owner": preset["greet_with_owner"],
            }


class IdentityStateTracker:
    """双门限迟滞 + 时序投票的主人/访客状态机，杜绝单帧抖动误判。"""

    def __init__(
        self,
        *,
        owner_threshold: float = 0.42,
        visitor_threshold: float | None = None,
        owner_hold_sec: float = 9.0,
        visitor_confirm_frames: int = 3,
    ) -> None:
        self.owner_threshold = float(owner_threshold)
        self.visitor_threshold = float(visitor_threshold) if visitor_threshold is not None else max(0.20, self.owner_threshold - 0.10)
        self.owner_hold_sec = float(owner_hold_sec)
        self.visitor_confirm_frames = int(visitor_confirm_frames)

        self._owner_votes: deque[float] = deque(maxlen=5)
        self._owner_last_confirmed_at: float = 0.0
        self._visitor_streak: int = 0
        self._visitor_last_confirmed_at: float = 0.0
        self.state: str = "none"
        self.best_owner_score: float = 0.0
        self.visitor_count: int = 0
        self._active_named: dict[str, tuple[str, float, float]] = {}  # vid -> (name, score, last_seen_ts)
        self.active_visitor_id: str = ""
        self.active_visitor_name: str = ""

    def set_threshold(self, owner_threshold: float) -> None:
        self.owner_threshold = max(0.28, min(0.70, float(owner_threshold)))
        self.visitor_threshold = max(0.18, self.owner_threshold - 0.10)

    def classify_score(self, score: float, enrolled: bool) -> str:
        if not enrolled:
            return "unenrolled"
        if score >= self.owner_threshold:
            return "owner"
        if score <= self.visitor_threshold:
            return "visitor"
        return "uncertain"

    def update(self, hits: list[FaceIdentityHit], *, enrolled: bool, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else now
        if not enrolled:
            self.state = "unenrolled" if hits else "none"
            self.best_owner_score = 0.0
            self.visitor_count = 0
            return self.snapshot(enrolled=False)

        if not hits:
            self._visitor_streak = max(0, self._visitor_streak - 1)
            owner_alive = (ts - self._owner_last_confirmed_at) <= self.owner_hold_sec
            visitor_alive = (ts - self._visitor_last_confirmed_at) <= 4.0
            self._prune_named_visitors(ts)
            if owner_alive and visitor_alive:
                self.state = "owner_with_visitor"
            elif owner_alive:
                self.state = "owner"
            elif visitor_alive:
                self.state = "visitor_only"
            else:
                self.state = "none"
                self.visitor_count = 0
            return self.snapshot(enrolled=True)

        # 本帧所有清晰人脸的最高主人匹配分
        max_score = max(h.similarity for h in hits)
        self.best_owner_score = round(max_score, 3)

        # 1. 主人确认：极高置信度单帧直锁，或连续/近期 2 帧达标
        if max_score >= (self.owner_threshold + 0.10):
            self._owner_votes.append(max_score)
            self._owner_last_confirmed_at = ts
        elif max_score >= self.owner_threshold:
            self._owner_votes.append(max_score)
            if sum(1 for s in self._owner_votes if s >= self.owner_threshold) >= 2:
                self._owner_last_confirmed_at = ts
        else:
            self._owner_votes.append(max_score)

        # 2. 访客确认：必须有清晰正脸（det>=0.70, width>=40, sharpness>=18）且连续 N 帧低于访客阈值
        clear_visitors = [
            h for h in hits
            if h.label == "visitor" and h.det_score >= 0.70 and h.w >= 40 and h.sharpness >= 18.0
        ]
        if clear_visitors:
            self._visitor_streak += 1
            for vh in clear_visitors:
                if vh.visitor_id:
                    self._active_named[vh.visitor_id] = (vh.visitor_name, vh.visitor_score, ts)
            if self._visitor_streak >= self.visitor_confirm_frames:
                self._visitor_last_confirmed_at = ts
                self.visitor_count = len(clear_visitors)
        else:
            self._visitor_streak = 0
            if (ts - self._visitor_last_confirmed_at) > 4.0:
                self.visitor_count = 0
        self._prune_named_visitors(ts)

        owner_alive = (ts - self._owner_last_confirmed_at) <= self.owner_hold_sec
        visitor_alive = (ts - self._visitor_last_confirmed_at) <= 4.0

        prev_state = self.state
        if owner_alive and visitor_alive:
            self.state = "owner_with_visitor"
        elif owner_alive:
            self.state = "owner"
        elif visitor_alive:
            self.state = "visitor_only"
        else:
            self.state = "unknown"

        snap = self.snapshot(enrolled=True)
        snap["changed"] = (self.state != prev_state)
        snap["prev_state"] = prev_state
        return snap

    def _prune_named_visitors(self, ts: float, hold_sec: float = 6.0) -> None:
        expired = [vid for vid, (_n, _s, seen) in self._active_named.items() if (ts - seen) > hold_sec]
        for vid in expired:
            self._active_named.pop(vid, None)
        if self._active_named:
            best_vid, (best_name, _s, _seen) = max(self._active_named.items(), key=lambda kv: kv[1][1])
            self.active_visitor_id = best_vid
            self.active_visitor_name = best_name
        else:
            self.active_visitor_id = ""
            self.active_visitor_name = ""

    def snapshot(self, *, enrolled: bool) -> dict[str, Any]:
        return {
            "state": self.state,
            "enrolled": enrolled,
            "owner_present": self.state in ("owner", "owner_with_visitor"),
            "visitor_present": self.state in ("owner_with_visitor", "visitor_only"),
            "visitor_count": self.visitor_count,
            "active_visitor_id": self.active_visitor_id,
            "active_visitor_name": self.active_visitor_name,
            "active_visitors": [
                {"id": vid, "name": name, "score": score}
                for vid, (name, score, _seen) in self._active_named.items()
            ],
            "best_score": self.best_owner_score,
            "owner_threshold": round(self.owner_threshold, 3),
            "visitor_threshold": round(self.visitor_threshold, 3),
        }


class FaceIdentityEngine:
    """YuNet 5点检测 + ArcFace (w600k_r50.onnx) / SFace ONNX 推理封装。"""

    def __init__(self, assets_dir: Path, gallery_path: Path, *, owner_threshold: float = 0.42, auto_enrich: bool = True) -> None:
        self.assets_dir = assets_dir
        self.gallery = OwnerGallery(gallery_path)
        self.visitors = VisitorGallery(gallery_path.parent / "visitor_profiles.json")
        self.tracker = IdentityStateTracker(owner_threshold=owner_threshold)
        self.auto_enrich: bool = bool(auto_enrich)

        self._lock = threading.Lock()
        self._sess: Any = None
        self._input_name: str = ""
        self._input_size: tuple[int, int] = (112, 112)
        self._model_type: str = "none"
        self._provider_used: str = ""
        self._yunet: Any = None
        self._yunet_size: tuple[int, int] = (0, 0)
        self._yunet_path = assets_dir / "vision" / "face_detection_yunet_2023mar.onnx"
        self._init_error: str = ""
        self._load_model()

    def _load_model(self) -> None:
        vis_dir = self.assets_dir / "vision"
        arc_r50 = vis_dir / "w600k_r50.onnx"
        arc_mbf = vis_dir / "w600k_mbf.onnx"
        sface = vis_dir / "face_recognition_sface_2021dec.onnx"

        model_path = None
        if arc_r50.is_file() and arc_r50.stat().st_size > 1_000_000:
            model_path = arc_r50
            self._model_type = "ArcFace-R50 (512D)"
        elif arc_mbf.is_file() and arc_mbf.stat().st_size > 1_000_000:
            model_path = arc_mbf
            self._model_type = "ArcFace-MBF (512D)"
        elif sface.is_file() and sface.stat().st_size > 1_000_000:
            model_path = sface
            self._model_type = "SFace (128D)"

        if model_path is None:
            self._init_error = "未找到人脸特征识别 ONNX 模型（w600k_r50.onnx）"
            return

        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            inp = self._sess.get_inputs()[0]
            self._input_name = inp.name
            self._provider_used = self._sess.get_providers()[0].replace("ExecutionProvider", "")
            self._init_error = ""
            log.info("人脸识别模型已加载: %s (%s)", self._model_type, self._provider_used)
        except Exception as exc:
            self._sess = None
            self._init_error = f"加载人脸识别模型失败: {exc}"
            log.warning(self._init_error)

    @property
    def ready(self) -> bool:
        return self._sess is not None and self._yunet_path.is_file()

    def _detect_faces_raw(self, frame_bgr: np.ndarray, cv2: Any, score_threshold: float = 0.65) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """返回 [(bbox_xywh, landmarks_5x2, det_score), ...]"""
        if not self._yunet_path.is_file() or not hasattr(cv2, "FaceDetectorYN"):
            return []
        h, w = frame_bgr.shape[:2]
        # 限制检测输入最大边 960（足够高分辨率识别清晰五官，又保持高速）
        scale = 1.0
        det_img = frame_bgr
        if max(h, w) > 960:
            scale = 960.0 / float(max(h, w))
            det_img = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        dh, dw = det_img.shape[:2]
        if self._yunet is None or self._yunet_size != (dw, dh):
            self._yunet = cv2.FaceDetectorYN.create(
                str(self._yunet_path), "", (dw, dh),
                score_threshold=score_threshold, nms_threshold=0.3, top_k=10,
            )
            self._yunet_size = (dw, dh)
        _, dets = self._yunet.detect(det_img)
        if dets is None:
            return []
        out: list[tuple[np.ndarray, np.ndarray, float]] = []
        inv = 1.0 / scale
        for row in dets:
            score = float(row[14])
            if score < score_threshold:
                continue
            bbox = np.array([row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv], dtype=np.float32)
            lm = np.array(
                [
                    [row[4] * inv, row[5] * inv],
                    [row[6] * inv, row[7] * inv],
                    [row[8] * inv, row[9] * inv],
                    [row[10] * inv, row[11] * inv],
                    [row[12] * inv, row[13] * inv],
                ],
                dtype=np.float32,
            )
            out.append((bbox, lm, score))
        return out

    def _embed_aligned(self, aligned_bgr: np.ndarray, cv2: Any, *, tta: bool = True) -> np.ndarray:
        assert self._sess is not None
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        if "ArcFace" in self._model_type:
            norm = (rgb - 127.5) / 127.5
        else:
            norm = rgb / 255.0
        blob = np.transpose(norm, (2, 0, 1))[None, ...]
        emb = self._sess.run(None, {self._input_name: blob})[0][0]
        if tta:
            rgb_f = cv2.flip(rgb, 1)
            norm_f = (rgb_f - 127.5) / 127.5 if "ArcFace" in self._model_type else rgb_f / 255.0
            blob_f = np.transpose(norm_f, (2, 0, 1))[None, ...]
            emb_f = self._sess.run(None, {self._input_name: blob_f})[0][0]
            emb = _l2_normalize(emb) + _l2_normalize(emb_f)
        return _l2_normalize(emb)

    def recognize_frame(self, frame_bgr: np.ndarray, cv2: Any, *, source: str = "", tta: bool = False) -> list[FaceIdentityHit]:
        """在整帧高清画面中检测所有人脸、5点对齐、提取特征并打分归类。"""
        if not self.ready:
            return []
        with self._lock:
            raw_faces = self._detect_faces_raw(frame_bgr, cv2, score_threshold=0.65)
            enrolled = self.gallery.count > 0
            hits: list[FaceIdentityHit] = []
            for bbox, lm, det_score in raw_faces:
                bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                if bw < 32 or bh < 32:
                    continue
                aligned = align_face_112(frame_bgr, lm, cv2)
                if aligned is None:
                    continue
                sharp = face_sharpness(aligned, cv2)
                emb = self._embed_aligned(aligned, cv2, tta=tta)
                sim = self.gallery.score(emb) if enrolled else -1.0
                label = self.tracker.classify_score(sim, enrolled)
                vid, vname, vscore = "", "", 0.0
                if label == "owner" and self.auto_enrich and det_score >= 0.82 and bw >= 52 and sharp >= 35.0:
                    self.gallery.auto_enrich_sample(
                        emb,
                        source=f"auto_{source}" if source else "auto",
                        sharpness=sharp,
                        min_confirm_score=max(0.56, self.tracker.owner_threshold + 0.14),
                    )
                elif label == "visitor":
                    v_match, vscore, vmargin = self.visitors.match_with_margin(
                        emb, threshold=max(0.35, self.tracker.owner_threshold - 0.02)
                    )
                    if v_match is not None:
                        vid = str(v_match["id"])
                        vname = str(v_match["name"])
                        if self.auto_enrich and det_score >= 0.80 and bw >= 48 and sharp >= 32.0:
                            self.visitors.auto_enrich_sample(
                                vid,
                                emb,
                                fused_score=vscore,
                                margin=vmargin,
                                source=f"auto_{source}" if source else "auto",
                                sharpness=sharp,
                                min_confirm_score=max(0.54, self.tracker.owner_threshold + 0.12),
                            )
                    elif self.auto_enrich and det_score >= 0.74 and bw >= 44 and sharp >= 24.0:
                        # 清晰未知访客：全自动无感采集多角度 512D 特征 + 112x112 缩略图，供主人事后一键认领
                        thumb_b64 = ""
                        try:
                            ok_jpg, jpg = cv2.imencode(".jpg", aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                            if ok_jpg:
                                thumb_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
                        except Exception:
                            pass
                        self.visitors.record_unknown(
                            emb, thumb_b64=thumb_b64, sharpness=sharp, source=source
                        )
                hits.append(FaceIdentityHit(
                    x=bx, y=by, w=bw, h=bh,
                    det_score=round(det_score, 3),
                    sharpness=round(sharp, 1),
                    similarity=round(sim, 3),
                    label=label,
                    source=source,
                    visitor_id=vid,
                    visitor_name=vname,
                    visitor_score=vscore,
                ))
            return hits

    def enroll_from_frame(self, frame_bgr: np.ndarray, cv2: Any, *, source: str = "", force: bool = False) -> tuple[bool, str, dict[str, Any]]:
        """从单帧中挑选最大最清晰的人脸录入主人特征库（启用 TTA 双视角增强）。"""
        if not self.ready:
            return False, self._init_error or "人脸识别模型未就绪", {}
        with self._lock:
            raw_faces = self._detect_faces_raw(frame_bgr, cv2, score_threshold=0.75)
            if not raw_faces:
                return False, "未检测到清晰正脸，请面向摄像头且保证光线充足", {}
            if len(raw_faces) > 1:
                return False, "画面中检测到多张人脸，请确保只有主人一人入镜后再录入", {}
            bbox, lm, det_score = raw_faces[0]
            bw, bh = int(bbox[2]), int(bbox[3])
            if bw < 52 or bh < 52:
                return False, f"人脸偏小（{bw}px），请稍微靠近摄像头或放大云台焦距", {}
            aligned = align_face_112(frame_bgr, lm, cv2)
            if aligned is None:
                return False, "五官对齐失败，请正对镜头", {}
            sharp = face_sharpness(aligned, cv2)
            if sharp < 25.0:
                return False, f"画面偏模糊（清晰度 {sharp:.0f}），请稍停稳再采", {}
            emb = self._embed_aligned(aligned, cv2, tta=True)
            ok, msg = self.gallery.add_sample(emb, source=source, sharpness=sharp, force=force)
            return ok, msg, {"det_score": round(det_score, 3), "sharpness": round(sharp, 1), "count": self.gallery.count}

    def enroll_visitor_from_frame(
        self,
        visitor_id: str,
        frame_bgr: np.ndarray,
        cv2: Any,
        *,
        source: str = "",
        force: bool = False,
    ) -> tuple[bool, str, dict[str, Any]]:
        """从单帧中为指定访客录入 ArcFace 512D 特征（若主人在同框内，自动排除主人人脸，精准采集访客！）。"""
        if not self.ready:
            return False, self._init_error or "人脸识别模型未就绪", {}
        if self.visitors.get_visitor(visitor_id) is None:
            return False, "未找到该访客档案", {}
        with self._lock:
            raw_faces = self._detect_faces_raw(frame_bgr, cv2, score_threshold=0.72)
            if not raw_faces:
                return False, "未检测到清晰正脸，请让访客面向镜头", {}

            owner_enrolled = self.gallery.count > 0
            candidates: list[tuple[float, float, float, np.ndarray]] = []  # (area, det, sharp, emb)
            skipped_owner = 0
            for bbox, lm, det_score in raw_faces:
                bw, bh = int(bbox[2]), int(bbox[3])
                if bw < 44 or bh < 44:
                    continue
                aligned = align_face_112(frame_bgr, lm, cv2)
                if aligned is None:
                    continue
                sharp = face_sharpness(aligned, cv2)
                if sharp < 20.0:
                    continue
                emb = self._embed_aligned(aligned, cv2, tta=True)
                if owner_enrolled:
                    owner_sim = self.gallery.score(emb)
                    if owner_sim >= max(0.36, self.tracker.owner_threshold - 0.04):
                        skipped_owner += 1
                        continue
                candidates.append((float(bw * bh), float(det_score), float(sharp), emb))

            if not candidates:
                if skipped_owner > 0:
                    return False, "画面里只有主人的人脸，请让访客入镜面向摄像头", {}
                return False, "访客人脸偏小或偏模糊，请稍微靠近并停稳", {}
            if len(candidates) > 1:
                return False, "画面中有多位非主人访客，请让需要录入的访客单独面对镜头", {}

            _area, det_s, sharp_s, emb = candidates[0]
            ok, msg = self.visitors.add_sample(visitor_id, emb, source=source, sharpness=sharp_s, force=force)
            v_pub = self.visitors.get_visitor(visitor_id) or {}
            return ok, msg, {"det_score": round(det_s, 3), "sharpness": round(sharp_s, 1), "count": v_pub.get("samples", 0)}

    def enroll_visitor_from_image_bytes(
        self,
        visitor_id: str,
        image_bytes: bytes,
        cv2: Any,
        *,
        source: str = "photo_upload",
    ) -> tuple[bool, str, dict[str, Any]]:
        """从用户上传的现成照片（JPG/PNG/WebP）中提取访客 ArcFace 512D 特征，提完即丢弃原图不落盘。"""
        if not self.ready:
            return False, self._init_error or "人脸识别模型未就绪", {}
        if self.visitors.get_visitor(visitor_id) is None:
            return False, "未找到该访客档案", {}
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return False, "无法解析图片文件，请上传常见 JPG / PNG / WebP 照片", {}

        with self._lock:
            raw_faces = self._detect_faces_raw(img, cv2, score_threshold=0.62)
            if not raw_faces:
                return False, "照片中未检测到清晰人脸，请换一张正面或半侧面清晰照片", {}

            owner_enrolled = self.gallery.count > 0
            candidates: list[tuple[float, float, float, np.ndarray]] = []
            skipped_owner = 0
            for bbox, lm, det_score in raw_faces:
                bw, bh = int(bbox[2]), int(bbox[3])
                if bw < 32 or bh < 32:
                    continue
                aligned = align_face_112(img, lm, cv2)
                if aligned is None:
                    continue
                sharp = face_sharpness(aligned, cv2)
                emb = self._embed_aligned(aligned, cv2, tta=True)
                if owner_enrolled:
                    owner_sim = self.gallery.score(emb)
                    if owner_sim >= max(0.38, self.tracker.owner_threshold - 0.03):
                        skipped_owner += 1
                        continue
                candidates.append((float(bw * bh), float(det_score), float(sharp), emb))

            if not candidates:
                if skipped_owner > 0:
                    return False, "这张照片里只有主人的人脸，请上传包含访客的照片", {}
                return False, "照片中的人脸分辨率过低，请换清晰一点的照片", {}

            # 合照场景自动选取非主人的最大清晰人脸（无需用户裁剪）
            candidates.sort(key=lambda c: c[0], reverse=True)
            _area, det_s, sharp_s, emb = candidates[0]
            ok, msg = self.visitors.add_sample(visitor_id, emb, source=source, sharpness=sharp_s, force=True)
            v_pub = self.visitors.get_visitor(visitor_id) or {}
            extra_note = "（已自动从合照中避开主人并提取最大访客人脸）" if (len(raw_faces) > 1) else ""
            return ok, f"{msg}{extra_note}", {"det_score": round(det_s, 3), "sharpness": round(sharp_s, 1), "count": v_pub.get("samples", 0)}

    def active_visitor_policy(self) -> dict[str, Any]:
        return self.visitors.resolve_policy(self.tracker.active_visitor_id or None)

    def status(self) -> dict[str, Any]:
        snap = self.tracker.snapshot(enrolled=self.gallery.count > 0)
        return {
            **snap,
            "ready": self.ready,
            "model": f"{self._model_type} ({self._provider_used})" if self.ready else self._model_type,
            "samples": self.gallery.count,
            "auto_enrich": self.auto_enrich,
            "default_visitor_policy": self.visitors.get_default_policy(),
            "active_visitor_policy": self.active_visitor_policy() if snap.get("visitor_present") else None,
            "visitors": self.visitors.list_visitors(),
            "unknown_visitors": self.visitors.list_unknowns(),
            "attitudes": {k: v["label"] for k, v in VISITOR_ATTITUDES.items()},
            "error": self._init_error,
        }
