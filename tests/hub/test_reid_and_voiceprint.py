"""背身多目标追踪 + 当天衣着 ReID + 云台只追主人 + CAM++ 中文声纹识别单元测试。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from keyuyu_hub.providers.face_id import FaceIdentityHit
from keyuyu_hub.providers.person_reid import (
    AppearanceFeat,
    MultiPersonReIDTracker,
    PersonAppearanceExtractor,
)
from keyuyu_hub.providers.voiceprint import VoiceprintEngine


@dataclass
class _DummyPerson:
    x1: int
    y1: int
    x2: int
    y2: int
    kpts: np.ndarray | None = None

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


class _StubExtractor(PersonAppearanceExtractor):
    """用合成衣着颜色特征测试跨背身追踪与离场重入 ReID，无需加载大模型。"""

    def __init__(self) -> None:
        self._sess = None
        self.model_name = "Stub-Color"

    def extract(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int], kpts: Any, cv2_mod: Any, *, with_neural: bool = True) -> AppearanceFeat:
        return AppearanceFeat(neural=None, color=self._torso_color_feature(frame_bgr, box, kpts, cv2_mod))


def test_back_turned_tracking_and_reentry_reid_and_owner_only_ptz() -> None:
    ext = _StubExtractor()
    tracker = MultiPersonReIDTracker(ext, reid_threshold=0.75)

    # 造一张带两种明显不同衣着颜色的合成帧：左边主人穿紫色上衣，右边访客穿绿色上衣
    frame = np.full((360, 640, 3), 25, dtype=np.uint8)
    frame[70:290, 80:210] = (210, 80, 175)   # Owner purple jacket (BGR)
    frame[70:290, 410:540] = (70, 215, 75)   # Visitor green jacket (BGR)

    p_owner = _DummyPerson(80, 70, 210, 290)
    p_visitor = _DummyPerson(410, 70, 540, 290)

    # 1. t=10s：两人都露脸，ArcFace 绑定身份 + 记住当天衣着
    f_owner = FaceIdentityHit(115, 80, 55, 55, det_score=0.95, sharpness=80.0, similarity=0.72, label="owner")
    f_vis = FaceIdentityHit(445, 80, 55, 55, det_score=0.92, sharpness=75.0, similarity=0.14, label="visitor")
    tracks = tracker.update(
        [p_owner, p_visitor], frame, cv2,
        scaled_face_hits=[(f_owner, 1.0, 1.0), (f_vis, 1.0, 1.0)],
        owner_enrolled=True, now=10.0,
    )
    assert len(tracks) == 2
    assert tracker.outfit_mem.owner_count == 1 and tracker.outfit_mem.visitor_count == 1

    # 2. t=12s..20s：两人全部背身（不再有任何人脸命中）并轻微走动 -> 连续追踪依然死死锁定双方身份！
    p_owner_moved = _DummyPerson(95, 72, 225, 292)
    p_vis_moved = _DummyPerson(395, 72, 525, 292)
    frame2 = np.full((360, 640, 3), 25, dtype=np.uint8)
    frame2[72:292, 95:225] = (210, 80, 175)
    frame2[72:292, 395:525] = (70, 215, 75)
    for t_step in (11.5, 13.5, 15.5, 17.5):
        tracks = tracker.update([p_owner_moved, p_vis_moved], frame2, cv2, scaled_face_hits=None, owner_enrolled=True, now=t_step)
    by_id = {tr.identity: tr for tr in tracks}
    assert "owner" in by_id and "visitor" in by_id
    assert by_id["owner"].id_source == "track"
    assert by_id["visitor"].id_source == "track"

    # 云台只追主人：即使访客框更大，也依然只锁定主人！
    p_vis_huge = _DummyPerson(360, 50, 580, 330)
    tracks[1].det = p_vis_huge
    ptz_tgt = tracker.select_ptz_target(tracks, owner_only=True, owner_enrolled=True)
    assert ptz_tgt is by_id["owner"].det

    # 3. t=30s：两人离开画面 >5s 轨迹过期，随后在完全不同位置「背身重新走进来」-> 当天衣着 ReID 重新认出！
    tracker.update([], frame2, cv2, owner_enrolled=True, now=26.0)
    assert len(tracker.tracks) == 0

    frame3 = np.full((360, 640, 3), 25, dtype=np.uint8)
    # 主人换到了画面右侧背身进入，访客换到了画面左侧背身进入！
    frame3[80:300, 440:570] = (210, 80, 175)
    frame3[80:300, 50:180] = (70, 215, 75)
    re_owner = _DummyPerson(440, 80, 570, 300)
    re_vis = _DummyPerson(50, 80, 180, 300)
    tracks3 = tracker.update([re_owner, re_vis], frame3, cv2, scaled_face_hits=None, owner_enrolled=True, now=30.0)
    by_id3 = {tr.identity: tr for tr in tracks3}
    assert "owner" in by_id3 and by_id3["owner"].id_source == "reid" and by_id3["owner"].det is re_owner
    assert "visitor" in by_id3 and by_id3["visitor"].id_source == "reid" and by_id3["visitor"].det is re_vis


def test_campplus_voiceprint_enroll_and_verify(tmp_path: Path) -> None:
    assets_dir = Path(__file__).resolve().parents[2] / "assets"
    if not (assets_dir / "voiceprint" / "campplus_zh.onnx").is_file() or not (assets_dir / "voice_pool" / "greet_morning.wav").is_file():
        return
    eng = VoiceprintEngine(assets_dir, tmp_path / "vp.json", threshold=0.48, enforce_owner_only=True)
    assert eng.ready is True

    ok, _msg, _meta = eng.enroll_wav(assets_dir / "voice_pool" / "greet_morning.wav", note="sample1")
    assert ok is True and eng.gallery.count == 1

    # 同说话人不同台词 -> 高分通过
    res_same = eng.verify_wav(assets_dir / "voice_pool" / "greet_day.wav")
    assert res_same["speaker"] == "owner" and res_same["allowed"] is True and res_same["score"] > 0.70
