"""高精度主人 / 访客身份识别引擎与多角度特征库防抖单元测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from keyuyu_hub.providers.face_id import (
    FaceIdentityHit,
    IdentityStateTracker,
    OwnerGallery,
)


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_owner_gallery_diversity_and_scoring(tmp_path: Path) -> None:
    gpath = tmp_path / "face_gallery.json"
    gal = OwnerGallery(gpath, max_samples=10)
    assert gal.count == 0

    owner_front = _unit(101)
    # 模拟同一主人轻微转头（高余弦相似度 ~0.82，但不重复 <0.965）
    owner_left = owner_front * 0.85 + _unit(102) * 0.52
    owner_left /= np.linalg.norm(owner_left)
    stranger = _unit(999)

    ok1, _ = gal.add_sample(owner_front, source="ptz", sharpness=90.0, force=True)
    assert ok1 is True and gal.count == 1

    # 几乎完全重复的帧应被拒绝，确保多角度样本多样性
    dup = owner_front * 0.995 + _unit(103) * 0.05
    dup /= np.linalg.norm(dup)
    ok_dup, _ = gal.add_sample(dup, source="ptz", sharpness=90.0, force=False)
    assert ok_dup is False and gal.count == 1

    ok2, _ = gal.add_sample(owner_left, source="a200", sharpness=110.0, force=False)
    assert ok2 is True and gal.count == 2

    # 重新加载持久化文件后评分依然稳定且高区分度
    gal2 = OwnerGallery(gpath)
    assert gal2.count == 2
    s_owner = gal2.score(owner_front * 0.9 + _unit(104) * 0.3)
    s_stranger = gal2.score(stranger)
    assert s_owner > 0.70
    assert s_stranger < 0.20


def test_identity_state_tracker_hysteresis_and_copresence() -> None:
    tr = IdentityStateTracker(owner_threshold=0.42, owner_hold_sec=8.0, visitor_confirm_frames=3)

    # 1. 高分主人单帧直锁
    owner_hit = FaceIdentityHit(10, 10, 80, 80, det_score=0.95, sharpness=80.0, similarity=0.68, label="owner")
    st = tr.update([owner_hit], enrolled=True, now=100.0)
    assert st["state"] == "owner" and st["owner_present"] is True and st["visitor_present"] is False

    # 2. 模糊/单帧低分不会立刻把主人误判为访客
    blur_low = FaceIdentityHit(10, 10, 80, 80, det_score=0.65, sharpness=10.0, similarity=0.18, label="visitor")
    st2 = tr.update([blur_low], enrolled=True, now=101.0)
    assert st2["state"] == "owner"

    # 3. 旁边出现清晰陌生访客连续 3 帧 -> 切换为 owner_with_visitor
    vis_hit = FaceIdentityHit(200, 20, 75, 75, det_score=0.90, sharpness=65.0, similarity=0.12, label="visitor")
    tr.update([owner_hit, vis_hit], enrolled=True, now=102.0)
    tr.update([owner_hit, vis_hit], enrolled=True, now=102.4)
    st3 = tr.update([owner_hit, vis_hit], enrolled=True, now=102.8)
    assert st3["state"] == "owner_with_visitor" and st3["visitor_count"] == 1

    # 4. 主人离开超过 hold_sec 且只有访客持续在场 -> 切换为 visitor_only
    for dt in (112.0, 112.4, 112.8):
        st4 = tr.update([vis_hit], enrolled=True, now=dt)
    assert st4["state"] == "visitor_only" and st4["owner_present"] is False and st4["visitor_present"] is True
