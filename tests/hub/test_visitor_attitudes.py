"""具名访客独立态度与全局默认访客态度单元测试。"""
from __future__ import annotations

import numpy as np

from keyuyu_hub.bilibili.prompts import describe_time_and_scene
from keyuyu_hub.providers.face_id import FaceIdentityHit, IdentityStateTracker, OwnerGallery, VisitorGallery


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def test_visitor_gallery_default_and_named_matching(tmp_path):
    """支持同时配置「全局默认访客态度」和「每一个具名访客独立人脸特征与专属态度」，并持久化重载。"""
    p = tmp_path / "visitor_profiles.json"
    g = VisitorGallery(p)

    # 1. 全局默认访客态度更新
    dp = g.update_default_policy(
        attitude="aloof",
        note="陌生人一律公事公办",
        greeting="主人不在，请勿随意碰电脑。",
        allow_interact=False,
    )
    assert dp["attitude"] == "aloof"
    assert dp["attitude_label"] == "高冷警戒"

    # 2. 创建两位不同态度的具名访客
    v1 = g.create_visitor("小明", attitude="warm", note="铁哥们，可以顺便损两句", greeting="哟，小明来啦？", allow_interact=True)
    v2 = g.create_visitor("室友", attitude="tsundere", note="喜欢借鼠标", allow_interact=False)

    e1 = _unit_vec(101)
    e2 = _unit_vec(202)
    e_stranger = _unit_vec(303)

    ok1, _ = g.add_sample(v1["id"], e1, source="ptz", sharpness=80.0, force=True)
    ok2, _ = g.add_sample(v2["id"], e2, source="ptz", sharpness=75.0, force=True)
    assert ok1 and ok2

    # 3. 持久化重载后精准匹配
    g2 = VisitorGallery(p)
    assert g2.get_default_policy()["attitude"] == "aloof"

    # 带轻微噪声依然准确命中对应访客
    e1_noisy = e1 + 0.05 * _unit_vec(999)
    matched1, s1 = g2.match(e1_noisy, threshold=0.40)
    assert matched1 is not None and matched1["id"] == v1["id"] and s1 > 0.8

    matched2, s2 = g2.match(e2, threshold=0.40)
    assert matched2 is not None and matched2["id"] == v2["id"] and s2 > 0.9

    matched_s, _ = g2.match(e_stranger, threshold=0.40)
    assert matched_s is None

    # 4. 策略解析：具名访客走专属策略，未命中走全局默认策略
    pol1 = g2.resolve_policy(v1["id"])
    assert pol1["is_named"] is True and pol1["attitude"] == "warm" and pol1["allow_interact"] is True
    pol_def = g2.resolve_policy(None)
    assert pol_def["is_named"] is False and pol_def["attitude"] == "aloof" and pol_def["allow_interact"] is False


def test_identity_tracker_propagates_named_visitor_and_prompt(tmp_path):
    """状态机确认具名访客后，提示词精准注入其昵称、态度和主人特别嘱咐。"""
    g = VisitorGallery(tmp_path / "vp.json")
    v1 = g.create_visitor("小明", attitude="warm", note="铁哥们", allow_interact=True)
    tracker = IdentityStateTracker(owner_threshold=0.42, visitor_confirm_frames=2)

    hit = FaceIdentityHit(
        x=100, y=100, w=80, h=80,
        det_score=0.92, sharpness=65.0, similarity=0.12,
        label="visitor", visitor_id=v1["id"], visitor_name="小明", visitor_score=0.81,
    )
    tracker.update([hit], enrolled=True, now=10.0)
    res = tracker.update([hit], enrolled=True, now=10.5)
    assert res["state"] == "visitor_only"
    assert res["active_visitor_id"] == v1["id"]
    assert res["active_visitor_name"] == "小明"

    pol = g.resolve_policy(res["active_visitor_id"])
    lines = describe_time_and_scene(
        activity={"category": "idle"},
        environment={"identity_state": "visitor_only", "active_visitor_policy": pol},
    )
    joined = "\n".join(lines)
    assert "小明" in joined and "热情友好" in joined and "铁哥们" in joined


def test_passive_unknown_visitor_clustering_and_claim(tmp_path):
    """未知访客多次路过自动按向量聚类去重，事后一键认领建档后立刻可被 ArcFace 识别。"""
    g = VisitorGallery(tmp_path / "vp_unk.json")
    vec_a = _unit_vec(501)
    vec_a_2 = vec_a + 0.08 * _unit_vec(502)
    vec_b = _unit_vec(601)

    u1 = g.record_unknown(vec_a, thumb_b64="ZmFrZQ==", sharpness=40.0, now=100.0)
    u2 = g.record_unknown(vec_a_2, thumb_b64="YmV0dGVy", sharpness=85.0, now=105.0)
    u3 = g.record_unknown(vec_b, thumb_b64="b3RoZXI=", sharpness=50.0, now=110.0)

    # 同一人的两次出现应聚成一条记录，且保留更清晰的缩略图
    assert u1["id"] == u2["id"]
    assert u3["id"] != u1["id"]
    unks = g.list_unknowns()
    assert len(unks) == 2
    by_id = {u["id"]: u for u in unks}
    assert by_id[u1["id"]]["seen_count"] == 2
    assert by_id[u1["id"]]["thumb_b64"] == "YmV0dGVy"

    # 一键认领为「老王」（高冷警戒），待认领队列移除并立刻可在 match() 中识别
    ok, msg, pub = g.claim_unknown(u1["id"], name="老王", attitude="aloof", note="爱借东西")
    assert ok and pub is not None and pub["name"] == "老王" and pub["attitude"] == "aloof"
    assert len(g.list_unknowns()) == 1
    matched, score = g.match(vec_a, threshold=0.40)
    assert matched is not None and matched["name"] == "老王" and score > 0.9


def test_auto_enrich_adds_new_angle_and_blocks_pollution(tmp_path):
    """自动采集只补录高置信度的新角度特征，严格拒绝重复角度、低分陌生人和跨人边界模糊帧。"""
    # 1. 主人特征库自进化
    og = OwnerGallery(tmp_path / "owner.json")
    base = _unit_vec(701)
    ortho = _unit_vec(702)
    ortho = ortho - float(np.dot(ortho, base)) * base
    ortho = ortho / float(np.linalg.norm(ortho))
    og.add_sample(base, force=True)

    # 几乎相同角度 (cos ~ 0.99) -> 拒绝重复
    dup = 0.99 * base + 0.14 * ortho
    assert og.auto_enrich_sample(dup, sharpness=60.0, now=1000.0) is False
    # 陌生人低分 (cos ~ 0.2) -> 严格拒绝，绝不污染
    stranger = 0.2 * base + 0.98 * ortho
    assert og.auto_enrich_sample(stranger, sharpness=60.0, now=1000.0) is False
    # 同一人的新角度/新光照 (cos ~ 0.78，在 [0.56, 0.90) 之间) -> 自动采集成功！
    new_angle = 0.78 * base + 0.62 * ortho
    assert og.auto_enrich_sample(new_angle, sharpness=60.0, now=1000.0) is True
    assert og.count == 2
    # 冷却期内拒绝频繁写入
    assert og.auto_enrich_sample(0.72 * base + 0.69 * ortho, sharpness=60.0, now=1010.0) is False

    # 2. 具名访客自进化（含 margin 防跨人串脸门控）
    vg = VisitorGallery(tmp_path / "vis.json")
    v = vg.create_visitor("小明", attitude="warm")
    vg.add_sample(v["id"], base, force=True)
    # margin 太小（与另一位访客分差不足 0.12）-> 拒绝补采
    assert vg.auto_enrich_sample(v["id"], new_angle, fused_score=0.78, margin=0.05, now=2000.0) is False
    # 高置信度且分差充足 -> 自动补采成功
    assert vg.auto_enrich_sample(v["id"], new_angle, fused_score=0.78, margin=0.35, now=2000.0) is True
    assert vg.get_visitor(v["id"])["samples"] == 2


