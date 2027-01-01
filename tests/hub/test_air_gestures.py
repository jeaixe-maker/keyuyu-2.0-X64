"""华捷艾米 A200 红外结构光 3D 隔空触控手势与静态杂物过滤单元测试。"""
from __future__ import annotations

import numpy as np

from keyuyu_hub.providers.a200_depth import (
    AirGestureTracker,
    Hand3D,
    StaticClutterFilter,
    analyze_depth_frame,
)


def test_air_push_mute_gesture() -> None:
    # 默认关闭 air_push，避免抬手挥手切歌时误触静音/暂停音乐
    default_tracker = AirGestureTracker()
    t = 10.0
    for step, z in enumerate((355, 340, 315, 285, 245)):
        assert default_tracker.update(Hand3D(active=True, x=0.05, y=0.0, z_mm=z), now=t + step * 0.08) == ""

    # 显式开启时仍保留算法能力
    tracker = AirGestureTracker(enable_push=True)
    for step, z in enumerate((355, 340, 315, 285, 245)):
        g = tracker.update(Hand3D(active=True, x=0.05, y=0.0, z_mm=z), now=t + step * 0.08)
        if step < 4:
            assert g == ""
        else:
            assert g == "air_push"


def test_air_swipe_left_and_right() -> None:
    tracker = AirGestureTracker()
    # 向左滑动（x 从 +0.35 -> -0.25）
    fired = ""
    for i, x in enumerate((0.35, 0.20, 0.05, -0.10, -0.25)):
        g = tracker.update(Hand3D(active=True, x=x, y=0.02, z_mm=290), now=20.0 + i * 0.09)
        if g:
            fired = g
            break
    assert fired == "air_swipe_left"

    # 冷却结束后向右滑动（x 从 -0.30 -> +0.28）
    fired2 = ""
    for i, x in enumerate((-0.30, -0.15, 0.02, 0.16, 0.28)):
        g = tracker.update(Hand3D(active=True, x=x, y=-0.02, z_mm=295), now=23.0 + i * 0.09)
        if g:
            fired2 = g
            break
    assert fired2 == "air_swipe_right"


def test_air_pat_head_gesture() -> None:
    tracker = AirGestureTracker()
    # 手悬停在上半区（y=-0.35）左右来回轻晃超过 0.7s
    xs = (-0.12, -0.02, 0.10, 0.16, 0.06, -0.06, -0.14, -0.02, 0.11)
    fired = ""
    for i, x in enumerate(xs):
        g = tracker.update(Hand3D(active=True, x=x, y=-0.35, z_mm=310), now=30.0 + i * 0.10)
        if g:
            fired = g
            break
    assert fired == "air_pat"


def test_air_poke_steady_hold() -> None:
    tracker = AirGestureTracker()
    fired = ""
    for i in range(8):
        g = tracker.update(Hand3D(active=True, x=0.02, y=0.10, z_mm=280), now=40.0 + i * 0.09)
        if g:
            fired = g
            break
    assert fired == "air_poke"


def test_static_clutter_filter_suppresses_desk_edge() -> None:
    flt = StaticClutterFilter(grid=40, static_frames=6)
    roi = np.full((160, 160), 2600, dtype=np.uint16)
    # 右边缘静止桌沿（270mm）
    roi[:, 135:158] = 270
    mask = None
    for _ in range(8):
        mask = flt.update_and_mask(roi)
    assert mask is not None
    # 右边缘被识别为静态杂物屏蔽，中间干净区域不受影响
    assert mask[80, 145] == True  # noqa: E712
    assert mask[80, 60] == False  # noqa: E712

    # 结合 analyze_depth_frame：仅静态桌沿存在时不会误报 hand.active
    full = np.full((200, 200), 2600, dtype=np.uint16)
    full[20:180, 20:180] = roi
    m = analyze_depth_frame(full, clutter_mask=mask)
    assert m["hand"].active is False


def test_air_swipe_at_one_meter_seated_distance() -> None:
    """机箱顶置 A200 场景：坐在 105cm 处伸手至 62cm 挥手也能稳定识别 hand.active 与 air_swipe。"""
    frame = np.full((240, 240), 2600, dtype=np.uint16)
    # 躯干在 1050mm（占前景中心）
    frame[50:210, 60:180] = 1050
    # 伸出手掌在 620mm（面积约 24x24 像素，占 ROI 约 1.5%）
    frame[90:114, 108:132] = 620
    m = analyze_depth_frame(frame)
    assert m["present"] is True
    assert 1000 <= m["distance_mm"] <= 1100
    assert m["hand"].active is True
    assert 600 <= m["hand"].z_mm <= 640

    tracker = AirGestureTracker()
    fired = ""
    for i, x in enumerate((0.20, 0.08, -0.04, -0.16)):
        g = tracker.update(Hand3D(active=True, x=x, y=0.0, z_mm=620), now=50.0 + i * 0.09, body_mm=1050)
        if g:
            fired = g
            break
    assert fired == "air_swipe_left"

    # 1 米坐姿抬手到上方（y=-0.32, z=650mm）较大幅度左右摸头，应稳命中 air_pat 而不会被 air_swipe 抢跑
    pat_tracker = AirGestureTracker()
    pat_fired = ""
    for i, x in enumerate((-0.20, -0.04, 0.14, 0.02, -0.14, 0.05)):
        g = pat_tracker.update(Hand3D(active=True, x=x, y=-0.32, z_mm=650), now=70.0 + i * 0.11, body_mm=1050)
        if g:
            pat_fired = g
            break
    assert pat_fired == "air_pat"
