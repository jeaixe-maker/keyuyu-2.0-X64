"""免按键关键词唤醒与 PipeWire 自身麦克风流豁免的单元测试。"""
from __future__ import annotations

from keyuyu_hub.activity.mic_sensor import parse_wpctl_external_mic_active
from keyuyu_hub.activity.wake_word import DEFAULT_WAKE_KEYWORDS, match_wake_word


def test_wake_word_exact_and_homophones() -> None:
    matched, kw, rem = match_wake_word("刻鱼鱼", DEFAULT_WAKE_KEYWORDS)
    assert matched is True and kw == "刻鱼鱼" and rem == ""

    matched, kw, rem = match_wake_word("嘿，小雨，帮我看看今天B站更新了什么", DEFAULT_WAKE_KEYWORDS)
    assert matched is True and kw == "小鱼" and rem == "帮我看看今天B站更新了什么"

    matched, kw, rem = match_wake_word("可鱼鱼今天天气不错", DEFAULT_WAKE_KEYWORDS)
    assert matched is True and kw == "刻鱼鱼" and rem == "今天天气不错"

    matched, kw, rem = match_wake_word("今天的代码真难写", DEFAULT_WAKE_KEYWORDS)
    assert matched is False and kw == "" and rem == ""


def test_mic_sensor_ignores_keyuyu_self_streams() -> None:
    self_only = """
 └─ Streams:
       116. keyuyu-wake-mic
             92. input_FR        < USB Audio Device:capture_FR\t[active]
            127. input_FL        < USB Audio Device:capture_FL\t[active]
Video
"""
    assert parse_wpctl_external_mic_active(self_only) is False

    with_meeting = """
 └─ Streams:
       116. keyuyu-wake-mic
             92. input_FR        < USB Audio Device:capture_FR\t[active]
       140. Chromium input
            141. input_FL        < USB Audio Device:capture_FL\t[active]
Video
"""
    assert parse_wpctl_external_mic_active(with_meeting) is True


def test_a200_depth_frame_analysis() -> None:
    import numpy as np
    from keyuyu_hub.providers.a200_depth import analyze_depth_frame

    # 空房间（背景 > 2m）
    empty = np.full((240, 320), 2600, dtype=np.uint16)
    m_empty = analyze_depth_frame(empty)
    assert m_empty["present"] is False and m_empty["too_close"] is False and m_empty["hand_poke"] is False

    # 正常坐在屏幕前 68cm
    seated = np.full((240, 320), 2500, dtype=np.uint16)
    seated[60:210, 90:230] = 680
    m_seated = analyze_depth_frame(seated)
    assert m_seated["present"] is True and 650 <= m_seated["distance_mm"] <= 710
    assert m_seated["too_close"] is False and m_seated["hand_poke"] is False

    # 凑太近（36cm）
    close = np.full((240, 320), 2500, dtype=np.uint16)
    close[40:220, 70:250] = 360
    m_close = analyze_depth_frame(close)
    assert m_close["present"] is True and m_close["too_close"] is True

    # 坐着 68cm，同时伸出一只手到镜头前 26cm（3D 隔空拍一拍）
    poke = seated.copy()
    poke[100:155, 130:185] = 260
    m_poke = analyze_depth_frame(poke)
    assert m_poke["present"] is True and m_poke["hand_poke"] is True and m_poke["too_close"] is False
