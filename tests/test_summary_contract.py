"""行为契约自动化测试：弹幕三道清洗、15+9 分区表、五类总结硬约束与音字分段。"""
from __future__ import annotations

import io
import wave

import pytest

from keyuyu_hub.bilibili.cleaner import clean_danmaku, extract_bvid
from keyuyu_hub.bilibili.prompts import DEFAULT_PERSONA, affection_guidance, match_lore_hints, review_request, summary_request
from keyuyu_hub.bilibili.zones import CHILD_ZONES, PARENT_ZONES, resolve_zone
from keyuyu_hub.providers.tts import concat_wav_bytes, split_sentences


def test_danmaku_three_stage_cleaning_contract():
    raw = [
        "速度呢",
        "速度呢？",
        "速度呢！",
        "速度 呢",
        "哈哈哈哈哈哈哈哈哈太好笑了",
        "这是一条超级超级长的弹幕" * 8,
    ]
    res = clean_danmaku(raw)
    assert res.raw_count == 6
    assert res.unique_count == 3
    assert res.items[0] == "速度呢"
    assert res.items[1] == "哈哈哈…太好笑了"
    assert len(res.items[2]) == 61 and res.items[2].endswith("…")


def test_zones_15_parents_and_9_children_contract():
    assert len(PARENT_ZONES) == 15
    assert len(CHILD_ZONES) == 9
    r_parent = resolve_zone(36)
    assert r_parent.fetch_rid == 36 and r_parent.child_name is None
    r_child = resolve_zone(17)
    assert r_child.fetch_rid == 4 and r_child.child_name == "单机游戏"
    with pytest.raises(ValueError, match="15 个父分区"):
        resolve_zone(999999)


def test_five_summary_prompts_and_hard_constraints():
    assert "刻鱼鱼" in DEFAULT_PERSONA and "<example>" in DEFAULT_PERSONA
    assert "去八股" in DEFAULT_PERSONA and "综上所述" in DEFAULT_PERSONA
    # Lorebook 按话题触发：平时不污染，聊到才命中
    assert match_lore_hints("帮我修一下这个 Python 报错") == []
    assert any("烤鱼" in h for h in match_lore_hints("晚上吃什么好呢"))
    assert any("摆件" in h for h in match_lore_hints("你柜子里藏了什么手办"))
    assert "共事不久" in affection_guidance(15)
    assert "熟稔搭档" in affection_guidance(50)
    assert "很熟了" in affection_guidance(85)
    mat = {
        "title": "测试标题",
        "owner_name": "测试UP",
        "duration_s": 600,
        "desc_text": "简介内容",
        "transcript": "这里提到了 16GB 显存与 Tesla T10。",
        "danmaku": ["太强了"],
        "comments": [{"user": "甲", "text": "同意", "like": 10}],
    }
    for kind in ("video", "danmaku", "comment", "highlight"):
        sys_p, usr_p = summary_request(kind, {**mat, "reference": "已确认事实：16GB 显存"} if kind == "highlight" else mat)
        assert "不要加「（音）」" in sys_p
        assert "不超过 20 字" in sys_p
        assert "（刷屏）" in sys_p
        if kind == "highlight":
            assert "3~6 条" in sys_p and "400 字" in sys_p
            assert "已确认的视频总结" in usr_p

    sys_r, usr_r = review_request(mat, {"video": "视频总结事实基准"})
    assert "200~500 字" in sys_r
    assert "已经写好的总结" in usr_r


def test_bvid_extraction():
    assert extract_bvid("https://www.bilibili.com/video/BV1FbnS6FE3e/?spm_id=1") == "BV1FbnS6FE3e"
    assert extract_bvid("BV1xx411c7mD") == "BV1xx411c7mD"
    assert extract_bvid("not a bvid") is None


def test_sentence_split_and_wav_concat_timestamps():
    sents = split_sentences("第一句结论。第二句理由！第三句收尾？")
    assert sents == ["第一句结论。", "第二句理由！", "第三句收尾？"]

    def make_wav(seconds: float, rate: int = 16000) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x00\x00" * int(rate * seconds))
        return buf.getvalue()

    merged, durs = concat_wav_bytes([make_wav(0.5), make_wav(1.0)])
    assert len(merged) > 44
    assert durs == [0.5, 1.0]
