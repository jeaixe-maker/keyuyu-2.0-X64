"""弹幕三道清洗、评论清洗与 BV 号提取（严格遵守契约 §0.3）。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_SPAM_REPEAT_RE = re.compile(r"(.)\1{4,}")
_BVID_RE = re.compile(r"BV[0-9A-Za-z]{10}")
_BARE_BVID_RE = re.compile(r"^BV[0-9A-Za-z]{8,12}$")


def danmaku_fingerprint(text: str) -> str:
    """去空白与全部标点、转小写，用于判断同内容弹幕。"""
    chars: list[str] = []
    for ch in text.lower():
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S", "C", "Z")):
            continue
        chars.append(ch)
    return "".join(chars)


def compress_spam_chars(text: str) -> str:
    """连续重复同一字符 ≥5 次，压成 3 个 + `…`。"""
    return _SPAM_REPEAT_RE.sub(lambda m: m.group(1) * 3 + "…", text)


def truncate_danmaku(text: str, max_len: int = 60) -> str:
    """单条弹幕超过 60 字截断为 60 字 + `…`。"""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "…"


@dataclass
class CleanedDanmaku:
    raw_count: int
    unique_count: int
    items: list[str]


def clean_danmaku(raw_items: list[str], *, max_items: int = 160) -> CleanedDanmaku:
    """弹幕三道处理（顺序固定）：
    1. 指纹去重（同一内容只留第一次出现）；
    2. 刷屏压缩（连续重复同一字符 ≥5 → 3 个 + …）；
    3. 单条截断（>60 字 → 60 字 + …）。
    """
    non_empty = [s.strip() for s in raw_items if isinstance(s, str) and s.strip()]
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in non_empty:
        fp = danmaku_fingerprint(item)
        key = fp if fp else item
        if key in seen:
            continue
        seen.add(key)
        step2 = compress_spam_chars(item)
        step3 = truncate_danmaku(step2, 60)
        cleaned.append(step3)
    return CleanedDanmaku(
        raw_count=len(non_empty),
        unique_count=len(cleaned),
        items=cleaned[:max_items],
    )


def clean_comments(raw_comments: list[dict[str, Any]], *, max_items: int = 40) -> list[dict[str, Any]]:
    """清洗热评：压刷屏、限长度、保留点赞数与用户名。"""
    out: list[dict[str, Any]] = []
    for c in raw_comments:
        msg = str(c.get("text") or "").strip()
        if not msg:
            continue
        msg = compress_spam_chars(msg)
        if len(msg) > 220:
            msg = msg[:220] + "…"
        out.append({
            "user": str(c.get("user") or "匿名")[:32],
            "text": msg,
            "like": int(c.get("like") or 0),
        })
        if len(out) >= max_items:
            break
    return out


def extract_bvid(text: str) -> str | None:
    s = (text or "").strip()
    m = _BVID_RE.search(s)
    if m:
        return m.group(0)
    if _BARE_BVID_RE.match(s):
        return s
    return None
