"""B 站严格只读客户端（契约红线：全部 GET、白名单路径、零 csrf / bili_jct 外泄）。

所有发往 B 站的请求都经过 `_safe_get()` 统一拦截校验：
1. 方法只能是 GET；
2. 主机只能是 `api.bilibili.com`、`comment.bilibili.com` 或 playurl 返回的合法 CDN 主机；
3. `api.bilibili.com` 路径必须在 11 条读接口白名单内；
4. Header / Query / URL 中若检测到 `csrf` 或 `bili_jct` 的值，直接拒绝发送并抛异常。
"""
from __future__ import annotations

import asyncio
import hashlib
import html
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from .zones import resolve_zone

log = logging.getLogger("keyuyu.bili")

API_HOST = "api.bilibili.com"
DANMAKU_HOST = "comment.bilibili.com"
API_BASE = f"https://{API_HOST}"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

READ_PATH_WHITELIST: frozenset[str] = frozenset({
    "/x/web-interface/nav",
    "/x/web-interface/view",
    "/x/web-interface/newlist",
    "/x/web-interface/dynamic/region",
    "/x/web-interface/ranking/v2",
    "/x/space/wbi/arc/search",
    "/x/space/arc/search",
    "/x/v2/reply",
    "/x/player/wbi/playurl",
    "/x/player/playurl",
    "/x/v1/dm/list.so",
})

MIXIN_KEY_TAB: tuple[int, ...] = (
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61,
    26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36,
    20, 34, 44, 52,
)

_DM_TAG_RE = re.compile(r"<d\b[^>]*>(.*?)</d>", re.DOTALL)


class BiliError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None, endpoint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.endpoint = endpoint


class ReadOnlyViolationError(BiliError):
    """触发只读红线保护时抛出。"""


HttpGetFn = Callable[[str, dict[str, str], float], Awaitable[httpx.Response]]


def decompress_danmaku(raw: bytes) -> str:
    """依次尝试 UTF-8 原文 / raw deflate / zlib / gzip / brotli 解压弹幕 XML。"""
    if raw.lstrip().startswith(b"<"):
        return raw.decode("utf-8", errors="replace")
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS, zlib.MAX_WBITS | 16):
        try:
            return zlib.decompress(raw, wbits).decode("utf-8", errors="replace")
        except Exception:
            continue
    try:
        import brotli  # type: ignore
        return brotli.decompress(raw).decode("utf-8", errors="replace")
    except Exception:
        return raw.decode("utf-8", errors="replace")


def parse_danmaku_xml(xml_text: str) -> list[str]:
    items: list[str] = []
    try:
        root = ET.fromstring(xml_text)
        for el in root.findall("d"):
            if el.text and el.text.strip():
                items.append(html.unescape(el.text.strip()))
        if items:
            return items
    except Exception:
        pass
    for m in _DM_TAG_RE.finditer(xml_text):
        txt = html.unescape(m.group(1)).strip()
        if txt:
            items.append(txt)
    return items


class BiliClient:
    """严格只读 B 站客户端。"""

    def __init__(
        self,
        *,
        sessdata: str = "",
        bili_jct: str = "",
        buvid3: str = "",
        request_interval_ms: int = 1200,
        http_get: HttpGetFn | None = None,
    ) -> None:
        self._sessdata = sessdata.strip()
        # 契约：bili_jct 仅存本地做防外泄校验哨兵，绝不拼入任何请求头或参数
        self._bili_jct_forbidden = bili_jct.strip()
        self._buvid3 = buvid3.strip()
        self.request_interval_ms = max(0, int(request_interval_ms))
        self._http_get = http_get
        self._wbi_key: str | None = None
        self._wbi_at: float = 0.0
        self._throttle_lock = asyncio.Lock()
        self._last_req_ts: float = 0.0
        self._allowed_cdn_hosts: set[str] = set()

    def cookie_header(self) -> str:
        """仅包含只读所需的 SESSDATA 与 buvid3，绝不含 bili_jct。"""
        parts: list[str] = []
        if self._sessdata:
            parts.append(f"SESSDATA={self._sessdata}")
        if self._buvid3:
            parts.append(f"buvid3={self._buvid3}")
        return "; ".join(parts)

    def headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {
            "User-Agent": USER_AGENT,
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
            "Accept-Language": "zh-CN,zh;q=0.9",
        }
        ck = self.cookie_header()
        if ck:
            h["Cookie"] = ck
        if extra:
            h.update(extra)
        return h

    def _assert_read_only(self, url: str, headers: dict[str, str]) -> None:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if host == API_HOST:
            if parsed.path not in READ_PATH_WHITELIST:
                raise ReadOnlyViolationError(f"禁止访问非只读白名单路径：{parsed.path}", endpoint=parsed.path)
        elif host == DANMAKU_HOST:
            pass
        elif host in self._allowed_cdn_hosts:
            pass
        else:
            raise ReadOnlyViolationError(f"禁止请求未授权主机：{host}")

        qs = urllib.parse.parse_qs(parsed.query)
        if "csrf" in qs or "csrf_token" in qs or "bili_jct" in qs:
            raise ReadOnlyViolationError("只读红线：URL 参数禁止携带 csrf / bili_jct")

        if self._bili_jct_forbidden:
            if self._bili_jct_forbidden in url:
                raise ReadOnlyViolationError("只读红线：检测到 bili_jct 出现在 URL 中")
            for k, v in headers.items():
                if self._bili_jct_forbidden in str(v) or "bili_jct" in str(v).lower():
                    raise ReadOnlyViolationError(f"只读红线：检测到 bili_jct 出现在请求头 {k} 中")

    async def _throttle(self) -> None:
        if self.request_interval_ms <= 0:
            return
        async with self._throttle_lock:
            now = time.monotonic()
            wait = (self._last_req_ts + self.request_interval_ms / 1000.0) - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_req_ts = time.monotonic()

    async def _safe_get(
        self,
        url: str,
        *,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 20.0,
    ) -> httpx.Response:
        hdrs = self.headers(extra_headers)
        self._assert_read_only(url, hdrs)
        await self._throttle()
        if self._http_get is not None:
            return await self._http_get(url, hdrs, timeout)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            return await client.get(url, headers=hdrs)

    async def _json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        sign: bool = False,
    ) -> Any:
        q: dict[str, str] = {}
        for k, v in (params or {}).items():
            if v is not None and v != "":
                q[k] = str(v)
        if sign:
            q = await self._sign_wbi(q)
        query_str = urllib.parse.urlencode(q)
        url = f"{API_BASE}{path}" + (f"?{query_str}" if query_str else "")
        resp = await self._safe_get(url)
        if resp.status_code in (412, 429):
            raise BiliError(
                f"B 站触发风控 (HTTP {resp.status_code})，请适当调大请求间隔并确认 Cookie 最新。",
                code=resp.status_code,
                endpoint=path,
            )
        if resp.status_code >= 400:
            raise BiliError(f"B 站接口 {path} 返回 HTTP {resp.status_code}", code=resp.status_code, endpoint=path)
        payload = resp.json()
        code = payload.get("code")
        if not isinstance(code, int):
            raise BiliError(f"B 站接口 {path} 返回了非预期数据", endpoint=path)
        if code != 0:
            raise BiliError(
                f"B 站接口 {path} 返回错误 {code}：{payload.get('message') or '未知原因'}",
                code=code,
                endpoint=path,
            )
        return payload.get("data")

    async def _wbi_mixin_key(self) -> str:
        if self._wbi_key and (time.monotonic() - self._wbi_at) < 600:
            return self._wbi_key
        data = await self._json("/x/web-interface/nav")
        wbi_img = (data or {}).get("wbi_img") or {}
        img_url = str(wbi_img.get("img_url") or "")
        sub_url = str(wbi_img.get("sub_url") or "")
        img_key = img_url.rsplit("/", 1)[-1].split(".")[0]
        sub_key = sub_url.rsplit("/", 1)[-1].split(".")[0]
        raw = img_key + sub_key
        if len(raw) < 64:
            raise BiliError("无法取得 WBI 签名密钥：Cookie 可能已过期", endpoint="/x/web-interface/nav")
        key = "".join(raw[i] for i in MIXIN_KEY_TAB)[:32]
        self._wbi_key = key
        self._wbi_at = time.monotonic()
        return key

    async def _sign_wbi(self, params: dict[str, str]) -> dict[str, str]:
        key = await self._wbi_mixin_key()
        signed = dict(params)
        signed["wts"] = str(int(time.time()))
        cleaned_pairs: list[str] = []
        for k in sorted(signed.keys()):
            val = re.sub(r"[!'()*]", "", str(signed[k]))
            cleaned_pairs.append(f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(val, safe='')}")
        query = "&".join(cleaned_pairs)
        signed["w_rid"] = hashlib.md5((query + key).encode("utf-8")).hexdigest()
        return signed

    async def check_cookie(self) -> dict[str, Any]:
        """主动检测 Cookie 是否有效，用于登录态过期提醒。"""
        try:
            data = await self._json("/x/web-interface/nav")
            is_login = bool((data or {}).get("isLogin"))
            uname = str((data or {}).get("uname") or "")
            return {
                "ok": is_login,
                "is_login": is_login,
                "uname": uname,
                "message": f"已登录：{uname}" if is_login else "未登录或 SESSDATA 已过期",
            }
        except Exception as exc:
            return {"ok": False, "is_login": False, "uname": "", "message": str(exc)}

    async def _newlist(self, rid: int, page_size: int, pn: int = 1) -> list[dict[str, Any]]:
        data = await self._json("/x/web-interface/newlist", {"rid": rid, "type": 0, "ps": page_size, "pn": pn})
        archives = (data or {}).get("archives")
        return archives if isinstance(archives, list) else []

    async def zone_videos(self, rid: int, limit: int = 5) -> tuple[list[dict[str, Any]], list[str]]:
        """获取分区最新视频（遵循 15 父 + 9 子精确过滤契约）。"""
        warnings: list[str] = []
        resolved = resolve_zone(rid)
        page_size = min(50, max(limit * 5, 20))
        first = await self._newlist(resolved.fetch_rid, page_size, 1)

        if resolved.child_name is None:
            if not first:
                raise BiliError(
                    f"分区「{resolved.label}」({resolved.fetch_rid}) 返回空列表，请检查 Cookie。",
                    endpoint="/x/web-interface/newlist",
                )
            return [_to_brief(x) for x in first[:limit] if x.get("bvid")], warnings

        matched = [x for x in first if x.get("tname") == resolved.child_name]
        for pn in (2, 3):
            if len(matched) >= limit:
                break
            more = await self._newlist(resolved.fetch_rid, page_size, pn)
            if not more:
                break
            matched.extend(x for x in more if x.get("tname") == resolved.child_name)

        dedup: dict[str, dict[str, Any]] = {}
        for item in matched:
            bv = item.get("bvid")
            if bv and bv not in dedup:
                dedup[bv] = item

        if not dedup:
            warnings.append(f"子分区「{resolved.label}」在父分区前 3 页未找到投稿，已回退父分区列表")
            return [_to_brief(x) for x in first[:limit] if x.get("bvid")], warnings

        return [_to_brief(x) for x in list(dedup.values())[:limit]], warnings

    async def up_videos(self, mid: str, limit: int = 5) -> list[dict[str, Any]]:
        """获取 UP 主最新投稿列表。"""
        page_size = min(50, max(limit, 5))
        try:
            data = await self._json(
                "/x/space/wbi/arc/search",
                {
                    "mid": mid,
                    "ps": page_size,
                    "pn": 1,
                    "order": "pubdate",
                    "platform": "web",
                    "web_location": 1550101,
                },
                sign=True,
            )
            vlist = ((data or {}).get("list") or {}).get("vlist") or []
            if isinstance(vlist, list):
                return [_to_brief(x) for x in vlist[:limit] if x.get("bvid")]
        except Exception as exc:
            log.info("UP %s WBI 接口失败，回退旧接口: %s", mid, exc)

        data = await self._json("/x/space/arc/search", {"mid": mid, "ps": page_size, "pn": 1, "order": "pubdate"})
        vlist = ((data or {}).get("list") or {}).get("vlist") or []
        return [_to_brief(x) for x in vlist[:limit] if x.get("bvid")]

    async def view(self, bvid: str) -> dict[str, Any]:
        data = await self._json("/x/web-interface/view", {"bvid": bvid})
        pages = (data or {}).get("pages") or []
        first = pages[0] if pages else {}
        owner = (data or {}).get("owner") or {}
        return {
            "bvid": str((data or {}).get("bvid") or bvid),
            "aid": int((data or {}).get("aid") or 0),
            "cid": int(first.get("cid") or (data or {}).get("cid") or 0),
            "title": str((data or {}).get("title") or bvid),
            "desc_text": str((data or {}).get("desc") or ""),
            "duration_s": int(first.get("duration") or (data or {}).get("duration") or 0),
            "cover_url": str((data or {}).get("pic") or ""),
            "zone_rid": int((data or {}).get("tid") or 0),
            "zone_name": str((data or {}).get("tname") or ""),
            "owner_mid": str(owner.get("mid") or ""),
            "owner_name": str(owner.get("name") or ""),
            "pubdate": int((data or {}).get("pubdate") or 0),
        }

    async def danmaku(self, cid: int) -> list[str]:
        url = f"https://{DANMAKU_HOST}/{cid}.xml"
        resp = await self._safe_get(url)
        if resp.status_code >= 400:
            raise BiliError(f"获取弹幕失败 HTTP {resp.status_code}", code=resp.status_code, endpoint=url)
        xml_text = decompress_danmaku(resp.content)
        return parse_danmaku_xml(xml_text)

    async def comments(self, aid: int, *, pages: int = 3, page_size: int = 20) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pn in range(1, pages + 1):
            data = await self._json(
                "/x/v2/reply",
                {"type": 1, "oid": aid, "sort": 2, "ps": page_size, "pn": pn},
            )
            replies = (data or {}).get("replies") or []
            if not replies:
                break
            for r in replies:
                member = r.get("member") or {}
                content = r.get("content") or {}
                msg = str(content.get("message") or "").strip()
                if msg:
                    out.append({
                        "user": str(member.get("uname") or "匿名"),
                        "text": msg,
                        "like": int(r.get("like") or 0),
                    })
        return out

    async def audio_url(self, bvid: str, cid: int) -> dict[str, Any]:
        """获取 DASH 音轨直链（fnval=16 + platform=pc，30280 音质优先）。"""
        params = {"bvid": bvid, "cid": cid, "fnval": 16, "fnver": 0, "fourk": 0, "platform": "pc"}
        try:
            data = await self._json("/x/player/wbi/playurl", params, sign=bool(self._sessdata))
        except Exception:
            data = await self._json("/x/player/playurl", params, sign=False)

        dash = (data or {}).get("dash") or {}
        audios = dash.get("audio") or []
        if not audios:
            raise BiliError("未找到可用的 DASH 音轨直链", endpoint="/x/player/wbi/playurl")

        # 优先 30280，其次按 bandwidth 降序
        audios_sorted = sorted(
            audios,
            key=lambda a: (1 if int(a.get("id") or 0) == 30280 else 0, int(a.get("bandwidth") or 0)),
            reverse=True,
        )
        chosen = audios_sorted[0]
        url = str(chosen.get("baseUrl") or chosen.get("base_url") or "")
        if not url:
            raise BiliError("DASH 音轨条目缺少 baseUrl", endpoint="/x/player/wbi/playurl")

        cdn_host = (urllib.parse.urlparse(url).hostname or "").lower()
        if cdn_host:
            self._allowed_cdn_hosts.add(cdn_host)
        return {
            "url": url,
            "id": int(chosen.get("id") or 0),
            "mime": str(chosen.get("mimeType") or chosen.get("mime_type") or "audio/mp4"),
        }

    async def download_audio(self, url: str, dest: Path, *, bvid: str = "") -> Path:
        referer = f"https://www.bilibili.com/video/{bvid}/" if bvid else "https://www.bilibili.com/"
        resp = await self._safe_get(url, extra_headers={"Referer": referer}, timeout=120.0)
        if resp.status_code >= 400:
            raise BiliError(f"下载音轨失败 HTTP {resp.status_code}", code=resp.status_code, endpoint=url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return dest


def _to_brief(raw: dict[str, Any]) -> dict[str, Any]:
    owner = raw.get("owner") or {}
    dur = raw.get("duration") or raw.get("length") or 0
    if isinstance(dur, str) and ":" in dur:
        parts = [int(p) for p in dur.split(":") if p.isdigit()]
        dur_s = sum(p * (60 ** i) for i, p in enumerate(reversed(parts)))
    else:
        dur_s = int(dur or 0)
    return {
        "bvid": str(raw.get("bvid") or ""),
        "title": str(raw.get("title") or ""),
        "owner_mid": str(owner.get("mid") or raw.get("mid") or ""),
        "owner_name": str(owner.get("name") or raw.get("author") or ""),
        "duration_s": dur_s,
        "tname": str(raw.get("tname") or ""),
        "pubdate": int(raw.get("pubdate") or raw.get("created") or 0),
    }
