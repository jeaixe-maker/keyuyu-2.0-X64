"""B 站严格只读红线 + 密钥脱敏契约自动化测试。

任何违背 GET-only、白名单路径、bili_jct 绝不出本机的修改都会让本测试立即变红。
"""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
import pytest

from keyuyu_hub.bilibili.client import (
    API_HOST,
    DANMAKU_HOST,
    READ_PATH_WHITELIST,
    BiliClient,
    ReadOnlyViolationError,
)
from keyuyu_hub.config import ConfigManager


def _make_mock_get(seen: list[dict[str, Any]]):
    async def mock_get(url: str, headers: dict[str, str], timeout: float) -> httpx.Response:
        seen.append({"method": "GET", "url": url, "headers": dict(headers)})
        parsed = urllib.parse.urlparse(url)
        if parsed.hostname == DANMAKU_HOST:
            return httpx.Response(200, content=b'<i><d p="1">hello</d></i>')
        if parsed.path == "/x/web-interface/nav":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "isLogin": True,
                        "uname": "tester",
                        "wbi_img": {
                            "img_url": "https://x/" + "a" * 32 + ".png",
                            "sub_url": "https://x/" + "b" * 32 + ".png",
                        },
                    },
                },
            )
        if parsed.path == "/x/web-interface/newlist":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "archives": [
                            {
                                "bvid": "BV1xx411c7mD",
                                "title": "测试视频",
                                "tname": "单机游戏",
                                "duration": 180,
                                "owner": {"mid": 1, "name": "UP主"},
                            }
                        ]
                    },
                },
            )
        if parsed.path == "/x/web-interface/view":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "bvid": "BV1xx411c7mD",
                        "aid": 123,
                        "cid": 456,
                        "title": "测试视频",
                        "desc": "简介",
                        "duration": 180,
                        "owner": {"mid": 1, "name": "UP主"},
                        "pages": [{"cid": 456, "duration": 180}],
                    },
                },
            )
        if parsed.path == "/x/v2/reply":
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "replies": [
                            {"member": {"uname": "评论员"}, "content": {"message": "很干货"}, "like": 42}
                        ]
                    },
                },
            )
        if "playurl" in parsed.path:
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "dash": {
                            "audio": [
                                {"id": 30280, "baseUrl": "https://upos.bili.example/a.m4s", "bandwidth": 128000}
                            ]
                        }
                    },
                },
            )
        if url == "https://upos.bili.example/a.m4s":
            return httpx.Response(200, content=b"FAKE_M4S_BYTES" * 64)
        return httpx.Response(200, json={"code": 0, "data": {}})

    return mock_get


@pytest.mark.asyncio
async def test_bili_strict_read_only_and_zero_csrf(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    secret_jct = "csrf-token-must-never-leave-local"
    client = BiliClient(
        sessdata="sess-val",
        bili_jct=secret_jct,
        buvid3="buvid-val",
        request_interval_ms=0,
        http_get=_make_mock_get(seen),
    )

    videos, _ = await client.zone_videos(17, limit=2)
    assert len(videos) == 1
    detail = await client.view("BV1xx411c7mD")
    dm = await client.danmaku(detail["cid"])
    assert dm == ["hello"]
    cm = await client.comments(detail["aid"], pages=1)
    assert len(cm) == 1
    src = await client.audio_url(detail["bvid"], detail["cid"])
    await client.download_audio(src["url"], tmp_path / "audio.m4s", bvid=detail["bvid"])

    assert len(seen) >= 6
    cdn_host = urllib.parse.urlparse(src["url"]).hostname
    for req in seen:
        assert req["method"] == "GET"
        parsed = urllib.parse.urlparse(req["url"])
        assert parsed.hostname in {API_HOST, DANMAKU_HOST, cdn_host}
        if parsed.hostname == API_HOST:
            assert parsed.path in READ_PATH_WHITELIST
        assert "csrf" not in req["url"].lower()
        assert secret_jct not in req["url"]
        assert secret_jct not in json.dumps(req["headers"])
        assert "bili_jct" not in json.dumps(req["headers"]).lower()


@pytest.mark.asyncio
async def test_bili_blocks_write_paths_and_unknown_hosts():
    client = BiliClient(bili_jct="secret-jct", request_interval_ms=0)
    with pytest.raises(ReadOnlyViolationError):
        await client._safe_get("https://api.bilibili.com/x/v2/reply/add?oid=1")
    with pytest.raises(ReadOnlyViolationError):
        await client._safe_get("https://api.bilibili.com/x/web-interface/view?bvid=BV1xx&csrf=abc")
    with pytest.raises(ReadOnlyViolationError):
        await client._safe_get("https://evil.example.com/steal")


def test_config_secrets_masked_and_blank_preserves(tmp_path: Path):
    (tmp_path / "config").mkdir(parents=True)
    (tmp_path / "config" / "keyuyu.example.toml").write_text(
        '[bilibili]\nsessdata = ""\nbili_jct = ""\nbuvid3 = ""\n[llm]\nopenai_api_key = ""\n',
        encoding="utf-8",
    )
    cfg = ConfigManager(home=tmp_path)
    cfg.update({"bilibili": {"sessdata": "S1", "bili_jct": "J1"}, "llm": {"openai_api_key": "K1"}})

    masked = cfg.masked()
    assert masked["bilibili"]["sessdata"] == ""
    assert masked["bilibili"]["sessdata_configured"] is True
    assert masked["bilibili"]["bili_jct"] == ""
    assert masked["bilibili"]["bili_jct_configured"] is True
    assert masked["llm"]["openai_api_key"] == ""
    assert masked["llm"]["openai_api_key_configured"] is True

    # 留空字段不能覆盖已有值
    cfg.update({"bilibili": {"sessdata": "", "buvid3": "B1"}, "llm": {"openai_api_key": "   "}})
    assert cfg.get("bilibili", "sessdata") == "S1"
    assert cfg.get("bilibili", "bili_jct") == "J1"
    assert cfg.get("bilibili", "buvid3") == "B1"
    assert cfg.get("llm", "openai_api_key") == "K1"
