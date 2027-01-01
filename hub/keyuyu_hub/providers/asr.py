"""本地 ASR Provider 抽象：默认对接本机 Tesla T10 Paraformer 服务（不出本机）。"""
from __future__ import annotations

import logging
from pathlib import Path

import httpx

from ..config import ConfigManager
from .base import ProviderHealth

log = logging.getLogger("keyuyu.asr")


class LocalASRProvider:
    """调用本地 OpenAI 兼容 `/audio/transcriptions` 接口（Paraformer-large + VAD + 标点）。"""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config

    def _endpoint(self) -> str:
        return str(self.config.get("asr", "endpoint", "http://127.0.0.1:18791/v1") or "").rstrip("/")

    async def transcribe(self, wav_path: Path) -> str:
        provider = str(self.config.get("asr", "provider", "paraformer_local"))
        if provider == "disabled":
            raise RuntimeError("ASR 已在配置中禁用")
        endpoint = self._endpoint()
        if not endpoint:
            raise RuntimeError("未配置 ASR 接口地址")
        url = endpoint if endpoint.endswith("/audio/transcriptions") else f"{endpoint}/audio/transcriptions"
        timeout = float(self.config.get("asr", "timeout_sec", 600))
        api_key = str(self.config.get("asr", "api_key", "") or "").strip()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

        with wav_path.open("rb") as f:
            files = {"file": (wav_path.name, f, "audio/wav")}
            data = {"model": "paraformer-large", "language": "zh", "response_format": "json"}
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, headers=headers, files=files, data=data)

        if resp.status_code >= 400:
            raise RuntimeError(f"本地 ASR 服务返回 HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        text = str(payload.get("text", "")).strip()
        if not text:
            raise RuntimeError("ASR 返回了空转写文本")
        return text

    async def health(self) -> ProviderHealth:
        provider = str(self.config.get("asr", "provider", "paraformer_local"))
        if provider == "disabled":
            return ProviderHealth("asr", ok=True, degraded=True, detail="已在配置中禁用")
        endpoint = self._endpoint()
        base = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(f"{base}/health")
            if resp.status_code == 200:
                meta = resp.json() if "json" in resp.headers.get("content-type", "") else {}
                return ProviderHealth("asr", ok=True, degraded=False, detail="本地 Paraformer 就绪", meta=meta)
            return ProviderHealth("asr", ok=False, degraded=True, detail=f"HTTP {resp.status_code}")
        except Exception as exc:
            return ProviderHealth(
                "asr",
                ok=False,
                degraded=True,
                detail=f"本地 Paraformer 未启动（将自动降级为标题+简介+弹幕+评论总结）: {exc}",
            )
