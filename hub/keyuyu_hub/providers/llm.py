"""LLM Provider 抽象：优先复用 DeepSeek Harness 已登录模型，支持 OpenAI 兼容网关回退。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from ..config import ConfigManager
from ..event_bus import DshBridge
from .base import ProviderHealth

log = logging.getLogger("keyuyu.llm")


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str


class LLMProvider:
    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        disable_reasoning: bool = True,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> LLMResult:
        raise NotImplementedError

    async def health(self) -> ProviderHealth:
        raise NotImplementedError


class HybridLLMProvider(LLMProvider):
    """按配置自动调度 DSH 桥接与 OpenAI-compat 网关。"""

    def __init__(self, config: ConfigManager, dsh_bridge: DshBridge) -> None:
        self.config = config
        self.dsh_bridge = dsh_bridge

    def _has_openai(self) -> bool:
        base = str(self.config.get("llm", "openai_base_url", "") or "").strip()
        key = str(self.config.get("llm", "openai_api_key", "") or "").strip()
        return bool(base and key)

    async def _complete_via_dsh(
        self,
        system: str,
        user: str,
        max_tokens: int,
        disable_reasoning: bool,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> LLMResult:
        timeout = float(self.config.get("llm", "timeout_sec", 180))
        params: dict[str, Any] = {
            "system": system,
            "user": user,
            "maxTokens": max_tokens,
            "disableReasoning": disable_reasoning,
        }
        if image_b64:
            params["imageBase64"] = image_b64
            params["imageMime"] = image_mime
        res = await self.dsh_bridge.rpc("llm.complete", params, timeout=timeout)
        text = str((res or {}).get("text", "")).strip()
        if not text:
            raise RuntimeError("DeepSeek Harness 返回了空文本")
        return LLMResult(
            text=text,
            model=str((res or {}).get("model", "dsh")),
            provider=str((res or {}).get("provider", "dsh_bridge")),
        )

    async def _complete_via_openai(
        self,
        system: str,
        user: str,
        max_tokens: int,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> LLMResult:
        base = str(self.config.get("llm", "openai_base_url", "") or "").rstrip("/")
        key = str(self.config.get("llm", "openai_api_key", "") or "").strip()
        model = str(self.config.get("llm", "openai_model", "deepseek-chat") or "deepseek-chat").strip()
        timeout = float(self.config.get("llm", "timeout_sec", 180))
        if not base or not key:
            raise RuntimeError("未配置 OpenAI 兼容网关地址或 API Key")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        user_content: Any = user
        if image_b64:
            user_content = [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image_b64}"}},
            ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.4,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"OpenAI 网关返回 HTTP {resp.status_code}: {resp.text[:240]}")
        data = resp.json()
        choices = data.get("choices") or []
        text = str((choices[0].get("message") or {}).get("content", "")).strip() if choices else ""
        if not text:
            raise RuntimeError("OpenAI 网关返回了空正文")
        return LLMResult(text=text, model=model, provider="openai_compat")

    async def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        disable_reasoning: bool = True,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> LLMResult:
        tokens = int(max_tokens or self.config.get("llm", "max_tokens", 2500))
        primary = str(self.config.get("llm", "provider", "dsh_bridge") or "dsh_bridge")

        if primary == "dsh_bridge":
            if self.dsh_bridge.connected:
                try:
                    return await self._complete_via_dsh(system, user, tokens, disable_reasoning, image_b64, image_mime)
                except Exception as exc:
                    if self._has_openai():
                        log.warning("DSH 桥接调用失败，回退至 OpenAI 兼容网关: %s", exc)
                        return await self._complete_via_openai(system, user, tokens, image_b64, image_mime)
                    raise
            if self._has_openai():
                return await self._complete_via_openai(system, user, tokens, image_b64, image_mime)
            raise RuntimeError("DeepSeek Harness 尚未连接，且未配置备用 OpenAI 兼容网关")

        # primary == openai_compat
        if self._has_openai():
            try:
                return await self._complete_via_openai(system, user, tokens, image_b64, image_mime)
            except Exception as exc:
                if self.dsh_bridge.connected:
                    log.warning("OpenAI 网关调用失败，回退至 DSH 桥接: %s", exc)
                    return await self._complete_via_dsh(system, user, tokens, disable_reasoning, image_b64, image_mime)
                raise
        if self.dsh_bridge.connected:
            return await self._complete_via_dsh(system, user, tokens, disable_reasoning, image_b64, image_mime)
        raise RuntimeError("未配置 OpenAI 兼容网关，且 DeepSeek Harness 未连接")

    async def complete_stream(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        disable_reasoning: bool = True,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> AsyncIterator[str]:
        """流式产出 LLM 文本增量（优先走 DSH WebSocket 流式通道，不可用时无缝回退整段返回）。"""
        tokens = int(max_tokens or self.config.get("llm", "max_tokens", 2500))
        primary = str(self.config.get("llm", "provider", "dsh_bridge") or "dsh_bridge")
        timeout = float(self.config.get("llm", "timeout_sec", 180))

        if primary == "dsh_bridge" and self.dsh_bridge.connected:
            params: dict[str, Any] = {
                "system": system,
                "user": user,
                "maxTokens": tokens,
                "disableReasoning": disable_reasoning,
            }
            if image_b64:
                params["imageBase64"] = image_b64
                params["imageMime"] = image_mime
            yielded = False
            try:
                async for delta in self.dsh_bridge.rpc_stream("llm.complete", params, timeout=timeout):
                    yielded = True
                    yield delta
                return
            except Exception as exc:
                if not yielded and self._has_openai():
                    log.warning("DSH 流式桥接失败，回退 OpenAI 兼容网关: %s", exc)
                    res = await self._complete_via_openai(system, user, tokens, image_b64, image_mime)
                    yield res.text
                    return
                raise

        res = await self.complete(
            system,
            user,
            max_tokens=tokens,
            disable_reasoning=disable_reasoning,
            image_b64=image_b64,
            image_mime=image_mime,
        )
        if res.text:
            yield res.text

    async def health(self) -> ProviderHealth:
        primary = str(self.config.get("llm", "provider", "dsh_bridge"))
        dsh_ok = self.dsh_bridge.connected
        oai_ok = self._has_openai()
        if dsh_ok:
            return ProviderHealth(
                name="llm",
                ok=True,
                degraded=False,
                detail="已通过 DeepSeek Harness 桥接复用登录模型",
                meta={"primary": primary, "dsh_connected": True, "openai_fallback": oai_ok},
            )
        if oai_ok:
            return ProviderHealth(
                name="llm",
                ok=True,
                degraded=(primary == "dsh_bridge"),
                detail="DSH 未连接，当前使用 OpenAI 兼容网关回退",
                meta={"primary": primary, "dsh_connected": False, "openai_fallback": True},
            )
        return ProviderHealth(
            name="llm",
            ok=False,
            degraded=True,
            detail="DSH 未连接且未配置备用网关（启动 DSH 即可自动恢复）",
            meta={"primary": primary, "dsh_connected": False, "openai_fallback": False},
        )
