"""Provider 通用健康状态模型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProviderHealth:
    name: str
    ok: bool
    degraded: bool = False
    detail: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "degraded": self.degraded,
            "detail": self.detail,
            "meta": self.meta,
        }
