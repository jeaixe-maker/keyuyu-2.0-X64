"""统一配置加载与安全脱敏管理。

所有相对路径均相对于 KEYUYU_HOME（默认为项目根目录），零硬编码绝对路径。
敏感字段（B 站 Cookie、可选 API Key）仅存放在本机 config/keyuyu.local.toml（权限 0600），
接口对外只暴露 *_configured 布尔标记，且更新时留空字段不会抹掉已存密钥。
"""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

import tomli_w

SECRET_PATHS: tuple[tuple[str, str], ...] = (
    ("llm", "openai_api_key"),
    ("bilibili", "sessdata"),
    ("bilibili", "bili_jct"),
    ("bilibili", "buvid3"),
    ("asr", "api_key"),
)


def resolve_home(home: str | Path | None = None) -> Path:
    if home is not None:
        return Path(home).expanduser().resolve()
    env = os.environ.get("KEYUYU_HOME", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    # hub/keyuyu_hub/config.py -> 项目根目录
    return Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class ConfigManager:
    """加载、合并、保存并脱敏输出 TOML 配置。"""

    def __init__(self, home: str | Path | None = None) -> None:
        self.home = resolve_home(home)
        self.example_path = self.home / "config" / "keyuyu.example.toml"
        self.local_path = self.home / "config" / "keyuyu.local.toml"
        self._data: dict[str, Any] = {}
        self.reload()

    def reload(self) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if self.example_path.is_file():
            with self.example_path.open("rb") as f:
                base = tomllib.load(f)
        local: dict[str, Any] = {}
        if self.local_path.is_file():
            with self.local_path.open("rb") as f:
                local = tomllib.load(f)
        self._data = _deep_merge(base, local)
        return self._data

    @property
    def raw(self) -> dict[str, Any]:
        return self._data

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self._data.get(section, {}).get(key, default)

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs).expanduser()
        if p.is_absolute():
            return p
        return (self.home / p).resolve()

    @property
    def data_dir(self) -> Path:
        p = self.resolve_path(self.get("hub", "data_dir", "data"))
        p.mkdir(parents=True, exist_ok=True)
        (p / "audio").mkdir(parents=True, exist_ok=True)
        (p / "tmp").mkdir(parents=True, exist_ok=True)
        (p / "logs").mkdir(parents=True, exist_ok=True)
        return p

    @property
    def assets_dir(self) -> Path:
        return self.resolve_path(self.get("hub", "assets_dir", "assets"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "keyuyu.db"

    def masked(self) -> dict[str, Any]:
        """返回供前端 / API 使用的脱敏配置：明文密钥与 Cookie 绝不回传。"""
        out = copy.deepcopy(self._data)
        for sec, key in SECRET_PATHS:
            if sec in out and isinstance(out[sec], dict):
                val = str(out[sec].get(key, "") or "")
                out[sec][f"{key}_configured"] = bool(val.strip())
                out[sec][key] = ""
        return out

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """更新配置并写入 config/keyuyu.local.toml（权限 0600）。
        契约：密码/Cookie 字段留空视为「不修改」，绝不抹除已保存的密钥。
        """
        cleaned = copy.deepcopy(patch)
        for sec, key in SECRET_PATHS:
            if sec in cleaned and isinstance(cleaned[sec], dict):
                cleaned[sec].pop(f"{key}_configured", None)
                if key in cleaned[sec]:
                    val = cleaned[sec][key]
                    if val is None or (isinstance(val, str) and val.strip() == ""):
                        del cleaned[sec][key]

        existing_local: dict[str, Any] = {}
        if self.local_path.is_file():
            with self.local_path.open("rb") as f:
                existing_local = tomllib.load(f)

        merged_local = _deep_merge(existing_local, cleaned)
        self.local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.local_path.with_suffix(".toml.tmp")
        with tmp_path.open("wb") as f:
            tomli_w.dump(merged_local, f)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self.local_path)
        self.reload()
        return self.masked()
