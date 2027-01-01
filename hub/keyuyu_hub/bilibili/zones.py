"""B 站实测分区表：15 个父分区 + 9 个实测子分区。

契约：B 站 newlist 接口仅对父分区返回列表；子分区需拉取对应父分区列表，
再按条目的 `tname` 精确过滤（最多翻 3 页，仍空则回退父分区并记告警）。
"""
from __future__ import annotations

from dataclasses import dataclass

PARENT_ZONES: tuple[dict[str, int | str], ...] = (
    {"rid": 4, "name": "游戏"},
    {"rid": 36, "name": "知识"},
    {"rid": 188, "name": "科技"},
    {"rid": 160, "name": "生活"},
    {"rid": 5, "name": "娱乐"},
    {"rid": 181, "name": "影视"},
    {"rid": 202, "name": "资讯"},
    {"rid": 119, "name": "鬼畜"},
    {"rid": 129, "name": "舞蹈"},
    {"rid": 155, "name": "时尚"},
    {"rid": 1, "name": "动画"},
    {"rid": 3, "name": "音乐"},
    {"rid": 13, "name": "番剧"},
    {"rid": 11, "name": "电视剧"},
    {"rid": 167, "name": "国创"},
)

CHILD_ZONES: tuple[dict[str, int | str], ...] = (
    {"rid": 17, "name": "单机游戏", "parent": 4},
    {"rid": 171, "name": "电子竞技", "parent": 4},
    {"rid": 172, "name": "手机游戏", "parent": 4},
    {"rid": 65, "name": "网络游戏", "parent": 4},
    {"rid": 230, "name": "科学科普", "parent": 36},
    {"rid": 207, "name": "财经商业", "parent": 36},
    {"rid": 95, "name": "数码", "parent": 188},
    {"rid": 21, "name": "日常", "parent": 160},
    {"rid": 201, "name": "热点", "parent": 202},
)

ZONE_PRESETS: tuple[dict[str, int | str], ...] = CHILD_ZONES + PARENT_ZONES

_PARENT_MAP = {int(z["rid"]): str(z["name"]) for z in PARENT_ZONES}
_CHILD_MAP = {int(z["rid"]): (str(z["name"]), int(z["parent"])) for z in CHILD_ZONES}


@dataclass(frozen=True)
class ResolvedZone:
    fetch_rid: int
    label: str
    child_name: str | None = None


def is_parent_zone(rid: int) -> bool:
    return int(rid) in _PARENT_MAP


def zone_name(rid: int) -> str:
    r = int(rid)
    if r in _PARENT_MAP:
        return _PARENT_MAP[r]
    if r in _CHILD_MAP:
        return _CHILD_MAP[r][0]
    return f"分区 {r}"


def resolve_zone(rid: int) -> ResolvedZone:
    """将订阅的 rid 解析为实际请求的父分区号与可选的精确 tname 过滤名。"""
    r = int(rid)
    if r in _PARENT_MAP:
        return ResolvedZone(fetch_rid=r, label=_PARENT_MAP[r])
    if r in _CHILD_MAP:
        name, parent = _CHILD_MAP[r]
        return ResolvedZone(fetch_rid=parent, label=name, child_name=name)
    allowed = "、".join(f"{z['name']} {z['rid']}" for z in PARENT_ZONES)
    raise ValueError(
        f"分区 {r} 不在内置实测分区表里：B 站只给父分区提供「最新」列表。"
        f"请从预设芯片选择，或使用 15 个父分区号之一（{allowed}）。"
    )
