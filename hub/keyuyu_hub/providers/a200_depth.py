"""华捷艾米（HJIMI）A200 红外结构光 3D 深度与「隔空触控屏」手势引擎。

核心能力：
1. **3D 隔空触控手势（把非触摸竖屏副屏变成空气触控屏）**：
   - **抬手前推（`air_push`）**：手掌在空气层快速前推 ≥ 7.5 cm → 一键静音 / 暂停语音与日报播报；
   - **隔空左滑 / 右滑（`air_swipe_left` / `air_swipe_right`）**：空气中左右挥手 → 切换今日 B 站日报/视频总结（无视频时切免打扰/快轨）；
   - **上方悬停轻晃（`air_pat`）**：手在屏幕上方来回轻晃 → 隔空摸头（刻鱼鱼微羞反应 + 紫光灯效 + 好感提升）；
   - **稳停轻戳（`air_poke`）**：手掌伸到 18~32 cm 稳停 0.5s → 隔空拍一拍（优先播报待播日报或零延迟应答）；
   - **实时 3D 空气光标（`vision.air_hand`）**：手进入 18~39 cm 空气层时实时把 `(x, y, z_mm)` 推给副屏显示紫光光晕并吸引刻鱼鱼目光；
2. **自适应静态杂物屏蔽**：自动学习并屏蔽桌沿/显示器支架等静止近处遮挡物（>3s 不动），避免任何误触；
3. **全黑关灯夜视在场 + 毫米级护眼测距**：不依赖室内灯光，精确量出距离（cm），`< 44 cm` 贴屏提醒；
4. **独立子进程隔离 + 权限自动热恢复**：不拖垮主进程，装完 udev 规则 3 秒内自动点亮。
"""
from __future__ import annotations

import glob
import logging
import os
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger("keyuyu.a200_depth")

_MAGIC = 0x44494D49  # "IMID"


def find_a200_usb_devnode(vid: str = "2dbb", pid: str | tuple[str, ...] | None = None) -> tuple[str, bool]:
    """扫描 `/sys/bus/usb/devices` 找到华捷艾米 A200 3D 传感器（如 2dbb:0304 / 2dbb:0306 / 2dbb:03xx）的设备节点与读写权限。"""
    for idv_path in sorted(glob.glob("/sys/bus/usb/devices/*/idVendor")):
        dev_dir = Path(idv_path).parent
        try:
            v = (dev_dir / "idVendor").read_text(encoding="utf-8").strip().lower()
            p = (dev_dir / "idProduct").read_text(encoding="utf-8").strip().lower()
            if v != vid:
                continue
            if isinstance(pid, str) and pid:
                if p != pid.lower():
                    continue
            elif isinstance(pid, (tuple, list, set)):
                if p not in {x.lower() for x in pid}:
                    continue
            else:
                # 兼容不同批次 A200 3D 深度传感器（如 0304 / 0306 及其他 03xx，排除 02xx 普通 RGB 摄像头）
                prod = ""
                try:
                    prod = (dev_dir / "product").read_text(encoding="utf-8", errors="ignore").lower()
                except Exception:
                    pass
                if not (p.startswith("03") or "3d" in prod or "depth" in prod):
                    continue
            busnum = int((dev_dir / "busnum").read_text(encoding="utf-8").strip())
            devnum = int((dev_dir / "devnum").read_text(encoding="utf-8").strip())
            node = f"/dev/bus/usb/{busnum:03d}/{devnum:03d}"
            writable = os.access(node, os.R_OK | os.W_OK)
            return node, writable
        except Exception:
            continue
    return "", False


@dataclass
class Hand3D:
    active: bool = False
    x: float = 0.0          # -1.0 (left) .. +1.0 (right)
    y: float = 0.0          # -1.0 (top)  .. +1.0 (bottom)
    z_mm: int = 0           # median distance of hand blob in mm
    area_ratio: float = 0.0
    px_x: int = 0           # pixel x in full frame (for heatmap overlay)
    px_y: int = 0           # pixel y in full frame


class StaticClutterFilter:
    """轻量 60×60 静态近处遮挡物屏蔽器（自动过滤静止超过 3 秒的桌沿/显示器支架，且不误屏蔽静坐人体）。"""

    def __init__(self, grid: int = 60, static_frames: int = 36) -> None:
        self.grid = grid
        self.static_frames = static_frames
        self._prev: np.ndarray | None = None
        self._age: np.ndarray | None = None

    def update_and_mask(self, roi: np.ndarray) -> np.ndarray:
        """返回与 `roi` 同尺寸的布尔掩码，True 表示该像素属于静止近景杂物（180~850mm），应从手势层剔除。"""
        h, w = roi.shape[:2]
        ys = np.linspace(0, h - 1, self.grid).astype(np.int32)
        xs = np.linspace(0, w - 1, self.grid).astype(np.int32)
        small = roi[np.ix_(ys, xs)].astype(np.int32)

        near = (small >= 180) & (small <= 850)
        if self._prev is None or self._age is None:
            self._prev = small
            self._age = np.zeros((self.grid, self.grid), dtype=np.int16)
            return np.zeros((h, w), dtype=bool)

        still = near & (np.abs(small - self._prev) <= 28)
        self._age = np.where(still, np.minimum(self._age + 1, self.static_frames + 30), np.maximum(self._age - 3, 0))
        self._prev = small

        static_small = self._age >= self.static_frames
        if not np.any(static_small):
            return np.zeros((h, w), dtype=bool)

        # 对静态杂物做 1 格 3×3 膨胀，彻底吞掉桌沿/支架的边缘抖动像素
        dilated = static_small.copy()
        dilated[1:, :] |= static_small[:-1, :]
        dilated[:-1, :] |= static_small[1:, :]
        dilated[:, 1:] |= static_small[:, :-1]
        dilated[:, :-1] |= static_small[:, 1:]

        # 最近邻上采样回 ROI 尺寸（极快，零 OpenCV 依赖）
        yi = np.minimum((np.arange(h) * self.grid) // max(1, h), self.grid - 1)
        xi = np.minimum((np.arange(w) * self.grid) // max(1, w), self.grid - 1)
        return dilated[np.ix_(yi, xi)]


class AirGestureTracker:
    """基于 3D 手掌质心轨迹 (t, x, y, z_mm) 的隔空触控状态机。"""

    def __init__(self, *, enable_push: bool = False) -> None:
        self.enable_push: bool = bool(enable_push)
        self._trail: deque[tuple[float, float, float, int]] = deque(maxlen=48)
        self._last_fire_at: float = 0.0
        self._cooldowns: dict[str, float] = {}
        self._hover_fired_poke: bool = False
        self._last_seen_at: float = 0.0
        self.last_gesture: str = ""
        self.last_gesture_at: float = 0.0

    def reset_trail(self) -> None:
        self._trail.clear()
        self._hover_fired_poke = False

    def _can_fire(self, kind: str, now: float, min_cd: float) -> bool:
        if (now - self._last_fire_at) < 0.95:
            return False
        if (now - self._cooldowns.get(kind, 0.0)) < min_cd:
            return False
        return True

    def _commit(self, kind: str, now: float) -> str:
        self._last_fire_at = now
        self._cooldowns[kind] = now
        self.last_gesture = kind
        self.last_gesture_at = now
        self._trail.clear()
        if kind == "air_poke":
            self._hover_fired_poke = True
        return kind

    def update(self, hand: Hand3D, now: float | None = None, body_mm: int = 0) -> str:
        """输入当前帧 3D 手掌状态（支持随入座距离自适应 18~82cm 交互层），命中手势时返回手势名。"""
        ts = time.monotonic() if now is None else now
        if not hand.active:
            if (ts - self._last_seen_at) > 0.35:
                self.reset_trail()
            return ""

        self._last_seen_at = ts
        self._trail.append((ts, hand.x, hand.y, hand.z_mm))
        # 只保留最近 1.15 秒轨迹
        while self._trail and (ts - self._trail[0][0]) > 1.15:
            self._trail.popleft()

        if len(self._trail) < 3:
            return ""

        push_max_z = min(680, max(285, body_mm - 240)) if body_mm >= 550 else 285
        poke_max_z = min(720, max(325, body_mm - 220)) if body_mm >= 550 else 325

        # 1. 可选：抬手向前一推（air_push，默认关闭，避免抬手挥手切歌时误触静音/暂停音乐）
        if self.enable_push and hand.z_mm <= push_max_z and self._can_fire("air_push", ts, 1.8):
            for t0, x0, y0, z0 in self._trail:
                dt = ts - t0
                if 0.12 <= dt <= 0.60:
                    dz = z0 - hand.z_mm  # >0 表示向镜头靠近
                    dx = abs(hand.x - x0)
                    dy = abs(hand.y - y0)
                    if dz >= 75 and dx < 0.38 and dy < 0.38:
                        return self._commit("air_push", ts)

        # 2. 隔空摸头（air_pat 优先于挥手：手在中上半区轻晃往返 >=0.44s 带至少 1 次折返即可摸头，适配机箱顶置俯拍）
        recent_pat = [p for p in self._trail if (ts - p[0]) <= 1.10]
        if len(recent_pat) >= 4 and (recent_pat[-1][0] - recent_pat[0][0]) >= 0.44:
            ys = [p[2] for p in recent_pat]
            xs = [p[1] for p in recent_pat]
            if max(ys) <= 0.24 and (sum(ys) / len(ys)) <= 0.05:
                path_x = 0.0
                reversals = 0
                prev_dir = 0
                for i in range(1, len(xs)):
                    step = xs[i] - xs[i - 1]
                    path_x += abs(step)
                    if abs(step) >= 0.03:
                        cur_dir = 1 if step > 0 else -1
                        if prev_dir != 0 and cur_dir != prev_dir:
                            reversals += 1
                        prev_dir = cur_dir
                span_x = max(xs) - min(xs)
                if path_x >= 0.24 and span_x >= 0.09 and reversals >= 1 and self._can_fire("air_pat", ts, 3.8):
                    return self._commit("air_pat", ts)

        # 3. 隔空左滑 / 右滑（air_swipe_left / air_swipe_right → 切歌 / 切日报）
        # - 上方摸头区（y < -0.15）提高挥手门槛至 0.56，防止抬高摸头时第一下横向就被抢判成挥手；
        # - 平举正常区（y >= -0.15）：远距（>45cm）用 0.30，近距用 0.38，一挥就灵；过滤底部边缘杂波(y>0.72)
        if hand.y <= 0.72:
            if hand.y < -0.15:
                min_swipe_dx = 0.56
            else:
                min_swipe_dx = 0.30 if hand.z_mm > 450 else 0.38
            for t0, x0, y0, z0 in self._trail:
                dt = ts - t0
                if 0.10 <= dt <= 0.90:
                    dx = hand.x - x0
                    dy = hand.y - y0
                    dz = abs(hand.z_mm - z0)
                    if abs(dx) >= min_swipe_dx and abs(dx) >= abs(dy) * 1.45 and dz < 165:
                        kind = "air_swipe_right" if dx > 0 else "air_swipe_left"
                        if self._can_fire(kind, ts, 1.4):
                            return self._commit(kind, ts)

        # 4. 隔空稳停拍一拍（air_poke：在上方摸头区需更稳停 >=0.68s 避免刚举手准备摸头就被抢跑）
        if not self._hover_fired_poke and hand.z_mm <= poke_max_z:
            need_hold_s = 0.68 if hand.y <= -0.12 else 0.46
            max_jitter = 0.10 if hand.y <= -0.12 else 0.16
            recent_hold = [p for p in self._trail if (ts - p[0]) <= max(0.75, need_hold_s + 0.15)]
            if len(recent_hold) >= 4 and (recent_hold[-1][0] - recent_hold[0][0]) >= need_hold_s:
                xs = [p[1] for p in recent_hold]
                ys = [p[2] for p in recent_hold]
                zs = [p[3] for p in recent_hold]
                if (max(xs) - min(xs)) < max_jitter and (max(ys) - min(ys)) < max_jitter and (max(zs) - min(zs)) < 55:
                    if self._can_fire("air_poke", ts, 4.0):
                        return self._commit("air_poke", ts)

        return ""


class NapDetector:
    """基于红外结构光前景高度骤降 + 持续静止的「趴桌打盹自动护眠」状态机。"""

    def __init__(self, nap_sec: float = 90.0) -> None:
        self.nap_sec = float(nap_sec)
        self.baseline_y: float = -0.05
        self.napping: bool = False
        self._still_since: float = 0.0
        self._wake_streak: int = 0
        self._prev_small: np.ndarray | None = None

    def update(self, roi: np.ndarray, *, present: bool, fg_y_norm: float, now: float | None = None) -> str:
        """返回 'nap_started' | 'nap_ended' | ''。"""
        ts = time.monotonic() if now is None else now
        h, w = roi.shape[:2]
        ys = np.linspace(0, max(0, h - 1), 32).astype(np.int32)
        xs = np.linspace(0, max(0, w - 1), 32).astype(np.int32)
        small = roi[np.ix_(ys, xs)].astype(np.int32)
        motion_mm = 0.0
        if self._prev_small is not None and self._prev_small.shape == small.shape:
            valid = (small >= 200) & (small <= 1500) & (self._prev_small >= 200) & (self._prev_small <= 1500)
            if np.any(valid):
                motion_mm = float(np.mean(np.abs(small[valid] - self._prev_small[valid])))
        self._prev_small = small

        if not present:
            self._still_since = 0.0
            if self.napping:
                self.napping = False
                return "nap_ended"
            return ""

        # 正常坐姿活动时平滑学习基准高度
        if not self.napping and fg_y_norm < 0.18 and motion_mm > 16.0:
            self.baseline_y = self.baseline_y * 0.94 + fg_y_norm * 0.06

        head_dropped = (fg_y_norm >= self.baseline_y + 0.15) or (fg_y_norm >= 0.24)
        is_still = motion_mm < 15.0

        if not self.napping:
            if head_dropped and is_still:
                if self._still_since == 0.0:
                    self._still_since = ts
                elif (ts - self._still_since) >= self.nap_sec:
                    self.napping = True
                    self._wake_streak = 0
                    return "nap_started"
            else:
                self._still_since = 0.0
        else:
            if (not head_dropped) or motion_mm > 34.0:
                self._wake_streak += 1
                if self._wake_streak >= 3:
                    self.napping = False
                    self._still_since = 0.0
                    self._wake_streak = 0
                    return "nap_ended"
            else:
                self._wake_streak = 0
        return ""


def analyze_depth_frame(
    depth_mm: np.ndarray,
    *,
    mirror_x: bool = True,
    clutter_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """从原始 uint16 毫米深度图提取在场、精确距离、贴屏与 3D 空气层手掌坐标。"""
    h, w = depth_mm.shape[:2]
    # 交互 ROI（留出四周边沿，减少近景支架干扰）
    y1, y2 = int(h * 0.10), int(h * 0.90)
    x1, x2 = int(w * 0.10), int(w * 0.90)
    roi = depth_mm[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    total_px = max(1, roi.size)

    valid_roi = roi
    if clutter_mask is not None and clutter_mask.shape == roi.shape:
        hand_clean_mask = ~clutter_mask
        # 仅屏蔽 420mm 以内的近景桌沿杂物对人体在场的干扰，绝不误屏蔽静坐人体本身
        fg_clean_mask = (~clutter_mask) | (valid_roi > 420)
    else:
        hand_clean_mask = np.ones((rh, rw), dtype=bool)
        fg_clean_mask = hand_clean_mask

    # 有效桌前人体范围：200mm ~ 1850mm（兼容机箱顶置 A200 时 0.9~1.5m 正常坐姿）
    fg_mask = fg_clean_mask & (valid_roi >= 200) & (valid_roi <= 1850)
    fg_ratio = float(np.count_nonzero(fg_mask)) / float(total_px)

    # 身体层（420~1850mm）：取中位数锁定躯干距离，避免前伸手掌拉低身体基准
    body_mask = fg_clean_mask & (valid_roi >= 420) & (valid_roi <= 1850)
    body_ratio = float(np.count_nonzero(body_mask)) / float(total_px)
    body_mm = int(np.percentile(valid_roi[body_mask], 50)) if body_ratio >= 0.04 else 0

    present = fg_ratio >= 0.06
    dist_mm = 0
    too_close = False
    hand = Hand3D(active=False)

    # 自适应 3D 隔空手势层：180mm ~ min(820mm, body_mm - 160mm)
    # - 坐 68cm 时：手层 <= 52cm；坐 105cm 时：手层 <= 82cm（伸手即可轻松触发）
    # - 无人身体基准时回退近距 39cm 防远处杂物误触
    if body_mm >= 520:
        hand_max_mm = max(380, min(820, body_mm - 160))
    else:
        hand_max_mm = 380
    hand_mask = hand_clean_mask & (valid_roi >= 180) & (valid_roi <= hand_max_mm)
    hand_px = int(np.count_nonzero(hand_mask))
    hand_ratio = float(hand_px) / float(total_px)

    # 远距（50~82cm）手掌面积占比更小，放宽下限至 0.006 提升 1 米坐姿挥手灵敏度
    min_hand_ratio = 0.006 if hand_max_mm > 450 else 0.012
    if min_hand_ratio <= hand_ratio <= 0.28:
        hy_idx, hx_idx = np.nonzero(hand_mask)
        cx_roi = float(np.median(hx_idx))
        cy_roi = float(np.median(hy_idx))
        hz_mm = int(np.percentile(valid_roi[hand_mask], 35))
        nx = (cx_roi / float(max(1, rw)) - 0.5) * 2.0
        ny = (cy_roi / float(max(1, rh)) - 0.5) * 2.0
        if mirror_x:
            nx = -nx
        hand = Hand3D(
            active=True,
            x=round(max(-1.0, min(1.0, nx)), 3),
            y=round(max(-1.0, min(1.0, ny)), 3),
            z_mm=hz_mm,
            area_ratio=round(hand_ratio, 3),
            px_x=int(x1 + cx_roi),
            px_y=int(y1 + cy_roi),
        )
        present = True

    if present:
        fg_vals = valid_roi[fg_mask] if np.any(fg_mask) else valid_roi[hand_mask]
        dist_mm = body_mm if body_mm > 0 else (int(np.percentile(fg_vals, 35)) if fg_vals.size > 0 else 0)
        # 整个人凑太近：前景占比大且主体距离在 220~440mm（非单纯伸手）
        if not hand.active and 220 <= dist_mm <= 440 and fg_ratio >= 0.18:
            too_close = True

    fg_y_norm = 0.0
    if np.any(fg_mask):
        fy_idx, _ = np.nonzero(fg_mask)
        fg_y_norm = round((float(np.median(fy_idx)) / float(max(1, rh)) - 0.5) * 2.0, 3)

    hand_poke = hand.active and hand.z_mm <= 340

    return {
        "present": present,
        "distance_mm": dist_mm,
        "distance_cm": round(dist_mm / 10.0, 1) if dist_mm > 0 else 0.0,
        "fg_ratio": round(fg_ratio, 3),
        "fg_y_norm": fg_y_norm,
        "too_close": too_close,
        "hand_poke": hand_poke,
        "hand_mm": hand.z_mm if hand.active else 0,
        "hand": hand,
    }


def render_depth_heatmap_jpeg(
    depth_mm: np.ndarray,
    metrics: dict[str, Any],
    cv2: Any,
    *,
    gesture_badge: str = "",
) -> bytes | None:
    """将 16-bit 毫米深度图渲染为赛博 3D 热力图 JPEG（200~4500mm + 3D 手掌锁定圈）。"""
    valid = (depth_mm >= 200) & (depth_mm <= 4500)
    norm = np.zeros_like(depth_mm, dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip(depth_mm[valid].astype(np.float32), 200.0, 4500.0)
        scaled = 255.0 - (clipped - 200.0) * (230.0 / 4300.0)
        norm[valid] = scaled.astype(np.uint8)

    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color[~valid] = (14, 14, 22)

    h, w = color.shape[:2]
    cv2.rectangle(color, (int(w * 0.10), int(h * 0.10)), (int(w * 0.90), int(h * 0.90)), (215, 165, 255), 1)

    hand: Hand3D | None = metrics.get("hand")
    if hand and hand.active:
        cv2.circle(color, (hand.px_x, hand.px_y), 18, (255, 120, 255), 2)
        cv2.circle(color, (hand.px_x, hand.px_y), 4, (255, 255, 255), -1)
        cv2.putText(
            color,
            f"HAND {hand.z_mm // 10}cm ({hand.x:+.1f},{hand.y:+.1f})",
            (max(8, hand.px_x - 70), max(42, hand.px_y - 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 220, 255),
            1,
            cv2.LINE_AA,
        )

    valid_all = depth_mm[valid]
    env_cm = int(np.percentile(valid_all, 50) / 10.0) if valid_all.size > 0 else 0
    dist_txt = f"{metrics['distance_cm']:.0f}cm" if metrics["distance_cm"] > 0 else (f"bg {env_cm}cm" if env_cm > 0 else "--")
    tag = gesture_badge or ("AIR-HAND" if (hand and hand.active) else ("TOO-CLOSE!" if metrics["too_close"] else ("PRESENT" if metrics["present"] else "STANDBY")))
    cv2.putText(
        color,
        f"A200 3D AirTouch | {dist_txt} | {tag}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 238, 255),
        1,
        cv2.LINE_AA,
    )
    ok_enc, jpg = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    return jpg.tobytes() if ok_enc else None


def _read_exact(stream: Any, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        part = stream.read(n - got)
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


class A200DepthMonitor:
    """独立子进程托管的华捷艾米 A200 红外结构光 3D 深度与隔空触控监测器。"""

    def __init__(
        self,
        *,
        home: Path,
        enabled: bool = True,
        mirror_x: bool = True,
        nap_detect_enabled: bool = False,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        on_hand: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.home = home
        self.enabled = enabled
        self.mirror_x = mirror_x
        self.nap_detect_enabled = bool(nap_detect_enabled)
        self.on_event = on_event
        self.on_hand = on_hand

        self.bridge_bin = home / "services" / "a200_depth" / "a200_depth_bridge"
        self.sdk_libs = home / "assets" / "vision" / "imi_sdk" / "repo" / "linux" / "libs"
        self.udev_rules = home / "config" / "55-iminect-usb.rules"

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._preview_jpeg: bytes | None = None
        self._preview_seq: int = 0
        self._last_preview_req_ts: float = 0.0

        self._clutter = StaticClutterFilter(grid=60, static_frames=36)
        self._gestures = AirGestureTracker()
        self._nap = NapDetector(nap_sec=90.0)

        self.ok = False
        self.needs_udev = False
        self.usb_node = ""
        self.present = False
        self.napping = False
        self.distance_mm = 0
        self.distance_cm = 0.0
        self.too_close = False
        self.hand_active = False
        self.hand_x = 0.0
        self.hand_y = 0.0
        self.hand_z_mm = 0
        self.last_gesture = ""
        self.resolution = ""
        self.detail = "等待初始化 A200 红外结构光…"

        self._close_streak = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="keyuyu-a200-depth", daemon=True)
        self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self._kill_proc()
            self.ok = False
            self.present = False
            self.hand_active = False
            self.detail = "红外结构光深度监测已关闭"

    def set_mirror(self, mirror_x: bool) -> None:
        self.mirror_x = bool(mirror_x)

    def stop(self) -> None:
        self._stop.set()
        self._kill_proc()
        if self._thread and self._thread.is_alive():
            self._thread.join(2.5)

    def _kill_proc(self) -> None:
        p = self._proc
        self._proc = None
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def get_preview_jpeg(self) -> bytes | None:
        self._last_preview_req_ts = time.monotonic()
        with self._lock:
            return self._preview_jpeg

    def get_preview_jpeg_with_seq(self) -> tuple[bytes | None, int]:
        self._last_preview_req_ts = time.monotonic()
        with self._lock:
            return self._preview_jpeg, self._preview_seq

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ok": self.ok,
            "needs_udev": self.needs_udev,
            "usb_node": self.usb_node,
            "resolution": self.resolution,
            "present": self.present,
            "napping": self.napping,
            "distance_mm": self.distance_mm,
            "distance_cm": self.distance_cm,
            "too_close": self.too_close,
            "hand_active": self.hand_active,
            "hand_x": self.hand_x,
            "hand_y": self.hand_y,
            "hand_z_mm": self.hand_z_mm,
            "last_gesture": self.last_gesture,
            "detail": self.detail,
            "udev_install_cmd": (
                f"sudo cp {self.udev_rules} /etc/udev/rules.d/55-iminect-usb.rules && "
                "sudo udevadm control --reload-rules && "
                "sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=2dbb"
            ),
        }

    def _loop(self) -> None:
        try:
            import cv2  # type: ignore
        except ImportError:
            cv2 = None

        while not self._stop.is_set():
            if not self.enabled:
                self._stop.wait(0.6)
                continue

            if not self.bridge_bin.is_file() or not self.sdk_libs.is_dir():
                self.ok = False
                self.detail = "未编译 a200_depth_bridge 或缺少 ImiSDK"
                self._stop.wait(5.0)
                continue

            node, writable = find_a200_usb_devnode("2dbb")
            self.usb_node = node
            if not node:
                self.ok = False
                self.needs_udev = False
                self.present = False
                self.hand_active = False
                self.detail = "未检测到华捷艾米 A200 3D 红外结构光摄像头 (2dbb:03xx)"
                self._stop.wait(3.5)
                continue

            if not writable:
                self.ok = False
                self.needs_udev = True
                self.present = False
                self.hand_active = False
                self.detail = f"已发现 A200 3D 结构光 ({node})，等待安装 USB udev 权限规则（装完后 3 秒内自动点亮）"
                self._stop.wait(3.0)
                continue

            self.needs_udev = False
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = f"{self.sdk_libs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            err_log_path = self.home / "data" / "logs" / "a200_depth.log"
            err_log_path.parent.mkdir(parents=True, exist_ok=True)
            err_file = None
            try:
                err_file = err_log_path.open("wb")
                proc = subprocess.Popen(
                    [str(self.bridge_bin), "30"],
                    cwd=str(self.sdk_libs),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=err_file,
                )
                self._proc = proc
            except Exception as exc:
                if err_file is not None:
                    err_file.close()
                self.ok = False
                self.detail = f"启动 A200 深度桥接失败: {exc}"
                self._stop.wait(3.0)
                continue

            log.info("A200 红外结构光 3D 隔空触控子进程已启动 (node=%s, 24fps)", node)
            last_preview_ts = 0.0
            last_hand_pub = 0.0
            prev_hand_active = False
            warmup_frames = 0

            while not self._stop.is_set() and self.enabled:
                if proc.stdout is None:
                    break
                hdr_bytes = _read_exact(proc.stdout, 16)
                if not hdr_bytes:
                    break
                magic, w, h, _fnum = struct.unpack("<IIII", hdr_bytes)
                if magic != _MAGIC or w == 0 or h == 0 or w > 2048 or h > 2048:
                    break
                payload = _read_exact(proc.stdout, w * h * 2)
                if not payload:
                    break

                depth_mm = np.frombuffer(payload, dtype=np.uint16).reshape((h, w))
                y1, y2 = int(h * 0.10), int(h * 0.90)
                x1, x2 = int(w * 0.10), int(w * 0.90)
                clutter_mask = self._clutter.update_and_mask(depth_mm[y1:y2, x1:x2])

                m = analyze_depth_frame(depth_mm, mirror_x=self.mirror_x, clutter_mask=clutter_mask)
                hand: Hand3D = m["hand"]
                now = time.monotonic()
                warmup_frames += 1
                # 启动前 40 帧（~1.6s）先让静态杂物屏蔽器学习完机箱顶面/桌沿，避免冷启动瞬间误触发挥手
                if warmup_frames <= 40:
                    gesture = ""
                else:
                    gesture = self._gestures.update(hand, now=now, body_mm=m["distance_mm"])
                if self.nap_detect_enabled:
                    nap_ev = self._nap.update(depth_mm[y1:y2, x1:x2], present=m["present"], fg_y_norm=m["fg_y_norm"], now=now)
                    self.napping = self._nap.napping
                    if nap_ev and self.on_event is not None:
                        log.info("A200 趴桌小憩状态变化: %s", nap_ev)
                        self.on_event(nap_ev, {"distance_cm": m["distance_cm"]})
                else:
                    self.napping = False

                self.ok = True
                self.resolution = f"{w}x{h}"
                self.present = m["present"]
                self.distance_mm = m["distance_mm"]
                self.distance_cm = m["distance_cm"]
                self.too_close = m["too_close"]
                self.hand_active = hand.active
                self.hand_x = hand.x
                self.hand_y = hand.y
                self.hand_z_mm = hand.z_mm
                if gesture:
                    self.last_gesture = gesture

                self.detail = (
                    f"红外 3D 隔空触控 ({w}x{h}) · "
                    + (f"手掌 {hand.z_mm // 10}cm" if hand.active else (f"距离 {m['distance_cm']:.0f}cm" if m["distance_cm"] > 0 else "待机"))
                    + (f" · 手势 {self.last_gesture}" if self.last_gesture and (now - self._gestures.last_gesture_at) < 4.0 else "")
                )

                # 推送 3D 空气手掌坐标给副屏 2D 虚拟伴侣（节流 ~12Hz，离开时补发一次 active=False）
                if self.on_hand is not None and (hand.active or prev_hand_active):
                    if (now - last_hand_pub) >= 0.08 or (hand.active != prev_hand_active):
                        last_hand_pub = now
                        self.on_hand({
                            "active": hand.active,
                            "x": hand.x,
                            "y": hand.y,
                            "z_mm": hand.z_mm,
                            "gesture": gesture,
                        })
                prev_hand_active = hand.active

                if gesture and self.on_event is not None:
                    log.info("A200 3D 隔空手势触发: %s (x=%.2f, y=%.2f, z=%dmm)", gesture, hand.x, hand.y, hand.z_mm)
                    self.on_event(gesture, {
                        "x": hand.x,
                        "y": hand.y,
                        "z_mm": hand.z_mm,
                        "distance_cm": m["distance_cm"],
                    })

                if m["too_close"]:
                    self._close_streak += 1
                    if self._close_streak >= 10:
                        self._close_streak = 0
                        if self.on_event is not None:
                            self.on_event("too_close", {"distance_cm": m["distance_cm"], "source": "a200_depth"})
                else:
                    self._close_streak = 0

                # 控制台有实时观看者时逐帧渲染（满硬件 25fps），无人观看时自动降回 2fps 省 CPU
                preview_gap = 0.0 if (now - self._last_preview_req_ts) < 3.5 else 0.50
                if cv2 is not None and (now - last_preview_ts) >= preview_gap:
                    last_preview_ts = now
                    badge = self.last_gesture.upper() if (now - self._gestures.last_gesture_at) < 2.2 else ""
                    jpg = render_depth_heatmap_jpeg(depth_mm, m, cv2, gesture_badge=badge)
                    if jpg:
                        with self._lock:
                            self._preview_jpeg = jpg
                            self._preview_seq += 1

            err_msg = ""
            if err_file is not None:
                try:
                    err_file.close()
                except Exception:
                    pass
            if err_log_path.is_file():
                try:
                    lines = [ln.strip() for ln in err_log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                    if lines:
                        err_msg = lines[-1]
                except Exception:
                    pass
            self._kill_proc()
            self.ok = False
            self.hand_active = False
            if self.enabled and not self._stop.is_set():
                self.detail = f"A200 深度流断开，准备重连… ({err_msg[:80]})" if err_msg else "A200 深度流断开，准备重连…"
                self._stop.wait(3.0)
