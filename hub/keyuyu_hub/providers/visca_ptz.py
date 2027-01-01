"""VISCA-over-UDP/TCP 云台与光学变焦控制器（适配 192.168.100.88 会议级 1080p PTZ 摄像头）。

实测该摄像头同时支持：
- UDP 1259（超低延迟，实测秒回 `90 50 ... ff`，最适合实时自动追人与顺滑遥控）
- TCP 5678（可靠备用通道）
"""
from __future__ import annotations

import logging
import socket
import threading
import time
from typing import Any

log = logging.getLogger("keyuyu.ptz")

CMD_STOP = bytes.fromhex("81 01 06 01 01 01 03 03 FF")
CMD_HOME = bytes.fromhex("81 01 06 04 FF")
CMD_ZOOM_STOP = bytes.fromhex("81 01 04 07 00 FF")
CMD_ZOOM_IN = bytes.fromhex("81 01 04 07 24 FF")
CMD_ZOOM_OUT = bytes.fromhex("81 01 04 07 34 FF")
CMD_INQ_POS = bytes.fromhex("81 09 06 12 FF")


def _pan_tilt_cmd(pan_speed: int, tilt_speed: int, h_dir: int, v_dir: int) -> bytes:
    ps = max(1, min(0x18, int(pan_speed)))
    ts = max(1, min(0x14, int(tilt_speed)))
    return bytes([0x81, 0x01, 0x06, 0x01, ps, ts, h_dir, v_dir, 0xFF])


class ViscaPtzController:
    def __init__(
        self,
        host: str = "192.168.100.88",
        port: int = 5678,
        udp_port: int = 1259,
        timeout: float = 0.8,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.udp_port = int(udp_port)
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._udp_sock: socket.socket | None = None
        self.ok = False
        self.last_error = ""
        self._moving = False
        self._last_cmd_at = 0.0

    def _get_udp(self) -> socket.socket:
        if self._udp_sock is None:
            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_sock.settimeout(self.timeout)
        return self._udp_sock

    def _send(self, payload: bytes, *, expect_reply: bool = False) -> bytes:
        with self._lock:
            # 优先使用超低延迟 UDP 1259
            try:
                sock = self._get_udp()
                sock.sendto(payload, (self.host, self.udp_port))
                self.ok = True
                self.last_error = ""
                self._last_cmd_at = time.monotonic()
                if expect_reply:
                    data, _ = sock.recvfrom(64)
                    return data
                return b""
            except Exception:
                pass
            # 回退 TCP 5678
            try:
                with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
                    s.settimeout(self.timeout)
                    s.sendall(payload)
                    self.ok = True
                    self.last_error = ""
                    self._last_cmd_at = time.monotonic()
                    if expect_reply:
                        return s.recv(64)
                    return b""
            except Exception as exc:
                self.ok = False
                self.last_error = str(exc)[:160]
                return b""

    def ping(self) -> bool:
        reply = self._send(CMD_INQ_POS, expect_reply=True)
        return len(reply) >= 4 and reply[0] == 0x90

    def stop(self) -> bool:
        self._moving = False
        self._send(CMD_STOP)
        return self.ok

    def home(self) -> bool:
        self._moving = False
        self._send(CMD_ZOOM_STOP)
        self._send(CMD_HOME)
        return self.ok

    def move(self, direction: str, *, speed: int = 8, duration_s: float = 0.45) -> bool:
        """点动控制（供控制台方向键使用）。"""
        d = direction.lower()
        mapping = {
            "left": (1, 3),
            "right": (2, 3),
            "up": (3, 1),
            "down": (3, 2),
            "up_left": (1, 1),
            "up_right": (2, 1),
            "down_left": (1, 2),
            "down_right": (2, 2),
        }
        if d == "home":
            return self.home()
        if d == "stop":
            return self.stop()
        if d == "zoom_in":
            self._send(CMD_ZOOM_IN)
            time.sleep(max(0.1, min(1.2, duration_s)))
            self._send(CMD_ZOOM_STOP)
            return self.ok
        if d == "zoom_out":
            self._send(CMD_ZOOM_OUT)
            time.sleep(max(0.1, min(1.2, duration_s)))
            self._send(CMD_ZOOM_STOP)
            return self.ok
        if d not in mapping:
            return False
        h_dir, v_dir = mapping[d]
        self._send(_pan_tilt_cmd(speed, speed, h_dir, v_dir))
        if duration_s > 0:
            time.sleep(max(0.08, min(1.2, duration_s)))
            self._send(CMD_STOP)
        return self.ok

    def track_offset(
        self,
        norm_x: float,
        norm_y: float,
        *,
        deadzone_x: float = 0.18,
        deadzone_y: float = 0.18,
        invert_x: bool = False,
        invert_y: bool = False,
    ) -> bool:
        """根据归一化人脸偏移 (-1..+1) 驱动云台平稳缓速追人。"""
        nx = -norm_x if invert_x else norm_x
        ny = -norm_y if invert_y else norm_y

        h_dir = 3
        v_dir = 3
        if nx < -deadzone_x:
            h_dir = 1
        elif nx > deadzone_x:
            h_dir = 2

        if ny < -deadzone_y:
            v_dir = 1
        elif ny > deadzone_y:
            v_dir = 2

        if h_dir == 3 and v_dir == 3:
            if self._moving:
                self._moving = False
                self._send(CMD_STOP)
            return True

        now = time.monotonic()
        if (now - self._last_cmd_at) < 0.16:
            return True
        pan_sp = max(3, min(10, int(abs(nx) * 12)))
        tilt_sp = max(2, min(7, int(abs(ny) * 9)))
        self._moving = True
        self._send(_pan_tilt_cmd(pan_sp, tilt_sp, h_dir, v_dir))
        return self.ok

    def status(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "udp_port": self.udp_port,
            "ok": self.ok,
            "moving": self._moving,
            "error": self.last_error,
        }
