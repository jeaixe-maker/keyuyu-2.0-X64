"""X11 前台窗口、全屏状态与键鼠空闲时长检测（零额外系统包依赖）。

- 键鼠空闲：通过 ctypes 直接调用系统自带的 `libXss.so.1` (`XScreenSaverQueryInfo`)；
- 前台窗口/全屏：调用系统自带的 `xprop` 读取 `_NET_ACTIVE_WINDOW`、`WM_CLASS`、`_NET_WM_NAME`、`_NET_WM_STATE`。
- 无 DISPLAY 或非 X11 环境下优雅降级，永不抛未捕获异常。
"""
from __future__ import annotations

import asyncio
import ctypes
import os
import re
from dataclasses import dataclass

_WIN_ID_RE = re.compile(r"0x[0-9a-fA-F]+")
_QUOTED_RE = re.compile(r'"([^"]*)"')
_PID_RE = re.compile(r"=\s*(\d+)")


class _XScreenSaverInfo(ctypes.Structure):
    _fields_ = [
        ("window", ctypes.c_ulong),
        ("state", ctypes.c_int),
        ("kind", ctypes.c_int),
        ("til_or_since", ctypes.c_ulong),
        ("idle", ctypes.c_ulong),
        ("eventMask", ctypes.c_ulong),
    ]


class _XssIdleReader:
    """复用 libX11 + libXss 读取 X11 键鼠空闲秒数。"""

    def __init__(self) -> None:
        self._x11 = None
        self._xss = None
        self._available = False
        try:
            self._x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
            self._xss = ctypes.cdll.LoadLibrary("libXss.so.1")
            self._x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            self._x11.XOpenDisplay.restype = ctypes.c_void_p
            self._x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
            self._x11.XDefaultRootWindow.restype = ctypes.c_ulong
            self._x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            self._x11.XFree.argtypes = [ctypes.c_void_p]
            self._xss.XScreenSaverAllocInfo.restype = ctypes.POINTER(_XScreenSaverInfo)
            self._xss.XScreenSaverQueryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.POINTER(_XScreenSaverInfo),
            ]
            self._xss.XScreenSaverQueryInfo.restype = ctypes.c_int
            self._available = True
        except Exception:
            self._available = False

    def idle_seconds(self) -> int:
        if not self._available or not os.environ.get("DISPLAY"):
            return 0
        dpy = self._x11.XOpenDisplay(None)  # type: ignore[union-attr]
        if not dpy:
            return 0
        info = self._xss.XScreenSaverAllocInfo()  # type: ignore[union-attr]
        try:
            root = self._x11.XDefaultRootWindow(dpy)  # type: ignore[union-attr]
            if self._xss.XScreenSaverQueryInfo(dpy, root, info):  # type: ignore[union-attr]
                return max(0, int(info.contents.idle // 1000))
            return 0
        finally:
            self._x11.XFree(info)  # type: ignore[union-attr]
            self._x11.XCloseDisplay(dpy)  # type: ignore[union-attr]


@dataclass
class X11WindowInfo:
    wm_class: str = ""
    title_local: str = ""  # 仅本机分类使用，严禁上传云端
    is_fullscreen: bool = False
    idle_sec: int = 0
    display_ok: bool = False
    win_id: str = ""
    pid: int = 0


class X11Sensor:
    def __init__(self) -> None:
        self._xss = _XssIdleReader()

    async def _run_cmd(self, *args: str, timeout: float = 1.2) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return stdout.decode("utf-8", errors="replace")
        except Exception:
            return ""

    async def poll(self) -> X11WindowInfo:
        if not os.environ.get("DISPLAY"):
            return X11WindowInfo(display_ok=False)

        idle_sec = self._xss.idle_seconds()
        root_out = await self._run_cmd("xprop", "-root", "_NET_ACTIVE_WINDOW")
        m = _WIN_ID_RE.search(root_out)
        if not m or m.group(0) == "0x0":
            return X11WindowInfo(idle_sec=idle_sec, display_ok=True)

        win_id = m.group(0)
        prop_out = await self._run_cmd(
            "xprop", "-id", win_id, "WM_CLASS", "_NET_WM_NAME", "WM_NAME", "_NET_WM_STATE", "_NET_WM_PID"
        )
        wm_class = ""
        title_local = ""
        pid = 0
        is_fullscreen = "_NET_WM_STATE_FULLSCREEN" in prop_out

        for line in prop_out.splitlines():
            if line.startswith("WM_CLASS"):
                vals = _QUOTED_RE.findall(line)
                if vals:
                    wm_class = vals[-1].lower()
            elif line.startswith("_NET_WM_NAME") and not title_local:
                vals = _QUOTED_RE.findall(line)
                if vals:
                    title_local = vals[0]
            elif line.startswith("WM_NAME") and not title_local:
                vals = _QUOTED_RE.findall(line)
                if vals:
                    title_local = vals[0]
            elif line.startswith("_NET_WM_PID"):
                pm = _PID_RE.search(line)
                if pm:
                    pid = int(pm.group(1))

        return X11WindowInfo(
            wm_class=wm_class,
            title_local=title_local,
            is_fullscreen=is_fullscreen,
            idle_sec=idle_sec,
            display_ok=True,
            win_id=win_id,
            pid=pid,
        )
