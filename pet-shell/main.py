#!/usr/bin/env python3
"""刻鱼鱼 虚拟伴侣桌宠原生外壳（PyQt6-WebEngine，适配 KDE Plasma + X11）。

支持双形态窗口与原生系统托盘：
1. `secondary_fullscreen`（副屏全屏模式，默认优先选竖屏副屏）：自动锁定非主屏（优先 portrait 竖屏），
   在副屏全屏展示刻鱼鱼竖屏陪伴界面；若未接副屏则优雅回退为单屏挂件；
2. `widget`（单屏透明挂件）：X11 无边框、背景透明、角落停靠、顶置、一键隐藏/恢复；
3. `auto`（默认）：检测到副屏时自动进入 `secondary_fullscreen`，单屏时自动进入 `widget`。
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
import webbrowser

# 必须在导入 PyQt6 之前设置：pip 版 PyQt6 仅内置 ibus 插件，
# 通过 IBUS_USE_PORTAL=1 对接本机 fcitx5 原生 org.freedesktop.portal.IBus 即可正常输入中文。
if os.environ.get("QT_IM_MODULE", "") in ("", "fcitx", "fcitx5"):
    os.environ["QT_IM_MODULE"] = "ibus"
    os.environ["IBUS_USE_PORTAL"] = "1"

# 适配老旧 AMD Oland 亮机卡：规避 Chromium GBM/GLX ARGB8888 分配崩溃，同时保持 Qt6 RHI 软件合成正常
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault(
    "QTWEBENGINE_CHROMIUM_FLAGS",
    "--autoplay-policy=no-user-gesture-required --disable-gpu-compositing "
    "--use-gl=angle --use-angle=swiftshader-webgl --enable-unsafe-swiftshader --disable-gpu-vsync",
)

from PyQt6.QtCore import QPoint, Qt, QTimer, QUrl
from PyQt6.QtGui import QAction, QColor, QGuiApplication, QIcon, QPainter, QPixmap, QScreen
from PyQt6.QtWebEngineCore import QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QApplication, QMainWindow, QMenu, QSystemTrayIcon


def _make_tray_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(155, 109, 255))
    p.setPen(QColor(235, 224, 255))
    p.drawEllipse(6, 6, 52, 52)
    p.end()
    return QIcon(pix)


def pick_secondary_screen(preferred_name: str = "") -> QScreen | None:
    """挑选副屏：若指定屏幕名优先匹配，否则优先非主屏里的竖屏（height > width），其次任意非主屏。"""
    screens = QGuiApplication.screens()
    primary = QGuiApplication.primaryScreen()
    if preferred_name:
        for s in screens:
            if s.name() == preferred_name:
                return s
    non_primary = [s for s in screens if s is not primary]
    if not non_primary:
        return None
    for s in non_primary:
        g = s.geometry()
        if g.height() > g.width():
            return s
    return non_primary[0]


class PetWindow(QMainWindow):
    def __init__(
        self,
        hub_url: str,
        mode: str,
        width: int,
        height: int,
        fps: int,
        screen_name: str = "",
    ) -> None:
        super().__init__()
        self.hub_url = hub_url.rstrip("/")
        self.screen_name = screen_name
        self.widget_w = width
        self.widget_h = height
        self.fps = fps
        self._drag_pos: QPoint | None = None
        self._target_url: str = ""
        self._loaded_ok: bool = False

        self.setWindowTitle("刻鱼鱼 · 虚拟伴侣桌宠")
        self.view = QWebEngineView(self)
        settings = self.view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
        self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCentralWidget(self.view)

        self._retry_timer = QTimer(self)
        self._retry_timer.setInterval(1500)
        self._retry_timer.timeout.connect(self._poll_hub_and_load)
        self.view.loadFinished.connect(self._on_load_finished)

        resolved_mode = mode
        if mode == "auto":
            resolved_mode = "secondary_fullscreen" if pick_secondary_screen(screen_name) is not None else "widget"
        self.mode = resolved_mode

        self.apply_mode(resolved_mode)
        self._setup_tray()

    def _hub_is_ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.hub_url}/api/health", timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _show_waiting_splash(self) -> None:
        html = (
            "<!doctype html><html><head><meta charset='utf-8'></head>"
            "<body style='margin:0;height:100vh;display:flex;flex-direction:column;"
            "align-items:center;justify-content:center;background:#100e1b;color:#cfc4eb;"
            "font-family:sans-serif;user-select:none;'>"
            "<div style='font-size:28px;letter-spacing:2px;margin-bottom:12px;'>刻鱼鱼正在醒来…</div>"
            "<div style='font-size:15px;opacity:0.65;'>等待本地中枢就绪（自动重连中）</div>"
            "</body></html>"
        )
        self.view.setHtml(html, QUrl("about:blank"))

    def _load_target_url(self, url: str) -> None:
        self._target_url = url
        self._loaded_ok = False
        if self._hub_is_ready():
            self._retry_timer.stop()
            self.view.setUrl(QUrl(url))
        else:
            self._show_waiting_splash()
            if not self._retry_timer.isActive():
                print("[pet-shell] 等待 Keyuyu Hub 就绪后自动加载…", flush=True)
                self._retry_timer.start()

    def _poll_hub_and_load(self) -> None:
        if not self._target_url:
            return
        if self._hub_is_ready():
            print("[pet-shell] Keyuyu Hub 已就绪，自动加载副屏桌宠", flush=True)
            self._retry_timer.stop()
            self.view.setUrl(QUrl(self._target_url))

    def _on_load_finished(self, ok: bool) -> None:
        cur = self.view.url().toString()
        if not self._target_url or cur == "about:blank":
            return
        if ok and cur.startswith(self.hub_url):
            self._loaded_ok = True
            self._retry_timer.stop()
            return
        # 遇到 ERR_CONNECTION_REFUSED 等开机竞态或中枢重启失败时，退回暗色等待页并自动重连
        self._loaded_ok = False
        self._show_waiting_splash()
        if not self._retry_timer.isActive():
            print(f"[pet-shell] 页面加载失败 ({cur})，1.5s 后自动重连…", flush=True)
            self._retry_timer.start()

    def apply_mode(self, mode: str) -> None:
        self.mode = mode
        primary = QGuiApplication.primaryScreen()

        if mode == "secondary_fullscreen":
            target = pick_secondary_screen(self.screen_name)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
            self.view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
            self.view.page().setBackgroundColor(QColor("#100e1b"))

            if target is not None:
                geo = target.geometry()
                orient = "portrait" if geo.height() > geo.width() else "landscape"
                url = f"{self.hub_url}/pet/?transparent=0&fps={self.fps}&mode=fullscreen&orient={orient}"
                self._load_target_url(url)
                # 使用无边框精确铺满副屏几何，先绑定目标 QScreen 再 showFullScreen，防止 KWin 抢回主屏
                self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
                self.setGeometry(geo)
                self.winId()
                if self.windowHandle() is not None:
                    self.windowHandle().setScreen(target)
                self.move(geo.x(), geo.y())
                self.resize(geo.width(), geo.height())
                self.showFullScreen()
                print(
                    f"[pet-shell] 副屏全屏模式 -> {target.name()} "
                    f"({geo.width()}x{geo.height()} @ {geo.x()},{geo.y()}, {orient})",
                    flush=True,
                )
            else:
                url = f"{self.hub_url}/pet/?transparent=0&fps={self.fps}&mode=fullscreen&orient=portrait"
                self._load_target_url(url)
                self.setWindowFlags(Qt.WindowType.Window)
                self.resize(540, 960)
                self.showNormal()
                print("[pet-shell] 未检测到副屏，已回退为独立竖屏窗口 (540x960)", flush=True)
        else:
            # 单屏 X11 透明无边框角落挂件（不用 Tool 标志，避免 KWin/X11 拦截输入法与键盘焦点）
            self.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.view.page().setBackgroundColor(Qt.GlobalColor.transparent)
            url = f"{self.hub_url}/pet/?transparent=1&fps={self.fps}&mode=widget"
            self._load_target_url(url)
            self.resize(self.widget_w, self.widget_h)
            if primary is not None:
                avail = primary.availableGeometry()
                self.move(avail.right() - self.widget_w - 24, avail.bottom() - self.widget_h - 16)
            self.showNormal()
            self.activateWindow()
            self.view.setFocus()
            print("[pet-shell] 单屏桌面透明挂件模式", flush=True)

    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(_make_tray_icon(), self)
        self.tray.setToolTip("刻鱼鱼 · 虚拟伴侣桌宠")
        menu = QMenu()

        act_toggle = QAction("隐藏 / 显示桌宠", self)
        act_toggle.triggered.connect(self._toggle_visible)
        menu.addAction(act_toggle)

        act_sec = QAction("切到副屏全屏（竖屏）", self)
        act_sec.triggered.connect(lambda: self.apply_mode("secondary_fullscreen"))
        menu.addAction(act_sec)

        act_wid = QAction("切到主屏透明挂件", self)
        act_wid.triggered.connect(lambda: self.apply_mode("widget"))
        menu.addAction(act_wid)

        act_reload = QAction("重新加载桌宠页面", self)
        act_reload.triggered.connect(lambda: self._load_target_url(self._target_url))
        menu.addAction(act_reload)

        menu.addSeparator()
        act_console = QAction("打开鱼塘与日报阅读台", self)
        act_console.triggered.connect(lambda: webbrowser.open(f"{self.hub_url}/"))
        menu.addAction(act_console)

        menu.addSeparator()
        act_stop_all = QAction("停止整套刻鱼鱼系统（灯带常亮星云紫）", self)
        act_stop_all.triggered.connect(self._stop_full_system)
        menu.addAction(act_stop_all)

        act_quit = QAction("仅关闭副屏窗口", self)
        act_quit.triggered.connect(QApplication.quit)
        menu.addAction(act_quit)

        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self._toggle_visible() if reason == QSystemTrayIcon.ActivationReason.Trigger else None
        )
        self.tray.show()

    def _stop_full_system(self) -> None:
        import subprocess

        ctl = Path(__file__).resolve().parents[1] / "scripts" / "desktop-control.sh"
        if ctl.is_file():
            subprocess.Popen([str(ctl), "stop"])
        else:
            QApplication.quit()

    def _toggle_visible(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            if self.mode == "secondary_fullscreen":
                self.showFullScreen()
            else:
                self.showNormal()
                self.raise_()

    def mousePressEvent(self, event) -> None:
        if (
            self.mode == "widget"
            and event.button() == Qt.MouseButton.LeftButton
            and (event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ):
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)


def main() -> None:
    parser = argparse.ArgumentParser(description="刻鱼鱼 虚拟伴侣桌宠外壳")
    parser.add_argument("--hub", default=os.environ.get("KEYUYU_HUB_URL", "http://127.0.0.1:18790"))
    parser.add_argument("--mode", choices=["auto", "widget", "secondary_fullscreen"], default="auto")
    parser.add_argument("--screen", default=os.environ.get("KEYUYU_PET_SCREEN", ""), help="指定目标副屏名（如 DisplayPort-0 / HDMI-0）")
    parser.add_argument("--width", type=int, default=340)
    parser.add_argument("--height", type=int, default=460)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    win = PetWindow(args.hub, args.mode, args.width, args.height, args.fps, args.screen)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
