"""本地隐私安全活动分类器 + 智能免打扰状态机（DND）。

契约：
- 桌面活动归类为 6 类：`coding / reading / watching / gaming / meeting / idle`；
- 原始窗口标题仅在本地规则匹配时瞬时使用，绝不入库、绝不上传云端 LLM；
- 开会/麦占用、全屏看视频/打游戏、连续高强度输入、夜间静默自动进入 DND，暂存日报与搭话，
  待主人切回空闲或轻松状态后再自然释放。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

CODING_APPS = (
    "code", "antigravity", "cursor", "jetbrains", "pycharm", "idea", "clion", "goland",
    "konsole", "kitty", "alacritty", "wezterm", "gnome-terminal", "tilix", "tmux",
    "neovim", "nvim", "vim", "emacs", "sublime_text", "zed", "windsurf",
)
GAMING_APPS = (
    "steam", "steam_app_", "lutris", "heroic", "retroarch", "minecraft", "cyberpunk",
    "starrail", "yuanshen", "gamescope", "wine", "proton", "dota", "cs2",
)
MEETING_APPS = (
    "wemeet", "zoom", "teams", "discord", "feishu", "lark", "dingtalk", "voov", "obs", "skype",
)
WATCHING_APPS = (
    "mpv", "vlc", "celluloid", "totem", "kodi", "potplayer", "smplayer", "bilili",
)
READING_APPS = (
    "okular", "evince", "zathura", "calibre", "obsidian", "logseq", "notion", "typora", "libreoffice", "wps",
)
BROWSER_APPS = (
    "firefox", "chromium", "google-chrome", "chrome", "brave", "vivaldi", "edge", "zen",
)

WATCHING_TITLE_HINTS = ("bilibili", "哔哩哔哩", "youtube", "爱奇艺", "腾讯视频", "优酷", "netflix", "twitch", "斗鱼", "虎牙")
READING_TITLE_HINTS = ("docs", "documentation", "wiki", "arxiv", "github", "知乎", "掘金", "mdn", "pdf", "文档", "论文")
CODING_TITLE_HINTS = ("deepseek harness", "localhost:3080", "github.com", "pull request", "gitlab")
MEETING_TITLE_HINTS = ("腾讯会议", "zoom meeting", "google meet", "飞书会议", "teams meeting", "语音通话")

# 本地应用/网页标签识别规则（仅输出枚举标签名，绝不持久化或上传任何原始窗口标题）
APP_TAG_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("bilibili", ("bilili", "bilibili"), ("bilibili", "哔哩哔哩", "b站")),
    ("qq", ("linuxqq", "qq"), ("qq", "tim")),
    ("weixin", ("wechat", "weixin"), ("微信", "wechat")),
    ("yunyinyue", ("netease", "yesplaymusic", "musicfox", "electron-netease"), ("网易云音乐", "music.163.com", "yesplaymusic")),
    ("taobao", ("taobao",), ("淘宝", "taobao", "天猫", "tmall")),
    ("weibo", ("weibo",), ("微博", "weibo")),
    ("eleme", ("eleme",), ("饿了么", "ele.me")),
    ("meituan", ("meituan",), ("美团", "meituan")),
    ("ide", ("code", "cursor", "antigravity", "pycharm", "jetbrains", "clion", "goland", "zed", "windsurf", "sublime_text"), ("visual studio code", "antigravity")),
    ("terminal", ("konsole", "kitty", "alacritty", "wezterm", "gnome-terminal", "tilix"), ()),
    ("docs", ("obsidian", "logseq", "notion", "typora", "okular", "evince", "zathura", "calibre"), ("github", "stackoverflow", "mdn", "arxiv", "readthedocs", "documentation", "知乎", "掘金", "文档", "论文")),
)


def detect_app_tag(wm_class: str, title_local: str, media_player: str = "") -> str:
    """严格本地匹配当前前台应用/网页对应的场景标签，绝不泄露标题原文。"""
    cls = (wm_class or "").lower()
    title = (title_local or "").lower()
    player = (media_player or "").lower()
    for tag, cls_hints, title_hints in APP_TAG_RULES:
        if any(h in cls for h in cls_hints):
            return tag
        if tag == "qq":
            # 防止普通英文词（如 "aqqa"）误命中，仅在独立词或中文语境匹配
            if cls in ("qq", "linuxqq") or " qq" in title or "qq " in title or title.startswith("qq") or "腾讯qq" in title:
                return tag
            continue
        if any(h in title for h in title_hints):
            return tag
    if any(h in player for h in ("netease", "yesplaymusic", "cloudmusic")):
        return "yunyinyue"
    return ""


@dataclass
class ActivitySnapshot:
    category: str               # coding | reading | watching | gaming | meeting | idle
    app_group: str              # ide | terminal | browser | media | game | meeting | reader | other
    is_fullscreen: bool
    mic_active: bool
    media_status: str           # Playing | Paused | Stopped | ""
    idle_sec: int
    dnd_active: bool = False
    dnd_reason: str = ""
    focus_sec: int = 0
    sedentary_sec: int = 0
    present: bool = True

    def to_safe_dict(self) -> dict[str, Any]:
        """严格脱敏字典：不含原始窗口标题，可供事件总线、SQLite、前端与 LLM 安全使用。"""
        return {
            "category": self.category,
            "app_group": self.app_group,
            "is_fullscreen": self.is_fullscreen,
            "mic_active": self.mic_active,
            "media_status": self.media_status,
            "idle_sec": self.idle_sec,
            "dnd_active": self.dnd_active,
            "dnd_reason": self.dnd_reason,
            "focus_sec": self.focus_sec,
            "sedentary_sec": self.sedentary_sec,
            "present": self.present,
        }


def classify_local_activity(
    *,
    wm_class: str,
    title_local: str,
    is_fullscreen: bool,
    idle_sec: int,
    mic_active: bool,
    media_status: str,
    idle_threshold_sec: int = 120,
) -> ActivitySnapshot:
    cls = (wm_class or "").lower()
    title = (title_local or "").lower()

    # 1. 麦克风占用或会议软件优先判定为 meeting
    if mic_active or any(k in cls for k in MEETING_APPS) or any(k in title for k in MEETING_TITLE_HINTS):
        return ActivitySnapshot("meeting", "meeting", is_fullscreen, mic_active, media_status, idle_sec)

    # 2. 长时间键鼠空闲（且非正在播放视频/全屏观影）判定为 idle
    if idle_sec >= idle_threshold_sec and not (is_fullscreen and media_status == "Playing"):
        return ActivitySnapshot("idle", "idle", is_fullscreen, mic_active, media_status, idle_sec)

    # 3. 游戏类
    if any(k in cls for k in GAMING_APPS):
        return ActivitySnapshot("gaming", "game", is_fullscreen, mic_active, media_status, idle_sec)

    # 4. 独立视频播放器
    if any(k in cls for k in WATCHING_APPS):
        return ActivitySnapshot("watching", "media", is_fullscreen, mic_active, media_status, idle_sec)

    # 5. IDE / 终端编码
    if any(k in cls for k in CODING_APPS):
        grp = "terminal" if any(t in cls for t in ("konsole", "kitty", "alacritty", "terminal", "wezterm")) else "ide"
        return ActivitySnapshot("coding", grp, is_fullscreen, mic_active, media_status, idle_sec)

    # 6. 独立阅读/笔记软件
    if any(k in cls for k in READING_APPS):
        return ActivitySnapshot("reading", "reader", is_fullscreen, mic_active, media_status, idle_sec)

    # 7. 浏览器按本地标题关键词细分为 watching / coding / reading
    if any(k in cls for k in BROWSER_APPS):
        if any(k in title for k in WATCHING_TITLE_HINTS) or (is_fullscreen and media_status == "Playing"):
            return ActivitySnapshot("watching", "browser", is_fullscreen, mic_active, media_status, idle_sec)
        if any(k in title for k in CODING_TITLE_HINTS):
            return ActivitySnapshot("coding", "browser", is_fullscreen, mic_active, media_status, idle_sec)
        return ActivitySnapshot("reading", "browser", is_fullscreen, mic_active, media_status, idle_sec)

    if media_status == "Playing" and is_fullscreen:
        return ActivitySnapshot("watching", "media", is_fullscreen, mic_active, media_status, idle_sec)

    return ActivitySnapshot("idle" if idle_sec >= 60 else "reading", "other", is_fullscreen, mic_active, media_status, idle_sec)


def in_quiet_hours(now_hhmm: str, start_hhmm: str, end_hhmm: str) -> bool:
    if not start_hhmm or not end_hhmm or start_hhmm == end_hhmm:
        return False
    if start_hhmm < end_hhmm:
        return start_hhmm <= now_hhmm < end_hhmm
    # 跨午夜，例如 23:30 - 08:00
    return now_hhmm >= start_hhmm or now_hhmm < end_hhmm


class DndStateMachine:
    """智能免打扰状态机与连续专注/久坐计时器。"""

    def __init__(
        self,
        *,
        deep_focus_min: int = 12,
        sedentary_remind_min: int = 60,
        quiet_start: str = "23:30",
        quiet_end: str = "08:00",
        quiet_check_fn: Callable[[ActivitySnapshot, datetime], bool] | None = None,
    ) -> None:
        self.deep_focus_sec = max(60, int(deep_focus_min) * 60)
        self.sedentary_sec_limit = max(300, int(sedentary_remind_min) * 60)
        self.quiet_start = quiet_start
        self.quiet_end = quiet_end
        self.quiet_check_fn = quiet_check_fn

        self.manual_dnd: bool = False
        self._focus_sec: float = 0.0
        self._sedentary_sec: float = 0.0
        self._last_sedentary_alert_at: float = 0.0
        self._was_dnd: bool = False
        self._prev_category: str = "idle"
        self._prev_idle: bool = False

    def evaluate(
        self,
        obs: ActivitySnapshot,
        *,
        dt_sec: float = 3.0,
        now_dt: datetime | None = None,
    ) -> tuple[ActivitySnapshot, list[str]]:
        """更新状态机，返回填充完 DND 信息的快照以及触发的跃迁事件名列表。"""
        now = now_dt or datetime.now()
        transitions: list[str] = []

        # 1. 累计专注与久坐计时
        if obs.category in ("coding", "reading") and obs.idle_sec < 30:
            self._focus_sec += dt_sec
        elif obs.category == "idle" and obs.idle_sec >= 90:
            self._focus_sec = 0.0

        if obs.idle_sec < 120:
            self._sedentary_sec += dt_sec
            obs.present = True
        else:
            if obs.idle_sec >= 300:
                self._sedentary_sec = 0.0
                obs.present = False

        # 2. 判定 DND 原因
        dnd_reason = ""
        if self.manual_dnd:
            dnd_reason = "manual"
        elif obs.category == "meeting" or obs.mic_active:
            dnd_reason = "meeting_or_mic"
        elif obs.is_fullscreen and obs.category in ("watching", "gaming"):
            dnd_reason = f"fullscreen_{obs.category}"
        elif obs.category == "coding" and self._focus_sec >= self.deep_focus_sec and obs.idle_sec < 25:
            dnd_reason = "deep_focus"
        elif (
            self.quiet_check_fn(obs, now)
            if self.quiet_check_fn is not None
            else in_quiet_hours(now.strftime("%H:%M"), self.quiet_start, self.quiet_end)
        ):
            dnd_reason = "quiet_hours"

        obs.dnd_active = bool(dnd_reason)
        obs.dnd_reason = dnd_reason
        obs.focus_sec = int(self._focus_sec)
        obs.sedentary_sec = int(self._sedentary_sec)

        # 3. 检测关键状态跃迁
        if self._was_dnd and not obs.dnd_active:
            transitions.append("dnd_ended")
        if self._prev_idle and obs.idle_sec < 15 and not obs.dnd_active:
            transitions.append("returned_from_idle")
        if self._prev_category != obs.category:
            transitions.append(f"category:{obs.category}")

        now_ts = now.timestamp()
        if (
            not obs.dnd_active
            and self._sedentary_sec >= self.sedentary_sec_limit
            and (now_ts - self._last_sedentary_alert_at) > 1800
        ):
            self._last_sedentary_alert_at = now_ts
            transitions.append("sedentary_due")

        self._was_dnd = obs.dnd_active
        self._prev_category = obs.category
        self._prev_idle = obs.idle_sec >= 180
        return obs, transitions
