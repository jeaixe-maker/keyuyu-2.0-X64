#!/usr/bin/env python3
"""逐条在副屏桌宠上试播本地刻鱼鱼预渲染短语音池（同步切换高清表情、五元音口型与进度提示）。

用法示例：
  ./scripts/audition_voice_pool.py                  # 从头逐条试播全部语音
  ./scripts/audition_voice_pool.py --start 29       # 从第 29 条开始播
  ./scripts/audition_voice_pool.py --filter app_    # 只播键名或台词包含 app_ 的条目
  ./scripts/audition_voice_pool.py --key awake_2    # 只试播单条指定键名
  ./scripts/audition_voice_pool.py --list           # 列出全部编号、键名、时长与台词
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VDIR = ROOT / "assets" / "voice_pool"
LINES_PATH = VDIR / "lines.json"


def infer_trigger(key: str) -> str:
    """按语音键名自动匹配对应触发器（单句精细表情仍由服务端 KEY_EXPRESSIONS 优先覆盖）。"""
    for prefix in (
        "app_bilibili", "app_qq", "app_weixin", "app_taobao",
        "app_weibo", "app_yunyinyue", "app_eleme", "app_meituan",
        "app_ide", "app_terminal", "app_docs", "game_exit",
        "digest_ready", "cookie_expired", "reminder_due", "think",
        "resume_short", "resume_long", "morning_resume", "awake",
        "random_ask", "random_cute", "random_homework", "random_work",
        "outdoor", "eat", "buy", "air_pat",
    ):
        if key == prefix or key.startswith(prefix + "_"):
            return prefix
    if key in ("close", "stare"):
        return "pet_close"
    if key in ("sleep", "sleepy"):
        return "sleep"
    if key.startswith("idle_") or key in ("smile", "bond_20"):
        return "pet_click"
    return key


def wav_duration(wav_path: Path) -> float:
    if not wav_path.is_file():
        return 3.0
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate())
    except Exception:
        return 3.0


def main() -> int:
    parser = argparse.ArgumentParser(description="副屏逐条试播刻鱼鱼预渲染短语音池")
    parser.add_argument("--hub", default=os.environ.get("KEYUYU_HUB_URL", "http://127.0.0.1:18790"), help="Hub 地址")
    parser.add_argument("--start", type=int, default=1, help="从第 N 条开始播放（1-based）")
    parser.add_argument("--end", type=int, default=0, help="播到第 N 条结束（0 表示播到末尾）")
    parser.add_argument("--filter", default="", help="只播键名或台词包含该关键字的条目")
    parser.add_argument("--key", default="", help="只试播单个指定键名（如 awake_2）")
    parser.add_argument("--keys", default="", help="按顺序试播多个指定键名，逗号分隔（如 greet_day,game_exit_2,random_cute_1）")
    parser.add_argument("--gap", type=float, default=0.75, help="每条之间的停顿秒数")
    parser.add_argument("--list", action="store_true", help="仅列出全部条目不播放")
    args = parser.parse_args()

    lines: dict[str, str] = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    all_items = list(lines.items())
    total = len(all_items)

    selected: list[tuple[int, str, str]] = []
    if args.keys:
        idx_map = {k: (idx, k, txt) for idx, (k, txt) in enumerate(all_items, 1)}
        for want in (x.strip() for x in args.keys.split(",") if x.strip()):
            if want in idx_map:
                selected.append(idx_map[want])
    else:
        for idx, (k, txt) in enumerate(all_items, 1):
            if args.key:
                if k == args.key:
                    selected.append((idx, k, txt))
                continue
            if idx < max(1, args.start):
                continue
            if args.end > 0 and idx > args.end:
                continue
            if args.filter and (args.filter not in k and args.filter not in txt):
                continue
            selected.append((idx, k, txt))

    if not selected:
        print("没有匹配到任何语音条目。")
        return 1

    if args.list:
        for idx, k, txt in selected:
            dur = wav_duration(VDIR / f"{k}.wav")
            print(f"[{idx:02d}/{total}] {k:20s} ({dur:4.1f}s) {txt}")
        return 0

    hub_url = args.hub.rstrip("/")
    print(f"开始在副屏逐条试播，共 {len(selected)}/{total} 条刻鱼鱼语音（按 Ctrl+C 可随时停止）…", flush=True)
    try:
        for pos, (idx, key, text) in enumerate(selected, 1):
            dur = wav_duration(VDIR / f"{key}.wav")
            payload = {
                "trigger": infer_trigger(key),
                "force": True,
                "key": key,
                "toast": f"🔊 试播 [{idx}/{total}] {key} ({dur:.1f}s)",
            }
            req = urllib.request.Request(
                f"{hub_url}/api/pet/interact",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            print(f"[{idx:02d}/{total}] {key} ({dur:.1f}s): {text}", flush=True)
            time.sleep(dur + (max(0.1, args.gap) if pos < len(selected) else 0.3))
    except KeyboardInterrupt:
        print("\n已手动停止试播。", flush=True)
        return 0

    print("试播完成！", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
