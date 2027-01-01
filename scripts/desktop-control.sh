#!/usr/bin/env bash
# 刻鱼鱼整套系统桌面一键启动 / 停止脚本（带 KDE 桌面通知反馈）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export KEYUYU_HOME
export DISPLAY="${DISPLAY:-:0}"

notify() {
    local icon="$1" title="$2" body="$3"
    if command -v notify-send >/dev/null 2>&1; then
        notify-send -a "刻鱼鱼 (Keyuyu)" -i "$icon" "$title" "$body" || true
    fi
}

has_unit() {
    systemctl --user list-unit-files "$1" 2>/dev/null | grep -q "$1"
}

case "${1:-}" in
    start)
        notify "media-playback-start" "正在启动刻鱼鱼系统…" "正在拉起 DSH / 语音识别 / 刻鱼鱼 TTS / Hub 中枢与副屏桌宠"
        "$SCRIPT_DIR/keyuyu-ctl.sh" start
        if has_unit "ypm-lyrics-overlay.service"; then
            systemctl --user start ypm-lyrics-overlay.service || true
        fi
        ready=0
        for _ in $(seq 1 30); do
            if curl -fsS --max-time 1 "http://127.0.0.1:18790/api/health" >/dev/null 2>&1; then
                ready=1
                break
            fi
            sleep 0.5
        done
        if [[ "$ready" -eq 1 ]]; then
            notify "emblem-default" "刻鱼鱼系统已启动" "全部核心服务已在线（刻鱼鱼五情绪语音缓存后台预热中）"
        else
            notify "dialog-warning" "刻鱼鱼服务已拉起（初始化中）" "中枢仍在加载模型，可稍候几秒或运行 doctor.sh 查看"
        fi
        ;;
    stop)
        notify "media-playback-stop" "正在停止刻鱼鱼系统…" "正在关闭副屏桌宠、Hub、TTS、ASR、DSH 与歌词浮窗"
        if has_unit "ypm-lyrics-overlay.service"; then
            systemctl --user stop ypm-lyrics-overlay.service || true
        fi
        "$SCRIPT_DIR/stop.sh"
        notify "media-playback-stop" "刻鱼鱼系统已完全停止" "全部服务已关闭，Tesla T10 显存已释放"
        ;;
    *)
        echo "用法: $0 {start|stop}" >&2
        exit 1
        ;;
esac
