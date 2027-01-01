#!/usr/bin/env bash
# 一键停止刻鱼鱼全部受管服务（兼容 systemd user 与手工 PID 模式）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"

if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files keyuyu.target 2>/dev/null | grep -q keyuyu.target; then
    "$SCRIPT_DIR/keyuyu-ctl.sh" stop
fi

PID_DIR="$KEYUYU_HOME/data/tmp/pids"
for name in pet tts asr hub; do
    pidfile="$PID_DIR/$name.pid"
    if [[ -f "$pidfile" ]]; then
        pid="$(cat "$pidfile")"
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            echo "[STOP] $name (PID $pid)"
        fi
        rm -f "$pidfile"
    fi
done

# 兜底把 ESP32-S3 灯带锁定为常亮星云紫（防止异常退出后停在闪烁状态或被串口复位）
if [[ -x "$KEYUYU_HOME/.venv-hub/bin/python" ]]; then
    "$KEYUYU_HOME/.venv-hub/bin/python" -c "from keyuyu_hub.providers.led import send_solid_keyuyu_purple; send_solid_keyuyu_purple()" 2>/dev/null || true
fi
