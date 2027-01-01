#!/usr/bin/env bash
# 查看刻鱼鱼全套服务运行状态。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files keyuyu.target 2>/dev/null | grep -q keyuyu.target; then
    for u in dsh-web.service keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service; do
        st="$(systemctl --user is-active "$u" 2>/dev/null || true)"
        printf "  %-22s %s\n" "$u" "${st:-inactive}"
    done
    exit 0
fi

KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"
PID_DIR="$KEYUYU_HOME/data/tmp/pids"
for name in hub pet asr tts; do
    pidfile="$PID_DIR/$name.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        printf "  %-6s RUNNING (PID %s)\n" "$name" "$(cat "$pidfile")"
    else
        printf "  %-6s STOPPED\n" "$name"
    fi
done
