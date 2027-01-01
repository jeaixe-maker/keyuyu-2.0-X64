#!/usr/bin/env bash
# 一键启动刻鱼鱼服务：若已安装 systemd user 服务则委托 keyuyu-ctl.sh，避免双开进程冲突；否则按传统模式启动。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"

if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files keyuyu.target 2>/dev/null | grep -q keyuyu.target; then
    "$SCRIPT_DIR/keyuyu-ctl.sh" start
    echo "鱼塘与中枢控制台：http://127.0.0.1:18790/"
    echo "桌宠独立页：http://127.0.0.1:18790/pet/"
    exit 0
fi

LOG_DIR="$KEYUYU_HOME/data/logs"
PID_DIR="$KEYUYU_HOME/data/tmp/pids"
mkdir -p "$LOG_DIR" "$PID_DIR"

WITH_PET=0
WITH_GPU=0
PET_MODE="auto"
for arg in "$@"; do
    case "$arg" in
        --with-pet)   WITH_PET=1 ;;
        --with-gpu)   WITH_GPU=1 ;;
        --all)        WITH_PET=1; WITH_GPU=1 ;;
        --fullscreen) WITH_PET=1; PET_MODE="secondary_fullscreen" ;;
        --widget)     WITH_PET=1; PET_MODE="widget" ;;
    esac
done

CUDA_LIB_PATHS=""
for d in "$KEYUYU_HOME"/.venv-asr/lib/python*/site-packages/nvidia/*/lib; do
    [[ -d "$d" ]] && CUDA_LIB_PATHS="${CUDA_LIB_PATHS:+$CUDA_LIB_PATHS:}$d"
done
export LD_LIBRARY_PATH="${CUDA_LIB_PATHS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export KEYUYU_HOME
export DISPLAY="${DISPLAY:-:0}"

start_proc() {
    local name="$1"; shift
    local pidfile="$PID_DIR/$name.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "[SKIP] $name 已在运行 (PID $(cat "$pidfile"))"
        return 0
    fi
    setsid nohup "$@" >> "$LOG_DIR/$name.log" 2>&1 < /dev/null &
    echo $! > "$pidfile"
    echo "[START] $name (PID $!) -> $LOG_DIR/$name.log"
}

start_proc "hub" "$KEYUYU_HOME/.venv-hub/bin/python" -m keyuyu_hub.main
if [[ "$WITH_GPU" -eq 1 ]]; then
    [[ -x "$KEYUYU_HOME/.venv-asr/bin/python" ]] && start_proc "asr" "$KEYUYU_HOME/.venv-asr/bin/python" "$KEYUYU_HOME/services/asr_paraformer/server.py"
    [[ -x "$KEYUYU_HOME/.venv-tts/bin/python" ]] && start_proc "tts" "$KEYUYU_HOME/.venv-tts/bin/python" "$KEYUYU_HOME/services/tts_gptsovits/launcher.py"
fi
for _ in $(seq 1 30); do
    curl -fsS --max-time 1 "http://127.0.0.1:18790/api/health" >/dev/null 2>&1 && break
    sleep 0.3
done
if [[ "$WITH_PET" -eq 1 ]]; then
    start_proc "pet" "$KEYUYU_HOME/.venv-hub/bin/python" "$KEYUYU_HOME/pet-shell/main.py" --mode "$PET_MODE"
fi
echo "鱼塘阅读台：http://127.0.0.1:18790/"
echo "桌宠独立页：http://127.0.0.1:18790/pet/"
