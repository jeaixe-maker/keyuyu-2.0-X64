#!/usr/bin/env bash
# 刻鱼鱼（Keyuyu）一键总控脚本：start | stop | restart | status | install-autostart
set -euo pipefail

KEYUYU_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export KEYUYU_HOME
export DISPLAY="${DISPLAY:-:0}"

# 收集本地 .venv-asr 中的 CUDA 12 / cuDNN 动态库，供 Hub 的 onnxruntime-gpu 复用（零重复占用磁盘）
CUDA_LIB_PATHS=""
for d in "$KEYUYU_HOME"/.venv-asr/lib/python*/site-packages/nvidia/*/lib; do
  if [[ -d "$d" ]]; then
    CUDA_LIB_PATHS="${CUDA_LIB_PATHS:+$CUDA_LIB_PATHS:}$d"
  fi
done
export KEYUYU_CUDA_LD_PATH="$CUDA_LIB_PATHS"

UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

install_units() {
  mkdir -p "$UNIT_DIR"

  if [[ -x "$HOME/.local/bin/dsh-start-server" ]]; then
    cat > "$UNIT_DIR/dsh-web.service" <<EOF
[Unit]
Description=DeepSeek Harness Web Server (Port 3080)
After=network-online.target

[Service]
Type=simple
ExecStart=$HOME/.local/bin/dsh-start-server
Restart=on-failure
RestartSec=4

[Install]
WantedBy=keyuyu.target default.target
EOF
  fi

  cat > "$UNIT_DIR/keyuyu-asr.service" <<EOF
[Unit]
Description=Keyuyu Local Paraformer ASR (Tesla T10 CUDA)
After=network-online.target

[Service]
Type=simple
Environment=KEYUYU_HOME=$KEYUYU_HOME
ExecStart=$KEYUYU_HOME/.venv-asr/bin/python $KEYUYU_HOME/services/asr_paraformer/server.py
Restart=on-failure
RestartSec=4

[Install]
WantedBy=keyuyu.target
EOF

  cat > "$UNIT_DIR/keyuyu-tts.service" <<EOF
[Unit]
Description=Keyuyu Local Keyuyu GPT-SoVITS TTS (Tesla T10 CUDA)
After=network-online.target

[Service]
Type=simple
Environment=KEYUYU_HOME=$KEYUYU_HOME
ExecStart=$KEYUYU_HOME/.venv-tts/bin/python $KEYUYU_HOME/services/tts_gptsovits/launcher.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=keyuyu.target
EOF

  cat > "$UNIT_DIR/keyuyu-hub.service" <<EOF
[Unit]
Description=Keyuyu Unified Hub (Bilibili + Mind + Vision + Wake + 3D AirTouch)
After=network-online.target pipewire.service graphical-session.target dsh-web.service
Wants=dsh-web.service keyuyu-asr.service keyuyu-tts.service

[Service]
Type=simple
Environment=KEYUYU_HOME=$KEYUYU_HOME
Environment=DISPLAY=:0
Environment=LD_LIBRARY_PATH=$CUDA_LIB_PATHS
ExecStart=$KEYUYU_HOME/.venv-hub/bin/python -m keyuyu_hub.main
Restart=on-failure
RestartSec=3

[Install]
WantedBy=keyuyu.target
EOF

  cat > "$UNIT_DIR/keyuyu-pet.service" <<EOF
[Unit]
Description=Keyuyu Portrait 2D 虚拟伴侣 Desktop Pet
After=keyuyu-hub.service graphical-session.target
Wants=keyuyu-hub.service

[Service]
Type=simple
Environment=KEYUYU_HOME=$KEYUYU_HOME
Environment=DISPLAY=:0
ExecStartPre=/bin/sleep 2
ExecStart=$KEYUYU_HOME/.venv-hub/bin/python $KEYUYU_HOME/pet-shell/main.py --mode auto
Restart=on-failure
RestartSec=4

[Install]
WantedBy=keyuyu.target
EOF

  cat > "$UNIT_DIR/keyuyu.target" <<EOF
[Unit]
Description=Keyuyu Full AI Companion Stack (with DeepSeek Harness)
Wants=dsh-web.service keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service

[Install]
WantedBy=default.target
EOF

  systemctl --user daemon-reload
  systemctl --user enable keyuyu.target keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service
  [[ -f "$UNIT_DIR/dsh-web.service" ]] && systemctl --user enable dsh-web.service
  echo "[OK] 已安装并启用开机自启 systemd user 服务：keyuyu.target（含 dsh-web.service）"
}

case "${1:-status}" in
  install-autostart)
    install_units
    ;;
  start)
    systemctl --user start keyuyu.target
    ;;
  stop)
    systemctl --user stop keyuyu-pet.service keyuyu-hub.service keyuyu-tts.service keyuyu-asr.service dsh-web.service keyuyu.target || true
    ;;
  restart)
    systemctl --user restart dsh-web.service keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service
    ;;
  status)
    systemctl --user status dsh-web.service keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service --no-pager || true
    ;;
  *)
    echo "用法: $0 {install-autostart|start|stop|restart|status}"
    exit 1
    ;;
esac
