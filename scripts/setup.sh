#!/usr/bin/env bash
# 刻鱼鱼一键初始化脚本（安全可重复执行，绝不修改 DeepSeek Harness 核心源码）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export PATH="$HOME/.local/bin:/opt/node24/bin:$PATH"

echo "=== 1. 导入老备份固定资产（只读复制） ==="
"$SCRIPT_DIR/import_assets.sh"

echo "=== 2. 检查/安装 uv 与 Hub 虚拟环境 (.venv-hub) ==="
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
cd "$KEYUYU_HOME"
[[ -d .venv-hub ]] || uv venv --python 3.12 --seed .venv-hub
uv pip install --python .venv-hub/bin/python -e "./hub[dev,shell]"

echo "=== 3. 注册官方 DeepSeek Harness 插件 (@keyuyu/dsh-plugin -> web profile) ==="
DSH_BIN="/opt/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js"
NODE24="/opt/node24/bin/node"
if [[ -x "$NODE24" && -f "$DSH_BIN" ]]; then
    if ! command -v pnpm >/dev/null 2>&1; then
        mkdir -p "$HOME/.local/bin"
        npm --prefix "$HOME/.local/lib/pnpm-cli" install pnpm --silent
        ln -sf "$HOME/.local/lib/pnpm-cli/node_modules/.bin/pnpm" "$HOME/.local/bin/pnpm"
    fi
    "$NODE24" "$DSH_BIN" plugin --profile web add "link:$KEYUYU_HOME/dsh-plugin"
else
    echo "[WARN] 未检测到 /opt/dsh 或 /opt/node24，跳过 DSH 插件注册。"
fi

echo "=== 4. 生成桌面快捷方式模板 ==="
mkdir -p "$SCRIPT_DIR/desktop"
cat > "$SCRIPT_DIR/desktop/keyuyu-console.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=刻鱼鱼 · 鱼塘阅读台
Comment=启动刻鱼鱼中枢并打开鱼塘与今日日报阅读界面
Exec=bash -c '"$KEYUYU_HOME/scripts/start.sh" && xdg-open http://127.0.0.1:18790/'
Icon=applications-multimedia
Terminal=false
Categories=Utility;AudioVideo;
EOF

cat > "$SCRIPT_DIR/desktop/keyuyu-pet.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=刻鱼鱼 · 虚拟伴侣桌宠
Comment=启动刻鱼鱼中枢与 2D 虚拟伴侣 透明桌面挂件
Exec=bash -c '"$KEYUYU_HOME/scripts/start.sh" --with-pet'
Icon=applications-games
Terminal=false
Categories=Utility;
EOF
chmod +x "$SCRIPT_DIR/desktop/"*.desktop

echo "=== 5. 检查串口与外设权限 ==="
if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "dialout"; then
    echo "[提示] 当前用户 $USER 尚未加入 dialout 组，ESP32-S3 灯带 (/dev/ttyACM0) 将以只读降级模式运行。"
    echo "       如需点亮灯带，请手动执行以下任一命令后重新登录："
    echo "       sudo usermod -aG dialout $USER"
    echo "       或添加 udev 规则：echo 'SUBSYSTEM==\"tty\", ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"55d3\", MODE=\"0666\"' | sudo tee /etc/udev/rules.d/99-ch343.rules && sudo udevadm control --reload-rules && sudo udevadm trigger"
fi

echo ""
echo "基础初始化完成！可选下一步："
echo "  - 安装 Tesla T10 本地 Paraformer ASR : $KEYUYU_HOME/services/asr_paraformer/install.sh"
echo "  - 安装 Tesla T10 本地刻鱼鱼 GPT-SoVITS : $KEYUYU_HOME/services/tts_gptsovits/install.sh"
echo "  - 执行全链路健康自检                 : $KEYUYU_HOME/scripts/doctor.sh"
