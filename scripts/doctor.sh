#!/usr/bin/env bash
# 刻鱼鱼全链路环境与运行态健康自检（doctor.sh）。
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"
HUB_URL="${KEYUYU_HUB_URL:-http://127.0.0.1:18790}"

ok()   { printf "  [ OK ] %s\n" "$1"; }
warn() { printf "  [WARN] %s\n" "$1"; }
fail() { printf "  [FAIL] %s\n" "$1"; }

echo "================ 刻鱼鱼 (Keyuyu) 全链路健康自检 ================"
echo "KEYUYU_HOME: $KEYUYU_HOME"

echo ""
echo "1. DeepSeek Harness & 官方插件"
if [[ -x /opt/node24/bin/node && -f /opt/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js ]]; then
    ok "Node 24 ($(/opt/node24/bin/node -v)) 与官方 DSH 已就绪（未修改 /opt/dsh）"
    if grep -q "@keyuyu/dsh-plugin" "$HOME/.dsh/profiles/web/package.json" 2>/dev/null; then
        ok "官方插件 @keyuyu/dsh-plugin 已挂载至 ~/.dsh/profiles/web"
    else
        warn "官方插件尚未挂载至 ~/.dsh/profiles/web（请运行 scripts/setup.sh）"
    fi
else
    warn "未检测到 /opt/node24 或 /opt/dsh"
fi

echo ""
echo "2. 本地计算 GPU (Tesla T10 CUDA)"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO="$(nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader 2>/dev/null || true)"
    [[ -n "$GPU_INFO" ]] && ok "GPU: $GPU_INFO" || warn "nvidia-smi 无输出"
else
    warn "未检测到 nvidia-smi"
fi

echo ""
echo "3. 资产、视觉/声纹模型与语音池一致性"
ok "内置原创 Canvas 2D 虚拟伴侣渲染层已就绪（零专有模型依赖）"
if ls "$KEYUYU_HOME/assets/gptsovits/default"/*/*.ckpt >/dev/null 2>&1; then
    ok "GPT-SoVITS 用户自备权重已放置"
else
    warn "未检测到用户自备 GPT-SoVITS 权重（可选，详见 docs/DOWNLOADS.md）"
fi
[[ -f "$KEYUYU_HOME/assets/vision/yolov8n-pose.onnx" ]] && ok "YOLOv8n-Pose 模型就绪" || warn "缺少 yolov8n-pose.onnx（详见 docs/DOWNLOADS.md）"
[[ -f "$KEYUYU_HOME/assets/vision/w600k_r50.onnx" ]] && ok "ArcFace-R50 512D 主人人脸模型就绪" || warn "缺少 w600k_r50.onnx（详见 docs/DOWNLOADS.md）"
[[ -f "$KEYUYU_HOME/assets/vision/osnet_reid.onnx" ]] && ok "YoutuReID 768D 背身 ReID 模型就绪" || warn "缺少 osnet_reid.onnx（详见 docs/DOWNLOADS.md）"
[[ -f "$KEYUYU_HOME/assets/voiceprint/campplus_zh.onnx" ]] && ok "CAM++ 192D 中文声纹模型就绪" || warn "缺少 campplus_zh.onnx（详见 docs/DOWNLOADS.md）"
[[ -x "$KEYUYU_HOME/services/a200_depth/a200_depth_bridge" ]] && ok "A200 红外结构光 3D 桥接程序已编译" || warn "未编译 a200_depth_bridge（可选，需自备 ImiSDK 后运行 build.sh）"

python3 - "$KEYUYU_HOME" <<'PY' || true
import json, sys
from pathlib import Path
root = Path(sys.argv[1]) / "assets" / "voice_pool"
lines = json.loads((root / "lines.json").read_text(encoding="utf-8"))
man = json.loads((root / "manifest.json").read_text(encoding="utf-8")) if (root / "manifest.json").is_file() else {}
entries = man.get("entries", man) if isinstance(man, dict) else {}
missing = [k for k in lines if not (root / f"{k}.wav").is_file() or entries.get(k, {}).get("text") != lines[k]]
if not missing:
    print(f"  [ OK ] 预渲染刻鱼鱼短语音池完全同步 ({len(lines)} 条 WAV + manifest)")
else:
    print(f"  [WARN] 预渲染语音池有 {len(missing)} 条未同步: {missing[:5]}")
PY

echo ""
echo "4. 桌面感知、音频与外设权限"
[[ -n "${DISPLAY:-}" ]] && ok "X11 DISPLAY=$DISPLAY" || warn "当前 shell 未设置 DISPLAY（systemd 服务已自动注入 DISPLAY=:0）"
ldconfig -p 2>/dev/null | grep -q libXss.so.1 && ok "libXss.so.1 就绪（键鼠空闲检测）" || warn "缺少 libXss.so.1"
if command -v wpctl >/dev/null 2>&1; then
    if wpctl status -n 2>/dev/null | grep -qiE "timesintelli|usb.*audio.*input|alsa_input\.usb"; then
        ok "USB 4麦阵列 (Timesintelli) 已识别"
    else
        warn "未检测到 USB 麦克风"
    fi
fi
PORT=""
for p in /dev/ttyUSB* /dev/ttyACM*; do
    [[ -e "$p" ]] && { PORT="$p"; break; }
done
if [[ -n "$PORT" ]]; then
    if [[ -r "$PORT" && -w "$PORT" ]]; then
        ok "ESP32-S3 串口可读写：$PORT"
    else
        warn "检测到 ESP32-S3 串口 $PORT 但当前用户无读写权限"
    fi
else
    warn "未检测到 ESP32-S3 串口（已优雅降级）"
fi
if [[ -f /etc/udev/rules.d/55-iminect-usb.rules ]]; then
    ok "A200 红外结构光 USB udev 规则已安装"
else
    warn "未安装 /etc/udev/rules.d/55-iminect-usb.rules（A200 3D 深度不可用）"
fi
if [[ -f "$KEYUYU_HOME/config/keyuyu.local.toml" ]]; then
    PERM="$(stat -c '%a' "$KEYUYU_HOME/config/keyuyu.local.toml" 2>/dev/null || echo '')"
    [[ "$PERM" == "600" ]] && ok "keyuyu.local.toml 权限安全 (0600)" || warn "keyuyu.local.toml 权限为 $PERM（建议 chmod 600）"
fi

echo ""
echo "5. Systemd User 开机自启服务"
if command -v systemctl >/dev/null 2>&1; then
    for u in dsh-web.service keyuyu-asr.service keyuyu-tts.service keyuyu-hub.service keyuyu-pet.service; do
        st="$(systemctl --user is-active "$u" 2>/dev/null || true)"
        en="$(systemctl --user is-enabled "$u" 2>/dev/null || true)"
        if [[ "$st" == "active" && "$en" == "enabled" ]]; then
            ok "$u -> active (开机自启)"
        elif [[ "$st" == "active" ]]; then
            warn "$u -> active (未开机自启)"
        else
            warn "$u -> ${st:-inactive} (${en:-disabled})"
        fi
    done
fi

echo ""
echo "6. 在线中枢与全模块实时探测"
if curl -fsS --max-time 3 "$HUB_URL/api/health" >/tmp/keyuyu_health.json 2>/dev/null; then
    ok "Keyuyu Hub 在线 ($HUB_URL)"
    curl -fsS --max-time 3 "$HUB_URL/api/pet/state" >/tmp/keyuyu_pet.json 2>/dev/null || echo '{}' >/tmp/keyuyu_pet.json
    python3 - <<'PY' || true
import json
with open("/tmp/keyuyu_health.json", encoding="utf-8") as f:
    d = json.load(f)
with open("/tmp/keyuyu_pet.json", encoding="utf-8") as f:
    p = json.load(f)
print("       DSH 桥接:", "已连接" if d["hub"]["dsh_connected"] else "未连接（打开 DSH 后自动连上）")
for k, v in d["providers"].items():
    tag = "OK" if v["ok"] and not v["degraded"] else ("DEGRADED" if v["degraded"] else "FAIL")
    print(f"       Provider [{k:6s}] {tag:8s} - {v['detail']}")
circ = p.get("circadian") or {}
if circ:
    print(f"       自适应作息: mode={circ.get('mode')} | 阶段={circ.get('phase_cn')} | 本轮清醒={circ.get('awake_hours')}h | 画像={circ.get('pattern_label')}")
ident = p.get("identity") or {}
if ident:
    print(f"       视觉身份: state={ident.get('state')} | 人脸样本={ident.get('samples')} | 模型={ident.get('model')}")
vp = p.get("voiceprint") or {}
if vp:
    print(f"       声纹识别: ready={vp.get('ready')} | 样本={vp.get('samples')} | 模型={vp.get('model')}")
wake = p.get("wake") or {}
if wake:
    print(f"       关键词唤醒: enabled={wake.get('enabled')} | listening={wake.get('listening')} | 麦={wake.get('mic_target')}")
PY
    rm -f /tmp/keyuyu_health.json /tmp/keyuyu_pet.json
else
    warn "Keyuyu Hub 当前未运行（可执行 scripts/keyuyu-ctl.sh start 启动）"
fi
echo "================================================================"
