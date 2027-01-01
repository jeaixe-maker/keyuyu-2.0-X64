#!/usr/bin/env bash
# 安装 NVIDIA CUDA 本地 GPT-SoVITS 独立虚拟环境 (.venv-tts)
# 说明：本仓库不包含 7GB+ GPT-SoVITS 引擎与预训练底座权重，请先参考 docs/DOWNLOADS.md
# 将上游 GPT-SoVITS 克隆/放置到 services/tts_gptsovits/engine/ 目录后再启动服务。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PATH="$HOME/.local/bin:$PATH"

ENGINE_DST="$SCRIPT_DIR/engine"
if [[ ! -d "$ENGINE_DST" ]]; then
    echo "[HINT] 尚未检测到 $ENGINE_DST，请参考 docs/DOWNLOADS.md 下载 GPT-SoVITS 引擎并解压到此处。"
fi

cd "$KEYUYU_HOME"
uv venv --python 3.12 --seed .venv-tts
uv pip install --python .venv-tts/bin/python \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    "torch==2.6.0+cu124" "torchaudio==2.6.0+cu124" fastapi uvicorn httpx python-multipart PyYAML \
    "numpy<2.0" scipy librosa==0.10.2 resampy "matplotlib<3.10" tensorboard ffmpeg-python \
    numba "pytorch-lightning>=2.4" onnxruntime-gpu tqdm cn2an pypinyin g2p_en \
    sentencepiece "transformers>=4.51,<5" "peft<0.18.0" chardet psutil jieba \
    fast_langdetect wordsegment rotary_embedding_torch x-transformers \
    split-lang ToJyutping g2pk2 ko_pron opencc-python-reimplemented

# 无 python3-dev 时提供 jieba_fast 纯 Python 兼容层（直接复用 jieba）
SITE_PKG="$KEYUYU_HOME/.venv-tts/lib/python3.12/site-packages"
mkdir -p "$SITE_PKG/jieba_fast"
cat > "$SITE_PKG/jieba_fast/__init__.py" <<'EOF'
import sys
import jieba
import jieba.posseg as posseg
from jieba import *  # noqa: F401,F403

sys.modules["jieba_fast.posseg"] = posseg
EOF

.venv-tts/bin/python -c "import torch; print('TTS VENV READY | CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
