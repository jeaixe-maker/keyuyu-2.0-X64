#!/usr/bin/env bash
# 安装 Tesla T10 (CUDA sm_75) 本地 Paraformer ASR 独立虚拟环境 (.venv-asr)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEYUYU_HOME="${KEYUYU_HOME:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PATH="$HOME/.local/bin:$PATH"

cd "$KEYUYU_HOME"
uv venv --python 3.12 --seed .venv-asr
uv pip install --python .venv-asr/bin/python \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    torch torchaudio fastapi uvicorn python-multipart funasr modelscope

.venv-asr/bin/python -c "import torch, funasr; print('ASR VENV READY | CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
