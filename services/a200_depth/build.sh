#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDK_DIR="$ROOT/assets/vision/imi_sdk/repo/linux"
OUT="$ROOT/services/a200_depth/a200_depth_bridge"

if [[ ! -d "$SDK_DIR/libs" ]]; then
  echo "缺少 HJIMI ImiSDK：$SDK_DIR/libs" >&2
  exit 1
fi

g++ -O2 "$ROOT/services/a200_depth/a200_depth_bridge.cpp" \
  -I"$SDK_DIR/include" \
  -L"$SDK_DIR/libs" \
  -Wl,-rpath,"$SDK_DIR/libs" \
  -liminect -ldl \
  -o "$OUT"

echo "Built $OUT"
