# 外部大型软件、AI 模型与硬件 SDK 下载指南

为保持 `keyuyu-X64` 仓库轻量、纯净且严格遵守各方开源/商业授权协议，本仓库**不包含**任何超大模型权重、预训练底座、闭源厂商 SDK 或第三方角色模型。

所有外设与本地 AI 引擎均支持**按需安装、缺失时自动优雅降级**。请按你需要的模块参照下表下载放置：

---

## 1. 核心运行环境与大模型宿主

| 软件 | 大小 | 是否必需 | 官方获取方式 | 说明 |
| :--- | :---: | :---: | :--- | :--- |
| **Python 3.12 + `uv`** | ~50 MB | 必需 | https://docs.astral.sh/uv/ | 运行 `scripts/setup.sh` 自动创建 `.venv-hub` |
| **Node.js 24+** | ~45 MB | 使用 DSH 插件时必需 | https://nodejs.org/ | 驱动 `@keyuyu/dsh-plugin` |
| **DeepSeek Harness (DSH)** | ~120 MB | 推荐（可选 OpenAI 网关替代） | DeepSeek 官方渠道 | 挂载 `dsh-plugin/` 即可零魔改复用已登录模型 |
| **ffmpeg / libXss / xprop / PipeWire** | 系统包 | 推荐 | `sudo apt install ffmpeg x11-utils libxss1 pipewire-utils` | 音频转码、X11 窗口与键鼠空闲检测、麦克风采集 |

---

## 2. 本地 GPU 语音识别（Paraformer ASR，`:18791`）

| 组件 | 大小 | 放置路径 | 获取方式 |
| :--- | :---: | :--- | :--- |
| **FunASR Paraformer-zh + FSMN-VAD + CT-Punc** | ~2.1 GB | 自动下载至 `~/.cache/modelscope`（或设 `MODELSCOPE_CACHE=assets/asr_modelscope`） | 运行 `./services/asr_paraformer/install.sh` 后首次启动 `server.py` 自动从 [ModelScope FunASR](https://github.com/modelscope/FunASR) 拉取 |

---

## 3. 本地 GPU 语音合成（GPT-SoVITS，`:18792`，可选）

| 组件 | 大小 | 放置路径 | 获取方式 |
| :--- | :---: | :--- | :--- |
| **GPT-SoVITS 推理引擎与预训练底座**（含 `chinese-roberta-wwm-ext-large`、`chinese-hubert-base` 等） | ~7.4 GB | `services/tts_gptsovits/engine/`（需包含 `api_v2.py`） | 上游开源仓库：[RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) |
| **用户自备角色 TTS 权重**（`.ckpt` + `.pth`） | ~300 MB | `assets/gptsovits/default/GPT_weights_v5dev/` 与 `SoVITS_weights_v5dev/` | 请使用**你拥有合法授权或自行训练**的声音模型（本仓库不提供任何第三方版权角色语音） |
| **参考音频与情绪路由配置** | 数 MB | `assets/gptsovits/default/ref/emotions.json` 及对应 3~8 秒 `.wav` | 复制 `assets/gptsovits/default/ref/emotions.example.json` 为 `emotions.json` 并填入你的参考音频与文本 |
| **快轨短语音池 WAV（可选）** | ~15 MB | `assets/voice_pool/*.wav` | 配好 TTS 后运行 `.venv-hub/bin/python scripts/regen_voice_pool.py` 根据 `lines.json` 一键本地生成 |

> **性能优化补丁**：若使用 GPT-SoVITS v5dev，推荐参考 [patches/gptsovits_v5_ref_cache_guide.md](../patches/gptsovits_v5_ref_cache_guide.md) 为引擎加上「5 情绪显存常驻缓存 + v5 CFM Batch=4 批合成」，长文合成可提速 **2.8×**。

---

## 4. 视觉检测、主客识别与中文声纹 ONNX 模型（全链路可选）

全部使用开源 ONNX 模型，运行于 `onnxruntime-gpu`（无 GPU 时自动回退 CPU）：

| 模型 | 用途 | 约大小 | 放置路径 | 官方开源来源 |
| :--- | :--- | :---: | :--- | :--- |
| **YOLOv8n-Pose** | 17 关键点人体检测与云台追人 | ~13 MB | `assets/vision/yolov8n-pose.onnx` | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（导出 `yolo export model=yolov8n-pose.pt format=onnx`） |
| **YuNet (2023mar)** | 轻量化五官 5 点人脸检测与对齐 | ~0.2 MB | `assets/vision/face_detection_yunet_2023mar.onnx` | [OpenCV Zoo - face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| **ArcFace-R50 (w600k_r50)** | 512D 高精度主人/访客人脸识别 | ~166 MB | `assets/vision/w600k_r50.onnx` | [InsightFace buffalo_l](https://github.com/deepinsight/insightface) |
| **YoutuReID / OSNet ReID** | 768D / 512D 背身外观追踪 | ~38 MB | `assets/vision/osnet_reid.onnx` | [OpenCV Zoo - person_reid_youtu](https://github.com/opencv/opencv_zoo/tree/main/models/person_reid_youtu) |
| **CAM++ zh-CN (192D)** | 关灯/背身中文声纹验证 | ~28 MB | `assets/voiceprint/campplus_zh.onnx` | [ModelScope 3D-Speaker / speech_campplus_sv_zh-cn_16k-common](https://github.com/modelscope/3D-Speaker) |

---

## 5. 华捷艾米 A200 红外结构光 3D 深度 SDK（可选）

| 组件 | 放置路径 | 说明 |
| :--- | :--- | :--- |
| **Huajie IMI (ImiSDK) Linux x86_64** | `assets/vision/imi_sdk/repo/linux/{include,libs}/` | 闭源厂商硬件 SDK，请向华捷艾米官方获取；放入后执行 `./services/a200_depth/build.sh` 编译 `a200_depth_bridge`，并安装 `sudo cp config/55-iminect-usb.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules` |

---

## 6. 本地音乐 MCP 联动（YesPlayMusic 3.x，可选）

| 软件 | 大小 | 官方开源来源 | 说明 |
| :--- | :---: | :--- | :--- |
| **YesPlayMusic 3.2+**（含内置本地 MCP） | ~40 MB | 请从对应支持 MCP 的 YesPlayMusic 3.x 开源发布页下载 Linux AppImage / 解压版 | 启动并在设置中开启本地 MCP（默认 `http://127.0.0.1:18888/mcp`），Keyuyu Hub 自动探测并启用智能压音、歌词封面联动与 3D 挥手切歌 |

---

## 7. 虚拟伴侣前端渲染层说明（为什么不含 Live2D）

- 由于 Live2D Cubism Core SDK 及其模型生态采用**专有闭源商业许可**（不适合在纯开源项目中直接再分发），`keyuyu-X64` 默认在 [web/pet/app.js](../web/pet/app.js) 中内置了一套 **100% 原创、零依赖的 HTML5 Canvas 2D 虚拟伴侣渲染引擎**（支持 12 套情绪主题、视线跟随、自然眨眼、实时音频口型与 3D 景深视差）。
- 如果你希望接入自己的 2D/3D 形象：
  - **推荐纯开源方案**：接入 Three.js + `@pixiv/three-vrm`（MIT 协议）加载开源 **VRM 3D 模型**；
  - **自备其他渲染引擎**：仅需替换 `web/pet/app.js` 中的 `initAvatarCanvas()` / `drawCyberCompanion()` / `applyMotion()` 三个钩子，后端 WebSocket 事件协议（`pet.speak / pet.speak_chunk / vision.gaze / vision.air_hand / music.state`）完全保持兼容。
