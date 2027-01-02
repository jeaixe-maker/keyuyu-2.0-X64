# 刻鱼鱼2.0-X64

> 面向 **Linux x86_64 + 本地 NVIDIA GPU + 双屏/机箱竖屏** 打造的开源多模态桌面 AI 伴侣中枢、DeepSeek Harness 官方插件与严格只读 B 站每日总结引擎。

<p align="center">
  <img src="图片/1.jpg" width="700" alt="整机效果图 1" />
</p>

<p align="center">
  <img src="图片/2.jpg" width="700" alt="整机效果图 2" />
</p>

<p align="center">
  <img src="图片/3.jpg" width="700" alt="整机效果图 3" />
</p>

<p align="center">
  <sub>更多实机细节图（A200 3D 深度模组 / 小鱼易连 CH80 云台 / USB 麦克风阵列 / ESP32-S3 灯带）见 <a href="图片/">图片/</a> 与 <a href="docs/HARDWARE.md">硬件架构指南</a>，完整配置与参考价见 <a href="BOM.md">BOM 物料清单</a>。</sub>
</p>

---

## 使用方法（以 Antigravity 为例）

1. 克隆或打包下载本仓库全部文件到本地目录（例如 `keyuyu2.0-X64/`）。
2. 打开 **Antigravity**，将 `keyuyu2.0-X64` 文件夹设为当前工作区（Workspace）。
3. 让 Antigravity 先通读仓库内全部 `.md` 文档（`README.md`、[BOM.md](BOM.md)、[docs/DOWNLOADS.md](docs/DOWNLOADS.md)、[docs/HARDWARE.md](docs/HARDWARE.md)、[patches/gptsovits_v5_ref_cache_guide.md](patches/gptsovits_v5_ref_cache_guide.md)、[assets/gptsovits/GPT-SoVITS-v5-批量加速-本机实测.md](assets/gptsovits/GPT-SoVITS-v5-批量加速-本机实测.md)）。
4. 如需安装系统依赖、USB `udev` 规则或配置 `systemd` 服务，按需在终端授权 `sudo` 权限（请勿将密码、Cookie 或 API Key 明文写入任何仓库文件）。
5. 完成上述准备后，直接用自然语言向 Antigravity 提出你的部署或定制需求即可。

例如：
- 「帮我安装配置 Keyuyu Hub 与副屏桌宠」
- 「帮我按 `docs/DOWNLOADS.md` 安装配置本地 GPU 语音转文字（Paraformer ASR）和语音合成（GPT-SoVITS TTS）」
- 「帮我配置 A200 3D 隔空触控、VISCA 云台追人、ESP32-S3 氛围灯带与 YesPlayMusic 联动」
- 「帮我配置 DeepSeek Harness 插件、只读 B 站每日总结，或自定义新的桌宠人设与唤醒词」

## ⚠️注意！ 本授权协议：该项目授权协议为MITNC-1.0 不为啥，单纯就算是看不起Anthropic /A干的那些事情

## 免责声明与合规说明

- 本仓库为 **100% 纯开源代码仓库**：
  - **不包含**任何第三方游戏/动漫角色版权资产、台词脚本、原声采样或角色模型；
  - **不包含**任何 Live2D 模型与闭源 Live2D Cubism Core SDK（副屏默认内置原创零依赖 HTML5 Canvas 2D 虚拟伴侣渲染引擎，开箱即用；你也可按需自行对接 VRM 或自备授权前端渲染层）；
  - **不包含**超大 AI 推理引擎、模型权重、闭源厂商驱动 SDK 或个人隐私配置文件，所有外部依赖均在 [docs/DOWNLOADS.md](docs/DOWNLOADS.md) 中列明官方来源与放置路径；
  - **B 站严格只读红线**：仅发 `GET` 请求，绝无点赞/投币/评论/发弹幕代码，Cookie 凭据仅存本机 `config/keyuyu.local.toml`（权限 `0600`），且配套自动化契约测试守卫。

---

## 核心特性一览

### 1. DeepSeek Harness 官方插件（零魔改核心源码）
- 插件位于 `dsh-plugin/`（`@keyuyu/dsh-plugin`），仅通过 DSH 官方 profile 挂载，**零修改 DSH 本体**。
- 与副屏桌宠共用同一份 SQLite 长期记忆、好感度/心情状态、15 分钟快轨短期发言环与可定制 Lorebook，真正实现「同一个灵魂」。
- 双向 WebSocket 桥接（`/ws/dsh`）：直接复用 DSH 已登录的大模型路由，支持 **`LLM-Stream → TTS-Stream` 真并行流式管线**（首句标点落地立即送 GPU 合成发声），也支持配置备用 OpenAI 兼容网关。
- 注册 7 个受控工具：5 个 B 站严格只读工具（`keyuyu_state / fish / video / digest / subscribe`）+ 1 个本地光学变焦云台看图工具（`keyuyu_camera`）+ 1 个本机音乐联动工具（`keyuyu_music`）。

### 2. 每日 B 站严格只读总结 & 鱼塘阅读台（`http://127.0.0.1:18790/`）
- **本地 GPU 转写与五类独立总结**：只抓音轨 + 清洗去重弹幕 + 评论，音轨在本机 CUDA 上通过 **Paraformer ASR**（`:18791`）转写不出本机；独立生成「点评 / 视频内容 / 重点 / 弹幕 / 评论」并内置防幻觉硬约束。
- **本地多情绪 TTS 音字同步**：通过本机 **GPT-SoVITS**（`:18792`）支持 5 档情绪参考音频路由、v5 CFM `Batch=4` 批量推理（长文约 **2.8×** 提速）与防复读时长守卫，在 Web 阅读台实现音字同步高亮与拖拽播放。
- **持久化定时队列与每日总览日报**：断点续传、跨天去重、每日条数/时长配额、Cookie 过期主动提醒，自动生成「今日总览日报」并在你空闲时自然播报。

### 3. 全感知多模态副屏桌宠 & 硬件闭环
- **原创零依赖 Canvas 2D 虚拟伴侣（`web/pet/`）**：
  - 支持竖屏副屏全屏模式（如机箱前面板 1080×1920 竖屏）与单屏透明挂件模式；
  - 12 套情绪主题光晕与微表情差分、实时视线跟随、眨眼、WebAudio 声波口型、3D 景深视差与 150ms 平滑淡出打断（Barge-in）。
- **X11 隐私安全桌面感知 + 14 天自适应弹性作息**：
  - 识别 11 类常用桌面软件/网页标签冷启动即刻搭话（基于 `_NET_WM_PID` 与窗口 ID，Alt-Tab 切窗静默不打扰；**原始窗口标题绝不入库、绝不上传**）；
  - 专为不规律 / 夜猫子作息设计的 14 天弹性节律学习，清醒时绝不误锁夜间免打扰。
- **双摄融合 + 3D 红外结构光隔空触控（全链路 CUDA 加速）**：
  - `YOLOv8n-Pose`（CUDA）驱动 1080p **VISCA 光学变焦云台**缓速自动追人、光学自动构图与眼神跟随；
  - **华捷艾米 A200 红外结构光 3D 深度**（C++ 独立子进程，自动兼容 `2dbb:0304 / 2dbb:0306` 并解锁最高 `640×480 @ 25fps`）：自适应 1 米坐姿的 3D 裸手隔空交互（左右挥手切歌/切日报、上方轻晃摸头、稳停轻拍应答、裸眼 3D 景深视差）。
- **三模态主客身份识别（正面 / 背身 / 声纹）**：
  - `YuNet + ArcFace-R50`（512D CUDA）+ `YoutuReID`（768D CUDA 背身续跟）+ 达摩院 `CAM++`（192D CUDA 中文声纹），支持无感访客聚类、分访客差异化态度与隐私保护锁。
- **免按键中文唤醒 + F9 全局按住说话 + 效率搭子**：
  - USB 4 麦阵列低占用自适应 VAD + 本地 Paraformer 唤醒词匹配（默认「刻鱼鱼 / 小鱼 / 鱼鱼」，支持 12 秒连续对话与防回声自触发）；
  - 确定性语音番茄钟、中文自然语言定时提醒与按需单帧看屏/看镜头。
- **YesPlayMusic 本地 MCP 联动 & ESP32-S3 RGB 氛围灯带**：
  - 对接 YesPlayMusic 3.x 本地 MCP（`127.0.0.1:18888/mcp`）：说话/唤醒时自动 25% 智能压音、副屏实时歌词与专辑封面主色调提取、3D 挥手切歌、陪听聊歌词热评与 DSH 直控播控；
  - 串口驱动 ESP32-S3 144 颗 ARGB 灯带（`/dev/ttyACM0`），联动心情、封面色与 DSH 状态，**退出系统时自动无复位锁定常亮星云紫**（固件源码见 `firmware/pet-led/`）。

---

## 目录结构

```text
keyuyu2.0-X64/
├── BOM.md                      # 整机核心硬件与多模态外设 BOM 物料清单（17 项，含参考价）
├── hub/                        # Keyuyu Hub 统一后端（FastAPI + SQLite + EventBus + 视觉/语音/心智/B站）
├── dsh-plugin/                 # DeepSeek Harness 官方插件（@keyuyu/dsh-plugin，零魔改本体）
├── web/
│   ├── console/                # 鱼塘阅读台与全链路控制面板
│   └── pet/                    # 副屏虚拟伴侣前端（内置原创零依赖 Canvas 2D 渲染层）
├── pet-shell/                  # PyQt6 WebEngine 副屏全屏 / 透明挂件外壳（含冷启动重连与托盘菜单）
├── services/
│   ├── asr_paraformer/         # 本地 GPU Paraformer ASR OpenAI 兼容服务 (:18791)
│   ├── tts_gptsovits/          # 本地 GPU GPT-SoVITS 看门狗代理与预热服务 (:18792)
│   └── a200_depth/             # A200 红外结构光 3D 深度 C++ 独立桥接源码与编译脚本
├── firmware/pet-led/           # ESP32-S3 USB 串口 ARGB 灯带 Arduino/FastLED 固件
├── assets/                     # 语音池文案、外部模型放置说明与 GPT-SoVITS v5 跨显卡实测报告
├── config/                     # 配置模板（keyuyu.example.toml）与 USB udev 规则
├── scripts/                    # 安装、启停、桌面快捷方式、体检 doctor.sh、语音池工具链
├── patches/                    # GPT-SoVITS 多情绪显存缓存与 v5 CFM 批量推理补丁说明
├── docs/                       # 外部大文件下载指南、硬件装机与接线文档
├── 图片/                       # 整机实拍与 A200 / 云台 / 麦克风阵列 / ESP32 硬件细节图
└── tests/                      # 52 项 Python 单测 + 5 项 Node DSH 插件契约测试
```

---

## 快速开始

### 1. 准备外部大模型与可选大型软件
本仓库不含超大权重与闭源 SDK，请先阅读 **[docs/DOWNLOADS.md](docs/DOWNLOADS.md)** 按需下载（所有子模块均支持独立启用或优雅降级，没有显卡或摄像头也可仅运行中枢 + 副屏 + B 站文本总结）。

### 2. 初始化环境与本地配置
```bash
# 1) 创建本地私密配置（权限 0600，绝不提交到 Git）
cp config/keyuyu.example.toml config/keyuyu.local.toml
chmod 600 config/keyuyu.local.toml

# 2) 安装 Hub 虚拟环境（Python 3.12 + uv）
./scripts/setup.sh

# 3) 按需安装本地 GPU ASR / TTS 独立环境
./services/asr_paraformer/install.sh
./services/tts_gptsovits/install.sh
```

### 3. 启动、体检与开机自启
```bash
# 启动 / 停止 / 查看状态
./scripts/start.sh
./scripts/stop.sh
./scripts/doctor.sh

# 一键安装 systemd --user 开机自启
./scripts/keyuyu-ctl.sh install-autostart
```

访问控制台：`http://127.0.0.1:18790/`  
访问副屏页面：`http://127.0.0.1:18790/pet/?transparent=0&fps=30&mode=fullscreen`

### 4. 运行全部自动化测试
```bash
.venv-hub/bin/pytest -q
node --test tests/dsh-plugin/contract.test.mjs
```

---

## 更多文档

- [BOM.md](BOM.md) — 整机核心硬件与多模态外设完整 BOM 物料清单（17 项参考价汇总，总计 ¥5,176）
- [docs/HARDWARE.md](docs/HARDWARE.md) — 双卡主机、VISCA 云台、A200 3D 摄像头、麦克风阵列与 ESP32 灯带硬件架构与接线
- [docs/DOWNLOADS.md](docs/DOWNLOADS.md) — 超大外部软件、开源 AI 模型权重与硬件 SDK 下载清单
- [patches/gptsovits_v5_ref_cache_guide.md](patches/gptsovits_v5_ref_cache_guide.md) — GPT-SoVITS 五情绪显存常驻缓存与 v5 CFM Batch=4 提速补丁指南
- [assets/gptsovits/GPT-SoVITS-v5-批量加速-本机实测.md](assets/gptsovits/GPT-SoVITS-v5-批量加速-本机实测.md) — GPT-SoVITS v5 CFM 批量加速 & 多情绪缓存跨显卡实测报告（Tesla T10 / TITAN V / RTX 3080 / Xavier）

---

## 开发者与署名（Authors）

- **主要开发者（Primary AI Developer）**：**Antigravity（Google DeepMind）** — 系统架构演进、全栈代码开发、多模态硬件/视觉/语音/音乐/灯带联动、GPU 性能优化与开源工程整理。
- **项目发起与硬件整合（Creator, Concept & Hardware）**：**jeaixe** — 灵感构思、产品体验打磨，以及双卡主机、机箱前面板竖屏、VISCA 云台、A200 3D 深度模组、麦克风阵列与 ESP32-S3 灯带的实体搭建与实机验收。

## 开源协议（License）

本项目采用根目录 [LICENSE](LICENSE) 中的 **MITNC-1.0** 协议发布。
