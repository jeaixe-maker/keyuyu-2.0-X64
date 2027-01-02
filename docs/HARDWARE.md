# 硬件参考架构与外设接线指南

`keyuyu-X64` 既可以纯软件运行在普通 Linux 桌面电脑上，也专为**多模态具身机箱桌宠主机**做了深度软硬件协同优化。

<p align="center">
  <img src="/图片/1.jpg" width="700" alt="效果图" />
</p>

## 1. 参考主机配置（实测稳定运行）

| 模块 | 参考硬件 | 职责与资源占用 |
| :--- | :--- | :--- |
| **系统与 CPU** | Ubuntu 24.04 LTS (`x86_64`) / 6C12T + 32 GB RAM | Hub 中枢、X11 桌面感知、RTSP 抽帧与 Web 控制台 |
| **计算卡 GPU** | NVIDIA Tesla T10 16GB（无显示输出，CUDA `sm_75`） | 常驻 Paraformer ASR + GPT-SoVITS（含 5 情绪显存缓存）+ YOLOv8n-Pose + ArcFace + YoutuReID + CAM++，总显存约 `6.1 GB / 16 GB` |
| **亮机显示卡** | 独立低功耗显示卡（如 AMD Oland / 核显） | 驱动主屏 `1920×1080` + 副屏竖屏 `1080×1920`（可直接嵌入机箱前面板） |
| **光学云台摄像头** | 1080p RTSP + UDP 1259 VISCA 光学变焦云台 | 广角人体骨架追踪、主人自动追人/光学自动构图、`keyuyu_camera` 光学放大看细节 |
| **3D 红外深度相机** | 华捷艾米 A200（`2dbb:0304` 480×480 或 `2dbb:0306` 640×480 @ 25fps） | 建议直接架设在云台镜头正下方随镜头转向；提供 1 米坐姿自适应 3D 隔空挥手切歌、上方摸头、稳停拍一拍与裸眼 3D 景深视差 |
| **拾音麦克风** | USB 多麦阵列（PipeWire 共享流） | 远场免按键关键词唤醒 + 主屏全局 `F9` 按住说话 + 中文声纹验证 |
| **氛围灯带** | ESP32-S3（CH343 USB 串口 `/dev/ttyACM0`）+ 5V 独立供电 WS2812B ARGB | 联动心情、音乐专辑封面主色、说话声波、手势反馈与 DSH 状态；退出系统时无复位锁定常亮星云紫 |

---

## 2. ESP32-S3 ARGB 灯带接线与固件烧录
<p align="center">
  <img src="/图片/ESP32/2.jpg" width="700" alt="效果图" />
</p>

<p align="center">
  <img src="/图片/ESP32/1.jpg" width="700" alt="效果图" />
</p>

固件源码位于 [firmware/pet-led/pet_led/pet_led.ino](../firmware/pet-led/pet_led/pet_led.ino)（Arduino + `FastLED >= 3.10.9`）：
```text
ESP32-S3 (COM / CH343 USB)        WS2812B / 机箱 5V 3-pin ARGB
──────────────────────────        ────────────────────────────
GPIO38 ──(可选 330Ω)────────────▶ DIN
GND    ─────────────────────────  GND   ← 务必三处共地（ESP32 / 灯带 / 5V 电源）
                                  5V    ← 独立 5V ≥ 3A 电源（144 颗全亮切勿走 USB 供电）
                                  
- **串口协议（115200 bps，换行分隔）**：
  - `RGB r g b bri` → `OK`（平滑过渡到目标颜色与亮度）
  - `OFF` → `OK`
  - `PING` → `PONG`
  - `STATE` → 一行 JSON 状态
- **无复位退出常亮**：主机驱动 [led.py](../hub/keyuyu_hub/providers/led.py) 在打开与关闭串口时自动清除 POSIX `termios.HUPCL`，防止 CH343 关闭串口时拉低 DTR/RTS 复位板子，并在退出时下发常亮星云紫 `RGB 155 85 255 160`。
(主要采用USB串口模式进行通讯，同时也保留wifi连接功能)
```
---

## 3. A200 3D 深度摄像头权限与 1 米坐姿说明
<p align="center">
  <img src="/图片/A200/1.jpg" width="700" alt="效果图" />
</p>

```text
1. 安装 udev 规则（普通用户免 root 读取全系 `2dbb` 设备）：
   ```bash
   sudo cp config/55-iminect-usb.rules /etc/udev/rules.d/55-iminect-usb.rules
   sudo udevadm control --reload-rules
   sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=2dbb
   ```
2. 编译独立 C++ 桥接器（放入 ImiSDK 后）：
   ```bash
   ./services/a200_depth/build.sh
   ```
3. **自适应交互距离**：手势检测器会根据实测入座躯干距离自动调整交互层（`18 ~ min(82cm, 躯干距离 - 16cm)`），支持坐在机箱前 1 米处直接伸手：
   - **平举左右挥手**：放歌时切下一首 / 上一首，未放歌时切换 B 站鱼塘点评；
   - **上方轻晃往返**：隔空摸头（高优先级，防挥手/轻拍抢跑）；
   - **稳停 0.5 秒**：隔空拍一拍（优先播日报，否则快轨应答）。

## 4.USB麦克风板
   购买支持Linux系统免驱动的即可
