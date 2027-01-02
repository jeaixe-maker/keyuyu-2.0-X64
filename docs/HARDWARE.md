# 硬件参考架构与外设接线指南

`keyuyu2.0-X64` 既可以纯软件运行在普通 Linux 桌面电脑上，也专为**多模态具身机箱桌宠主机**做了深度软硬件协同优化。完整硬件采购清单与参考价格见根目录 **[BOM.md](../BOM.md)**。

<p align="center">
  <img src="../图片/1.jpg" width="700" alt="整机实拍图 1" />
</p>

<p align="center">
  <img src="../图片/4.jpg" width="345" alt="整机细节图 4" />
  <img src="../图片/5.jpg" width="345" alt="整机细节图 5" />
</p>

---

## 1. 参考主机配置（实测稳定运行）

| 模块 | 参考硬件 | 职责与资源占用 |
| :--- | :--- | :--- |
| **系统与 CPU / 内存** | Ubuntu 24.04 LTS (`x86_64`) / AMD Ryzen 5 3600（6C12T）+ 32 GB DDR4 3600 | Hub 中枢、X11 桌面感知、RTSP 抽帧与 Web 控制台 |
| **主板与供电** | 七彩虹 CVN X570M GAMING FROZEN + 航嘉 GX750 全模组电源 | 双 PCIe 插槽稳定跑亮机卡 + 算力卡；BIOS 开启 `Above 4G Decoding` |
| **算力卡 GPU** | NVIDIA Tesla T10 16GB（无显示输出，CUDA `sm_75`，配独立 PWM 调速器） | 常驻 Paraformer ASR + GPT-SoVITS（含 5 情绪显存缓存）+ YOLOv8n-Pose + ArcFace + YoutuReID + CAM++，总显存约 `6.1 GB / 16 GB` |
| **亮机显示卡** | AMD Radeon R7 250 2GB（或其他低功耗独显/核显） | 驱动主屏 `1920×1080` + 机箱前面板 1080P 竖屏副屏（`1080×1920`），不抢占算力卡显存 |
| **光学云台摄像头** | 小鱼易连 CH80（1080p RTSP + UDP 1259 / TCP 5678 VISCA） | 广角人体骨架追踪、主人自动追人/光学自动构图、`keyuyu_camera` 光学放大看细节 |
| **3D 红外深度相机** | 华捷艾米 A200 V5（`2dbb:0304` 480×480 或 `2dbb:0306` 640×480 @ 25fps） | 架设在云台镜头正下方随镜头转向；提供 1 米坐姿自适应 3D 隔空挥手切歌、上方摸头、稳停拍一拍与裸眼 3D 景深视差 |
| **拾音麦克风** | VAUN USB 拾音模拟传输 麦克风阵列（PipeWire 共享流） | 远场免按键关键词唤醒 + 主屏全局 `F9` 按住说话 + 中文声纹验证 |
| **氛围灯带控制** | 乐鑫 ESP32-S3（CH343 USB 串口 `/dev/ttyACM0`）+ 5V 3 针 ARGB 控制器/灯带 | 联动心情、音乐专辑封面主色、说话声波、手势反馈与 DSH 状态；退出系统时无复位锁定常亮星云紫 |

---

## 2. ESP32-S3 ARGB 灯带接线与固件烧录

<p align="center">
  <img src="../图片/ESP32/2.jpg" width="345" alt="ESP32 接线图 2" />
  <img src="../图片/ESP32/1.jpg" width="345" alt="ESP32 接线图 1" />
</p>

固件源码位于 [firmware/pet-led/pet_led/pet_led.ino](../firmware/pet-led/pet_led/pet_led.ino)（Arduino + `FastLED >= 3.10.9`）：

```text
ESP32-S3 (COM / CH343 USB)        WS2812B / 机箱 5V 3-pin ARGB
──────────────────────────        ────────────────────────────
GPIO38 ──(可选 330Ω)────────────▶ DIN
GND    ─────────────────────────  GND   ← 务必三处共地（ESP32 / 灯带 / 5V 电源）
                                  5V    ← 独立 5V ≥ 3A 电源（144 颗全亮切勿走 USB 供电）
```

- **通信方式**：主要采用 **USB 串口模式** 进行稳定低延迟通信，同时也保留 Wi-Fi 连接扩展能力。
- **串口协议（115200 bps，换行分隔）**：
  - `RGB r g b bri` → `OK`（平滑过渡到目标颜色与亮度 `0~255`）
  - `OFF` → `OK`
  - `PING` → `PONG`
  - `STATE` → 一行 JSON 状态
- **无复位退出常亮**：主机驱动 [led.py](../hub/keyuyu_hub/providers/led.py) 在打开与关闭串口时自动清除 POSIX `termios.HUPCL`，防止 CH343 关闭串口时拉低 DTR/RTS 复位板子，并在退出时下发常亮星云紫 `RGB 155 85 255 160`。

---

## 3. A200 3D 深度摄像头权限与 1 米坐姿说明

<p align="center">
  <img src="../图片/A200/1.jpg" width="345" alt="A200 深度摄像头实拍 1" />
  <img src="../图片/A200/2.jpg" width="345" alt="A200 深度摄像头实拍 2" />
</p>

<p align="center">
  <img src="../图片/A200/3.jpg" width="345" alt="A200 深度摄像头实拍 3" />
  <img src="../图片/A200/4.jpg" width="345" alt="A200 深度摄像头实拍 4" />
</p>

1. 安装 `udev` 规则（普通用户免 root 读取全系 `2dbb` 华捷艾米设备）：

```bash
sudo cp config/55-iminect-usb.rules /etc/udev/rules.d/55-iminect-usb.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=usb --attr-match=idVendor=2dbb
```

2. 按 [docs/DOWNLOADS.md](DOWNLOADS.md) 放入厂商 ImiSDK 后，编译独立 C++ 桥接器（自动适配 `2dbb:0304 / 2dbb:0306` 并解锁最高 `640×480 @ 25fps`）：

```bash
./services/a200_depth/build.sh
```

3. **自适应交互距离**：手势检测器会根据实测入座躯干距离自动调整交互层（`18 ~ min(82cm, 躯干距离 - 16cm)`），支持坐在机箱前 1 米处直接伸手：
   - **平举左右挥手**：放歌时切下一首 / 上一首，未放歌时切换 B 站鱼塘点评；
   - **上方轻晃往返**：隔空摸头（高优先级，防挥手/轻拍抢跑）；
   - **稳停 0.5 秒**：隔空拍一拍（优先播日报，否则快轨应答）。

---

## 4. USB 麦克风阵列板

<p align="center">
  <img src="../图片/Microphone%20Board/1.png" width="345" alt="USB 麦克风阵列板 1" />
  <img src="../图片/Microphone%20Board/2.png" width="345" alt="USB 麦克风阵列板 2" />
</p>

- 购买支持 **Linux 系统免驱动（标准 USB Audio Class / UAC）** 的 USB 麦克风阵列板即可（实机使用 **VAUN USB 拾音模拟传输麦克风阵列**）。
- 系统通过 PipeWire / PulseAudio 共享采集流，同时供给远场中文唤醒词检测、F9 全局按住说话与 CAM++ 声纹识别，无需独占 ALSA 设备。

---

## 5. VISCA 光学变焦云台摄像头（小鱼易连 CH80）

<p align="center">
  <img src="../图片/Web%20camera/1.jpg" width="345" alt="小鱼易连 CH80 云台 1" />
  <img src="../图片/Web%20camera/2.jpg" width="345" alt="小鱼易连 CH80 云台 2" />
</p>

<p align="center">
  <img src="../图片/Web%20camera/3.jpg" width="228" alt="小鱼易连 CH80 云台 3" />
  <img src="../图片/Web%20camera/4.jpg" width="228" alt="小鱼易连 CH80 云台 4" />
  <img src="../图片/Web%20camera/5.jpg" width="228" alt="小鱼易连 CH80 云台 5" />
</p>

- 支持 **RTSP 1080p 主/副码流** 与 **VISCA-over-IP** 控制（优先超低延迟 **UDP 1259**，自动回退 **TCP 5678**）。
- 在 `config/keyuyu.local.toml` 中配置 `ptz_host` 与 RTSP 地址后，即可开启 `YOLOv8n-Pose` 缓速自动追人、光学自动构图与控制台手动方向/回中控制。
- A200 红外深度模组可直接固定在 CH80 镜头正下方，云台转向时 3D 深度视角同步跟随主人。
