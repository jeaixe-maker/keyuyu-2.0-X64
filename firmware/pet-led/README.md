# PetLED — ESP32-S3 USB 串口 ARGB 灯带固件

极简、免配网的 ESP32-S3 ARGB 串口控制器固件（Arduino + FastLED >= 3.10.9），默认控制 `GPIO38` 上的 144 颗 WS2812B 灯珠（GRB）。

## 串口控制协议（115200 bps）
- `RGB r g b bri` → `OK`（平滑过渡至目标 RGB 与亮度 `0~255`）
- `OFF` → `OK`
- `STATE` → 一行 JSON 状态
- `PING` → `PONG`

## 接线要点
- `GPIO38` → 灯带 `DIN`（长线可串 330Ω 电阻）
- `GND` → ESP32、灯带与独立 5V 电源三处共地
- `5V` → 144 颗灯珠需独立 5V ≥ 3A 电源供电，避免 USB 供电不足闪烁
- 建议使用 CH343 COM 口（`/dev/ttyACM0`）通信；Keyuyu Hub 关闭串口时会自动清除 `HUPCL` 防止复位并锁定常亮星云紫。
