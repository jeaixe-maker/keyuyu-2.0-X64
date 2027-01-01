// 华捷艾米（HJIMI）A200 红外结构光 3D 深度采集桥接进程
// 独立进程隔离运行：把毫米级 uint16 深度帧流式输出到 stdout，供 Keyuyu Hub Python 实时解析；
// 退出时安全关闭红外激光投射器与设备句柄，绝不拖垮主进程。
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <unistd.h>

#include "ImiNect.h"

static std::atomic<bool> g_stop{false};

static void on_signal(int) {
    g_stop.store(true);
}

static bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w <= 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

int main(int argc, char** argv) {
    int target_fps = 6;
    if (argc >= 2) {
        int v = std::atoi(argv[1]);
        if (v >= 1 && v <= 30) target_fps = v;
    }

    // 把 SDK 内部的 stdout 杂讯全部重定向到 stderr，保留 frame_fd 传输 100% 纯净二进制深度帧
    int frame_fd = ::dup(STDOUT_FILENO);
    if (frame_fd < 0) return 9;
    ::dup2(STDERR_FILENO, STDOUT_FILENO);

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    // 兼容 Ubuntu 24.04 libusb 1.0.27：先初始化默认 context，避免旧版 lib3000Driver 传 NULL 崩溃
    void* usb = dlopen("libusb-1.0.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (usb) {
        using init_fn = int (*)(void**);
        auto fn = reinterpret_cast<init_fn>(dlsym(usb, "libusb_init"));
        if (fn) fn(nullptr);
    }

    int ret = imiInitialize();
    if (ret != 0) {
        std::fprintf(stderr, "imiInitialize failed: %d\n", ret);
        return 10;
    }

    ImiDeviceAttribute* devs = nullptr;
    uint32_t count = 0;
    ret = imiGetDeviceList(&devs, &count);
    if (ret != 0 || count == 0 || !devs) {
        std::fprintf(stderr, "No HJIMI 3D depth sensor found (count=%u, ret=%d)\n", count, ret);
        imiDestroy();
        return 11;
    }

    ImiDeviceHandle dev = nullptr;
    ret = imiOpenDevice(devs[0].uri, &dev, IMI_DEVICE_CAMERA);
    if (ret != 0 || !dev) {
        std::fprintf(stderr, "imiOpenDevice failed: ret=%d err=0x%x (check udev rules for 2dbb:0304)\n",
                     ret, imiGetLastError());
        imiReleaseDeviceList(&devs);
        imiDestroy();
        return 12;
    }

    // A200 固件冷启动必须先做一次极短的 IR 帧预热（约 0.3s）以唤醒红外传感器与点阵投射器，
    // 否则直接开 DEPTH 会吐全 0 帧。
    {
        ImiStreamHandle ir_st = nullptr;
        if (imiOpenStream(dev, IMI_IR_FRAME, nullptr, nullptr, &ir_st) == 0 && ir_st) {
            ImiImageFrame* ir_f = nullptr;
            if (imiReadNextFrame(ir_st, &ir_f, 800) == 0 && ir_f) {
                imiReleaseFrame(&ir_f);
            }
            imiCloseStream(ir_st);
        }
    }

    // 桌面近景场景下，固件默认 30cm 刷脸机近距熄灯保护会被桌沿/支架（~28cm）误触发导致第 6 帧起全黑；
    // 关闭近距熄灯保护同时保持低功耗档位（0.8A），即可稳定持续输出 480x480 毫米级深度图。
    uint8_t safety_off = 0;
    imiSetDeviceProperty(dev, IMI_PROPERTY_LASER_SAFETY_MODE, &safety_off, sizeof(safety_off));

    // 自动挑选当前华捷艾米模组支持的最高原生深度分辨率（兼容 A200 0304 的 480x480 与 0306 的 640x400/640x480）
    const ImiFrameMode* modes = nullptr;
    uint32_t mcnt = 0;
    const ImiFrameMode* chosen = nullptr;
    if (imiGetSupportFrameMode(dev, IMI_DEPTH_FRAME, &modes, &mcnt) == 0 && modes && mcnt > 0) {
        long long best_score = -1;
        for (uint32_t i = 0; i < mcnt; ++i) {
            std::fprintf(stderr, "A200 Depth mode[%u]: %dx%d @ %dfps (fmt=%d)\n",
                         i, modes[i].resolutionX, modes[i].resolutionY, modes[i].framerate,
                         static_cast<int>(modes[i].pixelFormat));
            long long pixels = static_cast<long long>(modes[i].resolutionX) * modes[i].resolutionY;
            // 优先高分辨率，同分辨率优先高帧率
            long long score = pixels * 1000LL + modes[i].framerate;
            if (score > best_score) {
                best_score = score;
                chosen = &modes[i];
            }
        }
    }
    if (!chosen) {
        chosen = imiGetCurrentFrameMode(dev, IMI_DEPTH_FRAME);
    }
    if (chosen) {
        imiSetFrameMode(dev, IMI_DEPTH_FRAME, const_cast<ImiFrameMode*>(chosen));
        std::fprintf(stderr, "A200 Depth ready: %dx%d @ %dfps\n",
                     chosen->resolutionX, chosen->resolutionY, chosen->framerate);
    }

    ImiStreamHandle stream = nullptr;
    ret = imiOpenStream(dev, IMI_DEPTH_FRAME, nullptr, nullptr, &stream);
    if (ret != 0 || !stream) {
        std::fprintf(stderr, "imiOpenStream(IMI_DEPTH_FRAME) failed: ret=%d err=0x%x\n",
                     ret, imiGetLastError());
        imiCloseDevice(dev);
        imiReleaseDeviceList(&devs);
        imiDestroy();
        return 13;
    }

    const int min_interval_ms = (target_fps >= 25) ? 0 : (1000 / target_fps);
    auto last_emit = std::chrono::steady_clock::now() - std::chrono::milliseconds(min_interval_ms);

    while (!g_stop.load()) {
        ImiImageFrame* frame = nullptr;
        int fr = imiReadNextFrame(stream, &frame, 400);
        if (fr != 0 || !frame || !frame->pData) {
            continue;
        }

        auto now = std::chrono::steady_clock::now();
        auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_emit).count();
        if (diff >= min_interval_ms) {
            last_emit = now;
            uint32_t w = static_cast<uint32_t>(frame->width);
            uint32_t h = static_cast<uint32_t>(frame->height);
            uint32_t fnum = frame->frameNum;
            uint32_t payload_bytes = w * h * 2u;
            if (payload_bytes <= frame->size && w > 0 && h > 0) {
                uint32_t hdr[4] = {0x44494D49u /* "IMID" */, w, h, fnum};
                if (!write_all(frame_fd, hdr, sizeof(hdr)) ||
                    !write_all(frame_fd, frame->pData, payload_bytes)) {
                    imiReleaseFrame(&frame);
                    break;
                }
            }
        }
        imiReleaseFrame(&frame);
    }

    imiCloseStream(stream);
    imiCloseDevice(dev);
    imiReleaseDeviceList(&devs);
    imiDestroy();
    return 0;
}
