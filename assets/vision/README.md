# 视觉检测与身份识别 ONNX 模型目录

请按 [docs/DOWNLOADS.md](../../docs/DOWNLOADS.md) 下载以下开源 ONNX 模型并放于本目录（缺失任意模型均自动优雅降级）：

- `yolov8n-pose.onnx` — YOLOv8n-Pose 17 关键点人体姿态检测
- `face_detection_yunet_2023mar.onnx` — OpenCV Zoo YuNet 五官 5 点人脸检测
- `w600k_r50.onnx` — InsightFace ArcFace-R50 512D 人脸识别
- `osnet_reid.onnx` — OpenCV Zoo YoutuReID / OSNet 背身行人重识别
- `imi_sdk/repo/linux/{include,libs}/` — （可选）华捷艾米 A200 红外结构光闭源 SDK，放入后运行 `services/a200_depth/build.sh`
