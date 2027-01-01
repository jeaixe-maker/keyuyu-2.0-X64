# GPT-SoVITS 用户自备权重与参考音频目录

请将**你拥有合法授权或自行训练**的 GPT-SoVITS 模型权重与参考音频放入 `default/` 目录：

```text
assets/gptsovits/default/
├── GPT_weights_v5dev/
│   └── your-model.ckpt
├── SoVITS_weights_v5dev/
│   └── your-model.pth
└── ref/
    ├── emotions.json           # 从 emotions.example.json 复制并修改
    ├── calm-ref.wav            # 3~8 秒干净人声参考音频
    ├── happy-ref.wav
    ├── shy-ref.wav
    ├── angry-ref.wav
    └── sleepy-ref.wav
```

`services/tts_gptsovits/launcher.py` 启动时会自动扫描上述目录中的第一个 `.ckpt` 和 `.pth`，也可通过环境变量 `KEYUYU_TTS_GPT_WEIGHTS` / `KEYUYU_TTS_SOVITS_WEIGHTS` 显式指定。
