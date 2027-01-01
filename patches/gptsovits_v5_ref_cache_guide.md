# GPT-SoVITS 五情绪显存常驻缓存 & v5 CFM 批量推理加速指南

本仓库自带的 `services/tts_gptsovits/launcher.py` 与 `hub/keyuyu_hub/providers/tts.py` 已经做好了客户端侧的**多情绪开机预热**与 **4 句批量合成（`synthesize_batch`）** 支持。

如果你在本地 NVIDIA GPU（如 Tesla T10 16GB / RTX 30/40 系）上运行上游 `GPT-SoVITS`（特别是 `v5dev` 引擎），按下方两步微调 `TTS_infer_pack/TTS.py`，即可获得：
- **5 组情绪参考音频切换延迟 → 0ms**（不再每次切情绪重算 HuBERT / RoBERTa / VITS `decode_encp`）；
- **长文（B 站总结 / 每日日报）4 句批量合成实测提速 ~2.8×**（在 Tesla T10 上 23 秒音频由 `24.3s` 降至 `8.5s`，`RTF ≈ 0.375`）。

---

## 1. 在 `TTS.__init__` 中增加多情绪参考缓存池

在 `services/tts_gptsovits/engine/GPT_SoVITS/TTS_infer_pack/TTS.py` 的 `self.prompt_cache = {...}` 下方新增：

```python
self._prompt_cache_bank: dict = {}
```

在 `enable_half_precision()` 与 `set_device()` 开头清理缓存池：

```python
self._prompt_cache_bank.clear()
self.prompt_cache.pop("_v5_ref_cache", None)
```

---

## 2. 在 `TTS.run()` 中按 `(ref_audio_path, norm_prompt_text, prompt_lang)` 命中缓存

将 `run()` 中设置参考音频与参考文本提取的逻辑包裹为缓存查找：
- 当 `not aux_ref_audio_paths and not no_prompt_text` 时，计算 `cache_key = (ref_audio_path, norm_prompt_text, prompt_lang)`；
- 命中 `self._prompt_cache_bank` 时直接 `self.prompt_cache = cached`（O(1) 零耗时切换）；
- 未命中时新建一个干净的 `self.prompt_cache` 字典执行 `set_ref_audio()` 与文本 BERT 特征提取，完成后存入 `self._prompt_cache_bank[cache_key]`（建议最多缓存 16 组）。

---

## 3. 缓存 v5 参考声学特征（`_get_v5_ref_features`）

在 `using_vocoder_synthesis()` 和 `_v5_batched_synthesis()` 中，将重复执行的：
- `self.vits_model.decode_encp(prompt_semantic_tokens, prompt_phones, refer_audio_spec)`
- `mel_fn_v4(ref_audio)`

提取为辅助方法 `_get_v5_ref_features()` 并挂到 `self.prompt_cache["_v5_ref_cache"]` 上，每次合成复用同一份参考张量。

---

## 4. 启用 `GPT_SOVITS_V5_CFM_BATCH=4`

`services/tts_gptsovits/launcher.py` 启动 `api_v2.py` 时已默认注入 `GPT_SOVITS_V5_CFM_BATCH=4`，`hub/keyuyu_hub/providers/tts.py` 的 `synthesize_to_file()` 会自动将长文本按 4 句分组以 `\n` 拼接、`text_split_method="cut0"`、`parallel_infer=True`、`batch_size=4` 送入批量推理，并在超时长异常时自动回退逐句防复读重试。
