"""本地中文声纹识别引擎（阿里达摩院 3D-Speaker CAM++ 192维 ONNX + 纯 NumPy Kaldi 80维 Fbank）。

设计特点：
1. **100% 本地推理与存储**：声纹向量仅保存在 `data/voiceprint_gallery.json`（权限 0600），
   不保存原始录音，单次推理 < 15ms（CPU）；
2. **精准中文声纹（CAM++）**：专门在中文 16kHz 语音上训练，即使主人背对摄像头、关灯、
   或没入镜，只要开口说话即可高精度确认是否为「主人本人」；
3. **多句声纹库融合**：支持录入 3~12 句不同语调/距离的主人声音，融合 `max + top3_mean + centroid`
   评分，防止因某一句语速/音量变化误拒主人，同时拦截访客冒充唤醒！
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("keyuyu.voiceprint")


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log1p(hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (np.exp(mel / 1127.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    low_freq: float = 20.0,
    high_freq: float = 7600.0,
) -> np.ndarray:
    """构建 Kaldi 风格三角梅尔滤波器组 (n_mels, n_fft//2 + 1)。"""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float32)
    low_mel = float(_hz_to_mel(np.array([low_freq]))[0])
    high_mel = float(_hz_to_mel(np.array([high_freq]))[0])
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2, dtype=np.float32)
    hz_pts = _mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - left) / max(1e-6, center - left)
        down = (right - fft_freqs) / max(1e-6, right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_MEL_FB_16K = _build_mel_filterbank(16000, 512, 80, 20.0, 7600.0)


def extract_kaldi_fbank_80(samples_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """纯 NumPy 提取与 3D-Speaker CAM++ 兼容的 80 维 Kaldi Log Mel Fbank + 全局均值归一化 (T, 80)。"""
    x = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    if sample_rate != 16000 and len(x) > 0:
        # 线性重采样到 16kHz
        new_len = max(1, int(round(len(x) * 16000.0 / float(sample_rate))))
        xp = np.linspace(0.0, 1.0, len(x), dtype=np.float32)
        xnew = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        x = np.interp(xnew, xp, x).astype(np.float32)

    # 简单能量裁剪去掉首尾长静音段，提升短句声纹信噪比
    frame_len = 400   # 25ms @ 16kHz
    frame_shift = 160 # 10ms @ 16kHz
    if len(x) < frame_len + frame_shift * 5:
        return np.zeros((0, 80), dtype=np.float32)

    # 去除直流偏置并做 Kaldi 预加重 (0.97)
    x = x - float(np.mean(x))
    # Povey 窗（Kaldi 默认窗函数：Hann^0.85）
    n_frames = 1 + (len(x) - frame_len) // frame_shift
    idx = np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * frame_shift
    frames = x[idx].copy()

    # 仅保留有效语音帧（过滤极安静静音帧）
    frame_energy = np.mean(frames * frames, axis=1)
    peak_e = float(np.max(frame_energy)) if len(frame_energy) else 0.0
    if peak_e > 1e-8:
        active = frame_energy >= max(peak_e * 0.015, 1e-7)
        if int(np.sum(active)) >= 18:
            frames = frames[active]

    frames -= np.mean(frames, axis=1, keepdims=True)
    frames[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03

    hann = np.hanning(frame_len).astype(np.float32)
    povey = np.power(np.maximum(hann, 0.0), 0.85)
    frames *= povey[None, :]

    spec = np.fft.rfft(frames, n=512, axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel_energy = np.matmul(power, _MEL_FB_16K.T)
    fbank = np.log(np.maximum(mel_energy, 1e-10)).astype(np.float32)

    # CAM++ ONNX metadata: feature_normalize_type = "global-mean"
    fbank -= np.mean(fbank, axis=0, keepdims=True)
    return fbank


def load_wav_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    """读取 16-bit PCM WAV 为 [-1.0, 1.0] 单声道 float32 数组。"""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的 WAV 位深: {sw * 8}bit")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr, sr


class VoiceprintGallery:
    """本地多句主人声纹特征库（最多 15 条 192 维单位向量 + 质心，权限 0600）。"""

    def __init__(self, path: Path, max_samples: int = 15) -> None:
        self.path = path
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._samples: list[dict[str, Any]] = []
        self._matrix: np.ndarray | None = None
        self._centroid: np.ndarray | None = None
        self.load()

    def load(self) -> None:
        with self._lock:
            self._samples = []
            if self.path.is_file():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    for it in raw.get("samples", []):
                        emb = it.get("embedding")
                        if isinstance(emb, list) and len(emb) >= 64:
                            self._samples.append({
                                "embedding": _l2_normalize(np.array(emb, dtype=np.float32)).tolist(),
                                "note": str(it.get("note") or ""),
                                "duration_s": float(it.get("duration_s") or 0.0),
                                "created_at": float(it.get("created_at") or time.time()),
                            })
                except Exception as exc:
                    log.warning("读取主人声纹库失败: %s", exc)
            self._rebuild()

    def _rebuild(self) -> None:
        if not self._samples:
            self._matrix = None
            self._centroid = None
            return
        mat = np.array([s["embedding"] for s in self._samples], dtype=np.float32)
        mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        self._matrix = mat
        self._centroid = _l2_normalize(np.mean(mat, axis=0))

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "dim": len(self._samples[0]["embedding"]) if self._samples else 0,
            "count": len(self._samples),
            "updated_at": time.time(),
            "samples": self._samples,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._samples)

    def add_sample(self, embedding: np.ndarray, *, note: str = "", duration_s: float = 0.0) -> int:
        emb = _l2_normalize(embedding)
        with self._lock:
            if self._matrix is not None and self._matrix.shape[1] != emb.shape[0]:
                self._samples.clear()
            self._samples.append({
                "embedding": emb.tolist(),
                "note": note,
                "duration_s": round(duration_s, 2),
                "created_at": time.time(),
            })
            if len(self._samples) > self.max_samples:
                self._samples = self._samples[:2] + self._samples[-(self.max_samples - 2) :]
            self._rebuild()
            self._save_locked()
            return len(self._samples)

    def clear(self) -> None:
        with self._lock:
            self._samples = []
            self._matrix = None
            self._centroid = None
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass

    def score(self, embedding: np.ndarray) -> float:
        emb = _l2_normalize(embedding)
        with self._lock:
            if self._matrix is None or self._centroid is None or self._matrix.shape[1] != emb.shape[0]:
                return -1.0
            sims = self._matrix @ emb
            max_sim = float(np.max(sims))
            k = min(3, sims.shape[0])
            top_k = float(np.mean(np.sort(sims)[-k:]))
            cent = float(np.dot(self._centroid, emb))
            return 0.50 * max_sim + 0.25 * top_k + 0.25 * cent


class VoiceprintEngine:
    """3D-Speaker CAM++ 中文声纹识别封装。"""

    def __init__(
        self,
        assets_dir: Path,
        gallery_path: Path,
        *,
        threshold: float = 0.45,
        enforce_owner_only: bool = False,
    ) -> None:
        self.assets_dir = assets_dir
        self.gallery = VoiceprintGallery(gallery_path)
        self.threshold = float(threshold)
        self.enforce_owner_only = bool(enforce_owner_only)

        self._lock = threading.Lock()
        self._sess: Any = None
        self._input_name: str = ""
        self._model_name: str = "none"
        self._provider_used: str = ""
        self._error: str = ""
        self.last_score: float = 0.0
        self.last_speaker: str = "none"  # "owner" | "visitor" | "unenrolled" | "none"
        self.last_verified_at: float = 0.0
        self._load_model()

    def _load_model(self) -> None:
        model_path = self.assets_dir / "voiceprint" / "campplus_zh.onnx"
        if not model_path.is_file() or model_path.stat().st_size < 1_000_000:
            self._error = "未找到中文声纹模型 (assets/voiceprint/campplus_zh.onnx)"
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            avail = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            self._input_name = self._sess.get_inputs()[0].name
            self._model_name = "CAM++ zh-CN (192D)"
            active = self._sess.get_providers()
            self._provider_used = "CUDA" if (active and active[0] == "CUDAExecutionProvider") else "CPU"
            self._error = ""
            log.info("中文声纹识别模型已加载: %s (%s)", self._model_name, self._provider_used)
        except Exception as exc:
            self._sess = None
            self._error = f"声纹模型加载失败: {exc}"
            log.warning(self._error)

    @property
    def ready(self) -> bool:
        return self._sess is not None

    def set_options(self, *, threshold: float | None = None, enforce_owner_only: bool | None = None) -> dict[str, Any]:
        if threshold is not None:
            self.threshold = max(0.25, min(0.80, float(threshold)))
        if enforce_owner_only is not None:
            self.enforce_owner_only = bool(enforce_owner_only)
        return self.status()

    def embed_samples(self, samples_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        if not self.ready:
            return None
        fbank = extract_kaldi_fbank_80(samples_f32, sample_rate=sample_rate)
        if fbank.shape[0] < 20:
            return None
        inp = fbank[None, :, :].astype(np.float32)  # (1, T, 80)
        with self._lock:
            out = self._sess.run(None, {self._input_name: inp})[0][0]
        return _l2_normalize(out)

    def embed_wav(self, wav_path: Path) -> tuple[np.ndarray | None, float]:
        arr, sr = load_wav_mono_f32(wav_path)
        dur = len(arr) / float(max(1, sr))
        return self.embed_samples(arr, sr), dur

    def verify_wav(self, wav_path: Path) -> dict[str, Any]:
        """校验一段语音 WAV 是否为主人本人（返回 speaker='owner'|'visitor'|'unenrolled', score, allowed）。"""
        if not self.ready:
            return {"ok": False, "speaker": "unknown", "score": 0.0, "allowed": True, "reason": "声纹模型未就绪"}
        if self.gallery.count == 0:
            self.last_speaker = "unenrolled"
            return {"ok": True, "speaker": "unenrolled", "score": 0.0, "allowed": True, "reason": "尚未录入主人声纹"}
        try:
            emb, dur = self.embed_wav(wav_path)
        except Exception as exc:
            return {"ok": False, "speaker": "unknown", "score": 0.0, "allowed": True, "reason": str(exc)}
        if emb is None or dur < 0.35:
            return {"ok": False, "speaker": "too_short", "score": 0.0, "allowed": True, "reason": "语音过短，跳过声纹判定"}

        sim = self.gallery.score(emb)
        is_owner = sim >= self.threshold
        self.last_score = round(sim, 3)
        self.last_speaker = "owner" if is_owner else "visitor"
        self.last_verified_at = time.monotonic()
        allowed = is_owner or (not self.enforce_owner_only)
        return {
            "ok": True,
            "speaker": self.last_speaker,
            "score": self.last_score,
            "threshold": round(self.threshold, 3),
            "duration_s": round(dur, 2),
            "allowed": allowed,
        }

    def enroll_wav(self, wav_path: Path, *, note: str = "") -> tuple[bool, str, dict[str, Any]]:
        if not self.ready:
            return False, self._error or "声纹模型未就绪", {}
        try:
            emb, dur = self.embed_wav(wav_path)
        except Exception as exc:
            return False, f"读取录音失败: {exc}", {}
        if emb is None or dur < 0.7:
            return False, "有效语音太短（请清晰说满 1.5~3 秒，如「刻鱼鱼，我是主人，以后只听我的」）", {}
        cnt = self.gallery.add_sample(emb, note=note, duration_s=dur)
        self.last_speaker = "owner"
        self.last_score = 1.0
        return True, f"成功录入第 {cnt} 条主人声纹（有效时长 {dur:.1f}s）", {"count": cnt, "duration_s": round(dur, 2)}

    def clear_gallery(self) -> dict[str, Any]:
        self.gallery.clear()
        self.last_speaker = "unenrolled"
        self.last_score = 0.0
        return {"ok": True, "message": "已清空主人声纹库", "voiceprint": self.status()}

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "model": f"{self._model_name} ({self._provider_used})" if self.ready else self._model_name,
            "enrolled": self.gallery.count > 0,
            "samples": self.gallery.count,
            "threshold": round(self.threshold, 3),
            "enforce_owner_only": self.enforce_owner_only,
            "last_speaker": self.last_speaker,
            "last_score": self.last_score,
            "error": self._error,
        }
