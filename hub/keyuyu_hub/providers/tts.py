"""本地刻鱼鱼 GPT-SoVITS TTS Provider 抽象。

支持按句切分合成并拼接 WAV，同时记录每一句的精确起止时间 `segments`，
供 Web 阅读界面实现「星云紫」音字同步高亮与音频拖拽定位。
"""
from __future__ import annotations

import io
import json
import logging
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from ..config import ConfigManager
from .base import ProviderHealth

log = logging.getLogger("keyuyu.tts")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_HAS_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def clean_text_for_tts(text: str) -> str:
    """清洗容易诱发 GPT-SoVITS 注意力死循环复读的特殊符号（破折号、省略号、书名号、Markdown 等）。"""
    s = (text or "").strip()
    if not s:
        return ""
    s = s.replace("——", "，").replace("--", "，").replace("……", "，").replace("...", "，")
    s = re.sub(r"[「」『』《》【】\[\]\"“”‘’*#`~～]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[，,]{2,}", "，", s)
    s = s.lstrip("，,、。！？!?;；")
    if s and s[-1] not in "。！？!?":
        s += "。"
    return s


def split_sentences(text: str, max_chunk_chars: int = 45) -> list[str]:
    """按中文句末标点与适中长度（<=45字）切分句子，既支撑音字同步高亮，又防止长句诱发 GPT-SoVITS 复读。"""
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    out: list[str] = []
    for seg in raw:
        while len(seg) > max_chunk_chars:
            # 尽量在逗号/顿号/破折号处切分
            cut = max(
                seg.rfind("，", 0, max_chunk_chars),
                seg.rfind("、", 0, max_chunk_chars),
                seg.rfind(",", 0, max_chunk_chars),
                seg.rfind("——", 0, max_chunk_chars),
            )
            if cut < 12:
                cut = max_chunk_chars
            else:
                cut += 1
            out.append(seg[:cut].strip())
            seg = seg[cut:].strip()
        if seg:
            out.append(seg)
    return out


def wav_duration_sec(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            fr = w.getframerate() or 32000
            return w.getnframes() / float(fr)
    except Exception:
        return 0.0


def concat_wav_bytes(chunks: list[bytes]) -> tuple[bytes, list[float]]:
    """无损拼接同格式 WAV 音频并返回每段精确时长（秒）。"""
    durations: list[float] = []
    frames_all: list[bytes] = []
    params = None
    for chunk in chunks:
        with wave.open(io.BytesIO(chunk), "rb") as w:
            if params is None:
                params = w.getparams()
            n_frames = w.getnframes()
            fr = w.getframerate() or 32000
            durations.append(round(n_frames / float(fr), 3))
            frames_all.append(w.readframes(n_frames))
    if params is None:
        return b"", []
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams(params)
        for fr_bytes in frames_all:
            out.writeframes(fr_bytes)
    return buf.getvalue(), durations


@dataclass
class TTSResult:
    audio_path: str
    duration_s: float
    segments: list[dict[str, Any]]


class LocalTTSProvider:
    """对接本机 Tesla T10 GPT-SoVITS v5dev 刻鱼鱼语音服务（支持多情绪参考音路由与逐句流式合成）。"""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config
        self._emotion_cfg: dict[str, Any] = {}
        self._emotion_mtime: float = 0.0

    def _endpoint(self) -> str:
        return str(self.config.get("tts", "endpoint", "http://127.0.0.1:18792") or "").rstrip("/")

    def _load_emotion_config(self) -> dict[str, Any]:
        p = self.config.resolve_path(
            self.config.get("tts", "emotions_config", "assets/gptsovits/default/ref/emotions.json")
        )
        if not p.is_file():
            return {}
        try:
            mtime = p.stat().st_mtime
            if mtime != self._emotion_mtime:
                self._emotion_cfg = json.loads(p.read_text(encoding="utf-8"))
                self._emotion_mtime = mtime
        except Exception:
            pass
        return self._emotion_cfg

    def resolve_emotion_profile(self, emotion: str = "") -> dict[str, Any]:
        """根据表情名（如 '生气'/'害羞'）或情绪键（如 'angry'/'happy'）解析对应参考音频与韵律参数。"""
        base_ref = str(
            self.config.resolve_path(
                self.config.get("tts", "ref_audio", "assets/gptsovits/default/ref/default-ref.wav")
            )
        )
        base_text = str(self.config.get("tts", "ref_text", "今天的工作进度怎么样？有事直接叫我就好。"))
        base = {
            "emotion": "calm",
            "ref_audio": base_ref,
            "ref_text": base_text,
            "ref_lang": str(self.config.get("tts", "ref_lang", "zh")),
            "speed_factor": 1.0,
            "top_k": int(self.config.get("tts", "top_k", 8)),
            "top_p": float(self.config.get("tts", "top_p", 0.85)),
            "temperature": float(self.config.get("tts", "temperature", 0.72)),
            "repetition_penalty": float(self.config.get("tts", "repetition_penalty", 1.50)),
        }
        cfg = self._load_emotion_config()
        if not cfg:
            return base
        profiles = cfg.get("profiles") or {}
        expr_map = cfg.get("expression_map") or {}
        emo_key = str(emotion or "").strip()
        if emo_key in expr_map:
            emo_key = str(expr_map[emo_key])
        if emo_key not in profiles:
            emo_key = str(cfg.get("default") or "calm")
        prof = profiles.get(emo_key) or {}
        out = dict(base)
        out["emotion"] = emo_key
        if prof.get("ref_audio"):
            cand_path = self.config.resolve_path(str(prof["ref_audio"]))
            if cand_path.is_file():
                out["ref_audio"] = str(cand_path)
                if prof.get("ref_text"):
                    out["ref_text"] = str(prof["ref_text"])
        for k, cast in (
            ("speed_factor", float),
            ("top_k", int),
            ("top_p", float),
            ("temperature", float),
            ("repetition_penalty", float),
        ):
            if k in prof:
                out[k] = cast(prof[k])
        return out

    async def synthesize_one(self, text: str, *, emotion: str = "") -> bytes:
        endpoint = self._endpoint()
        timeout = float(self.config.get("tts", "timeout_sec", 300))
        prof = self.resolve_emotion_profile(emotion)
        ref_audio = prof["ref_audio"]
        ref_text = prof["ref_text"]
        ref_lang = prof["ref_lang"]

        cleaned = clean_text_for_tts(text)
        if not cleaned:
            return b""

        # GPT-SoVITS 的 "zh" 原生支持中英混排且不依赖日语 pyopenjtalk（"auto" 会触发 pyopenjtalk 导入）
        text_lang = "zh"
        top_k = prof["top_k"]
        top_p = prof["top_p"]
        temperature = prof["temperature"]
        rep_penalty = prof["repetition_penalty"]
        speed_factor = prof["speed_factor"]

        async def _call(temp: float, rp: float) -> bytes:
            payload = {
                "text": cleaned,
                "text_lang": text_lang,
                "ref_audio_path": ref_audio,
                "prompt_text": ref_text,
                "prompt_lang": ref_lang,
                "speed_factor": speed_factor,
                "top_k": top_k,
                "top_p": top_p,
                "temperature": temp,
                "repetition_penalty": rp,
                "text_split_method": "cut0",
                "parallel_infer": False,
                "media_type": "wav",
                "streaming_mode": False,
            }
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{endpoint}/tts", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"GPT-SoVITS 返回 HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.content

        audio = await _call(temperature, rep_penalty)
        # 防复读时长守卫：正常中文约 3~5 字/秒；若单句合成时长异常偏长（疑似自回归循环复读），自动降温加重惩罚重试一次
        dur = wav_duration_sec(audio)
        char_len = max(1, len(re.sub(r"[，。！？、,.!?\s]", "", cleaned)))
        max_expected_s = max(6.5, char_len * 0.55)
        if dur > max_expected_s:
            log.warning(
                "检测到疑似 TTS 复读（%d 字耗时长 %.1fs > 上限 %.1fs），自动收紧采样参数重试：%s",
                char_len, dur, max_expected_s, cleaned[:30],
            )
            retry_audio = await _call(max(0.55, temperature - 0.14), min(1.75, rep_penalty + 0.15))
            retry_dur = wav_duration_sec(retry_audio)
            if 0.2 < retry_dur < dur:
                return retry_audio
        return audio

    async def synthesize_batch(self, sentences: list[str], *, emotion: str = "") -> bytes:
        """批量合并 2~4 句一次送入 GPT-SoVITS v5 CFM 批量管线（Tesla T10 约 2.1x~2.4x 提速）。"""
        cleaned_list = [clean_text_for_tts(s) for s in sentences]
        cleaned_list = [c for c in cleaned_list if c]
        if not cleaned_list:
            return b""
        if len(cleaned_list) == 1:
            return await self.synthesize_one(cleaned_list[0], emotion=emotion)

        endpoint = self._endpoint()
        timeout = float(self.config.get("tts", "timeout_sec", 300))
        prof = self.resolve_emotion_profile(emotion)
        payload = {
            "text": "\n".join(cleaned_list),
            "text_lang": "zh",
            "ref_audio_path": prof["ref_audio"],
            "prompt_text": prof["ref_text"],
            "prompt_lang": prof["ref_lang"],
            "speed_factor": prof["speed_factor"],
            "top_k": prof["top_k"],
            "top_p": prof["top_p"],
            "temperature": prof["temperature"],
            "repetition_penalty": prof["repetition_penalty"],
            # cut0 保持原样，TextPreprocessor 会按 '\n' 精确切出这 N 句并走 v5 CFM batch 推理
            "text_split_method": "cut0",
            "batch_size": len(cleaned_list),
            "split_bucket": True,
            "parallel_infer": True,
            "fragment_interval": 0.14,
            "media_type": "wav",
            "streaming_mode": False,
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{endpoint}/tts", json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"GPT-SoVITS 批量合成返回 HTTP {resp.status_code}: {resp.text[:200]}")

        audio = resp.content
        dur = wav_duration_sec(audio)
        total_chars = max(1, sum(len(re.sub(r"[，。！？、,.!?\s]", "", c)) for c in cleaned_list))
        max_expected_s = max(12.0, total_chars * 0.60 + len(cleaned_list) * 1.2)
        if dur > max_expected_s:
            log.warning(
                "批量合成时长异常（%d 句 / %d 字耗时 %.1fs > %.1fs），自动回退逐句防复读合成",
                len(cleaned_list), total_chars, dur, max_expected_s,
            )
            serial_chunks = [await self.synthesize_one(c, emotion=emotion) for c in cleaned_list]
            merged, _ = concat_wav_bytes([x for x in serial_chunks if x])
            return merged
        return audio

    async def synthesize_to_file(self, text: str, output_rel_path: str, *, emotion: str = "") -> TTSResult:
        provider = str(self.config.get("tts", "provider", "gptsovits_local"))
        if provider == "disabled":
            raise RuntimeError("TTS 已在配置中禁用")

        max_chars = int(self.config.get("tts", "max_chars", 4000))
        clipped = text.strip()[:max_chars]
        sentences = split_sentences(clipped)
        if not sentences:
            raise RuntimeError("没有可合成的文本")

        batch_size = max(1, min(8, int(self.config.get("tts", "batch_size", 4) or 4)))
        wav_chunks: list[bytes] = []
        chunk_sentence_groups: list[list[str]] = []

        if batch_size > 1 and len(sentences) >= 2:
            for i in range(0, len(sentences), batch_size):
                group = sentences[i : i + batch_size]
                if len(group) == 1:
                    audio_bytes = await self.synthesize_one(group[0], emotion=emotion)
                else:
                    audio_bytes = await self.synthesize_batch(group, emotion=emotion)
                if audio_bytes:
                    wav_chunks.append(audio_bytes)
                    chunk_sentence_groups.append(group)
        else:
            for sent in sentences:
                audio_bytes = await self.synthesize_one(sent, emotion=emotion)
                if audio_bytes:
                    wav_chunks.append(audio_bytes)
                    chunk_sentence_groups.append([sent])

        merged, durations = concat_wav_bytes(wav_chunks)
        if not merged:
            raise RuntimeError("合成结果为空")

        segments: list[dict[str, Any]] = []
        cursor = 0.0
        for group, dur in zip(chunk_sentence_groups, durations):
            if len(group) == 1:
                segments.append({
                    "text": group[0],
                    "start_s": round(cursor, 3),
                    "end_s": round(cursor + dur, 3),
                })
                cursor += dur
            else:
                # 批内按有效字数+句末停顿权重切分时间，并严格锚定每批精确总时长（长文零漂移）
                weights = [max(2, len(re.sub(r"\s+", "", s))) + 2 for s in group]
                w_sum = float(sum(weights))
                batch_end = cursor + dur
                local_cursor = cursor
                for idx, (sent, w) in enumerate(zip(group, weights)):
                    seg_end = batch_end if idx == len(group) - 1 else (local_cursor + dur * (w / w_sum))
                    segments.append({
                        "text": sent,
                        "start_s": round(local_cursor, 3),
                        "end_s": round(seg_end, 3),
                    })
                    local_cursor = seg_end
                cursor = batch_end

        out_path = self.config.data_dir / "audio" / output_rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(merged)
        return TTSResult(audio_path=output_rel_path, duration_s=round(cursor, 3), segments=segments)

    async def synthesize_stream_chunks(
        self,
        text: str,
        file_prefix: str,
        *,
        emotion: str = "",
    ) -> AsyncIterator[dict[str, Any]]:
        """逐句流式合成：每合完一句立刻落盘并产出一段音频元数据，供副屏边合边播。"""
        provider = str(self.config.get("tts", "provider", "gptsovits_local"))
        if provider == "disabled":
            return
        max_chars = int(self.config.get("tts", "max_chars", 4000))
        sentences = split_sentences(text.strip()[:max_chars])
        if not sentences:
            return
        total = len(sentences)
        for idx, sent in enumerate(sentences):
            audio_bytes = await self.synthesize_one(sent, emotion=emotion)
            if not audio_bytes:
                continue
            rel = f"{file_prefix}-c{idx}.wav"
            out_path = self.config.data_dir / "audio" / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(audio_bytes)
            yield {
                "chunk_index": idx,
                "chunk_total": total,
                "text": sent,
                "audio_path": rel,
                "audio_url": f"/api/audio/{rel}",
                "duration_s": round(wav_duration_sec(audio_bytes), 3),
            }

    async def health(self) -> ProviderHealth:
        provider = str(self.config.get("tts", "provider", "gptsovits_local"))
        if provider == "disabled":
            return ProviderHealth("tts", ok=True, degraded=True, detail="已在配置中禁用")
        endpoint = self._endpoint()
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(f"{endpoint}/health")
            if resp.status_code == 200:
                meta = resp.json() if "json" in resp.headers.get("content-type", "") else {}
                return ProviderHealth("tts", ok=True, degraded=False, detail="本地刻鱼鱼 GPT-SoVITS 就绪", meta=meta)
            return ProviderHealth("tts", ok=False, degraded=True, detail=f"HTTP {resp.status_code}")
        except Exception as exc:
            return ProviderHealth(
                "tts",
                ok=False,
                degraded=True,
                detail=f"本地 GPT-SoVITS 未启动（文字总结正常保留，语音将跳过）: {exc}",
            )
