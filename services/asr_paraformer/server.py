"""本地 Tesla T10 GPU Paraformer ASR 微服务（音轨不出本机）。

提供 OpenAI 兼容 `/v1/audio/transcriptions` 与 `/health` 接口：
- 模型：Paraformer-zh + FSMN-VAD + CT-Punc（FunASR）
- 硬件：NVIDIA CUDA (Tesla T10 sm_75)，无 GPU 时自动回退 CPU
- 纠错：加载同目录 `glossary.json` 同音词正则纠错表
- 格式：自动用 ffmpeg 将任意音频（.wav / .webm / .m4s / .mp3）规范化为 16kHz 单声道 WAV
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("keyuyu.asr_service")

SERVICE_DIR = Path(__file__).resolve().parent
KEYUYU_HOME = Path(os.environ.get("KEYUYU_HOME", SERVICE_DIR.parents[1])).resolve()
LOCAL_MS_CACHE = KEYUYU_HOME / "assets" / "asr_modelscope"
if LOCAL_MS_CACHE.is_dir() and not os.environ.get("MODELSCOPE_CACHE"):
    os.environ["MODELSCOPE_CACHE"] = str(LOCAL_MS_CACHE)
GLOSSARY_PATH = SERVICE_DIR / "glossary.json"

app = FastAPI(title="Keyuyu Local Paraformer ASR", version="0.1.0")

_model: Any = None
_device: str = "cpu"
_load_error: str = ""
_glossary: list[tuple[re.Pattern[str], str]] = []


def _load_glossary() -> None:
    global _glossary
    _glossary = []
    if not GLOSSARY_PATH.is_file():
        return
    try:
        raw = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
        for pattern, repl in raw.items():
            _glossary.append((re.compile(pattern), str(repl)))
    except Exception as exc:
        log.warning("加载术语纠错表失败: %s", exc)


def apply_glossary(text: str) -> str:
    out = text
    for pat, repl in _glossary:
        out = pat.sub(repl, out)
    return out.strip()


def _ensure_model() -> Any:
    global _model, _device, _load_error
    if _model is not None:
        return _model
    try:
        import torch
        from funasr import AutoModel

        _device = "cuda:0" if torch.cuda.is_available() else "cpu"
        log.info("正在加载 Paraformer-zh + VAD + Punc (device=%s)...", _device)
        t0 = time.monotonic()
        _model = AutoModel(
            model=os.environ.get("KEYUYU_ASR_MODEL", "paraformer-zh"),
            vad_model=os.environ.get("KEYUYU_VAD_MODEL", "fsmn-vad"),
            punc_model=os.environ.get("KEYUYU_PUNC_MODEL", "ct-punc"),
            device=_device,
            disable_update=True,
        )
        log.info("Paraformer 加载完成，耗时 %.1fs", time.monotonic() - t0)
        _load_error = ""
        return _model
    except Exception as exc:
        _load_error = str(exc)
        log.error("Paraformer 加载失败: %s", exc)
        raise


def _normalize_audio(src: Path, dst: Path) -> Path:
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-vn", str(dst)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"ffmpeg 转码失败: {res.stderr.decode('utf-8', errors='replace')[-200:]}")
    return dst


@app.on_event("startup")
def on_startup() -> None:
    _load_glossary()
    if os.environ.get("KEYUYU_ASR_PRELOAD", "1") == "1":
        try:
            _ensure_model()
        except Exception:
            pass


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": _model is not None,
        "device": _device,
        "model": os.environ.get("KEYUYU_ASR_MODEL", "paraformer-zh"),
        "glossary_rules": len(_glossary),
        "error": _load_error,
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("paraformer-large"),
    language: str = Form("zh"),
    response_format: str = Form("json"),
) -> dict[str, Any]:
    try:
        asr = _ensure_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"ASR 模型未就绪: {exc}")

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.TemporaryDirectory(prefix="keyuyu-asr-") as td:
        raw_path = Path(td) / f"in{suffix}"
        wav_path = Path(td) / "norm16k.wav"
        raw_path.write_bytes(await file.read())
        try:
            _normalize_audio(raw_path, wav_path)
            t0 = time.monotonic()
            res = asr.generate(input=str(wav_path), batch_size_s=300)
            elapsed = round(time.monotonic() - t0, 3)
            raw_text = "".join(str(item.get("text", "")) for item in (res or []) if isinstance(item, dict))
            cleaned = apply_glossary(raw_text)
            return {"text": cleaned, "duration_infer_s": elapsed, "device": _device}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"转写失败: {exc}")


def main() -> None:
    host = os.environ.get("KEYUYU_ASR_HOST", "127.0.0.1")
    port = int(os.environ.get("KEYUYU_ASR_PORT", "18791"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
