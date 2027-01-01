"""本地 GPU GPT-SoVITS 语音包装服务（含动态配置生成、多情绪显存预热与合成看门狗）。

特性：
- 零硬编码：启动时根据 KEYUYU_HOME 自动探测 `assets/gptsovits/default/` 下的用户自备模型权重
  （也可通过环境变量 `KEYUYU_TTS_GPT_WEIGHTS` / `KEYUYU_TTS_SOVITS_WEIGHTS` 指定）；
- 显存预热：启动后自动读取 `emotions.json`，将多情绪参考音频预热常驻 GPU 显存；
- 看门狗：管理底层 `api_v2.py` 进程，若连续超时或异常退出自动拉起；
- 对外统一暴露 `:18792` 的 `GET /health` 与 `POST /tts` 接口。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request, Response

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("keyuyu.tts_service")

SERVICE_DIR = Path(__file__).resolve().parent
KEYUYU_HOME = Path(os.environ.get("KEYUYU_HOME", SERVICE_DIR.parents[1])).resolve()
ENGINE_DIR = Path(os.environ.get("KEYUYU_GSV_ENGINE", SERVICE_DIR / "engine")).resolve()
INTERNAL_PORT = int(os.environ.get("KEYUYU_TTS_INTERNAL_PORT", "18793"))
PUBLIC_HOST = os.environ.get("KEYUYU_TTS_HOST", "127.0.0.1")
PUBLIC_PORT = int(os.environ.get("KEYUYU_TTS_PORT", "18792"))


def _resolve_weights() -> tuple[Path | None, Path | None]:
    """优先读环境变量，否则自动扫描 `assets/gptsovits/default/` 下的第一个 `.ckpt` 与 `.pth` 权重。"""
    gpt_env = os.environ.get("KEYUYU_TTS_GPT_WEIGHTS", "").strip()
    sovits_env = os.environ.get("KEYUYU_TTS_SOVITS_WEIGHTS", "").strip()
    base = KEYUYU_HOME / "assets" / "gptsovits" / "default"

    gpt_w: Path | None = Path(gpt_env) if gpt_env else None
    sovits_w: Path | None = Path(sovits_env) if sovits_env else None
    if gpt_w is None and base.is_dir():
        cands = sorted(base.rglob("*.ckpt"))
        gpt_w = cands[0] if cands else None
    if sovits_w is None and base.is_dir():
        cands = sorted(base.rglob("*.pth"))
        sovits_w = cands[0] if cands else None
    return gpt_w, sovits_w


def generate_infer_yaml() -> Path | None:
    gpt_w, sovits_w = _resolve_weights()
    if not gpt_w or not gpt_w.is_file() or not sovits_w or not sovits_w.is_file():
        return None
    version = os.environ.get("KEYUYU_TTS_VERSION", "v5dev")
    cfg = {
        "custom": {
            "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
            "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
            "device": "cuda",
            "is_half": True,
            "version": version,
            "t2s_weights_path": str(gpt_w),
            "vits_weights_path": str(sovits_w),
        }
    }
    out = KEYUYU_HOME / "data" / "tmp" / "tts_infer.generated.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return out


class WorkerSupervisor:
    def __init__(self) -> None:
        self.proc: subprocess.Popen[Any] | None = None
        self.started_at: float = 0.0
        self.restarts: int = 0
        self.last_error: str = ""
        self.warmed_emotions: list[str] = []
        self._lock = asyncio.Lock()
        self._warmup_task: asyncio.Task[Any] | None = None
        self._http_client: httpx.AsyncClient | None = None

    def get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            timeout_s = float(os.environ.get("KEYUYU_TTS_REQ_TIMEOUT", "120"))
            self._http_client = httpx.AsyncClient(timeout=timeout_s)
        return self._http_client

    async def close_http_client(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
        self._http_client = None

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        api_py = ENGINE_DIR / "api_v2.py"
        if not api_py.is_file():
            self.last_error = f"未找到 GPT-SoVITS 引擎入口：{api_py}（请参考 docs/DOWNLOADS.md 下载引擎）"
            log.warning(self.last_error)
            return
        yaml_path = generate_infer_yaml()
        if yaml_path is None:
            self.last_error = (
                f"未找到用户自备 TTS 模型权重：请将 .ckpt / .pth 放入 "
                f"{KEYUYU_HOME / 'assets' / 'gptsovits' / 'default'}（详见 docs/DOWNLOADS.md）"
            )
            log.warning(self.last_error)
            return
        cmd = [
            sys.executable,
            str(api_py),
            "-a", "127.0.0.1",
            "-p", str(INTERNAL_PORT),
            "-c", str(yaml_path),
        ]
        env = os.environ.copy()
        env.setdefault("GPT_SOVITS_V5_CFM_BATCH", "4")
        log.info("启动 GPT-SoVITS worker (CFM_BATCH=%s): %s", env.get("GPT_SOVITS_V5_CFM_BATCH"), " ".join(cmd))
        self.proc = subprocess.Popen(cmd, cwd=str(ENGINE_DIR), env=env)
        self.started_at = time.monotonic()
        self.warmed_emotions = []
        self.last_error = ""

    async def warmup_emotion_profiles(self) -> None:
        """后台预热全部情绪参考音频，将 HuBERT/RoBERTa/VITS-encp 特征常驻 GPU 显存。"""
        for _ in range(90):
            if not self.is_alive():
                return
            try:
                async with httpx.AsyncClient(timeout=1.5) as client:
                    r = await client.get(f"http://127.0.0.1:{INTERNAL_PORT}/")
                    if r.status_code < 500:
                        break
            except Exception:
                pass
            await asyncio.sleep(1.0)
        else:
            return

        emo_file = KEYUYU_HOME / "assets" / "gptsovits" / "default" / "ref" / "emotions.json"
        if not emo_file.is_file():
            return
        try:
            cfg = json.loads(emo_file.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("读取 emotions.json 预热配置失败: %s", exc)
            return

        profiles = cfg.get("profiles") or {}
        seen: set[tuple[str, str]] = set()
        warmed: list[str] = []
        t_start = time.perf_counter()
        client = self.get_http_client()
        for emo_name, prof in profiles.items():
            ref_rel = str(prof.get("ref_audio") or "").strip()
            ref_text = str(prof.get("ref_text") or "").strip()
            if not ref_rel or not ref_text:
                continue
            ref_path = (KEYUYU_HOME / ref_rel).resolve() if not Path(ref_rel).is_absolute() else Path(ref_rel)
            if not ref_path.is_file():
                continue
            key = (str(ref_path), ref_text)
            if key in seen:
                warmed.append(emo_name)
                continue
            seen.add(key)
            payload = {
                "text": "嗯。",
                "text_lang": "zh",
                "ref_audio_path": str(ref_path),
                "prompt_text": ref_text,
                "prompt_lang": "zh",
                "text_split_method": "cut0",
                "parallel_infer": False,
                "media_type": "wav",
                "streaming_mode": False,
            }
            try:
                resp = await client.post(f"http://127.0.0.1:{INTERNAL_PORT}/tts", json=payload)
                if resp.status_code == 200:
                    warmed.append(emo_name)
            except Exception as exc:
                log.warning("预热情绪 %s 失败: %s", emo_name, exc)
        self.warmed_emotions = warmed
        log.info(
            "已完成 %d 组情绪参考显存预热 (%s)，耗时 %.2fs",
            len(warmed), ",".join(warmed), time.perf_counter() - t_start,
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    async def restart(self, reason: str) -> None:
        async with self._lock:
            log.warning("看门狗重启 GPT-SoVITS worker，原因: %s", reason)
            self.stop()
            self.restarts += 1
            self.start()
            if self._warmup_task is not None and not self._warmup_task.done():
                self._warmup_task.cancel()
            self._warmup_task = asyncio.create_task(self.warmup_emotion_profiles())


supervisor = WorkerSupervisor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    supervisor.start()
    supervisor._warmup_task = asyncio.create_task(supervisor.warmup_emotion_profiles())
    try:
        yield
    finally:
        if supervisor._warmup_task is not None and not supervisor._warmup_task.done():
            supervisor._warmup_task.cancel()
        await supervisor.close_http_client()
        supervisor.stop()


app = FastAPI(title="Keyuyu-X64 GPT-SoVITS Watchdog Proxy", version="0.2.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    alive = supervisor.is_alive()
    ready = False
    if alive:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                r = await client.get(f"http://127.0.0.1:{INTERNAL_PORT}/")
                ready = r.status_code < 500
        except Exception:
            ready = False
    return {
        "ok": alive and ready,
        "alive": alive,
        "ready": ready,
        "restarts": supervisor.restarts,
        "cfm_batch": int(os.environ.get("GPT_SOVITS_V5_CFM_BATCH", "4")),
        "warmed_emotions": supervisor.warmed_emotions,
        "engine_dir": str(ENGINE_DIR),
        "error": supervisor.last_error,
    }


@app.post("/tts")
async def proxy_tts(request: Request) -> Response:
    if not supervisor.is_alive():
        await supervisor.restart("worker 未存活")
        await asyncio.sleep(2.0)

    body = await request.body()
    timeout_s = float(os.environ.get("KEYUYU_TTS_REQ_TIMEOUT", "120"))
    try:
        client = supervisor.get_http_client()
        resp = await client.post(
            f"http://127.0.0.1:{INTERNAL_PORT}/tts",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        return Response(content=resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type", "audio/wav"))
    except httpx.TimeoutException as exc:
        await supervisor.restart(f"合成超时 ({timeout_s}s)")
        raise HTTPException(status_code=504, detail=f"本地 TTS 合成超时并已触发看门狗重启: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"本地 TTS 不可用: {exc}")


def main() -> None:
    uvicorn.run(app, host=PUBLIC_HOST, port=PUBLIC_PORT, log_level="info")


if __name__ == "__main__":
    main()
