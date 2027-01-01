#!/usr/bin/env python3
"""使用本机 Tesla T10 刻鱼鱼 GPT-SoVITS (:18792) 增量或全量合成快轨短语音并更新 manifest.json。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
VOICE_DIR = ROOT / "assets" / "voice_pool"
LINES_PATH = VOICE_DIR / "lines.json"
MANIFEST_PATH = VOICE_DIR / "manifest.json"
REF_DIR = ROOT / "assets" / "gptsovits" / "default" / "ref"
EMOTIONS_PATH = REF_DIR / "emotions.json"
TTS_ENDPOINT = "http://127.0.0.1:18792/tts"
REF_AUDIO = str(REF_DIR / "default-ref.wav")
REF_TEXT = "今天的工作进度怎么样？有事直接叫我就好。"


def load_emotion_cfg() -> dict:
    if EMOTIONS_PATH.is_file():
        try:
            return json.loads(EMOTIONS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


# 夜间/犯困/轻声台词直走 sleepy 温柔晚安原声，拉满昼夜情绪反差
KEY_EMOTION_OVERRIDES: dict[str, str] = {
    "sleep": "sleepy",
    "sleepy": "sleepy",
    "nap_wake": "sleepy",
    "greet_night": "sleepy",
    "awake_1": "sleepy",
    "awake_3": "sleepy",
    "awake_4": "sleepy",
    "awake_7": "sleepy",
}


def resolve_tts_params(expr: str, emo_cfg: dict, *, force_profile: str = "") -> tuple[str, dict]:
    expr_map = emo_cfg.get("expression_map") if isinstance(emo_cfg, dict) else {}
    profiles = emo_cfg.get("profiles") if isinstance(emo_cfg, dict) else {}
    prof_name = force_profile or (str(expr_map.get(expr, "calm")) if isinstance(expr_map, dict) else "calm")
    prof = profiles.get(prof_name) if isinstance(profiles, dict) else None
    ref_audio = REF_AUDIO
    ref_text = REF_TEXT
    speed_factor = 1.0
    temperature = 0.72
    top_k = 8
    top_p = 0.85
    rep_pen = 1.50
    if isinstance(prof, dict):
        raw_ref = str(prof.get("ref_audio") or "")
        cand = (ROOT / raw_ref) if raw_ref else Path("")
        if not cand.is_file() and raw_ref:
            cand = REF_DIR / raw_ref
        if cand.is_file():
            ref_audio = str(cand)
            if prof.get("ref_text") or prof.get("prompt_text"):
                ref_text = str(prof.get("ref_text") or prof.get("prompt_text"))
        speed_factor = float(prof.get("speed_factor", speed_factor))
        temperature = float(prof.get("temperature", temperature))
        top_k = int(prof.get("top_k", top_k))
        top_p = float(prof.get("top_p", top_p))
        rep_pen = float(prof.get("repetition_penalty", rep_pen))
    return prof_name, {
        "ref_audio_path": ref_audio,
        "prompt_text": ref_text,
        "speed_factor": speed_factor,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "repetition_penalty": rep_pen,
    }


def sync_lines_from_code() -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """把 orchestrator.py 中最新的 DEFAULT_FAST_LINES 同步写入 assets/voice_pool/lines.json。"""
    sys.path.insert(0, str(ROOT / "hub"))
    from keyuyu_hub.mind.orchestrator import FAST_TRACK_MAP, DEFAULT_FAST_LINES, KEY_EXPRESSIONS

    merged = dict(DEFAULT_FAST_LINES)
    LINES_PATH.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    expr_map: dict[str, tuple[str, str]] = {}
    for _trig, (keys, expr, mot, _dv) in FAST_TRACK_MAP.items():
        for k in keys:
            expr_map.setdefault(k, (expr, mot))
    expr_map.update(KEY_EXPRESSIONS)
    return merged, expr_map


def main() -> int:
    parser = argparse.ArgumentParser(description="增量/全量合成刻鱼鱼快轨预渲染短语音池（支持多情绪参考音频路由）")
    parser.add_argument("--all", action="store_true", help="强制重录全部条目的 WAV")
    parser.add_argument("--refresh-emotions", action="store_true", help="重录所有非 calm 情绪或参考音已变更的条目")
    args = parser.parse_args()

    lines, key_exprs = sync_lines_from_code()
    emo_cfg = load_emotion_cfg()
    existing_entries: dict[str, dict[str, str]] = {}
    if MANIFEST_PATH.is_file():
        try:
            man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            raw = man.get("entries") if isinstance(man, dict) and "entries" in man else man
            if isinstance(raw, dict):
                existing_entries = raw
        except Exception:
            pass

    entries: dict[str, dict[str, str]] = {}
    synth_count = 0
    reused_count = 0

    with httpx.Client(timeout=120.0) as client:
        for key, text in lines.items():
            out_wav = VOICE_DIR / f"{key}.wav"
            prev = existing_entries.get(key)
            expr = key_exprs.get(key, ("微笑", "Nod"))[0]
            prof_name, tts_params = resolve_tts_params(expr, emo_cfg, force_profile=KEY_EMOTION_OVERRIDES.get(key, ""))
            ref_name = Path(tts_params["ref_audio_path"]).name
            ref_changed = (
                args.refresh_emotions
                and prof_name != "calm"
                and (not isinstance(prev, dict) or prev.get("ref") != ref_name)
            )
            if (
                not args.all
                and not ref_changed
                and out_wav.is_file()
                and out_wav.stat().st_size > 2000
                and isinstance(prev, dict)
                and prev.get("text") == text
            ):
                entries[key] = dict(prev)
                reused_count += 1
                continue

            print(f"[TTS {synth_count + 1}] {key} ({expr}/{prof_name}/{ref_name}): {text}", flush=True)
            resp = client.post(
                TTS_ENDPOINT,
                json={
                    "text": text,
                    "text_lang": "zh",
                    "prompt_lang": "zh",
                    "text_split_method": "cut0",
                    "parallel_infer": False,
                    "media_type": "wav",
                    "streaming_mode": False,
                    **tts_params,
                },
            )
            resp.raise_for_status()
            out_wav.write_bytes(resp.content)
            entries[key] = {"file": f"{key}.wav", "text": text, "emotion": prof_name, "ref": ref_name}
            synth_count += 1
            # 每合成 5 条落盘一次 manifest，支持断点续传
            if synth_count % 5 == 0:
                MANIFEST_PATH.write_text(json.dumps({"entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")

    MANIFEST_PATH.write_text(json.dumps({"entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 总计 {len(entries)} 条语音（复用 {reused_count} 条，新合成 {synth_count} 条）-> {VOICE_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
