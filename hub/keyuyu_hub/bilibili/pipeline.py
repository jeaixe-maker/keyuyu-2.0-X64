"""单视频断点续传与优雅降级处理流水线。

固定顺序：
1. view -> 弹幕（三道清洗）-> 评论 -> 落库 stage=fetched；
2. playurl 取 DASH 音轨 -> 下载 .m4s -> ffmpeg 转 16k 单声道 wav -> 本地 ASR 转写 -> 落库 stage=transcribed；
3. 五类独立总结（生成顺序：video -> danmaku -> comment -> highlight -> review）-> 落库 stage=summarized；
4. 角色语音合成（默认仅 review，可配置 all / none）-> 落库 stage=done。

任意非致命步骤失败必须记录告警并降级，绝不整轮崩溃。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..config import ConfigManager
from ..db import Database, SUMMARY_GENERATION_ORDER, local_today_str
from ..event_bus import EventBus
from ..providers.asr import LocalASRProvider
from ..providers.llm import LLMProvider
from ..providers.tts import LocalTTSProvider
from .cleaner import clean_comments, clean_danmaku
from .client import BiliClient
from .prompts import review_request, summary_request

log = logging.getLogger("keyuyu.pipeline")

ProgressFn = Callable[[str, str], None]


async def convert_to_16k_mono_wav(src_path: Path, dst_path: Path) -> Path:
    """调用本机 ffmpeg 将 .m4s 转码为 16kHz 单声道 WAV 供 Paraformer 本地转写。"""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(dst_path),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0 or not dst_path.is_file():
        err = stderr.decode("utf-8", errors="replace")[-240:]
        raise RuntimeError(f"ffmpeg 转码失败 (rc={proc.returncode}): {err}")
    return dst_path


class VideoPipeline:
    """可断点续传的单视频处理流水线。"""

    def __init__(
        self,
        *,
        config: ConfigManager,
        db: Database,
        bus: EventBus,
        bili_factory: Callable[[], BiliClient],
        llm: LLMProvider,
        asr: LocalASRProvider,
        tts: LocalTTSProvider,
    ) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.bili_factory = bili_factory
        self.llm = llm
        self.asr = asr
        self.tts = tts

    async def process(self, bvid: str, *, force: bool = False) -> dict[str, Any]:
        existing = self.db.get_video(bvid)
        if existing and existing["status"] == "done" and not force:
            return existing

        warnings: list[str] = list((existing or {}).get("warnings", []))
        bili = self.bili_factory()

        async def emit(stage: str, message: str) -> None:
            await self.bus.publish("bili.progress", {"bvid": bvid, "stage": stage, "message": message})

        # ---------- Stage 1: Fetch metadata, danmaku, comments ----------
        if existing and existing["status"] in ("fetched", "transcribed", "summarized") and not force:
            rec = existing
            danmaku_items: list[str] = list(rec.get("danmaku_sample") or [])
            comment_items: list[dict[str, Any]] = list(rec.get("comment_sample") or [])
        else:
            await emit("fetch", f"正在读取 {bvid} 元数据、弹幕与热评")
            detail = await bili.view(bvid)
            pub_ts = detail.get("pubdate") or 0
            pub_at = datetime.fromtimestamp(pub_ts).isoformat(timespec="seconds") if pub_ts else ""

            dm_raw: list[str] = []
            try:
                dm_raw = await bili.danmaku(detail["cid"])
            except Exception as exc:
                warnings.append(f"弹幕获取失败（已降级）：{exc}")

            cleaned_dm = clean_danmaku(dm_raw)
            danmaku_items = cleaned_dm.items

            cm_raw: list[dict[str, Any]] = []
            try:
                cm_pages = int(self.config.get("bilibili", "comment_pages", 3))
                cm_size = int(self.config.get("bilibili", "comment_page_size", 20))
                cm_raw = await bili.comments(detail["aid"], pages=cm_pages, page_size=cm_size)
            except Exception as exc:
                warnings.append(f"评论获取失败（已降级）：{exc}")
            comment_items = clean_comments(cm_raw)

            rec = self.db.upsert_video({
                **detail,
                "pub_at": pub_at,
                "fetched_date": local_today_str(),
                "status": "fetched",
                "danmaku_raw_cnt": cleaned_dm.raw_count,
                "danmaku_uniq_cnt": cleaned_dm.unique_count,
                "comment_cnt": len(comment_items),
                "danmaku_sample": danmaku_items,
                "comment_sample": comment_items,
                "warnings": warnings,
            })

        # ---------- Stage 2: Local Audio ASR ----------
        transcript = str(rec.get("transcript") or "")
        if rec["status"] in ("transcribed", "summarized") and not force:
            pass
        else:
            max_min = int(self.config.get("bilibili", "max_video_minutes", 60))
            duration_s = int(rec.get("duration_s") or 0)
            if max_min > 0 and duration_s > max_min * 60:
                warnings.append(f"视频时长 {duration_s // 60} 分钟超过上限 {max_min} 分钟，跳过音轨转写，降级为标题/简介/弹幕/评论总结")
            elif str(self.config.get("asr", "provider", "paraformer_local")) == "disabled":
                warnings.append("ASR 已禁用，降级为标题/简介/弹幕/评论总结")
            else:
                tmp_dir = self.config.data_dir / "tmp"
                m4s_path = tmp_dir / f"{bvid}.m4s"
                wav_path = tmp_dir / f"{bvid}.16k.wav"
                try:
                    await emit("transcribe", f"正在下载 {bvid} 音轨并在本机转写")
                    source = await bili.audio_url(bvid, int(rec["cid"]))
                    await bili.download_audio(source["url"], m4s_path, bvid=bvid)
                    await convert_to_16k_mono_wav(m4s_path, wav_path)
                    transcript = await self.asr.transcribe(wav_path)
                except Exception as exc:
                    warnings.append(f"音轨转写失败（已降级为元数据+弹幕+评论总结）：{exc}")
                finally:
                    for p in (m4s_path, wav_path):
                        try:
                            p.unlink(missing_ok=True)
                        except OSError:
                            pass

            rec = self.db.upsert_video({
                "bvid": bvid,
                "status": "transcribed",
                "transcript": transcript,
                "warnings": warnings,
            })

        # ---------- Stage 3: Five Independent Summaries ----------
        existing_summaries: dict[str, str] = {
            k: v["content"] for k, v in (rec.get("summaries") or {}).items() if v.get("content")
        }
        material: dict[str, Any] = {
            "title": rec["title"],
            "owner_name": rec["owner_name"],
            "duration_s": rec["duration_s"],
            "desc_text": rec["desc_text"],
            "transcript": transcript,
            "danmaku": danmaku_items,
            "comments": comment_items,
        }

        succeeded_kinds = 0
        for kind in SUMMARY_GENERATION_ORDER:
            if kind in existing_summaries and not force:
                succeeded_kinds += 1
                continue
            try:
                await emit("summarize", f"正在生成 {bvid} 的「{kind}」总结")
                if kind == "review":
                    sys_p, usr_p = review_request(material, existing_summaries)
                elif kind == "highlight":
                    mat_h = {**material, "reference": existing_summaries.get("video", "")}
                    sys_p, usr_p = summary_request("highlight", mat_h)
                else:
                    sys_p, usr_p = summary_request(kind, material)

                res = await self.llm.complete(sys_p, usr_p, disable_reasoning=True)
                existing_summaries[kind] = res.text
                self.db.save_summary(bvid, kind, res.text, model_used=f"{res.provider}/{res.model}")
                succeeded_kinds += 1
            except Exception as exc:
                warnings.append(f"{kind} 总结失败：{exc}")

        if succeeded_kinds == 0:
            rec = self.db.upsert_video({
                "bvid": bvid,
                "status": "failed",
                "warnings": warnings,
                "error_msg": "五类总结全部失败",
            })
            await emit("failed", f"{bvid} 五类总结全部失败")
            return rec

        rec = self.db.upsert_video({"bvid": bvid, "status": "summarized", "warnings": warnings})

        # ---------- Stage 4: Optional Character TTS ----------
        tts_mode = str(self.config.get("schedule", "tts_kinds", "review") or "review")
        tts_provider = str(self.config.get("tts", "provider", "gptsovits_local") or "disabled")
        if tts_mode != "none" and tts_provider != "disabled":
            target_kinds = list(SUMMARY_GENERATION_ORDER) if tts_mode == "all" else ["review"]
            for kind in target_kinds:
                text_to_speak = existing_summaries.get(kind, "").strip()
                if not text_to_speak:
                    continue
                existing_audio = ((rec.get("summaries") or {}).get(kind) or {}).get("audio_path", "")
                if existing_audio and not force:
                    continue
                try:
                    await emit("tts", f"正在用刻鱼鱼音色合成 {bvid} 的「{kind}」语音")
                    tts_res = await self.tts.synthesize_to_file(text_to_speak, f"{bvid}.{kind}.wav")
                    self.db.update_summary_audio(
                        bvid, kind, tts_res.audio_path, tts_res.duration_s, tts_res.segments
                    )
                except Exception as exc:
                    warnings.append(f"{kind} 语音合成失败（文字保留）：{exc}")

        rec = self.db.upsert_video({"bvid": bvid, "status": "done", "warnings": warnings, "error_msg": ""})
        self.db.add_memory(
            "bilibili",
            f"替主人看了 B 站视频《{rec['title']}》（{bvid}，UP：{rec['owner_name']}）",
            importance=5,
            tags=["bilibili", bvid],
        )
        await emit("done", f"已完成《{rec['title']}》")
        await self.bus.publish("bili.video_done", {"bvid": bvid, "title": rec["title"], "owner": rec["owner_name"]})
        return rec
