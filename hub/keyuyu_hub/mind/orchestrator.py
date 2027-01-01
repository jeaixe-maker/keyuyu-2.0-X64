"""统一心智与快慢双轨响应编排器（MindOrchestrator）。

设计原则：
- 静默是常态，不刷屏；免打扰（DND）期间严禁发声或弹气泡，只做细微动作与灯效；
- 心情/好感/记忆存储在 SQLite，与 DeepSeek Harness 共用同一份记忆，是同一个灵魂；
- 快轨：本地规则 + 18 条预渲染刻鱼鱼短语音池 + 2D 虚拟伴侣 表情/动作（0 延迟、0 Token）；
- 慢轨：直接对话 / 日报播报 / 低频状态跃迁时调用 LLM，支持分句刻鱼鱼 TTS 与防刷屏冷却。
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import wave
from datetime import datetime
from typing import Any, Awaitable, Callable

from ..bilibili.prompts import DEFAULT_PERSONA, affection_guidance, describe_time_and_scene, match_lore_hints
from ..config import ConfigManager
from ..db import Database, local_today_str, utc_now_iso
from ..event_bus import Event, EventBus
from ..providers.llm import LLMProvider
from ..providers.tts import LocalTTSProvider
from .companion import parse_focus_command, parse_reminder_command
from .look_tool import (
    capture_camera_jpeg,
    capture_primary_screen_jpeg,
    detect_look_intent,
    encode_jpeg_b64,
)

log = logging.getLogger("keyuyu.mind")

# 去八股、干练自然的原创刻鱼鱼日常口语快轨短句
DEFAULT_FAST_LINES: dict[str, str] = {
    "greet_morning": "早。刚醒还有点困的话先喝口水，缓过来再开工。",
    "greet_day": "嗯，早。寒暄就省了，有事直接叫我。",
    "greet_night": "天黑了。手头的事收尾了吗？",
    "wake": "回来了？刚才顺手把杂事理完了。",
    "sleep": "我不午休。你要是困就趴会儿，三分钟后我叫你。",
    "sleepy": "撑着没效率，先歇十分钟。",
    "stare": "……你好像挺闲的嘛。有话直说，别光盯着看。",
    "smile": "看来没看错人，跟你还挺聊得来的。",
    "close": "凑太近了——说话保持点距离。",
    "idle_1": "再磨蹭下去，今天可就收不了尾了。",
    "idle_2": "放松归放松，别彻底放飞了。",
    "idle_3": "没事做的话，要不看看今天的新视频整理？",
    "idle_4": "手头告一段落了，稍微喘口气吧。",
    "faces2": "旁边有人？那我先安静待着。",
    "bond_20": "难得清闲一会儿，就当是收工后的奖励吧。",
    "sit_long": "坐太久效率反而掉。起来走两步，别硬坐着。",
    "midnight": "十二点了。没做完的真急就丢给我理一遍，你先去睡。",
    "long_time": "这么久没动静，我还以为你忘了。回来就好。",
    "wake_ack": "我在，说吧。",
    "air_pat_1": "……别闹，隔着屏幕还想摸头？",
    "air_pat_2": "手拿开，别乱揉。",
    "visitor_only": "主人现在不在，有事请稍后再来。",
    "visitor_here": "旁边有客人？那我先安静待着。",
    "nap_wake": "醒了？先喝口水，缓一下再接着忙。",
    "focus_done": "时间到了。起身走两步，顺便喝口水。",
    "dark_close": "灯都关了还贴屏幕这么近，往后靠点，伤眼睛。",
    "greet_wake_late": "醒了？不管几点起，先喝口水把状态提起来。",
    "sleep_care": "你连续清醒挺久了，真急的留给我理一遍，先去睡吧。",
    # --- 锁屏/离座归来 ---
    "resume_short_1": "咳……你回来得比我预想的早。我只是顺便看看新出的外设参数……不对，只是在整理待办清单！",
    "resume_short_2": "终于回来了？我还以为你打算把进度拖到晚上呢。歇够了就继续吧。",
    "resume_long_1": "嗯？欢迎回来。正好，我刚把今天剩下的安排理顺了一遍。",
    "resume_long_2": "啊……你可算回来了。别误会，我只是怕你耽误太久……绝对不是在等你。",
    # --- 早安问候 ---
    "morning_resume_1": "早安。早上的状态会为一整天定调，就算还有点困，也先打起精神来。",
    "morning_resume_2": "嗯，早。多余的寒暄就省了，今天天气不错，先把最重要的事排在前面吧。",
    # --- 深夜/休息时段唤醒（8 句渐进） ---
    "awake_1": "唔……这么晚了，是还有急事没处理完？",
    "awake_2": "脆皮烤鱼……再来一盘……咳、我才没在说梦话！",
    "awake_3": "眼下已经不是硬撑的时候了，剩下的收尾……留给明天清醒的你自己吧。",
    "awake_4": "欸？你还没睡吗……怎么了，是遇上什么棘手的烦心事了？",
    "awake_5": "哈啊……明知道劳逸结合的道理，怎么偏偏挑这时候叫我。",
    "awake_6": "明天还有正事要办呢！熬夜会直接拖垮一整天的效率，快去休息。",
    "awake_7": "……今天真的到极限了。要是实在睡不着，就安静待一会儿，别折腾我了。",
    "awake_8": "真是的……再这样拿作息开玩笑，我可要认真生气了。",
    # --- 不定时日常/反差萌/学习/工作/出门/吃饭/购物 ---
    "random_ask_1": "嗯？看你刚才停了一下，是在构思方案，还是单纯在发呆？",
    "random_ask_2": "刚才把堆着的几件琐事一口气清完了，怎么样，这个效率还算利落吧？",
    "random_cute_1": "事先声明，我收藏的那些桌搭小摆件和键帽测评，全都是为了提升工作环境氛围！和冲动消费通通没关系！",
    "random_cute_2": "偶尔也想抛开日程去逛逛街啊……不过，如果是和你一起顺路走走，倒也不算浪费时间。",
    "random_homework_1": "在啃难题吗？虽然帮不上直接动笔的忙，但你向来没让我失望过，一步步拆解就行。",
    "random_homework_2": "这份资料的份量不小啊……能沉下心钻研这种硬骨头，确实值得肯定。",
    "random_work_1": "收一收心，无关的窗口先关掉，现在是专心推进正事的时间。",
    "random_work_2": "事多确实让人头疼，但今日事今日毕。放心，我就在旁边陪你盯完这一段。",
    "outdoor_1": "欸，准备出门透透气？正好，天气不错的时候，去街上走走最能换换脑子了。",
    "outdoor_2": "一直闷在屋里效率也会下降。去转一圈吧，回来再接着干。",
    "eat_1": "嗯……差不多到饭点了。虽然不该对食物起贪念，但偶尔还真挺想吃一顿焦香酥脆的烤鱼。",
    "eat_2": "该去吃饭了。顺便问一句，你平时不会往正常菜里加什么奇怪的口味吧？暴殄天物可不行。",
    "buy_1": "这么多式样、这么多选择……咳，只要在预算之内，能提升生活效率的东西就果断拿下吧。",
    "buy_2": "想要的东西太多确实也是一种烦恼……先列个优先级清单，免得买完后悔。",
    # --- 应用/网页感知（B站 / QQ / 微信 / 淘宝 / 微博 / 网易云 / 饿了么 / 美团） ---
    "app_bilibili_1": "这里倒是有不少真有本事的创作者，挑干货看确实能涨见识。",
    "app_bilibili_2": "稍微放松一下可以，但别一刷起来就没完没了，忘了时间。",
    "app_bilibili_3": "点赞、投币、收藏……你们管这叫三连对吧？认可别人的成果，本就该爽快表达出来。",
    "app_bilibili_4": "今天的视频总结我都替你归档在鱼塘里了，省得你一条条从头翻。",
    "app_bilibili_5": "看到有趣的内容你也会忍不住笑出来嘛，劳逸结合还是有必要的。",
    "app_bilibili_6": "科技、知识、音乐还是游戏？你平时常逛哪个分区，下次我帮你多留意。",
    "app_qq_1": "是在和朋友联络吗？正事聊完，偶尔闲谈几句也无妨。",
    "app_qq_2": "空间动态翻得这么认真，看来你对朋友们的近况挺上心的。",
    "app_qq_3": "你的联络人列表真热闹啊……倒不是羡慕，只是觉得你人缘确实不错。",
    "app_weixin_1": "忙归忙，记得常和家里人报个平安，心情也会踏实不少。",
    "app_weixin_2": "动动手指就能结清账目，这种顺手的工具确实省下不少繁琐流程。",
    "app_weixin_3": "咳，我才没有偷看你聊天。只是……有点好奇你的朋友圈平时都发些什么。",
    "app_taobao_1": "嗯？在逛网店吗？款式这么齐全，确实比一家家跑铺子省心多了。",
    "app_taobao_2": "购物车里囤了那么久还不决断，热门限量款一眨眼就会售罄下架的。",
    "app_taobao_3": "准备下单了？适当消费确实解压，不过记得货比三家，别被溢价坑了。",
    "app_weibo_1": "最新风向和消息传得真快，不过道听途说的东西，自己可得留个心眼甄别。",
    "app_weibo_2": "大家每天都在分享些意想不到的见闻，当成市井茶馆听听倒也挺有意思。",
    "app_weibo_3": "热点刷完就收手吧，把精力耗在无关的争吵上太不划算了。",
    "app_yunyinyue_1": "遇上合胃口的曲子就赶紧收进歌单吧，好听的东西本就该多听几遍。",
    "app_yunyinyue_2": "偶尔换换口味听听摇滚或者古典戏腔也不错，有功底的好作品我都挺欣赏的。",
    "app_yunyinyue_3": "边听歌边干活确实能稳住节奏，只要别分心去刷评论区就行。",
    "app_eleme_1": "这么多菜品挑得人眼花……看看有没有口碑靠谱的现做热菜？",
    "app_eleme_2": "吃饭可不能糊弄，营养跟不上，下午拿什么撑住精力？",
    "app_eleme_3": "下单前记得把忌口和备注写清楚，省得送来不对胃口。",
    "app_meituan_1": "嗯……凑单满减算清楚了吗？精打细算也是一种本事。",
    "app_meituan_2": "如果这家味道和分量都够诚意，吃完别忘了给个实在的好评。",
    "app_meituan_3": "是在看外卖，还是打算预约去外面吃一顿？",
    # --- 电脑高频桌面场景（编辑器 / 终端 / 文档）与游戏收工 ---
    "app_ide_1": "又开编辑器了？先把核心逻辑理顺再动手，省得后面反复返工。",
    "app_ide_2": "卡在报错上了？越急越容易看漏细节，深吸一口气，逐行排查。",
    "app_ide_3": "代码写得挺顺手嘛，记得顺手存一下进度，别白忙活。",
    "app_terminal_1": "跑命令前先看清楚路径和参数，别手快敲错了。",
    "app_terminal_2": "黑底白字盯着看久了最费眼，跑完这一批记得歇会儿。",
    "app_docs_1": "查资料讲究抓重点，无关的分支先放一放，别被带偏了。",
    "app_docs_2": "有条理地记笔记是好习惯，回头复盘能省不少功夫。",
    "game_exit_1": "打完这一局了？放松归放松，收收心喝口水，准备切回正事吧。",
    "game_exit_2": "玩得还尽兴吧？手腕活动一下，接下来打算做什么？",
    # --- 系统 / 日报短提醒 ---
    "digest_ready_1": "今天的 B 站日报我已经整理好了，空下来随时喊我念给你听。",
    "cookie_expired_1": "提醒一下，B 站的登录凭证过期了，有空记得去控制台刷新一下。",
    "reminder_due_1": "时间到了，你之前让我记着的事，现在该处理了。",
    # --- 慢轨思考垫词（0.85s 极速过渡，消除大模型等待空白） ---
    "think_1": "嗯，我想想。",
    "think_2": "稍等，我理一下。",
    "think_3": "让我看看。",
    "think_4": "嗯，先确认一下。",
    "think_5": "容我算一算。",
    "think_6": "稍等片刻。",
}

# 单句级精细表情与动作覆盖（让同一场景里的不同台词都能精准切到最贴合的 12 套高清表情）
KEY_EXPRESSIONS: dict[str, tuple[str, str]] = {
    "resume_short_1": ("害羞", "Shake"),
    "resume_short_2": ("微笑", "Nod"),
    "resume_long_1": ("开心", "Nod"),
    "resume_long_2": ("害羞", "Shake"),
    "morning_resume_1": ("严肃", "Nod"),
    "morning_resume_2": ("微笑", "Nod"),
    "awake_1": ("思考", "Idle"),
    "awake_2": ("害羞", "Shake"),
    "awake_3": ("无语", "Idle"),
    "awake_4": ("悲伤", "Nod"),
    "awake_5": ("鼓腮", "Shake"),
    "awake_6": ("生气", "Shake"),
    "awake_7": ("无语", "Idle"),
    "awake_8": ("生气", "Shake"),
    "random_ask_1": ("微笑", "Nod"),
    "random_ask_2": ("眨眼", "Nod"),
    "random_cute_1": ("害羞", "Shake"),
    "random_cute_2": ("微笑", "Nod"),
    "random_homework_1": ("微笑", "Nod"),
    "random_homework_2": ("思考", "Nod"),
    "random_work_1": ("严肃", "Nod"),
    "random_work_2": ("微笑", "Nod"),
    "outdoor_1": ("开心", "Nod"),
    "outdoor_2": ("微笑", "Nod"),
    "eat_1": ("害羞", "Nod"),
    "eat_2": ("思考", "Nod"),
    "buy_1": ("开心", "Nod"),
    "buy_2": ("思考", "Nod"),
    "app_bilibili_1": ("微笑", "Nod"),
    "app_bilibili_2": ("无语", "Shake"),
    "app_bilibili_3": ("眨眼", "Nod"),
    "app_bilibili_4": ("思考", "Nod"),
    "app_bilibili_5": ("开心", "Nod"),
    "app_bilibili_6": ("思考", "Nod"),
    "app_qq_1": ("微笑", "Nod"),
    "app_qq_2": ("思考", "Nod"),
    "app_qq_3": ("害羞", "Nod"),
    "app_weixin_1": ("微笑", "Nod"),
    "app_weixin_2": ("思考", "Nod"),
    "app_weixin_3": ("害羞", "Shake"),
    "app_taobao_1": ("开心", "Nod"),
    "app_taobao_2": ("无语", "Shake"),
    "app_taobao_3": ("眨眼", "Nod"),
    "app_weibo_1": ("严肃", "Nod"),
    "app_weibo_2": ("微笑", "Nod"),
    "app_weibo_3": ("思考", "Nod"),
    "app_yunyinyue_1": ("开心", "Nod"),
    "app_yunyinyue_2": ("微笑", "Nod"),
    "app_yunyinyue_3": ("思考", "Nod"),
    "app_eleme_1": ("开心", "Nod"),
    "app_eleme_2": ("严肃", "Nod"),
    "app_eleme_3": ("微笑", "Nod"),
    "app_meituan_1": ("思考", "Nod"),
    "app_meituan_2": ("微笑", "Nod"),
    "app_meituan_3": ("思考", "Nod"),
    "app_ide_1": ("严肃", "Nod"),
    "app_ide_2": ("思考", "Nod"),
    "app_ide_3": ("微笑", "Nod"),
    "app_terminal_1": ("严肃", "Nod"),
    "app_terminal_2": ("微笑", "Nod"),
    "app_docs_1": ("思考", "Nod"),
    "app_docs_2": ("微笑", "Nod"),
    "game_exit_1": ("微笑", "Nod"),
    "game_exit_2": ("开心", "Nod"),
    "digest_ready_1": ("开心", "Nod"),
    "cookie_expired_1": ("严肃", "Nod"),
    "reminder_due_1": ("严肃", "Nod"),
    "think_1": ("思考", "Nod"),
    "think_2": ("思考", "Nod"),
    "think_3": ("思考", "Nod"),
    "think_4": ("思考", "Nod"),
    "think_5": ("思考", "Nod"),
    "think_6": ("思考", "Idle"),
}

# 快轨触发器 → (语音键列表, 2D 虚拟伴侣 默认表情名, 动作名, 心情微调)
FAST_TRACK_MAP: dict[str, tuple[list[str], str, str, float]] = {
    "greet_morning": (["morning_resume_1", "morning_resume_2", "greet_morning"], "微笑", "Nod", 0.05),
    "morning_resume": (["morning_resume_1", "morning_resume_2"], "微笑", "Nod", 0.06),
    "greet_wake_late": (["greet_wake_late"], "微笑", "Nod", 0.05),
    "sleep_care": (["sleep_care"], "严肃", "Nod", 0.02),
    "greet_day": (["greet_day"], "微笑", "Nod", 0.04),
    "greet_night": (["greet_night"], "默认", "Idle", 0.03),
    "wake": (["wake"], "惊讶", "Nod", 0.05),
    "resume_short": (["resume_short_1", "resume_short_2"], "微笑", "Nod", 0.06),
    "resume_long": (["resume_long_1", "resume_long_2"], "开心", "Nod", 0.08),
    "awake": (["awake_1", "awake_2", "awake_3", "awake_4", "awake_5", "awake_6", "awake_7", "awake_8"], "无语", "Idle", -0.02),
    "wake_ack": (["wake_ack"], "微笑", "Nod", 0.03),
    "air_pat": (["air_pat_1", "air_pat_2"], "害羞", "Shake", 0.08),
    "visitor_only": (["visitor_only"], "严肃", "Idle", 0.0),
    "visitor_here": (["visitor_here"], "默认", "Idle", 0.0),
    "nap_wake": (["nap_wake"], "微笑", "Nod", 0.05),
    "focus_done": (["focus_done"], "开心", "Nod", 0.08),
    "dark_close": (["dark_close"], "生气", "Shake", 0.02),
    "sleep": (["sleep", "sleepy"], "无语", "Idle", -0.02),
    "pet_click": (["idle_1", "idle_2", "idle_3", "idle_4", "stare", "smile", "random_ask_1", "random_ask_2", "random_cute_1", "random_cute_2"], "眨眼", "Nod", 0.04),
    "pet_close": (["close", "stare"], "鼓腮", "Shake", 0.02),
    "sit_long": (["sit_long", "outdoor_1", "outdoor_2"], "微笑", "Nod", 0.02),
    "midnight": (["midnight"], "严肃", "Nod", 0.0),
    "long_time": (["long_time", "resume_long_1", "resume_long_2"], "鼓腮", "Nod", 0.08),
    "random_ask": (["random_ask_1", "random_ask_2"], "微笑", "Nod", 0.04),
    "random_cute": (["random_cute_1", "random_cute_2"], "害羞", "Nod", 0.06),
    "random_homework": (["random_homework_1", "random_homework_2"], "微笑", "Nod", 0.04),
    "random_work": (["random_work_1", "random_work_2"], "严肃", "Nod", 0.03),
    "outdoor": (["outdoor_1", "outdoor_2"], "开心", "Nod", 0.04),
    "eat": (["eat_1", "eat_2"], "微笑", "Nod", 0.04),
    "buy": (["buy_1", "buy_2"], "开心", "Nod", 0.04),
    "app_bilibili": (["app_bilibili_1", "app_bilibili_2", "app_bilibili_3", "app_bilibili_4", "app_bilibili_5", "app_bilibili_6"], "微笑", "Nod", 0.03),
    "app_qq": (["app_qq_1", "app_qq_2", "app_qq_3"], "微笑", "Nod", 0.03),
    "app_weixin": (["app_weixin_1", "app_weixin_2", "app_weixin_3"], "微笑", "Nod", 0.03),
    "app_taobao": (["app_taobao_1", "app_taobao_2", "app_taobao_3"], "开心", "Nod", 0.04),
    "app_weibo": (["app_weibo_1", "app_weibo_2", "app_weibo_3"], "微笑", "Nod", 0.02),
    "app_yunyinyue": (["app_yunyinyue_1", "app_yunyinyue_2", "app_yunyinyue_3"], "开心", "Nod", 0.04),
    "app_eleme": (["app_eleme_1", "app_eleme_2", "app_eleme_3"], "开心", "Nod", 0.04),
    "app_meituan": (["app_meituan_1", "app_meituan_2", "app_meituan_3"], "微笑", "Nod", 0.03),
    "app_ide": (["app_ide_1", "app_ide_2", "app_ide_3"], "严肃", "Nod", 0.03),
    "app_terminal": (["app_terminal_1", "app_terminal_2"], "严肃", "Nod", 0.02),
    "app_docs": (["app_docs_1", "app_docs_2"], "思考", "Nod", 0.03),
    "game_exit": (["game_exit_1", "game_exit_2"], "微笑", "Nod", 0.05),
    "digest_ready": (["digest_ready_1"], "开心", "Nod", 0.05),
    "cookie_expired": (["cookie_expired_1"], "严肃", "Nod", 0.0),
    "reminder_due": (["reminder_due_1"], "严肃", "Nod", 0.02),
    "think": (["think_1", "think_2", "think_3", "think_4", "think_5", "think_6"], "思考", "Nod", 0.0),
}


TRIGGER_SCENE_LABELS: dict[str, str] = {
    "greet_morning": "早安问候",
    "morning_resume": "早安问候",
    "greet_wake_late": "睡醒问候",
    "greet_day": "日常打招呼",
    "greet_night": "晚间问候",
    "wake": "回来打招呼",
    "resume_short": "短时离座回来",
    "resume_long": "久别离座回来",
    "awake": "深夜被唤醒",
    "air_pat": "主人隔空摸头",
    "pet_click": "主人戳了戳桌宠",
    "pet_close": "主人凑近屏幕",
    "dark_close": "关灯贴屏提醒",
    "sit_long": "久坐提醒",
    "midnight": "零点提醒",
    "sleep_care": "连续清醒疲劳关怀",
    "sleep": "午休/犯困闲聊",
    "nap_wake": "小憩醒来",
    "focus_done": "番茄钟专注结束",
    "long_time": "很久没动静",
    "random_ask": "日常随口搭话",
    "random_cute": "日常闲聊",
    "random_homework": "学习看资料搭话",
    "random_work": "工作写代码搭话",
    "outdoor": "出门透气建议",
    "eat": "饭点提醒",
    "buy": "购物闲聊",
    "app_bilibili": "主人打开B站",
    "app_qq": "主人打开QQ",
    "app_weixin": "主人打开微信",
    "app_taobao": "主人逛淘宝",
    "app_weibo": "主人刷微博",
    "app_yunyinyue": "主人打开网易云音乐",
    "app_eleme": "主人看饿了么",
    "app_meituan": "主人看美团",
    "app_ide": "主人打开代码编辑器",
    "app_terminal": "主人打开终端",
    "app_docs": "主人翻看文档资料",
    "game_exit": "主人打完游戏收工",
    "digest_ready": "B站今日日报提醒",
    "cookie_expired": "B站Cookie过期提醒",
    "reminder_due": "定时备忘提醒",
}


def infer_expression_and_motion(reply_text: str, user_text: str = "") -> tuple[str, str]:
    """根据刻鱼鱼回复语境智能匹配 12 套 2D 虚拟伴侣 表情与动作，彻底告别千篇一律的固定微笑。"""
    r = (reply_text or "").strip()
    u = (user_text or "").strip()
    if any(k in r for k in ("别闹", "头发要乱", "凑太近", "没什么好夸", "哪有", "才不是", "胡说", "别夸", "土偶", "怪不好意思", "脸红")):
        return "害羞", "Shake"
    if any(k in r for k in ("哼", "别乱动", "少拿我", "盯着看", "摸鱼", "又拖延", "磨蹭")):
        return "鼓腮", "Shake"
    if any(k in r for k in ("伤眼睛", "往后靠", "硬扛", "别硬坐", "生气", "说了多少次", "不许", "赶紧去睡")):
        return "生气", "Shake"
    if any(k in r for k in ("居然", "竟然", "真的假的", "意外", "吓一跳", "哇", "没想到", "突然")):
        return "惊讶", "Nod"
    if any(k in r for k in ("……", "算了", "随便你", "真是拿你没办法", "行吧", "无语", "懒得管", "挺闲的")):
        return "无语", "Shake"
    if any(k in r for k in ("我想想", "理一下", "算一下", "分析", "思路", "方案", "检查", "排查", "先确认")):
        return "思考", "Nod"
    if any(k in r for k in ("遗憾", "可惜", "难过", "抱歉", "没能", "失败了", "辛苦了", "累坏了")):
        return "悲伤", "Idle"
    if any(k in r for k in ("烤鱼", "太好了", "漂亮", "干得不错", "收工", "奖励", "开心", "心情不错", "哈哈", "挺聊得来")):
        return ("开心", "Nod") if any(k in r for k in ("烤鱼", "太好了", "哈哈", "开心", "奖励")) else ("眨眼", "Nod")
    if any(k in r for k in ("注意", "务必", "必须", "严谨", "红线", "报错", "问题在", "建议先")):
        return "严肃", "Nod"
    if any(k in u for k in ("夸", "好看", "可爱", "喜欢你", "摸摸头", "抱抱")):
        return "害羞", "Nod"
    # 长段叙事/平淡陈述用自然清爽表情，短句闲聊带微笑
    if len(r) >= 95:
        return "默认", "Talk"
    return "微笑", "Talk"


def _mood_label(valence: float, energy: float) -> str:
    if energy < 0.3:
        return "sleepy"
    if valence >= 0.45:
        return "happy"
    if valence <= -0.25:
        return "pouty"
    return "calm"


class MindOrchestrator:
    def __init__(
        self,
        *,
        config: ConfigManager,
        db: Database,
        bus: EventBus,
        llm: LLMProvider,
        tts: LocalTTSProvider,
        get_activity: Callable[[], dict[str, Any]],
        on_state_change: Callable[[], Awaitable[None]] | None = None,
        toggle_dnd: Callable[[bool], dict[str, Any]] | None = None,
        get_identity: Callable[[], dict[str, Any]] | None = None,
        is_visitor_locked: Callable[[], bool] | None = None,
        get_circadian: Callable[[], dict[str, Any]] | None = None,
        vision_provider: Any | None = None,
        companion_service: Any | None = None,
        music_service: Any | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.bus = bus
        self.llm = llm
        self.tts = tts
        self.get_activity = get_activity
        self.on_state_change = on_state_change
        self.toggle_dnd = toggle_dnd
        self.get_identity = get_identity
        self.is_visitor_locked = is_visitor_locked
        self.get_circadian = get_circadian
        self.vision_provider = vision_provider
        self.companion_service = companion_service
        self.music_service = music_service
        self._voice_lines: dict[str, str] = {}
        self._last_slow_at: float = 0.0
        self._video_cursor: int = -1
        self._last_picked_key: dict[str, str] = {}
        self._night_wake_idx: int = 0
        self._night_wake_at: float = float("-inf")
        self._active_utterance_id: str = ""
        self._stream_tts_task: asyncio.Task[None] | None = None
        self._recent_utterances: list[dict[str, Any]] = []
        self._audition_task: asyncio.Task[None] | None = None
        self._audition_state: dict[str, Any] = {
            "running": False,
            "gestures_blocked": False,
            "emotion_filter": "all",
            "index": 0,
            "total": 0,
            "current_key": "",
            "current_emotion": "",
            "current_text": "",
        }
        self._unsubs: list[Callable[[], None]] = []
        self._load_voice_pool()

    def _load_voice_pool(self) -> None:
        self._voice_lines = dict(DEFAULT_FAST_LINES)
        self._voice_audio_synced: set[str] = set()
        lines_path = self.config.assets_dir / "voice_pool" / "lines.json"
        if lines_path.is_file():
            try:
                loaded = json.loads(lines_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._voice_lines.update({str(k): str(v) for k, v in loaded.items()})
            except Exception:
                pass
        # 读取 manifest.json 校验音频是否与当前刻鱼鱼台词文本一致，避免嘴型/语音和气泡台词对不上
        manifest_path = self.config.assets_dir / "voice_pool" / "manifest.json"
        if manifest_path.is_file():
            try:
                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                entries = man.get("entries") if isinstance(man, dict) and "entries" in man else man
                if isinstance(entries, dict):
                    for k, info in entries.items():
                        txt = info.get("text", "") if isinstance(info, dict) else ""
                        if txt and txt == self._voice_lines.get(k):
                            self._voice_audio_synced.add(k)
            except Exception:
                pass

    def voice_pool_keys(self) -> list[str]:
        return sorted(self._voice_lines.keys())

    def start(self) -> None:
        self._unsubs.append(self.bus.subscribe_handler("activity.transition", self._on_activity_transition))
        self._unsubs.append(self.bus.subscribe_handler("activity.app_opened", self._on_app_opened))
        self._unsubs.append(self.bus.subscribe_handler("digest.ready", self._on_digest_ready))
        self._unsubs.append(self.bus.subscribe_handler("vision.event", self._on_vision_event))
        self._unsubs.append(self.bus.subscribe_handler("pet.voice_state", self._on_voice_state))

    def record_recent_utterance(self, scene: str, text: str, *, track: str = "fast", key: str = "") -> None:
        """将快轨/系统刚说过的话写入轻量短期内存环（15 分钟 TTL，不污染 SQLite 长期记忆）。"""
        clean = (text or "").strip()
        if not clean:
            return
        now = time.time()
        self._recent_utterances.append({
            "ts": now,
            "hhmm": datetime.now().strftime("%H:%M"),
            "scene": scene or "桌边搭话",
            "text": clean[:120],
            "track": track,
            "key": key,
        })
        if len(self._recent_utterances) > 8:
            self._recent_utterances = self._recent_utterances[-8:]

    def recent_utterances_lines(self, *, max_items: int = 5, max_age_sec: float = 900.0) -> list[str]:
        """返回最近 15 分钟内桌宠主动说过的话，供副屏 chat() 与 DSH 上下文共享。"""
        now = time.time()
        fresh = [u for u in self._recent_utterances if (now - float(u.get("ts") or 0.0)) <= max_age_sec]
        if len(fresh) != len(self._recent_utterances):
            self._recent_utterances = fresh
        return [
            f"[{u['hhmm']} {u['scene']}] 我刚对主人说：「{u['text']}」"
            for u in fresh[-max(1, max_items):]
        ]

    async def _on_voice_state(self, ev: Event) -> None:
        """开口即淡出打断（Barge-in）：F9 按下或语音唤醒命中时，立刻停止后台流式合成并 150ms 淡出当前语音。"""
        if self.is_auditioning():
            return
        if not ev.data.get("barge_in"):
            return
        self._cancel_active_stream()
        await self.bus.publish("pet.stop_audio", {"reason": "barge_in", "fade_ms": 150})

    def _voice_pool_audio_url(self, key: str) -> str:
        wav_file = self.config.assets_dir / "voice_pool" / f"{key}.wav"
        manifest_exists = (self.config.assets_dir / "voice_pool" / "manifest.json").is_file()
        audio_ready = wav_file.is_file() and (not manifest_exists or key in self._voice_audio_synced)
        return f"/assets/voice_pool/{key}.wav" if (
            self.config.get("pet", "fast_track_voice_pool", True) and audio_ready
        ) else ""

    def _cancel_active_stream(self) -> None:
        self._active_utterance_id = ""
        if self._stream_tts_task is not None and not self._stream_tts_task.done():
            self._stream_tts_task.cancel()
        self._stream_tts_task = None

    async def stop(self) -> None:
        self._cancel_active_stream()
        if self._audition_task is not None and not self._audition_task.done():
            self._audition_task.cancel()
        self._audition_task = None
        self._audition_state["running"] = False
        self._audition_state["gestures_blocked"] = False
        for fn in self._unsubs:
            fn()
        self._unsubs.clear()

    def is_auditioning(self) -> bool:
        return bool(self._audition_state.get("running"))

    def _voice_pool_entries(self) -> list[dict[str, Any]]:
        vdir = self.config.assets_dir / "voice_pool"
        man_entries: dict[str, Any] = {}
        man_path = vdir / "manifest.json"
        if man_path.is_file():
            try:
                raw = json.loads(man_path.read_text(encoding="utf-8"))
                man_entries = raw.get("entries") if isinstance(raw, dict) and "entries" in raw else (raw if isinstance(raw, dict) else {})
            except Exception:
                man_entries = {}
        items: list[dict[str, Any]] = []
        for idx, (k, txt) in enumerate(self._voice_lines.items(), 1):
            info = man_entries.get(k) if isinstance(man_entries.get(k), dict) else {}
            emo = str(info.get("emotion") or "calm")
            wav_p = vdir / f"{k}.wav"
            dur = 3.0
            if wav_p.is_file():
                try:
                    with wave.open(str(wav_p), "rb") as wf:
                        dur = wf.getnframes() / float(wf.getframerate())
                except Exception:
                    dur = 3.0
            items.append({"index": idx, "key": k, "text": txt, "emotion": emo, "duration_s": round(dur, 2)})
        return items

    def _infer_trigger_for_key(self, key: str) -> str:
        for trig, (keys, _expr, _mot, _dv) in FAST_TRACK_MAP.items():
            if key in keys:
                return trig
        return "pet_click"

    def audition_status(self) -> dict[str, Any]:
        entries = self._voice_pool_entries()
        by_emo: dict[str, int] = {}
        for it in entries:
            e = it["emotion"]
            by_emo[e] = by_emo.get(e, 0) + 1
        return {
            **self._audition_state,
            "pool_total": len(entries),
            "by_emotion": by_emo,
        }

    async def start_audition(self, *, emotion: str = "all", gap_sec: float = 0.65) -> dict[str, Any]:
        """后台全语音/分情绪逐条试播：播放期间自动屏蔽全部手势与环境打断。"""
        await self.stop_audition(silent=True)
        self._load_voice_pool()
        all_entries = self._voice_pool_entries()
        emo_filter = (emotion or "all").strip().lower()
        if emo_filter == "new3":
            selected = [it for it in all_entries if it["emotion"] in ("happy", "shy", "sleepy")]
        elif emo_filter in ("calm", "happy", "shy", "angry", "sleepy"):
            selected = [it for it in all_entries if it["emotion"] == emo_filter]
        else:
            emo_filter = "all"
            selected = all_entries

        if not selected:
            return self.audition_status()

        gap = max(0.2, min(3.0, float(gap_sec)))
        self._audition_state = {
            "running": True,
            "gestures_blocked": True,
            "emotion_filter": emo_filter,
            "index": 0,
            "total": len(selected),
            "current_key": "",
            "current_emotion": "",
            "current_text": "",
        }
        await self.bus.publish("pet.audition", {**self._audition_state, "toast": f"🔊 全语音测试开始（共 {len(selected)} 条 · 已屏蔽手势）"})

        async def _runner() -> None:
            try:
                total = len(selected)
                for pos, item in enumerate(selected, 1):
                    if not self._audition_state.get("running"):
                        break
                    k = item["key"]
                    emo = item["emotion"]
                    txt = item["text"]
                    dur = float(item["duration_s"])
                    self._audition_state.update({
                        "index": pos,
                        "total": total,
                        "current_key": k,
                        "current_emotion": emo,
                        "current_text": txt,
                    })
                    trig = self._infer_trigger_for_key(k)
                    toast = f"🔊 全语音测试 [{pos}/{total}] {k} ({emo} · 已屏蔽手势)"
                    await self.emit_fast_track(trig, force=True, key=k, toast=toast, _from_audition=True)
                    await self.bus.publish("pet.audition", dict(self._audition_state))
                    await asyncio.sleep(dur + (gap if pos < total else 0.35))
            except asyncio.CancelledError:
                return
            finally:
                was_running = bool(self._audition_state.get("running"))
                self._audition_state["running"] = False
                self._audition_state["gestures_blocked"] = False
                if was_running:
                    await self.bus.publish("pet.audition", {**self._audition_state, "toast": "✅ 全语音测试完成，已恢复手势交互"})

        self._audition_task = asyncio.create_task(_runner(), name="keyuyu-voice-audition")
        return self.audition_status()

    async def stop_audition(self, *, silent: bool = False) -> dict[str, Any]:
        was_running = bool(self._audition_state.get("running"))
        self._audition_state["running"] = False
        self._audition_state["gestures_blocked"] = False
        if self._audition_task is not None and not self._audition_task.done():
            self._audition_task.cancel()
            try:
                await self._audition_task
            except asyncio.CancelledError:
                pass
        self._audition_task = None
        if not silent and was_running:
            await self.bus.publish("pet.stop_audio", {"reason": "audition_stopped", "toast": "⏹ 已停止语音测试，恢复手势交互"})
            await self.bus.publish("pet.audition", {**self._audition_state, "toast": "⏹ 已停止语音测试"})
        return self.audition_status()

    def _adjust_mind(self, *, d_valence: float = 0.0, d_energy: float = 0.0, d_affection: float = 0.0, spoke: bool = False) -> dict[str, Any]:
        cur = self.db.get_mind_state()
        v = max(-1.0, min(1.0, float(cur["valence"]) + d_valence))
        e = max(0.05, min(1.0, float(cur["energy"]) + d_energy))
        a = max(0.0, min(100.0, float(cur["affection"]) + d_affection))
        updates: dict[str, Any] = {
            "valence": round(v, 3),
            "energy": round(e, 3),
            "affection": round(a, 2),
            "current_mood": _mood_label(v, e),
        }
        if spoke:
            updates["last_spoke_at"] = utc_now_iso()
        return self.db.update_mind_state(**updates)

    async def emit_fast_track(
        self,
        trigger: str,
        *,
        force: bool = False,
        key: str = "",
        toast: str = "",
        _from_audition: bool = False,
    ) -> dict[str, Any] | None:
        """快轨响应：0 延迟、0 Token，直接复用本地预渲染刻鱼鱼短语音与 2D 虚拟伴侣 动作。"""
        if self.is_auditioning() and not _from_audition:
            return None
        act = self.get_activity()
        if act.get("dnd_active") and not force:
            # 免打扰期间仅发静默细微动作，不发声不弹气泡
            await self.bus.publish("pet.ambient", {"reason": "dnd_silent", "trigger": trigger, "motion": "Idle"})
            return None

        # 夜间/休息时段主动戳桌宠或唤醒：自动走「深夜唤醒」8 句渐进反馈
        if not key and trigger in ("pet_click", "wake_ack") and force:
            circ = self.get_circadian() if self.get_circadian is not None else {}
            phase = str(circ.get("phase") or "")
            if act.get("dnd_reason") == "quiet_hours" or phase in ("resting", "wind_down"):
                trigger = "awake"

        spec = FAST_TRACK_MAP.get(trigger, FAST_TRACK_MAP["pet_click"])
        candidates, expression, motion, d_val = spec
        if key and key in self._voice_lines:
            picked_key = key
        elif trigger == "awake":
            now_m = time.monotonic()
            if (now_m - self._night_wake_at) > 1800.0:
                self._night_wake_idx = 0
            picked_key = candidates[min(self._night_wake_idx, len(candidates) - 1)]
            self._night_wake_idx = (self._night_wake_idx + 1) % len(candidates)
            self._night_wake_at = now_m
        else:
            prev_k = self._last_picked_key.get(trigger, "")
            pool = [c for c in candidates if c != prev_k] or candidates
            picked_key = random.choice(pool)
            self._last_picked_key[trigger] = picked_key
        key = picked_key
        if key in KEY_EXPRESSIONS:
            expression, motion = KEY_EXPRESSIONS[key]
        text = self._voice_lines.get(key, "我在，有事直说就好。")
        audio_url = self._voice_pool_audio_url(key)
        self._cancel_active_stream()

        mind = self._adjust_mind(
            d_valence=d_val,
            d_affection=0.45 if trigger == "air_pat" else (0.2 if trigger == "pet_click" else 0.05),
            spoke=True,
        )
        payload = {
            "track": "fast",
            "trigger": trigger,
            "voice_key": key,
            "text": text,
            "expression": expression,
            "motion": motion,
            "audio_url": audio_url,
            "toast": toast,
            "segments": [],
            "mind": mind,
        }
        await self.bus.publish("pet.speak", payload)
        await self.bus.publish("mind.updated", mind)
        if not _from_audition and trigger not in ("think", "wake_ack") and key != "wake_ack":
            scene = TRIGGER_SCENE_LABELS.get(trigger, f"场景:{trigger}")
            self.record_recent_utterance(scene, text, track="fast", key=key)
        if self.on_state_change:
            await self.on_state_change()
        return payload

    async def deliver_pending_notifications(self) -> dict[str, Any] | None:
        """主人空闲时，从缓冲队列取出最高优先级待播报事项（如今日 B 站日报）自然播报。"""
        if self.is_auditioning():
            return None
        act = self.get_activity()
        if act.get("dnd_active"):
            return None
        # 访客在场时暂缓私密日报播报，等访客离开后再自然播报
        if self.get_identity is not None:
            ident = self.get_identity() or {}
            if ident.get("visitor_present") and ident.get("visitor_privacy_lock", True):
                return None
        pending = self.db.list_pending_notifications(limit=1)
        if not pending:
            return None
        notif = pending[0]
        kind = notif["kind"]
        payload = notif.get("payload") or {}

        audio_url = ""
        if payload.get("audio_path"):
            audio_url = f"/api/audio/{payload['audio_path']}"
        elif kind == "daily_digest":
            audio_url = self._voice_pool_audio_url("digest_ready_1")
        elif kind == "cookie_expired":
            audio_url = self._voice_pool_audio_url("cookie_expired_1")
        elif kind == "reminder":
            audio_url = self._voice_pool_audio_url("reminder_due_1")

        text = f"{notif['title']}：{notif['body']}"
        expr = "微笑" if kind == "daily_digest" else "惊讶"
        motion = "Talk" if kind == "daily_digest" else "Nod"

        self.db.mark_notification_delivered(int(notif["id"]))
        if kind == "daily_digest" and payload.get("digest_date"):
            self.db.mark_digest_announced(str(payload["digest_date"]))

        mind = self._adjust_mind(d_valence=0.05, spoke=True)
        ev_data = {
            "track": "notification",
            "notification_kind": kind,
            "text": text,
            "expression": expr,
            "motion": motion,
            "audio_url": audio_url,
            "payload": payload,
            "mind": mind,
        }
        await self.bus.publish("pet.speak", ev_data)
        await self.bus.publish("mind.updated", mind)
        self.record_recent_utterance("离线通知播报", text, track="notification", key=kind)
        if self.on_state_change:
            await self.on_state_change()
        return ev_data

    async def speak_direct(self, text: str, *, with_tts: bool = True, expression: str = "微笑", motion: str = "Talk", toast: str = "") -> dict[str, Any]:
        """直接让刻鱼鱼开口说一句指定的话（用于番茄钟、定时提醒等确定性回应）。"""
        self._cancel_active_stream()
        audio_url = ""
        segments: list[dict[str, Any]] = []
        if with_tts and str(self.config.get("tts", "provider", "gptsovits_local")) != "disabled":
            try:
                fname = f"pet-direct-{int(time.time() * 1000)}.wav"
                tts_res = await self.tts.synthesize_to_file(text, fname, emotion=expression)
                audio_url = f"/api/audio/{tts_res.audio_path}"
                segments = tts_res.segments
            except TypeError:
                try:
                    tts_res = await self.tts.synthesize_to_file(text, fname)
                    audio_url = f"/api/audio/{tts_res.audio_path}"
                    segments = tts_res.segments
                except Exception as exc:
                    log.debug("直接语音合成降级跳过: %s", exc)
            except Exception as exc:
                log.debug("直接语音合成降级跳过: %s", exc)
        mind = self._adjust_mind(d_valence=0.04, d_affection=0.2, spoke=True)
        payload = {
            "track": "companion",
            "text": text,
            "expression": expression,
            "motion": motion,
            "audio_url": audio_url,
            "segments": segments,
            "toast": toast,
            "mind": mind,
        }
        await self.bus.publish("pet.speak", payload)
        await self.bus.publish("mind.updated", mind)
        self.record_recent_utterance("桌宠提醒/回应", text, track="companion")
        if self.on_state_change:
            await self.on_state_change()
        return payload

    async def chat(self, user_text: str, *, with_tts: bool = True) -> dict[str, Any]:
        """慢轨直接对话：优先拦截番茄钟/定时提醒指令，支持显式「你看这个」看屏/看镜头。"""
        clean = user_text.strip()
        if not clean:
            raise ValueError("消息不能为空")

        # 1. 本地确定性拦截：语音番茄钟专注指令
        if self.companion_service is not None:
            fcmd = parse_focus_command(clean)
            if fcmd is not None:
                if fcmd["action"] == "start":
                    mins = int(fcmd["minutes"])
                    await self.companion_service.start_focus(mins)
                    return await self.speak_direct(
                        f"好，{mins} 分钟专注开始。期间我保持静音，专心干活吧。",
                        with_tts=with_tts,
                        toast=f"⏱ 专注 {mins} 分钟已开启",
                    )
                if fcmd["action"] == "stop":
                    await self.companion_service.stop_focus()
                    return await self.speak_direct(
                        "行，专注先停了，稍微活动一下。",
                        with_tts=with_tts,
                        toast="⏱ 专注已结束",
                    )

            # 2. 本地确定性拦截：中文自然语言定时备忘提醒
            rcmd = parse_reminder_command(clean)
            if rcmd is not None:
                if rcmd["action"] == "list":
                    items = self.companion_service.list_reminders()
                    if not items:
                        return await self.speak_direct("目前没有待办提醒，有事直接让我记就行。", with_tts=with_tts)
                    lines = "；".join(f"{it['fire_at'][11:16]} {it['text']}" for it in items[:4])
                    return await self.speak_direct(f"记着 {len(items)} 条：{lines}。", with_tts=with_tts)
                if rcmd["action"] == "add":
                    fire_dt = rcmd["fire_at"]
                    item = self.companion_service.add_reminder(rcmd["text"], fire_dt)
                    hhmm = fire_dt.strftime("%H:%M")
                    day_prefix = "明天 " if fire_dt.date() != datetime.now().astimezone().date() else ""
                    self.db.add_memory("pet_chat", f"主人定了提醒：{day_prefix}{hhmm} {item['text']}", importance=6, tags=["reminder"])
                    return await self.speak_direct(
                        f"记下了，{day_prefix}{hhmm} 我准时叫你{item['text']}。",
                        with_tts=with_tts,
                        toast=f"⏰ 已设提醒 {day_prefix}{hhmm}",
                    )

        # 3. 显式按需触发「刻鱼鱼，你看这个」（平时 0 抓拍，仅本次抓一帧用完即弃）
        look_mode = detect_look_intent(clean)
        image_b64: str | None = None
        if look_mode == "screen":
            await self.bus.publish("pet.ambient", {"toast": "👁 仅本次看了一眼屏幕"})
            jpg = await capture_primary_screen_jpeg(self.config.data_dir / "tmp")
            if jpg:
                image_b64 = encode_jpeg_b64(jpg)
        elif look_mode == "camera":
            await self.bus.publish("pet.ambient", {"toast": "👁 仅本次看了一眼镜头"})
            jpg = await capture_camera_jpeg(self.vision_provider)
            if jpg:
                image_b64 = encode_jpeg_b64(jpg)

        mind = self.db.get_mind_state()
        act = self.get_activity()
        env = self.vision_provider.environment_snapshot() if (self.vision_provider and hasattr(self.vision_provider, "environment_snapshot")) else None
        circ = self.get_circadian() if self.get_circadian is not None else None
        memories = self.db.list_memories(limit=6)
        digest = self.db.get_digest(local_today_str()) or self.db.get_digest()

        ctx_lines = [
            f"心情={mind['current_mood']}，好感={mind['affection']:.0f}/100。{affection_guidance(float(mind['affection']))}",
            *describe_time_and_scene(activity=act, environment=env, circadian=circ),
        ]
        if env is None and self.get_identity is not None:
            ident = self.get_identity() or {}
            ist = str(ident.get("state") or "")
            if ist == "owner_with_visitor":
                ctx_lines.append("视觉识别：主人旁边正有访客在场，说话请保持礼貌克制，别提私密或过于亲昵的内容。")
            elif ist == "visitor_only":
                ctx_lines.append("视觉识别：当前桌前是陌生访客（不是主人），请礼貌疏离回应，勿泄露主人隐私或B站鱼塘。")
            elif ist == "owner":
                ctx_lines.append("视觉识别：已高置信度确认为主人本人独处。")
        if digest and digest.get("headline") and any(w in clean for w in ("视频", "b站", "B站", "日报", "总结", "鱼塘", "看什么")):
            ctx_lines.append(f"今日 B 站日报：{digest['headline']}")
        if (
            self.music_service is not None
            and hasattr(self.music_service, "has_track")
            and self.music_service.has_track()
            and any(w in clean for w in ("这首歌", "在听", "歌词", "热评", "评论", "好听", "放什么", "网易云", "切歌", "歌手", "专辑", "音乐", "听歌"))
        ):
            try:
                want_cmts = any(w in clean for w in ("评", "大家", "网友", "怎么看"))
                music_ctx = await self.music_service.build_chat_context(include_comments=want_cmts)
                ctx_lines.extend(music_ctx)
            except Exception:
                pass
        recent_said = self.recent_utterances_lines(max_items=5, max_age_sec=900.0)
        if recent_said:
            ctx_lines.append(
                "你刚刚在桌边主动说过的话（若主人紧接着顺着这些话茬追问或调侃，请保持同一套凛娇反差口吻自然衔接，不要装失忆）：\n"
                + "\n".join(f"- {line}" for line in recent_said)
            )
        if memories:
            ctx_lines.append("近期记忆：" + "；".join(m["summary"] for m in memories[:4]))
        # 联合匹配 Lorebook：同时扫描用户输入与最近一条桌宠快轨台词，确保用户随口接茬（如「真的假的？」）也能命中原设背景
        lore_query = f"{clean}\n{recent_said[-1]}" if recent_said else clean
        lore_hits = match_lore_hints(lore_query)
        if lore_hits:
            ctx_lines.extend(lore_hits)

        system = (
            f"{DEFAULT_PERSONA}\n\n"
            f"## 当前场景：副屏桌边即时对话\n"
            f"- 严格遵守第 3 条副屏格式：直接回 1~2 句（最多 80 字）纯文本不换行，口语自然、标点规范以便语音播报，说完就停。\n"
            f"- 若顺着刚才在桌边随口说过的话聊，保持同一套干练略带凛娇反差的语气自然接茬；对方没问 B 站就别主动提 B 站或鱼塘。\n"
            f"## 目标对话用户与实时状态\n"
            + "\n".join(ctx_lines)
        )

        self._cancel_active_stream()
        utterance_id = f"utt-{int(time.time() * 1000)}"
        self._active_utterance_id = utterance_id

        # 0.85s 思考垫词：若 LLM 超过 0.85 秒尚未返回，先自然说一句极短思考垫词消除冷场
        filler_task: asyncio.Task[None] | None = None
        if with_tts and self.config.get("pet", "fast_track_voice_pool", True):
            async def _delayed_filler() -> None:
                try:
                    await asyncio.sleep(0.85)
                    if self._active_utterance_id != utterance_id:
                        return
                    candidates = FAST_TRACK_MAP["think"][0]
                    prev_k = self._last_picked_key.get("think", "")
                    pool = [c for c in candidates if c != prev_k] or candidates
                    fk = random.choice(pool)
                    self._last_picked_key["think"] = fk
                    f_url = self._voice_pool_audio_url(fk)
                    if not f_url:
                        return
                    await self.bus.publish("pet.speak", {
                        "track": "filler",
                        "utterance_id": utterance_id,
                        "voice_key": fk,
                        "text": self._voice_lines.get(fk, "嗯，我想想。"),
                        "expression": "思考",
                        "motion": "Nod",
                        "audio_url": f_url,
                        "segments": [],
                        "mind": mind,
                    })
                except asyncio.CancelledError:
                    return
                except Exception:
                    return

            filler_task = asyncio.create_task(_delayed_filler(), name="keyuyu-think-filler")

        tts_enabled = with_tts and str(self.config.get("tts", "provider", "gptsovits_local")) != "disabled"
        use_streaming_pipeline = (
            tts_enabled
            and hasattr(self.llm, "complete_stream")
            and hasattr(self.tts, "synthesize_one")
        )

        if use_streaming_pipeline:
            return await self._chat_streaming_pipeline(
                clean=clean,
                system=system,
                image_b64=image_b64,
                utterance_id=utterance_id,
                filler_task=filler_task,
                mind=mind,
            )

        reply_text = ""
        try:
            res = await self.llm.complete(
                system,
                clean,
                max_tokens=300 if image_b64 else 256,
                disable_reasoning=True,
                image_b64=image_b64,
            )
            reply_text = res.text.strip()
        except Exception as exc:
            log.warning("桌宠慢轨 LLM 不可用，降级本地短句: %s", exc)
            if image_b64:
                reply_text = "画面我抓到了，不过当前连接的大模型路由不支持直接看图，你可以在设置里配一个支持视觉的模型。"
            else:
                reply_text = "大模型暂时还没连上，先确认 DeepSeek Harness 已打开，我再接着跟你聊。"

        expr, mot = infer_expression_and_motion(reply_text, clean)

        self.db.add_memory(
            "pet_chat",
            f"主人对桌宠说「{clean[:40]}」，刻鱼鱼回应「{reply_text[:45]}」",
            importance=6,
            tags=["pet_chat"],
        )
        mind_after = self._adjust_mind(d_valence=0.06, d_affection=0.5, spoke=True)

        audio_url = ""
        segments: list[dict[str, Any]] = []
        chunk_total = 1
        pending_stream = None
        if tts_enabled:
            ts_ms = int(time.time() * 1000)
            if hasattr(self.tts, "synthesize_stream_chunks"):
                try:
                    stream = self.tts.synthesize_stream_chunks(reply_text, f"pet-chat-{ts_ms}", emotion=expr)
                    first_chunk = await anext(stream, None)
                    if first_chunk is not None:
                        audio_url = str(first_chunk.get("audio_url") or "")
                        chunk_total = int(first_chunk.get("chunk_total") or 1)
                        segments = [{
                            "text": str(first_chunk.get("text") or ""),
                            "start_sec": 0.0,
                            "end_sec": float(first_chunk.get("duration_s") or 0.0),
                        }]
                        if chunk_total > 1:
                            pending_stream = stream
                except Exception as exc:
                    log.debug("桌宠流式对话 TTS 降级跳过: %s", exc)
            else:
                try:
                    fname = f"pet-chat-{ts_ms}.wav"
                    tts_res = await self.tts.synthesize_to_file(reply_text, fname)
                    audio_url = f"/api/audio/{tts_res.audio_path}"
                    segments = tts_res.segments
                except Exception as exc:
                    log.debug("桌宠对话 TTS 降级跳过: %s", exc)

        if filler_task is not None and not filler_task.done():
            filler_task.cancel()

        payload = {
            "track": "slow",
            "utterance_id": utterance_id,
            "chunk_index": 0,
            "chunk_total": chunk_total,
            "text": reply_text,
            "expression": expr,
            "motion": mot,
            "audio_url": audio_url,
            "segments": segments,
            "mind": mind_after,
        }
        await self.bus.publish("pet.speak", payload)
        await self.bus.publish("mind.updated", mind_after)

        if pending_stream is not None and self._active_utterance_id == utterance_id:
            async def _stream_rest() -> None:
                try:
                    async for ch in pending_stream:
                        if self._active_utterance_id != utterance_id:
                            break
                        await self.bus.publish("pet.speak_chunk", {
                            "utterance_id": utterance_id,
                            "chunk_index": int(ch.get("chunk_index") or 1),
                            "chunk_total": int(ch.get("chunk_total") or chunk_total),
                            "text": str(ch.get("text") or ""),
                            "audio_url": str(ch.get("audio_url") or ""),
                            "duration_s": float(ch.get("duration_s") or 0.0),
                        })
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    log.debug("桌宠后台流式句段合成中断: %s", exc)

            self._stream_tts_task = asyncio.create_task(_stream_rest(), name=f"keyuyu-tts-{utterance_id}")

        if self.on_state_change:
            await self.on_state_change()
        return payload

    async def _chat_streaming_pipeline(
        self,
        *,
        clean: str,
        system: str,
        image_b64: str | None,
        utterance_id: str,
        filler_task: asyncio.Task[None] | None,
        mind: dict[str, Any],
    ) -> dict[str, Any]:
        """LLM-Stream → TTS-Stream 并行管线：首句标点落地立即送 Tesla T10 合成发声，后续句与大模型生成并行推进。"""
        from ..providers.tts import wav_duration_sec

        sent_queue: asyncio.Queue[str | None] = asyncio.Queue()
        full_parts: list[str] = []
        ts_ms = int(time.time() * 1000)

        def _extract_ready_sentences(buf: str, emitted_count: int) -> tuple[list[str], str]:
            ready: list[str] = []
            while True:
                # 优先在句末强标点切句
                strong = -1
                for ch in ("。", "！", "？", "!", "?", "\n"):
                    pos = buf.find(ch)
                    if pos != -1 and (strong == -1 or pos < strong):
                        strong = pos
                if strong != -1:
                    seg = buf[: strong + 1].strip()
                    buf = buf[strong + 1 :]
                    if seg:
                        ready.append(seg)
                        emitted_count += 1
                    continue
                # 首句为了压低首音延迟：满 14 字遇逗号/分号即可提前切出首段送 TTS
                if emitted_count == 0 and len(buf) >= 14:
                    soft = -1
                    for ch in ("，", "；", ",", ";"):
                        pos = buf.find(ch)
                        if pos >= 8 and (soft == -1 or pos < soft):
                            soft = pos
                    if soft != -1:
                        seg = buf[: soft + 1].strip()
                        buf = buf[soft + 1 :]
                        if seg:
                            ready.append(seg)
                            emitted_count += 1
                        continue
                # 防止超长无标点单句阻塞或诱发 TTS 复读
                if len(buf) >= 45:
                    cut = max(buf.rfind("，", 0, 45), buf.rfind("、", 0, 45), buf.rfind(",", 0, 45))
                    cut = (cut + 1) if cut >= 12 else 45
                    seg = buf[:cut].strip()
                    buf = buf[cut:]
                    if seg:
                        ready.append(seg)
                        emitted_count += 1
                    continue
                break
            return ready, buf

        async def _llm_producer() -> None:
            buf = ""
            emitted = 0
            try:
                async for delta in self.llm.complete_stream(
                    system,
                    clean,
                    max_tokens=300 if image_b64 else 256,
                    disable_reasoning=True,
                    image_b64=image_b64,
                ):
                    if not delta:
                        continue
                    full_parts.append(delta)
                    buf += delta
                    ready, buf = _extract_ready_sentences(buf, emitted)
                    for seg in ready:
                        emitted += 1
                        await sent_queue.put(seg)
                tail = buf.strip()
                if tail:
                    emitted += 1
                    await sent_queue.put(tail)
                if emitted == 0:
                    fallback = "嗯，我听到了。"
                    full_parts.append(fallback)
                    await sent_queue.put(fallback)
            except Exception as exc:
                log.warning("桌宠流式慢轨 LLM 不可用，降级本地短句: %s", exc)
                if not full_parts:
                    fallback = (
                        "画面我抓到了，不过当前连接的大模型路由不支持直接看图，你可以在设置里配一个支持视觉的模型。"
                        if image_b64
                        else "大模型暂时还没连上，先确认 DeepSeek Harness 已打开，我再接着跟你聊。"
                    )
                    full_parts.append(fallback)
                    await sent_queue.put(fallback)
            finally:
                await sent_queue.put(None)

        producer_task = asyncio.create_task(_llm_producer(), name=f"keyuyu-llm-{utterance_id}")

        # 等待首句并立刻在 Tesla T10 上并行合成（此时 DeepSeek 仍在继续吐后续句子）
        first_sent = await sent_queue.get()
        if first_sent is None:
            first_sent = "".join(full_parts).strip() or "嗯，我听到了。"

        expr, mot = infer_expression_and_motion(first_sent, clean)
        audio_url = ""
        segments: list[dict[str, Any]] = []
        try:
            wav0 = await self.tts.synthesize_one(first_sent, emotion=expr)
            if wav0:
                rel0 = f"pet-chat-{ts_ms}-c0.wav"
                out0 = self.config.data_dir / "audio" / rel0
                out0.parent.mkdir(parents=True, exist_ok=True)
                out0.write_bytes(wav0)
                audio_url = f"/api/audio/{rel0}"
                segments = [{
                    "text": first_sent,
                    "start_sec": 0.0,
                    "end_sec": round(wav_duration_sec(wav0), 3),
                }]
        except Exception as exc:
            log.debug("桌宠流式首句 TTS 降级跳过: %s", exc)

        if filler_task is not None and not filler_task.done():
            filler_task.cancel()

        mind_after = self._adjust_mind(d_valence=0.06, d_affection=0.5, spoke=True)
        initial_text = "".join(full_parts).strip() or first_sent

        payload = {
            "track": "slow",
            "utterance_id": utterance_id,
            "chunk_index": 0,
            "chunk_total": 1,
            "streaming": True,
            "text": initial_text,
            "expression": expr,
            "motion": mot,
            "audio_url": audio_url,
            "segments": segments,
            "mind": mind_after,
        }
        # 首句一合完立刻播给副屏，无需等待整段 LLM 结束
        await self.bus.publish("pet.speak", payload)
        await self.bus.publish("mind.updated", mind_after)

        # 后台继续消费 sent_queue 里的第 2..N 句并接续发声
        async def _stream_rest_pipeline() -> None:
            idx = 1
            try:
                while True:
                    seg = await sent_queue.get()
                    if seg is None:
                        break
                    if self._active_utterance_id != utterance_id:
                        break
                    try:
                        wav_i = await self.tts.synthesize_one(seg, emotion=expr)
                    except Exception as exc:
                        log.debug("桌宠后台流式句段 #%d 合成跳过: %s", idx, exc)
                        continue
                    if not wav_i or self._active_utterance_id != utterance_id:
                        continue
                    rel_i = f"pet-chat-{ts_ms}-c{idx}.wav"
                    out_i = self.config.data_dir / "audio" / rel_i
                    out_i.parent.mkdir(parents=True, exist_ok=True)
                    out_i.write_bytes(wav_i)
                    await self.bus.publish("pet.speak_chunk", {
                        "utterance_id": utterance_id,
                        "chunk_index": idx,
                        "text": seg,
                        "full_text": "".join(full_parts).strip(),
                        "audio_url": f"/api/audio/{rel_i}",
                        "duration_s": round(wav_duration_sec(wav_i), 3),
                    })
                    idx += 1
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log.debug("桌宠流式管线后台中断: %s", exc)

        if self._active_utterance_id == utterance_id:
            self._stream_tts_task = asyncio.create_task(_stream_rest_pipeline(), name=f"keyuyu-tts-{utterance_id}")

        # 等待 LLM 收尾（因首句 TTS 期间已并行生成，通常只需额外 0~0.3s）以记录完整记忆并刷新气泡全文
        await producer_task
        reply_text = "".join(full_parts).strip() or first_sent
        if reply_text != initial_text and self._active_utterance_id == utterance_id:
            await self.bus.publish("pet.speak_chunk", {
                "utterance_id": utterance_id,
                "chunk_index": -1,
                "full_text": reply_text,
            })

        self.db.add_memory(
            "pet_chat",
            f"主人对桌宠说「{clean[:40]}」，刻鱼鱼回应「{reply_text[:45]}」",
            importance=6,
            tags=["pet_chat"],
        )
        if self.on_state_change:
            await self.on_state_change()
        payload["text"] = reply_text
        return payload

    async def on_dsh_event(self, event: dict[str, Any]) -> None:
        """DSH 会话事件联动桌宠动作与心情（遵守 DND 静默原则）。"""
        kind = str(event.get("kind") or "")
        if kind == "approval":
            await self.bus.publish("pet.ambient", {"expression": "惊讶", "motion": "Nod", "hint": "DSH 等待你确认授权"})
        elif kind == "question":
            await self.bus.publish("pet.ambient", {"expression": "微笑", "motion": "Nod", "hint": "DSH 有问题需要你选择"})
        elif kind == "turn_end":
            mind = self._adjust_mind(d_valence=0.02, d_affection=0.1)
            await self.bus.publish("pet.ambient", {"expression": "微笑", "motion": "Idle", "mind": mind})
        elif kind == "thinking":
            await self.bus.publish("pet.ambient", {"expression": "思考", "motion": "Idle", "hint": "思考中…"})

    async def _on_digest_ready(self, _ev: Event) -> None:
        # 日报就绪时若主人正空闲则立即播报，若在免打扰中则留在队列等待切回空闲
        await self.deliver_pending_notifications()

    async def _on_activity_transition(self, ev: Event) -> None:
        if self.is_auditioning():
            return
        tr = str(ev.data.get("transition") or "")
        act = ev.data.get("activity") or self.get_activity()
        if act.get("dnd_active"):
            return

        # 优先释放 DND 期间暂存的待播报通知（如 B 站日报 / Cookie 过期提醒）
        if tr in ("dnd_ended", "returned_from_idle", "woke_up"):
            delivered = await self.deliver_pending_notifications()
            if delivered is not None:
                return

        if tr == "sedentary_due":
            await self.emit_fast_track("sit_long")
            return

        if tr == "resume_short":
            await self.emit_fast_track("resume_short")
            return

        if tr == "resume_long":
            await self.emit_fast_track("resume_long")
            return

        if tr == "game_exit":
            await self.emit_fast_track("game_exit")
            return

        if tr.startswith("nudge:"):
            kind = tr.split(":", 1)[1].strip()
            if kind in FAST_TRACK_MAP:
                await self.emit_fast_track(kind)
            return

        if tr == "woke_up":
            hour = datetime.now().hour
            await self.emit_fast_track("morning_resume" if 5 <= hour < 12 else "greet_wake_late")
            return

        if tr == "returned_from_idle":
            hour = datetime.now().hour
            circ = self.get_circadian() if self.get_circadian is not None else {}
            phase = str(circ.get("phase") or "")
            if phase == "just_woke":
                await self.emit_fast_track("morning_resume" if 5 <= hour < 12 else "greet_wake_late")
            elif 18 <= hour < 23:
                await self.emit_fast_track("greet_night")
            else:
                await self.emit_fast_track("wake")

    async def _on_app_opened(self, ev: Event) -> None:
        """响应本机 X11 前台应用/网页切换（严格冷却与免打扰静默，0 延迟快轨刻鱼鱼语音）。"""
        if self.is_auditioning():
            return
        app = str(ev.data.get("app") or "").strip().lower()
        act = ev.data.get("activity") or self.get_activity()
        if not app or act.get("dnd_active") or act.get("mic_active") or act.get("is_fullscreen"):
            return
        if self.is_visitor_locked and self.is_visitor_locked():
            return
        trigger = f"app_{app}"
        if trigger in FAST_TRACK_MAP:
            await self.emit_fast_track(trigger)

    async def _on_vision_event(self, ev: Event) -> None:
        if self.is_auditioning():
            return
        vtype = str(ev.data.get("kind") or "")
        act = self.get_activity()
        if vtype == "smile":
            # 看到主人笑时，静默给一个温柔微笑/眨眼回应，不打断干活
            mind = self._adjust_mind(d_valence=0.04, d_affection=0.15)
            await self.bus.publish("pet.ambient", {"expression": random.choice(["开心", "眨眼", "微笑"]), "motion": "Nod", "mind": mind})
        elif vtype == "too_close":
            await self.emit_fast_track("pet_close", force=not act.get("mic_active", False))
        elif vtype == "wave":
            # 隔空挥手：优先播报攒好的今日 B 站日报，否则自然回应问候
            delivered = await self.deliver_pending_notifications()
            if delivered is None:
                await self.emit_fast_track("greet_day", force=True)
        elif vtype == "air_push":
            # 已按主人偏好禁用隔空前推静音/暂停音乐，避免挥手切歌时误触
            return
        elif vtype == "air_pat":
            if self.is_visitor_locked and self.is_visitor_locked():
                await self.bus.publish("pet.ambient", {"toast": "🔒 访客隐私保护中"})
                return
            # 3D 隔空摸头：微羞专属反馈 + 好感微涨 + 柔紫灯效
            await self.bus.publish("pet.ambient", {"toast": "✨ 隔空摸头"})
            await self.emit_fast_track("air_pat", force=True)
        elif vtype in ("air_swipe_left", "air_swipe_right"):
            if self.is_visitor_locked and self.is_visitor_locked():
                await self.bus.publish("pet.ambient", {"toast": "🔒 访客隐私保护中"})
                return
            delta = 1 if vtype == "air_swipe_left" else -1
            if self.music_service is not None and hasattr(self.music_service, "is_playing") and self.music_service.is_playing():
                act_name = "next" if delta > 0 else "prev"
                toast_txt = "⏭ 隔空切下一首" if delta > 0 else "⏮ 隔空切上一首"
                try:
                    await self.music_service.control(act_name)
                    await self.bus.publish("pet.ambient", {"expression": "微笑", "motion": "Nod", "toast": toast_txt})
                    return
                except Exception:
                    pass
            await self._handle_air_swipe(delta)
        elif vtype in ("air_poke", "depth_poke"):
            if self.is_visitor_locked and self.is_visitor_locked():
                await self.bus.publish("pet.ambient", {"toast": "🔒 访客隐私保护中"})
                await self.emit_fast_track("visitor_only", force=True)
                return
            # 红外结构光 3D 隔空稳停轻拍：优先播日报，否则零延迟应答
            await self.bus.publish("pet.ambient", {"toast": "👆 隔空拍一拍"})
            delivered = await self.deliver_pending_notifications()
            if delivered is None:
                await self.emit_fast_track("wake_ack", force=True)
        elif vtype == "visitor_arrived":
            pol = ev.data.get("policy") or ((self.get_identity() or {}).get("active_visitor_policy") if self.get_identity else None) or {}
            vname = str(pol.get("visitor_name") or "访客")
            att = str(pol.get("attitude") or "polite")
            att_lbl = str(pol.get("attitude_label") or "礼貌克制")
            expr = str(pol.get("expression") or "微笑")
            motion = str(pol.get("motion") or "Idle")
            custom_greet = str(pol.get("greeting") or "").strip()
            toast = f"👥 {vname} 到场 · {att_lbl}"
            await self.bus.publish("pet.ambient", {"expression": expr, "motion": motion, "toast": toast})
            if not act.get("dnd_active"):
                if att == "silent" and not custom_greet:
                    return
                if custom_greet:
                    await self.speak_direct(custom_greet, with_tts=True, expression=expr, motion=motion, toast=toast)
                elif att == "polite" and not pol.get("is_named"):
                    await self.emit_fast_track("visitor_here", force=False)
                else:
                    line = str(pol.get("default_greet_with_owner") or "").strip()
                    if line:
                        if pol.get("is_named") and vname not in line:
                            line = f"{vname}，{line}"
                        await self.speak_direct(line, with_tts=True, expression=expr, motion=motion, toast=toast)
        elif vtype == "visitor_only":
            pol = ev.data.get("policy") or ((self.get_identity() or {}).get("active_visitor_policy") if self.get_identity else None) or {}
            vname = str(pol.get("visitor_name") or "陌生访客")
            att = str(pol.get("attitude") or "polite")
            att_lbl = str(pol.get("attitude_label") or "礼貌克制")
            expr = str(pol.get("expression") or "严肃")
            motion = str(pol.get("motion") or "Idle")
            allow = bool(pol.get("allow_interact", False))
            custom_greet = str(pol.get("greeting") or "").strip()
            self.db.add_memory("activity", f"主人离开期间，访客「{vname}」（态度={att_lbl}）在桌前停留", importance=7, tags=["visitor"])
            toast = f"👤 {vname} · {att_lbl}" if allow else f"🔒 {vname} · {att_lbl}（隐私保护）"
            await self.bus.publish("pet.ambient", {"expression": expr, "motion": motion, "toast": toast})
            if att == "silent" and not custom_greet:
                return
            if custom_greet:
                await self.speak_direct(custom_greet, with_tts=True, expression=expr, motion=motion, toast=toast)
            elif att == "polite" and not pol.get("is_named"):
                await self.emit_fast_track("visitor_only", force=True)
            else:
                line = str(pol.get("default_greet_alone") or "").strip()
                if line:
                    if pol.get("is_named") and vname not in line:
                        line = f"{vname}，{line}"
                    await self.speak_direct(line, with_tts=True, expression=expr, motion=motion, toast=toast)
        elif vtype == "owner_returned":
            prev_st = str(ev.data.get("prev_state") or "")
            await self.bus.publish("pet.ambient", {"expression": "微笑", "motion": "Nod", "toast": "👤 欢迎回来，主人"})
            if prev_st == "visitor_only":
                await self.deliver_pending_notifications()
        elif vtype == "nap_started":
            # 已按主人偏好禁用静坐/趴桌自动暂停音乐与小憩静音，避免听歌时误暂停
            return
        elif vtype == "nap_ended":
            return
        elif vtype == "dark_close":
            if not act.get("mic_active", False):
                await self.emit_fast_track("dark_close", force=not act.get("dnd_active", False))
        elif vtype == "returned":
            delivered = await self.deliver_pending_notifications()
            if delivered is None and not act.get("dnd_active"):
                await self.emit_fast_track("wake")
        elif vtype == "faces2":
            if not act.get("dnd_active"):
                await self.emit_fast_track("faces2")

    async def _handle_air_swipe(self, delta: int) -> None:
        """3D 隔空左滑/右滑：优先切换最近总结好的 B 站视频点评；鱼塘为空时右滑切换免打扰、左滑快轨互动。"""
        videos = [v for v in self.db.list_videos(limit=12) if v.get("status") == "done"]
        if videos:
            if self._video_cursor < 0:
                self._video_cursor = 0 if delta > 0 else len(videos) - 1
            else:
                self._video_cursor = (self._video_cursor + delta) % len(videos)
            item = videos[self._video_cursor]
            full = self.db.get_video(str(item["bvid"])) or item
            summaries = full.get("summaries") or {}
            review = summaries.get("review") or summaries.get("summary") or {}
            review_text = str(review.get("content") or full.get("title") or "").strip()
            audio_path = str(review.get("audio_path") or "")
            audio_url = f"/api/audio/{audio_path}" if audio_path else ""
            idx_tag = f"[{self._video_cursor + 1}/{len(videos)}]"
            title = str(full.get("title") or full.get("bvid") or "")[:28]
            toast = f"{'👉 下一条日报' if delta > 0 else '👈 上一条日报'} {idx_tag}"
            bubble_text = f"{idx_tag}《{title}》：{review_text[:95]}"
            await self.bus.publish("pet.speak", {
                "track": "air_swipe",
                "text": bubble_text,
                "expression": "微笑",
                "motion": "Talk",
                "audio_url": audio_url,
                "toast": toast,
                "mind": self.db.get_mind_state(),
            })
            return

        # 鱼塘暂无已总结视频且未放歌：不再误切换免打扰，统一触发轻快挥手互动
        await self.bus.publish("pet.ambient", {"toast": "👋 隔空挥手"})
        await self.emit_fast_track("pet_click", force=True)
