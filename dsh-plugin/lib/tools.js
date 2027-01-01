/**
 * 注册 7 个 keyuyu_* 工具：5 个 B 站严格只读工具 + 1 个本地云台镜头观察工具 + 1 个本机 YesPlayMusic 音乐联动工具。
 * 契约：严禁注册任何 B 站写操作工具，工具名/描述/参数中严禁出现写操作动词。
 */

const SUMMARY_ORDER = ['review', 'video', 'highlight', 'danmaku', 'comment']
const SUMMARY_LABELS = {
  review: '刻鱼鱼点评',
  video: '视频内容',
  highlight: '重点',
  danmaku: '弹幕',
  comment: '评论',
}

function textBlock(value) {
  return [{ type: 'text', text: String(value) }]
}

/** 保证返回值为无损可序列化 JSON（不含 undefined / 函数）。 */
export function jsonSafe(value) {
  return JSON.parse(JSON.stringify(value))
}

export function extractBvid(input) {
  const s = String(input || '').trim()
  const match = /BV[0-9A-Za-z]{10}/.exec(s)
  if (match) return match[0]
  return /^BV[0-9A-Za-z]{8,12}$/.test(s) ? s : undefined
}

function formatDuration(sec) {
  const n = Math.max(0, Math.round(Number(sec) || 0))
  const m = Math.floor(n / 60)
  const s = n % 60
  return m > 0 ? `${m}分${s}秒` : `${s}秒`
}

function renderVideo(video) {
  const lines = [`《${video.title}》 — ${video.owner_name || '未知 UP'} · ${formatDuration(video.duration_s)}`]
  const sums = video.summaries || {}
  for (const kind of SUMMARY_ORDER) {
    const item = sums[kind]
    if (item && typeof item.content === 'string' && item.content.trim() !== '') {
      lines.push(`\n【${SUMMARY_LABELS[kind]}】\n${item.content.trim()}`)
    }
  }
  const audioKinds = SUMMARY_ORDER.filter(k => sums[k]?.audio_path).map(k => SUMMARY_LABELS[k])
  if (audioKinds.length > 0) {
    lines.push(`\n已合成刻鱼鱼语音：${audioKinds.join('、')}（可在鱼塘 Web 阅读页播放）`)
  }
  if (Array.isArray(video.warnings) && video.warnings.length > 0) {
    lines.push(`\n（降级提醒：${video.warnings.join('；')}）`)
  }
  return lines.join('\n')
}

export function registerTools(ctx, hubClient) {
  const disposers = []
  const register = def => {
    disposers.push(ctx.tools.register(def))
  }

  register({
    name: 'keyuyu_state',
    description: '查看刻鱼鱼当前状态：订阅的 B 站分区与 UP 主、鱼塘最近看过的视频、今日日报概况、共享心情与桌面状态。开始养鱼查询前优先调用它。',
    parameters: { type: 'object', properties: {}, additionalProperties: false },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 30_000,
    execute: async () => {
      const state = await hubClient.get('/api/state')
      const lines = []
      const zones = (state.subscriptions || []).filter(s => s.kind === 'zone' && s.enabled).map(s => `${s.name}(${s.target_id})`)
      const ups = (state.subscriptions || []).filter(s => s.kind === 'up' && s.enabled).map(s => `${s.name}(${s.target_id})`)
      lines.push(`订阅分区：${zones.length ? zones.join('、') : '无'}`)
      lines.push(`订阅 UP 主：${ups.length ? ups.join('、') : '无'}`)
      lines.push(`今日已处理：${state.daily_usage?.count ?? 0} 条 · 当前${state.running ? '正在开渔' : '空闲'}`)
      if (state.today_digest?.headline) {
        lines.push(`今日日报（${state.today_digest.digest_date}）：${state.today_digest.headline}`)
      }
      const videos = state.videos || []
      if (videos.length === 0) {
        lines.push('鱼塘：还是空的')
      } else {
        lines.push('鱼塘（最近 8 个）：')
        for (const v of videos.slice(0, 8)) {
          lines.push(`- ${v.bvid}《${v.title}》 ${v.owner_name || ''} · ${formatDuration(v.duration_s)} · ${v.status}`)
        }
      }
      return jsonSafe({ report: lines.join('\n'), state })
    },
  })

  register({
    name: 'keyuyu_fish',
    description: '开渔一轮：按已订阅的 B 站分区与 UP 主，挑出尚未看过的最新视频，只读下载音轨并在本机转写，分别生成视频内容、弹幕、评论、重点与刻鱼鱼点评，并自动汇总今日日报。',
    parameters: {
      type: 'object',
      properties: {
        limit: { type: 'integer', minimum: 1, maximum: 3, description: '本轮最多处理几个视频，默认 1。' },
      },
      additionalProperties: false,
    },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 1_800_000,
    execute: async args => {
      const limit = Number.isFinite(Number(args?.limit)) ? Math.max(1, Math.min(3, Number(args.limit))) : 1
      const res = await hubClient.post('/api/fish', { limit, sync: true }, 1_750_000)
      const round = res.result || {}
      if (!round.count) {
        const reason = round.skipped_reason || '订阅的分区与 UP 主暂无未看过的新视频。'
        return jsonSafe({ report: `本轮没有新入塘视频：${reason}`, round })
      }
      const lines = [`本轮处理完成，共 ${round.count} 条视频：`]
      for (const item of round.items || []) {
        lines.push(`- ${item.bvid}《${item.title}》 (${item.status})`)
      }
      if (round.digest_ready) lines.push('今日总览日报已自动更新，可调用 keyuyu_digest 查看。')
      return jsonSafe({ report: lines.join('\n'), round })
    },
  })

  register({
    name: 'keyuyu_watch',
    description: '只读观看指定的一个 B 站视频：抓取元数据、弹幕、热评与音轨并在本机转文字，独立生成五类总结（含刻鱼鱼点评）与刻鱼鱼语音。用户给出 BV 号或视频链接时使用。',
    parameters: {
      type: 'object',
      properties: {
        bvid: { type: 'string', description: 'BV 号或包含 BV 号的 B 站视频链接。' },
      },
      required: ['bvid'],
      additionalProperties: false,
    },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 1_800_000,
    execute: async args => {
      const bvid = extractBvid(args?.bvid)
      if (!bvid) {
        return jsonSafe({ report: '没有从参数里识别到合法的 BV 号（形如 BV1xx411c7mD）。' })
      }
      const res = await hubClient.post('/api/watch', { bvid, sync: true }, 1_750_000)
      return jsonSafe({ report: renderVideo(res.video), video: res.video })
    },
  })

  register({
    name: 'keyuyu_summaries',
    description: '读取鱼塘里已总结的视频原文。传入 bvid 则读对应视频，不传则读最近一条；返回刻鱼鱼点评、视频内容、重点、弹幕、评论五类总结。',
    parameters: {
      type: 'object',
      properties: {
        bvid: { type: 'string', description: '可选的 BV 号或链接。' },
      },
      additionalProperties: false,
    },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 30_000,
    execute: async args => {
      let bvid = args?.bvid ? extractBvid(args.bvid) : undefined
      if (!bvid) {
        const state = await hubClient.get('/api/state')
        bvid = state.videos?.[0]?.bvid
        if (!bvid) return jsonSafe({ report: '鱼塘还是空的，可以先调用 keyuyu_fish 开渔一轮。' })
      }
      const video = await hubClient.get(`/api/videos/${encodeURIComponent(bvid)}`)
      return jsonSafe({ report: renderVideo(video), video })
    },
  })

  register({
    name: 'keyuyu_digest',
    description: '读取「今日总览日报」（或指定日期的日报），查看当天多条 B 站视频的浓缩简报与优先观看建议。',
    parameters: {
      type: 'object',
      properties: {
        date: { type: 'string', description: '可选日期，格式 YYYY-MM-DD；省略则读最新一份日报。' },
      },
      additionalProperties: false,
    },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 30_000,
    execute: async args => {
      const q = args?.date ? `?date=${encodeURIComponent(String(args.date))}` : ''
      const res = await hubClient.get(`/api/digests/latest${q}`)
      if (!res.exists || !res.digest) {
        return jsonSafe({ report: '还没有生成对应日期的每日总览日报。' })
      }
      const d = res.digest
      const report = `【${d.digest_date} 今日总览日报 · 共 ${d.video_count} 条】\n${d.headline}\n\n${d.content}`
      return jsonSafe({ report, digest: d })
    },
  })

  register({
    name: 'keyuyu_camera',
    description: '调用本机 1080p 光学变焦云台摄像头查看当前画面，或主动光学放大（zoom_in）/缩小（zoom_out）/上下左右转动（left/right/up/down）/回中复位（home）以看清桌面物体、手办、文字或房间细节。调整镜头期间会自动暂缓追人，看完后可调用 home 复位。',
    parameters: {
      type: 'object',
      properties: {
        action: {
          type: 'string',
          enum: ['look', 'zoom_in', 'zoom_out', 'left', 'right', 'up', 'down', 'home'],
          description: '动作：look 直接看当前画面；zoom_in 光学放大；zoom_out 光学拉远；left/right/up/down 转动镜头；home 回中复位并恢复自动追人。',
        },
        duration_s: {
          type: 'number',
          minimum: 0.15,
          maximum: 2.5,
          description: '变焦或转动持续秒数（0.3=微调，0.8~1.5=大幅放大/转动），默认 0.55。',
        },
        speed: {
          type: 'integer',
          minimum: 1,
          maximum: 12,
          description: '云台转动速度（1~12），默认 6。',
        },
        pause_tracking_sec: {
          type: 'number',
          minimum: 0,
          maximum: 120,
          description: '移动/放大后暂缓自动追人的秒数，防止画面被拉回，默认 25 秒。',
        },
        crop_center: {
          type: 'boolean',
          description: '是否在光学变焦基础上额外做 2x 中心高清裁切特写（适合看极小文字/元器件），默认 false。',
        },
        source: {
          type: 'string',
          enum: ['ptz', 'a200'],
          description: '画面源：ptz（默认，1080p 光学变焦云台）或 a200（桌前近景广角镜头）。',
        },
      },
      additionalProperties: false,
    },
    output: {
      schema: { type: 'object' },
      render: (_args, value) => {
        const blocks = textBlock(value.report)
        if (value && value.image && value.image.attachmentId) {
          blocks.push({ type: 'image', attachment: value.image })
        }
        return blocks
      },
    },
    timeoutMs: 30_000,
    execute: async (args, exec) => {
      const payload = {
        action: String(args?.action || 'look'),
        duration_s: Number.isFinite(Number(args?.duration_s)) ? Number(args.duration_s) : 0.55,
        speed: Number.isFinite(Number(args?.speed)) ? Number(args.speed) : 6,
        pause_tracking_sec: Number.isFinite(Number(args?.pause_tracking_sec)) ? Number(args.pause_tracking_sec) : 25,
        crop_center: Boolean(args?.crop_center),
        source: args?.source === 'a200' ? 'a200' : 'ptz',
      }
      const res = await hubClient.post('/api/pet/camera/inspect', payload, 25_000)
      const env = res.environment || {}
      const infoParts = [
        `动作=${res.action}`,
        `分辨率=${res.width}x${res.height}`,
        res.crop_center ? '含2x中心特写裁切' : '',
        res.ptz_moved ? '云台已执行' : '',
        res.tracking_paused_sec > 0 ? `自动追人已暂缓 ${res.tracking_paused_sec}s` : '',
        env.ambient_light ? `光线=${env.ambient_light}` : '',
        env.distance_cm ? `距屏≈${Math.round(env.distance_cm)}cm` : '',
      ].filter(Boolean)

      let imageRef
      let attachNote = ''
      const attachments = typeof ctx.get === 'function' ? ctx.get('attachments') : undefined
      let routeSupportsImage = true
      try {
        const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined
        const routed = exec?.agent?.session?.requestHeader?.()?.config
        const provider = routed?.provider ?? exec?.agent?.options?.provider
        const model = routed?.model ?? exec?.agent?.options?.model
        if (llm && typeof llm.resolveModelInfo === 'function' && provider && model) {
          const info = await llm.resolveModelInfo(provider, model, exec?.signal)
          if (info && Array.isArray(info.inputModalities) && !info.inputModalities.includes('image')) {
            routeSupportsImage = false
            attachNote = `（当前对话模型 ${model} 未声明图像输入能力，仅返回镜头操作结果；切到支持视觉的模型即可直接看到实时放大画面）`
          }
        }
      } catch {
        // 查不到路由元信息时默认尝试附带图像
      }

      if (routeSupportsImage && res.image_b64 && attachments && typeof attachments.saveImage === 'function') {
        try {
          const buf = Buffer.from(String(res.image_b64), 'base64')
          const saved = await attachments.saveImage({
            data: buf,
            mediaType: 'image/jpeg',
            name: `keyuyu-camera-${res.action}.jpg`,
          })
          imageRef = {
            attachmentId: saved.attachmentId,
            mediaType: saved.mediaType,
            bytes: saved.bytes,
            width: saved.width,
            height: saved.height,
            ...(saved.name ? { name: saved.name } : {}),
            ...(saved.originalDimensions ? { originalDimensions: { ...saved.originalDimensions } } : {}),
          }
        } catch (err) {
          attachNote = `（图像附件写入失败：${err instanceof Error ? err.message : String(err)}）`
        }
      } else if (!imageRef && !attachNote) {
        attachNote = '（当前会话未挂载图像附件存储，仅返回镜头状态）'
      }

      const report = `【刻鱼鱼云台镜头】${infoParts.join(' · ')}${attachNote ? `\n${attachNote}` : ''}`
      return jsonSafe({
        report,
        action: res.action,
        width: res.width,
        height: res.height,
        ptz_moved: Boolean(res.ptz_moved),
        tracking_paused_sec: res.tracking_paused_sec,
        ...(imageRef ? { image: imageRef } : {}),
      })
    },
  })

  register({
    name: 'keyuyu_music',
    description: '联动本机 YesPlayMusic 网易云音乐 MCP：查看当前播放歌曲、同步歌词与热门评论，或控制播放/暂停/切歌/调音量/红心收藏/按歌名搜索播放。',
    parameters: {
      type: 'object',
      properties: {
        action: {
          type: 'string',
          enum: ['status', 'play', 'pause', 'toggle', 'next', 'prev', 'volume', 'mute', 'shuffle', 'repeat', 'play_query', 'search', 'like'],
          description: '操作：status 查当前歌曲/歌词/热评；play/pause/toggle/next/prev 播控；volume 调音量(0~1)；play_query 搜歌直播；search 查曲库；like 红心收藏。',
        },
        query: {
          type: 'string',
          description: 'play_query 或 search 时使用的歌名、歌手或歌单关键词。',
        },
        value: {
          description: '可选参数：volume 时为 0~1 小数，mute/shuffle/like 时为布尔值，repeat 时为 off/all/one。',
        },
        include_lyrics: {
          type: 'boolean',
          description: 'action=status 时是否附带当前附近歌词，默认 true。',
        },
        include_comments: {
          type: 'boolean',
          description: 'action=status 时是否附带网易云热门评论，默认 false。',
        },
      },
      additionalProperties: false,
    },
    output: { schema: { type: 'object' }, render: (_args, value) => textBlock(value.report) },
    timeoutMs: 15_000,
    execute: async args => {
      const action = String(args?.action || 'status')
      const payload = {
        action,
        query: args?.query ? String(args.query) : '',
        value: args?.value !== undefined ? args.value : null,
        include_lyrics: args?.include_lyrics !== undefined ? Boolean(args.include_lyrics) : action === 'status',
        include_comments: Boolean(args?.include_comments),
      }
      const res = await hubClient.post('/api/pet/music/control', payload, 12_000)
      const st = res.state || {}
      const tr = st.track || {}
      const lines = []
      if (!res.ok && !st.available) {
        lines.push(res.error || '本机 YesPlayMusic 当前未打开（打开后即可自动联动）。')
      } else if (action === 'search') {
        lines.push(`【音乐搜索「${payload.query}」】\n${JSON.stringify(res.result || {}, null, 2).slice(0, 1200)}`)
      } else {
        const statusZh = st.playing ? '播放中' : '已暂停'
        lines.push(`【YesPlayMusic · ${statusZh}】《${tr.title || '无曲目'}》 - ${tr.artist || '未知'}（专辑：${tr.album || '未知'} · 音量 ${Math.round((st.volume || 0) * 100)}%）`)
        if (Array.isArray(res.lyrics_excerpt) && res.lyrics_excerpt.length > 0) {
          lines.push(`当前附近歌词：${res.lyrics_excerpt.join(' / ')}`)
        }
        if (Array.isArray(res.hot_comments) && res.hot_comments.length > 0) {
          lines.push(`热门评论：\n- ${res.hot_comments.join('\n- ')}`)
        }
      }
      return jsonSafe({ report: lines.join('\n'), ...res })
    },
  })

  return disposers
}
