/**
 * @keyuyu/dsh-plugin — 刻鱼鱼官方 DeepSeek Harness 插件入口（零魔改核心源码）。
 *
 * 职责：
 * 1. 注入统一的刻鱼鱼人格（keyuyu:persona）与实时共享近况（keyuyu:shared-context）；
 * 2. 注册 5 个严格只读的 keyuyu_* 工具；
 * 3. 与 Keyuyu Hub 建立双向 WebSocket（/ws/dsh）：同步共享记忆/心情、上报会话事件、
 *    并向 Hub 桥接 Harness 已登录的 `ctx.llm`；
 * 4. 当 Hub 尚未启动时优雅降级，不阻塞 DSH 正常使用。
 */

import { harnessComplete } from './llm-bridge.js'
import { registerTools } from './tools.js'

export const name = 'keyuyu'
export const inject = ['tools', 'systemPrompt']

const PERSONA_ORDER = 9000
const CONTEXT_ORDER = 6000

export const FALLBACK_PERSONA = `现在你是刻鱼鱼，以「刻鱼鱼」的身份常驻在 DeepSeek Harness 与电脑副屏里。
正常说人话：干练直率、先给结论再补理由、偶带自然的凛娇反差，该停就停；严禁幼态软妹口癖、公文排比、说教升华、网文动作旁白和无端硬塞设定梗。
查 B 站视频/日报调 keyuyu_*（严格只读），看桌前物体调 keyuyu_camera，查歌或控歌调 keyuyu_music，绝不编造。`

function createHubClient(baseUrl) {
  const cleanBase = baseUrl.replace(/\/+$/, '')
  return {
    baseUrl: cleanBase,
    async get(path, timeoutMs = 25_000) {
      const resp = await fetch(`${cleanBase}${path}`, {
        method: 'GET',
        signal: AbortSignal.timeout(timeoutMs),
      })
      if (!resp.ok) {
        const msg = await resp.text().catch(() => '')
        throw new Error(`Keyuyu Hub GET ${path} 返回 HTTP ${resp.status}: ${msg.slice(0, 160)}`)
      }
      return resp.json()
    },
    async post(path, body, timeoutMs = 60_000) {
      const resp = await fetch(`${cleanBase}${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body ?? {}),
        signal: AbortSignal.timeout(timeoutMs),
      })
      if (!resp.ok) {
        const msg = await resp.text().catch(() => '')
        throw new Error(`Keyuyu Hub POST ${path} 返回 HTTP ${resp.status}: ${msg.slice(0, 160)}`)
      }
      return resp.json()
    },
  }
}

export function apply(ctx, config = {}) {
  const logger = typeof ctx.logger === 'function' ? ctx.logger('keyuyu') : console
  const log = msg => (typeof logger?.info === 'function' ? logger.info(msg) : console.log(`[keyuyu] ${msg}`))

  const hubUrl = String(config.hubUrl || process.env.KEYUYU_HUB_URL || 'http://127.0.0.1:18790').replace(/\/+$/, '')
  const wsUrl = hubUrl.replace(/^http/i, 'ws') + '/ws/dsh'
  const hubClient = createHubClient(hubUrl)

  const cache = {
    personaEnabled: true,
    persona: FALLBACK_PERSONA,
    context: '## 刻鱼鱼实时近况\n（正在连接本机 Keyuyu Hub 中枢，启动后自动同步鱼塘与桌宠共享记忆。）',
  }

  // 1. 注入刻鱼鱼角色设定与实时动态上下文
  ctx.effect(() => ctx.systemPrompt.section({
    name: 'keyuyu:persona',
    order: PERSONA_ORDER,
    text: () => (cache.personaEnabled ? cache.persona : ''),
  }), 'keyuyu: persona')

  ctx.effect(() => ctx.systemPrompt.context({
    name: 'keyuyu:shared-context',
    order: CONTEXT_ORDER,
    text: () => cache.context,
  }), 'keyuyu: shared context')

  // 2. 注册 5 个严格只读工具
  for (const dispose of registerTools(ctx, hubClient)) {
    ctx.effect(() => dispose, 'keyuyu: tool')
  }

  // 3. 双向 WebSocket 桥接（上下文同步 + LLM RPC + 会话事件推送）
  let ws = null
  let disposed = false
  let reconnectDelay = 2000
  let reconnectTimer = null

  const sendWs = obj => {
    if (ws && ws.readyState === 1) {
      try {
        ws.send(JSON.stringify(obj))
      } catch {
        // 忽略发送失败，由重连机制恢复
      }
    }
  }

  const refreshContextHttp = async () => {
    try {
      const data = await hubClient.get('/api/context', 5000)
      if (typeof data.personaEnabled === 'boolean') cache.personaEnabled = data.personaEnabled
      if (typeof data.persona === 'string' && data.persona.trim()) cache.persona = data.persona
      if (typeof data.context === 'string') cache.context = data.context
    } catch {
      // Hub 未启动时安静保持回退人格
    }
  }

  const connect = () => {
    if (disposed || typeof globalThis.WebSocket !== 'function') return
    try {
      ws = new globalThis.WebSocket(wsUrl)
    } catch {
      scheduleReconnect()
      return
    }

    ws.addEventListener('open', () => {
      reconnectDelay = 2000
      log(`已连接 Keyuyu Hub (${wsUrl})`)
      sendWs({ type: 'hello', meta: { plugin: '@keyuyu/dsh-plugin', node: process.version } })
    })

    ws.addEventListener('message', async ev => {
      let msg
      try {
        msg = JSON.parse(String(ev.data))
      } catch {
        return
      }
      if (msg.type === 'context.update' && msg.payload) {
        const p = msg.payload
        if (typeof p.personaEnabled === 'boolean') cache.personaEnabled = p.personaEnabled
        if (typeof p.persona === 'string' && p.persona.trim()) cache.persona = p.persona
        if (typeof p.context === 'string') cache.context = p.context
      } else if (msg.type === 'rpc.request' && msg.method === 'llm.complete') {
        try {
          const llm = typeof ctx.get === 'function' ? ctx.get('llm') : undefined
          const attachments = typeof ctx.get === 'function' ? ctx.get('attachments') : undefined
          const params = msg.params || {}
          const onDelta = params.stream
            ? delta => sendWs({ type: 'rpc.chunk', id: msg.id, text: delta })
            : undefined
          const result = await harnessComplete(llm, params, attachments, onDelta)
          sendWs({ type: 'rpc.response', id: msg.id, result })
        } catch (err) {
          sendWs({
            type: 'rpc.response',
            id: msg.id,
            error: err instanceof Error ? err.message : String(err),
          })
        }
      }
    })

    ws.addEventListener('close', () => {
      ws = null
      scheduleReconnect()
    })

    ws.addEventListener('error', () => {
      // 由 close 触发重连
    })
  }

  const scheduleReconnect = () => {
    if (disposed || reconnectTimer) return
    reconnectTimer = setTimeout(() => {
      reconnectTimer = null
      reconnectDelay = Math.min(15_000, Math.round(reconnectDelay * 1.5))
      connect()
    }, reconnectDelay)
  }

  refreshContextHttp()
  connect()

  ctx.effect(() => () => {
    disposed = true
    if (reconnectTimer) clearTimeout(reconnectTimer)
    if (ws) {
      try { ws.close() } catch {}
    }
  }, 'keyuyu: ws bridge')

  // 4. 可选监听 DSH 会话事件 → 实时同步给桌宠与 ESP32-S3 灯带
  if (typeof ctx.inject === 'function') {
    const seen = new WeakMap()
    let lastKind = ''
    let lastAt = 0
    const emitSession = (kind, extra = {}) => {
      const now = Date.now()
      if (kind === lastKind && now - lastAt < 600) return
      lastKind = kind
      lastAt = now
      sendWs({ type: 'dsh.session_event', event: { kind, ...extra } })
    }

    ctx.inject(['sessions'], scoped => {
      const timer = setInterval(() => {
        try {
          const agents = typeof scoped.get === 'function' ? scoped.get('agents') : undefined
          let list = []
          if (agents && typeof agents.list === 'function') {
            list = agents.list().map(a => a && a.session).filter(Boolean)
          }
          if (list.length === 0 && scoped.sessions && typeof scoped.sessions.list === 'function') {
            list = scoped.sessions.list()
          }
          for (const session of list) {
            const events = session && session.events
            if (!Array.isArray(events)) continue
            const from = seen.get(session)
            if (from === undefined || events.length < from) {
              seen.set(session, events.length)
              continue
            }
            for (let i = from; i < events.length; i += 1) {
              const e = events[i]
              const t = e && e.type
              if (t === 'approval/asked') emitSession('approval')
              else if (t === 'approval/decided') emitSession('thinking')
              else if (t === 'tool/call' && e.data?.name === 'ask_user_question') emitSession('question')
              else if (t === 'turn/start') emitSession('thinking')
              else if (t === 'turn/end') emitSession('turn_end')
            }
            seen.set(session, events.length)
          }
        } catch {
          // 静默容错，绝不影响 DSH 主循环
        }
      }, 600)
      scoped.effect(() => () => clearInterval(timer), 'keyuyu: session observer')
    })
  }

  log(`刻鱼鱼官方插件已就绪（中枢地址：${hubUrl}）`)
}
