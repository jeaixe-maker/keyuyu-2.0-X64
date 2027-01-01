/**
 * 复用 DeepSeek Harness 已登录的 `ctx.llm` 完成纯文本总结与桌宠慢轨请求。
 * 无需用户另行填写 API 密钥。
 */

const PREFERRED_PROVIDERS = ['deepseek-account', 'deepseek-official']

function providerRank(id) {
  const idx = PREFERRED_PROVIDERS.indexOf(id)
  return idx === -1 ? PREFERRED_PROVIDERS.length : idx
}

export async function pickRoute(llm, preferred = {}) {
  if (!llm || typeof llm.listProviders !== 'function') return undefined
  const p = typeof preferred.provider === 'string' ? preferred.provider.trim() : ''
  const m = typeof preferred.model === 'string' ? preferred.model.trim() : ''
  if (p !== '' && m !== '') return { provider: p, model: m }

  let providers = []
  try {
    providers = [...llm.listProviders()]
  } catch {
    return undefined
  }
  providers.sort((a, b) => providerRank(a.id) - providerRank(b.id))

  for (const prov of providers) {
    try {
      const models = await llm.listModels(prov.id)
      const first = Array.isArray(models) ? models[0] : undefined
      if (first && typeof first.id === 'string') {
        return { provider: prov.id, model: m !== '' ? m : first.id }
      }
    } catch {
      // 跳过列不出模型的 provider
    }
  }
  return undefined
}

export async function harnessComplete(llm, input, attachments = undefined, onDelta = undefined) {
  if (!llm || typeof llm.prepareCall !== 'function') {
    throw new Error('Harness 模型服务尚未就绪')
  }
  const route = await pickRoute(llm, input.route || {})
  if (!route) throw new Error('Harness 中没有可用的已登录模型路由')

  const maxTokens = Number(input.maxTokens || 2500)
  const disableReasoning = input.disableReasoning !== false

  const prepare = async effort => llm.prepareCall(
    effort === undefined
      ? { provider: route.provider, model: route.model, maxTokens }
      : { provider: route.provider, model: route.model, maxTokens, reasoningEffort: effort },
    input.signal,
  )

  let call
  if (disableReasoning) {
    try {
      call = await prepare('off')
    } catch {
      // 部分模型不支持关闭推理档位，回退默认档位
    }
  }
  if (!call) call = await prepare(undefined)

  let content = [{ type: 'text', text: String(input.user || '') }]
  if (typeof input.imageBase64 === 'string' && input.imageBase64.length > 0 && attachments && typeof attachments.admitPromptContent === 'function') {
    try {
      const admitted = await attachments.admitPromptContent([
        { type: 'text', text: String(input.user || '') },
        {
          type: 'image',
          mediaType: String(input.imageMime || 'image/jpeg'),
          data: input.imageBase64,
          name: 'keyuyu-look.jpg',
        },
      ])
      if (Array.isArray(admitted) && admitted.length > 0) content = admitted
    } catch {
      // 若当前 DSH 路由不支持图片附件则降级回纯文本提示
    }
  }
  const messages = [{ role: 'user', content }]
  const byIndex = new Map()
  const seenTypes = new Set()

  for await (const chunk of call.stream({
    ...call.config,
    messages,
    system: String(input.system || ''),
    signal: input.signal,
  })) {
    seenTypes.add(chunk.type)
    if (chunk.type === 'text-delta') {
      byIndex.set(chunk.index, `${byIndex.get(chunk.index) ?? ''}${chunk.text}`)
      if (typeof onDelta === 'function' && typeof chunk.text === 'string' && chunk.text.length > 0) {
        try {
          onDelta(chunk.text)
        } catch {
          // 忽略流式回调异常，避免中断主生成流
        }
      }
    } else if (chunk.type === 'block-end') {
      const block = chunk.block
      if (block && typeof block === 'object' && block.type === 'text' && typeof block.text === 'string' && block.text !== '') {
        byIndex.set(chunk.index, block.text)
      }
    } else if (chunk.type === 'finish' && (chunk.reason?.kind === 'error' || chunk.reason?.kind === 'aborted')) {
      throw new Error(`模型调用失败：${chunk.reason?.failure?.message || chunk.reason?.kind}`)
    }
  }

  const text = [...byIndex.keys()]
    .sort((a, b) => a - b)
    .map(i => byIndex.get(i))
    .join('\n')
    .trim()

  if (!text) {
    throw new Error(`模型返回空内容（收到事件：${[...seenTypes].join('、') || '无'}）`)
  }
  return { text, provider: route.provider, model: route.model }
}
