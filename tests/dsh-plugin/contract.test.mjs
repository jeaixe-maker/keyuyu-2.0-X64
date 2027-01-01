import assert from 'node:assert/strict'
import test from 'node:test'

import { harnessComplete, pickRoute } from '../../dsh-plugin/lib/llm-bridge.js'
import { extractBvid, jsonSafe, registerTools } from '../../dsh-plugin/lib/tools.js'

test('DSH 插件只注册 7 个受控工具（B 站严格只读），不含任何 B 站写操作词汇', () => {
  const registered = new Map()
  const ctx = {
    tools: {
      register: def => {
        registered.set(def.name, def)
        return () => registered.delete(def.name)
      },
    },
  }
  const fakeHub = { get: async () => ({}), post: async () => ({}) }
  registerTools(ctx, fakeHub)

  assert.deepEqual(
    [...registered.keys()].sort(),
    ['keyuyu_camera', 'keyuyu_digest', 'keyuyu_fish', 'keyuyu_music', 'keyuyu_state', 'keyuyu_summaries', 'keyuyu_watch'],
  )

  const forbidden = ['发表', '发送', '发布', '上传', '点赞', '投币', '转发', 'send', 'upload', 'publish']
  for (const def of registered.values()) {
    const blob = `${def.name} ${def.description} ${JSON.stringify(def.parameters)}`.toLowerCase()
    for (const word of forbidden) {
      assert.equal(blob.includes(word), false, `工具 ${def.name} 违规出现写操作词：${word}`)
    }
  }
})

test('keyuyu_camera 支持光学变焦并在支持图像附件时返回原生 ImageBlock', async () => {
  const registered = new Map()
  const fakeAttachments = {
    saveImage: async ({ data, mediaType, name }) => ({
      attachmentId: 'att_cam_001',
      mediaType,
      bytes: data.length,
      width: 1280,
      height: 720,
      name,
    }),
  }
  const ctx = {
    get: key => (key === 'attachments' ? fakeAttachments : undefined),
    tools: {
      register: def => {
        registered.set(def.name, def)
        return () => registered.delete(def.name)
      },
    },
  }
  let capturedPayload
  const fakeHub = {
    get: async () => ({}),
    post: async (path, body) => {
      assert.equal(path, '/api/pet/camera/inspect')
      capturedPayload = body
      return {
        ok: true,
        action: body.action,
        ptz_moved: true,
        tracking_paused_sec: 25,
        crop_center: body.crop_center,
        width: 1280,
        height: 720,
        environment: { ambient_light: 'bright', distance_cm: 62 },
        image_b64: Buffer.from('fake-jpeg-bytes').toString('base64'),
      }
    },
  }
  registerTools(ctx, fakeHub)
  const camTool = registered.get('keyuyu_camera')
  const out = await camTool.execute({ action: 'zoom_in', duration_s: 0.9, crop_center: true }, {})
  assert.equal(capturedPayload.action, 'zoom_in')
  assert.equal(capturedPayload.crop_center, true)
  assert.equal(out.image.attachmentId, 'att_cam_001')

  const blocks = camTool.output.render({}, out)
  assert.equal(blocks.length, 2)
  assert.equal(blocks[0].type, 'text')
  assert.equal(blocks[1].type, 'image')
  assert.equal(blocks[1].attachment.attachmentId, 'att_cam_001')
})

test('keyuyu_music 支持读取当前歌曲歌词热评与本地播控', async () => {
  const registered = new Map()
  const ctx = { tools: { register: def => { registered.set(def.name, def); return () => registered.delete(def.name) } } }
  let sentBody
  const fakeHub = {
    get: async () => ({}),
    post: async (path, body) => {
      assert.equal(path, '/api/pet/music/control')
      sentBody = body
      return {
        ok: true,
        state: { available: true, playing: true, volume: 0.65, track: { title: '晴天', artist: '周杰伦', album: '叶惠美' } },
        lyrics_excerpt: ['故事的小黄花', '从出生那年就飘着'],
        hot_comments: ['青春的回忆杀'],
      }
    },
  }
  registerTools(ctx, fakeHub)
  const out = await registered.get('keyuyu_music').execute({ action: 'status', include_comments: true })
  assert.equal(sentBody.action, 'status')
  assert.equal(sentBody.include_comments, true)
  assert.match(out.report, /晴天/)
  assert.match(out.report, /故事的小黄花/)
  assert.match(out.report, /青春的回忆杀/)
})

test('工具输出保证无损 JSON 且提取 BV 号准确', () => {
  assert.equal(extractBvid('https://www.bilibili.com/video/BV1FbnS6FE3e'), 'BV1FbnS6FE3e')
  assert.equal(extractBvid('invalid'), undefined)
  const safe = jsonSafe({ ok: true, missing: undefined, nested: { a: 1, b: undefined } })
  assert.deepEqual(safe, { ok: true, nested: { a: 1 } })
})

test('LLM 桥接优先挑选 deepseek-account 并流式聚合正文', async () => {
  const fakeLlm = {
    listProviders: () => [{ id: 'other' }, { id: 'deepseek-account' }],
    listModels: async id => (id === 'deepseek-account' ? [{ id: 'deepseek-flash' }] : [{ id: 'x' }]),
    prepareCall: async cfg => ({
      config: cfg,
      stream: async function* () {
        yield { type: 'text-delta', index: 0, text: '效率优先，' }
        yield { type: 'text-delta', index: 0, text: '直奔主题。' }
        yield { type: 'finish', reason: { kind: 'stop' } }
      },
    }),
  }

  const route = await pickRoute(fakeLlm)
  assert.deepEqual(route, { provider: 'deepseek-account', model: 'deepseek-flash' })

  const deltas = []
  const res = await harnessComplete(fakeLlm, { system: '刻鱼鱼', user: '说一句' }, undefined, d => deltas.push(d))
  assert.equal(res.text, '效率优先，直奔主题。')
  assert.deepEqual(deltas, ['效率优先，', '直奔主题。'])
  assert.equal(res.provider, 'deepseek-account')
})
