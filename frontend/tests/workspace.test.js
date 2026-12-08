import { after, before, test } from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { createSSRApp } from 'vue'
import { renderToString } from '@vue/server-renderer'

let server, api, groupMessages, shouldSendOnKey, workspace
before(async () => {
  server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'silent' })
  api = await server.ssrLoadModule('/src/api/index.js')
  ;({ groupMessages, shouldSendOnKey } = await server.ssrLoadModule('/src/chatPresentation.js'))
  workspace = await server.ssrLoadModule('/src/workspace.js')
  globalThis.localStorage = { getItem: () => 'test-token', removeItem() {} }
})
after(async () => { await server.close() })

test('conversation groups associate process and final answer with each question', () => {
  const groups = groupMessages([
    { isUser: true, content: 'first' }, { type: 'ai-step', content: 'lookup' },
    { type: 'ai-final', content: 'answer' }, { isUser: true, content: 'second' },
    { type: 'ai-warn', content: 'warning' }, { type: 'ai-error', content: 'failure' }
  ])
  assert.equal(groups.length, 2)
  assert.equal(groups[0].process[0].content, 'lookup')
  assert.equal(groups[0].answers[0].content, 'answer')
  assert.equal(groups[1].process[0].content, 'warning')
  assert.equal(groups[1].answers[0].type, 'ai-error')
})

test('enter sends, but shift-enter and IME confirmation do not', () => {
  assert.equal(shouldSendOnKey({ key: 'Enter' }), true)
  assert.equal(shouldSendOnKey({ key: 'Enter', shiftKey: true }), false)
  assert.equal(shouldSendOnKey({ key: 'Enter', isComposing: true }), false)
  assert.equal(shouldSendOnKey({ key: 'Enter', keyCode: 229 }), false)
})

test('task selection preserves current backend chat types and PDF endpoint', () => {
  assert.deepEqual(workspace.selectionFor('paper', 'chain'), { type: 'doc', base: '/paper-reader' })
  assert.deepEqual(workspace.selectionFor('research', 'chain'), { type: 'doc', base: '/engines/chain' })
  assert.deepEqual(workspace.selectionFor('research', 'react'), { type: 'agent', base: '/cv-agent' })
  assert.deepEqual(workspace.selectionFor('research', 'tool_calling'), { type: 'tool_calling', base: '/engines/tool_calling' })
  assert.deepEqual(workspace.selectionFor('research', 'code'), { type: 'code', base: '/engines/code' })
  assert.throws(() => workspace.selectionFor('research', 'unknown'))
})

test('merged history sorts records and reports partial failures without inventing origins', async () => {
  const result = await workspace.loadAllSessions(async type => {
    if (type === 'code') throw new Error('unavailable')
    return { data: [{ session_id: type, title: type, updated_at: type === 'doc' ? '2026-01-01' : '2026-02-01' }] }
  })
  assert.equal(result.failed, true)
  assert.equal(result.sessions.length, 3)
  assert.equal(result.sessions.at(-1).path, '/paper-reader/doc')
  assert.equal(result.sessions.at(-1).label, '论文 / Chain')
  assert.equal(result.sessions.find(x => x.chat_type === 'agent').label, '问答 / ReAct')
})

test('persisted metadata routes research Chain and paper Chain separately', async () => {
  const research = { session_id: 'a', chat_type: 'doc', task_mode: 'research', engine: 'chain' }
  const paper = { session_id: 'b', chat_type: 'doc', task_mode: 'paper', engine: 'chain' }
  assert.equal(workspace.pathForSession(research), '/engines/chain/a')
  assert.equal(workspace.labelForSession(research), '科研问答 / Chain')
  assert.equal(workspace.pathForSession(paper), '/paper-reader/b')
  assert.equal(workspace.labelForSession(paper), '论文精读 / Chain')
  assert.equal(workspace.pathForSession({ session_id: 'old', chat_type: 'doc' }), '/paper-reader/old')
  assert.equal(workspace.persistedSelection({ ...paper, engine: 'code' }), null)
  assert.throws(() => workspace.selectionFor('paper', 'code'))
})

test('draft messages are handed to the matching session only once', () => {
  const file = { name: 'paper.pdf' }
  workspace.stageMessage('one', 'question', file)
  assert.equal(workspace.takeMessage('other'), null)
  assert.deepEqual(workspace.takeMessage('one'), { sessionId: 'one', message: 'question', attachment: file })
  assert.equal(workspace.takeMessage('one'), null)
})

function responseFrom(parts) {
  const encoder = new TextEncoder()
  return new Response(new ReadableStream({ start(controller) {
    parts.forEach(part => controller.enqueue(typeof part === 'string' ? encoder.encode(part) : part))
    controller.close()
  } }), { status: 200 })
}

test('PDF stream preserves split UTF-8 and multi-line SSE events', async () => {
  let authorization
  const chinese = new TextEncoder().encode('科研')
  globalThis.fetch = async (_, options) => {
    authorization = options.headers.Authorization
    return responseFrom(['data: first\r\ndata: ', chinese.slice(0, 2), chinese.slice(2), '\r\n\r\ndata: [DO', 'NE]\n\n'])
  }
  const received = []
  await new Promise((resolve, reject) => {
    const stream = api.connectPostSSE('/test', new FormData())
    stream.onmessage = ({ data }) => { received.push(data); if (data === '[DONE]') resolve() }
    stream.onerror = reject
  })
  assert.equal(authorization, 'Bearer test-token')
  assert.deepEqual(received, ['first\n科研', '[DONE]'])
})

test('PDF stream reports incomplete responses', async () => {
  globalThis.fetch = async () => responseFrom(['data: partial\n\n'])
  const error = await new Promise(resolve => {
    const stream = api.connectPostSSE('/test', new FormData())
    stream.onerror = resolve
  })
  assert.match(error.message, /意外结束/)
})

test('normal SSE uses authenticated fetch and preserves callbacks', async () => {
  let request
  globalThis.fetch = async (url, options) => { request = { url, options }; return responseFrom(['data: [FINAL] ok\n\ndata: [DONE]\n\n']) }
  const received = []
  await new Promise((resolve, reject) => {
    const stream = api.connectSSE('/ai/engine/chat', { message: 'hello' }, data => { received.push(data); if (data === '[DONE]') resolve() }, reject)
    assert.equal(typeof stream.close, 'function')
  })
  assert.match(request.url, /message=hello/)
  assert.equal(request.options.headers.Authorization, 'Bearer test-token')
  assert.equal(request.options.method, 'GET')
  assert.deepEqual(received, ['[FINAL] ok', '[DONE]'])
})

test('Markdown escapes unsafe input and renders a copy control for code blocks', async () => {
  const { default: Markdown } = await server.ssrLoadModule('/src/components/MarkdownRenderer.vue')
  const app = createSSRApp(Markdown, { content: '<script>alert(1)</script>\n\n[bad](javascript:alert(1))\n\n```python\nprint(1)\n```' })
  const html = await renderToString(app)
  assert.ok(!html.includes('<script>'))
  assert.ok(!html.includes('href="javascript:'))
  assert.ok(html.includes('复制代码'))
  assert.ok(html.includes('print(1)'))
})
