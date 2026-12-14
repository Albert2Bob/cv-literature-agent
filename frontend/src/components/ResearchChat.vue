<script setup>
import { computed, onMounted, onBeforeUnmount, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import ChatRoom from './ChatRoom.vue'
import SessionActions from './SessionActions.vue'
import EnginePicker from './EnginePicker.vue'
import AppIcon from './AppIcon.vue'
import { getEngine } from '../engines'
import { selectionFor, takeMessage, persistedSelection, pathForSession } from '../workspace'
import { chatWithEngine, chatWithCvAgent, chatWithPaperReader, chatWithPaperPdf, getSessionMessages, getSession, createSession } from '../api'
const props = defineProps({ mode: String })
const guest = computed(() => { try { return JSON.parse(localStorage.getItem('user') || '{}').user_type === 'guest' } catch { return false } })
const route = useRoute(), router = useRouter()
const sid = String(route.params.sessionId || '')
const engine = getEngine(route.params.engine)
const paper = props.mode === 'paper'
const base = engine ? '/engines/' + engine.key : paper ? '/paper-reader' : '/cv-agent'
const kind = engine?.chatType || (paper ? 'doc' : 'agent')
const title = ref(engine?.name || (paper ? '论文精读' : '科研问答'))
const messages = ref([]), state = ref('disconnected'), loading = ref(true), historyError = ref(''), meta = ref({})
const activeDocument = ref(null), mobileDocument = ref(false), ratio = ref(50), panel = ref(null)
const lastRequest = ref(null), fileStage = ref('')
const currentEngine = engine?.key || (paper ? 'chain' : 'react')
const selectedEngine = ref(currentEngine), engineAvailable = ref(false), switchOpen = ref(false), switchBusy = ref(false), switchError = ref('')
let connection = null, disposed = false, streamId = 0
const urls = new Set()
const running = computed(() => state.value === 'connecting')
function close() { streamId++; connection?.close(); connection = null; messages.value.forEach(m => { m.streaming = false }) }
function stop() { close(); state.value = 'stopped'; fileStage.value = '已停止接收'; window.dispatchEvent(new Event('sessions-changed')) }
function push(content, type = 'ai-final', extra = {}) { messages.value.push({ content, type, isUser: false, time: Date.now(), ...extra }) }
function fail(message) { push(message || '连接中断，请重试。', 'ai-error'); state.value = 'error'; fileStage.value = '处理失败'; close() }
async function load() {
 loading.value = true; historyError.value = ''
 try {
  const res = await getSessionMessages(sid)
  if (disposed) return
  messages.value = (res.data || []).map(m => ({ content: m.content, isUser: m.role === 'user', type: m.role === 'user' ? 'user-question' : 'ai-final', time: new Date(m.created_at || Date.now()).getTime() }))
 } catch(e) { if (!disposed) historyError.value = e.message || '历史消息加载失败，请重试后再发送。' }
 finally { if (!disposed) loading.value = false }
 if (!disposed && !historyError.value) { const pending = takeMessage(sid); if (pending) send(pending.message, pending.attachment) }
}
function pickEngine(key) { selectedEngine.value = key; switchError.value = ''; if (key !== currentEngine) switchOpen.value = true }
function cancelSwitch() { switchOpen.value = false; selectedEngine.value = currentEngine }
async function confirmSwitch() {
 if (switchBusy.value || !engineAvailable.value) return
 switchBusy.value = true; switchError.value = ''
 try { const next = selectionFor('research', selectedEngine.value); const res = await createSession(next.type, '新对话', { task_mode: 'research', engine: selectedEngine.value }); await router.push(`${next.base}/${res.data.session_id}`); window.dispatchEvent(new Event('sessions-changed')) }
 catch (e) { switchError.value = e.message || '创建对话失败，请重试。' }
 finally { switchBusy.value = false }
}
function send(message, pdf = null) {
 if (running.value || loading.value || historyError.value) return
 close(); state.value = 'connecting'; meta.value = {}; lastRequest.value = { message, pdf }
 let attachment
 if (pdf) { const url = URL.createObjectURL(pdf.file); urls.add(url); attachment = { name: pdf.name, url }; activeDocument.value = attachment; fileStage.value = '正在提交并处理 PDF…' }
 else fileStage.value = ''
 messages.value.push({ content: message, isUser: true, type: 'user-question', time: Date.now(), attachment })
 const id = streamId
 connection = engine ? chatWithEngine(engine.key, message, sid) : paper ? (pdf ? chatWithPaperPdf(pdf.file, message, sid) : chatWithPaperReader(message, sid)) : chatWithCvAgent(message, sid)
 function token(text) { const last = messages.value.at(-1); if (last && !last.isUser && last.streaming) last.content += text; else push(text, 'ai-final', { streaming: true }) }
 connection.onmessage = event => {
  if (disposed || id !== streamId) return
  const data = event.data
  if (!data || data === '[THINKING]') return
  if (data === '[DONE]') { state.value = 'disconnected'; if (pdf) fileStage.value = '回答完成'; close(); window.dispatchEvent(new Event('sessions-changed')); return }
  if (data.startsWith('[ERROR]')) { fail(data.slice(7).trim()); return }
  if (data.startsWith('[META]')) { try { meta.value = JSON.parse(data.slice(6).trim()) } catch {} return }
  const tags = { '[THINK]': 'ai-think', '[PLAN]': 'ai-plan', '[CODE]': 'ai-code', '[STEP]': 'ai-step', '[WARN]': 'ai-warn', '[FINAL]': 'ai-final' }
  for (const [tag, type] of Object.entries(tags)) {
   if (data.startsWith(tag)) {
    if (paper && type !== 'ai-final') return
    messages.value.forEach(m => { m.streaming = false }); push(data.slice(tag.length).trim(), type); return
   }
  }
  if (data.startsWith('[TOKEN]')) token(data.slice(7).replace(/^ /, ''))
  else if (paper) token(data)
  if (pdf) fileStage.value = '正在生成回答…'
 }
 connection.onerror = e => { if (!disposed && id === streamId) fail(e?.message || '连接失败或意外中断，请重试。') }
}
function retry() { if (lastRequest.value) send(lastRequest.value.message, lastRequest.value.pdf) }
function resize(event) {
 const rect = panel.value?.getBoundingClientRect()
 if (rect) ratio.value = Math.max(30, Math.min(70, (event.clientX - rect.left) / rect.width * 100))
}
function startResize(event) { event.currentTarget.setPointerCapture(event.pointerId) }
function moveResize(event) { if (event.currentTarget.hasPointerCapture(event.pointerId)) resize(event) }
function openDocument(doc) { activeDocument.value = doc; mobileDocument.value = true }
async function initialize() {
 loading.value = true; historyError.value = ''
 try {
  const res = await getSession(sid)
  if (disposed) return
  const item = res.data
  const target = persistedSelection(item) ? pathForSession(item) : null
  if (target && target !== route.path) { await router.replace(target); return }
  title.value = item.title || title.value
  await load()
 } catch (e) { if (!disposed) { historyError.value = e.response?.status === 405 ? '当前后端不支持会话详情接口，请重启本项目后端并确认连接的是更新后的服务。' : (e.message || '会话信息加载失败'); loading.value = false } }
}
onMounted(initialize)
onBeforeUnmount(() => { disposed = true; close(); urls.forEach(url => URL.revokeObjectURL(url)) })
</script>
<template>
 <div class="chat-page">
  <header class="chat-page-header"><div class="chat-title"><span class="eyebrow">{{ paper ? '论文精读' : '科研问答' }}</span><h1>{{ title }}</h1></div><SessionActions :session-id="sid" base-path="/conversations" :title="title" :disabled="running" @changed="title = $event" /></header>
  <div class="chat-engine-bar"><EnginePicker :model-value="selectedEngine" :disabled="running" @update:model-value="pickEngine" @status="engineAvailable = $event" /><span v-if="meta.model" class="muted">{{ meta.model }}</span></div>
  <p v-if="guest" class="guest-chat-note">访客模式不使用真实知识库、MCP、技能和代码工具。</p>
  <Teleport to="body"><div v-if="switchOpen" class="dialog-overlay" @click.self="!switchBusy && cancelSwitch()"><section class="dialog-card" role="dialog" aria-modal="true" aria-label="切换引擎"><h2>切换引擎并新建会话？</h2><p class="muted">当前会话和历史记录会保留。新会话不会继承当前对话；论文 PDF 精读使用 Chain。</p><p v-if="switchError" class="error-banner" role="alert">{{ switchError }}</p><div class="dialog-actions"><button class="secondary-button" :disabled="switchBusy" @click="cancelSwitch">取消</button><button class="primary-button" :disabled="switchBusy || !engineAvailable" @click="confirmSwitch">{{ switchBusy ? '创建中…' : '创建新会话' }}</button></div></section></div></Teleport>
  <p v-if="historyError" class="error-banner" role="alert">{{ historyError }} <button class="text-button" @click="initialize">重新加载</button></p>
  <p v-if="loading" class="loading-strip" role="status">正在读取历史消息…</p>
  <div v-if="activeDocument" class="document-mobile-tabs"><button :class="{ active: !mobileDocument }" @click="mobileDocument = false">对话</button><button :class="{ active: mobileDocument }" @click="mobileDocument = true">文档</button></div>
  <div ref="panel" class="chat-split" :class="{ 'with-document': activeDocument, 'show-document': mobileDocument && activeDocument }" :style="{ '--chat-ratio': ratio + '%' }">
   <div class="chat-main-pane"><ChatRoom :messages="messages" :connection-status="state" :enable-pdf-upload="paper" :disabled="loading || Boolean(historyError)" :ai-type="engine ? 'engine' : props.mode" @send-message="send" @open-document="openDocument" @stop="stop" @retry="retry" /></div>
   <div v-if="activeDocument" class="split-handle" role="separator" tabindex="0" aria-label="调整对话与文档宽度" aria-orientation="vertical" :aria-valuenow="ratio" aria-valuemin="30" aria-valuemax="70" @pointerdown="startResize" @pointermove="moveResize" @keydown.left.prevent="ratio = Math.max(30, ratio - 5)" @keydown.right.prevent="ratio = Math.min(70, ratio + 5)"></div>
   <aside v-if="activeDocument" class="paper-preview"><div class="paper-preview-header"><AppIcon name="paper" /><div><strong>{{ activeDocument.name }}</strong><small>{{ fileStage || '本次会话的 PDF 预览' }}</small></div><button class="icon-button" aria-label="关闭文档预览" @click="activeDocument = null"><AppIcon name="close" /></button></div><iframe :src="activeDocument.url" :title="activeDocument.name" /><p class="preview-note">预览文件仅保留在当前页面，刷新后需重新选择。</p></aside>
  </div>
 </div>
</template>
