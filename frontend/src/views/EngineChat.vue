<template>
  <div class="engine-chat-page">
    <header class="app-brand-bar">
      <div class="brand-lockup">
        <strong class="brand-mark">AI</strong>
        <span class="brand-name">AI 科研问答系统</span>
      </div>
      <div class="profile-summary">
        <span class="profile-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3" /><path d="M5.5 19c.8-3.3 3-5 6.5-5s5.7 1.7 6.5 5" /></svg>
        </span>
        <span>{{ nickname }}</span>
      </div>
    </header>

    <div class="conversation-bar">
      <button class="back-button" @click="goBack" aria-label="返回对话记录">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 18-6-6 6-6" /></svg>
      </button>
      <div class="title-block">
        <h1 class="title">{{ engine?.name || 'Agent 引擎' }}</h1>
        <span class="family-tag" :class="engine?.accent">{{ engine?.familyLabel }}</span>
      </div>
      <div class="conversation-actions">
        <button class="new-chat" type="button" @click="startNewSession">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
          新对话
        </button>
      </div>
    </div>

    <!-- 引擎切换 + 运行期元信息 -->
    <div class="engine-strip">
      <EngineSwitcher :current="engineKey" size="sm" label="引擎" />
      <div class="run-meta">
        <span v-if="meta.model" class="run-model">{{ meta.model }}</span>
        <span v-if="meta.tools">· {{ meta.tools }} 个工具</span>
        <span v-if="meta.max_steps">· 最多 {{ meta.max_steps }} 步</span>
        <span v-else>· 单次生成</span>
      </div>
    </div>

    <div class="content-wrapper">
      <div class="chat-area">
        <ChatRoom
          :messages="messages"
          :connection-status="connectionStatus"
          ai-type="engine"
          @send-message="sendMessage"
        />
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useHead } from '@vueuse/head'
import ChatRoom from '../components/ChatRoom.vue'
import EngineSwitcher from '../components/EngineSwitcher.vue'
import { getEngine } from '../engines'
import { chatWithEngine, createSession, getSessionMessages } from '../api'

const route = useRoute()
const router = useRouter()

const engineKey = computed(() => route.params.engine || '')
const engine = computed(() => getEngine(engineKey.value))

const messages = ref([])
const sessionId = ref(route.params.sessionId || '')
const connectionStatus = ref('disconnected')
const meta = ref({ model: '', tools: 0, max_steps: 0 })
const nickname = computed(() => {
  try {
    return JSON.parse(localStorage.getItem('user') || '{}').nickname || '研究者'
  } catch {
    return '研究者'
  }
})

useHead({
  title: computed(() => `${engine.value?.name || 'Agent 引擎'} - AI 科研问答系统`),
})

let eventSource = null

// 每个引擎的欢迎语 + 建议问题（引擎能力不同，提示词也要不同）
const GREETINGS = {
  chain: {
    intro: '我是「论文精读助手」（Chain 直连）：一次模型调用直接回答，不走工具，适合讲解、翻译与梳理。',
    hints: ['用三句话解释什么是感受野（receptive field）', '把这段话翻译并讲清楚：<英文段落>', 'DETR 的匈牙利匹配损失每一项是什么意思']
  },
  react: {
    intro: '我是「CV 科研问答智能体」（ReAct 文本动作）：用 Thought / Action / Observation 的文本循环调用工具。',
    hints: ['现在是几点？顺便算一下 ResNet-50 的 2048×7×7', '查一下知识库里 Swin 的移动窗口机制', '搜三篇 3D Gaussian Splatting 的论文']
  },
  tool_calling: {
    intro: '我是「ToolCallingAgent」：用模型原生的结构化工具调用拿参数、跑工具，再把结果写回结构化记忆。',
    hints: ['帮我检索 3 篇 2024 年后的 ViT 检测论文，并总结它们的共同点', '设计一个消融实验，需要几步、每步验证什么', '先查知识库再回答：DETR 的匹配为什么会不稳定']
  },
  code: {
    intro: '我是「CodeAgent」：把 Python 当作动作语言——可以在代码里循环调用工具、处理返回值、做中间计算，最后用 final_answer() 提交。',
    hints: ['把目标检测主流方法做成对比矩阵（按速度/精度/是否需要 anchor 分列）', '在 4090 上训 ViT-B/16、batch=64，估算显存并给出结论', '检索几篇扩散模型论文，按年份排序后挑两篇对比']
  }
}

function pushBlock(type, content) {
  messages.value.push({
    content,
    isUser: false,
    type,
    time: Date.now(),
    streaming: false
  })
}

function appendToken(chunk) {
  const last = messages.value[messages.value.length - 1]
  if (last && !last.isUser && last.type === 'ai-final' && last.streaming) {
    last.content += chunk
    return
  }
  messages.value.push({
    content: chunk,
    isUser: false,
    type: 'ai-final',
    time: Date.now(),
    streaming: true
  })
}

const strip = (data, tag) => data.slice(tag.length).replace(/^ /, '')

function handleEvent(data) {
  if (!data) return
  if (data === '[THINKING]') return
  if (data === '[DONE]') {
    finishStreaming()
    connectionStatus.value = 'disconnected'
    closeStream()
    return
  }

  if (data.startsWith('[META]')) {
    try {
      meta.value = JSON.parse(strip(data, '[META]'))
    } catch (e) { /* 元信息解析失败不影响对话 */ }
    return
  }

  if (data.startsWith('[THINK]')) {
    const text = strip(data, '[THINK]').trim()
    if (text) pushBlock('ai-think', text)
    return
  }
  if (data.startsWith('[PLAN]')) {
    pushBlock('ai-plan', strip(data, '[PLAN]').trim())
    return
  }
  if (data.startsWith('[CODE]')) {
    // 用围栏包起来交给 MarkdownRenderer，得到带底色的代码块
    pushBlock('ai-code', '```python\n' + strip(data, '[CODE]').trimEnd() + '\n```')
    return
  }
  if (data.startsWith('[STEP]')) {
    pushBlock('ai-step', strip(data, '[STEP]').trim())
    return
  }
  if (data.startsWith('[WARN]')) {
    pushBlock('ai-warn', strip(data, '[WARN]').trim())
    return
  }
  if (data.startsWith('[FINAL]')) {
    finishStreaming()
    pushBlock('ai-final', strip(data, '[FINAL]').trim())
    return
  }
  if (data.startsWith('[TOKEN]')) {
    appendToken(strip(data, '[TOKEN]'))
    return
  }
  if (data.startsWith('[ERROR]')) {
    finishStreaming()
    pushBlock('ai-error', strip(data, '[ERROR]').trim())
    connectionStatus.value = 'error'
    // 不立刻 close：服务端紧接着还会发 [DONE]，
    // 提前断开会让后端记一条「客户端提前关闭」的噪音日志。
    return
  }
}

function finishStreaming() {
  messages.value.forEach(message => { message.streaming = false })
}

function closeStream() {
  if (eventSource) {
    try { eventSource.close() } catch (e) { /* ignore */ }
    eventSource = null
  }
}

const sendMessage = (message) => {
  messages.value.push({
    content: message,
    isUser: true,
    type: 'user-question',
    time: Date.now()
  })

  closeStream()
  connectionStatus.value = 'connecting'
  meta.value = { model: '', tools: 0, max_steps: 0 }

  eventSource = chatWithEngine(engineKey.value, message, sessionId.value)
  eventSource.onmessage = (event) => handleEvent(event.data)
  eventSource.onerror = () => {
    // 服务端已发 [DONE] 时我们会主动 close，此时不应再报错
    if (!eventSource) return
    finishStreaming()
    connectionStatus.value = 'error'
    closeStream()
  }
}

async function loadSessionMessages(sid) {
  sessionId.value = sid
  messages.value = []
  meta.value = { model: '', tools: 0, max_steps: 0 }
  if (!sid) return
  try {
    const res = await getSessionMessages(sid)
    if (res.code === 0 && res.data) {
      for (const message of res.data) {
        messages.value.push({
          content: message.content,
          isUser: message.role === 'user',
          time: new Date(message.created_at || Date.now()).getTime(),
          type: message.role === 'user' ? 'user-question' : 'ai-final',
          streaming: false
        })
      }
    }
  } catch (e) { /* 历史加载失败不阻塞新对话 */ }
}

function showGreeting() {
  const greeting = GREETINGS[engineKey.value]
  if (!greeting) return
  const hints = greeting.hints.map(hint => `- ${hint}`).join('\n')
  pushBlock('ai-final', `${greeting.intro}\n\n**可以试试：**\n${hints}`)
}

async function startNewSession() {
  try {
    const res = await createSession(engine.value?.chatType || 'agent', '新对话')
    if (res.code === 0) {
      closeStream()
      router.push(`/engines/${engineKey.value}/${res.data.session_id}`)
    }
  } catch (e) { /* ignore */ }
}

function goBack() {
  closeStream()
  router.push(`/engines/${engineKey.value}`)
}

watch(() => route.params.sessionId, (sid) => {
  if (sid && sid !== sessionId.value) {
    loadSessionMessages(sid)
  }
})

// 在引擎之间切换（路由变化但组件复用）时重置页面状态
watch(engineKey, () => {
  closeStream()
  connectionStatus.value = 'disconnected'
  if (route.params.sessionId) {
    loadSessionMessages(route.params.sessionId)
  } else {
    messages.value = []
    showGreeting()
  }
})

onMounted(() => {
  if (route.params.sessionId) {
    loadSessionMessages(route.params.sessionId)
  } else {
    showGreeting()
  }
})

onBeforeUnmount(closeStream)
</script>

<style scoped>
.engine-chat-page {
  display: flex;
  flex-direction: column;
  height: 100vh;
  min-height: 620px;
  overflow: hidden;
  background: #fff;
}

.title-block {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.title-block .title {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.family-tag {
  flex: 0 0 auto;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 650;
  background: #f1f4f9;
  color: #5a6b83;
  border: 1px solid var(--line);
}
.family-tag.chain { color: #087f79; background: #e8f7f5; border-color: #b7e3dc; }
.family-tag.react { color: #155ecf; background: #eaf2ff; border-color: #c2d8f6; }
.family-tag.tool { color: #5b3fc4; background: #f1ecff; border-color: #d3c7f5; }
.family-tag.code { color: #b1560a; background: #fff2e4; border-color: #f2d3b0; }

.new-chat {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 8px 13px;
  color: var(--primary);
  background: #f2f7ff;
  border: 1px solid #d5e4fb;
  border-radius: 9px;
  cursor: pointer;
  font-size: 12.5px;
  font-weight: 650;
}
.new-chat:hover { background: #e9f2ff; border-color: #b9d3f7; }
.new-chat svg { width: 15px; height: 15px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; }

.engine-strip {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  min-height: 48px;
  padding: 6px clamp(16px, 2.4vw, 30px);
  background: #fbfcfe;
  border-bottom: 1px solid #eef2f8;
}

.run-meta {
  display: flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 6px;
  color: var(--subtle);
  font-size: 11.5px;
  white-space: nowrap;
}
.run-model { color: #3f5a7d; font-weight: 600; }

.content-wrapper {
  width: 100%;
  flex: 1;
  min-height: 0;
}
.chat-area {
  height: 100%;
  min-height: 0;
  margin: 0;
  padding: 0;
}

@media (max-width: 640px) {
  .engine-chat-page { min-height: 560px; }
  .engine-strip { flex-direction: column; align-items: flex-start; gap: 4px; padding: 8px 16px; }
  .run-meta { display: none; }
  .conversation-actions { display: flex; }
  .new-chat { padding: 7px 10px; font-size: 12px; }
}
</style>
