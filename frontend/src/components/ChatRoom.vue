<script setup>
import { computed, nextTick, ref, watch } from 'vue'
import MarkdownRenderer from './MarkdownRenderer.vue'
import CodeBlock from './CodeBlock.vue'
import AppIcon from './AppIcon.vue'
import { groupMessages, shouldSendOnKey } from '../chatPresentation'
const props = defineProps({ messages: { type: Array, default: () => [] }, connectionStatus: String, enablePdfUpload: Boolean, compact: Boolean, aiType: String, disabled: Boolean })
const emit = defineEmits(['send-message', 'open-document', 'stop', 'retry'])
const input = ref(''), attachment = ref(null), fileInput = ref(null), fileError = ref(''), scroller = ref(null), textarea = ref(null), atBottom = ref(true), copyStatus = ref('')
const running = computed(() => props.connectionStatus === 'connecting')
const labels = { 'ai-think': '分析', 'ai-plan': '执行计划', 'ai-code': '代码动作', 'ai-step': '工具调用', 'ai-warn': '运行提示' }
const groups = computed(() => groupMessages(props.messages))
const expanded = ref({})
function trackScroll() { const el = scroller.value; if (el) atBottom.value = el.scrollHeight - el.scrollTop - el.clientHeight < 100 }
async function bottom(force = false) { if (!force && !atBottom.value) return; await nextTick(); if (scroller.value) scroller.value.scrollTop = scroller.value.scrollHeight; atBottom.value = true }
watch(() => props.messages.map(m => m.content).join(''), () => bottom())
watch(running, value => { if (value) { expanded.value = {}; bottom(true) } })
function resize() { if (textarea.value) { textarea.value.style.height = 'auto'; textarea.value.style.height = Math.min(textarea.value.scrollHeight, 180) + 'px' } }
function keydown(event) {
 if (shouldSendOnKey(event)) { event.preventDefault(); send() }
}
function send() {
 if (running.value || props.disabled) return
 const message = input.value.trim() || (attachment.value ? '请系统精读这篇论文，梳理核心方法、实验、结论与局限性。' : '')
 if (!message) return
 emit('send-message', message, attachment.value)
 input.value = ''; attachment.value = null; if (fileInput.value) fileInput.value.value = ''
 nextTick(resize); bottom(true)
}
function choose(event) {
 const file = event.target.files?.[0]; attachment.value = null; fileError.value = ''
 if (!file) return
 if (!/\.pdf$/i.test(file.name)) fileError.value = '请选择 PDF 文件'
 else if (file.size > 30 * 1024 * 1024) fileError.value = 'PDF 不能超过 30 MB'
 else attachment.value = { file, name: file.name, size: file.size }
 event.target.value = ''
}
async function copy(text) { try { await navigator.clipboard.writeText(text); copyStatus.value = '已复制' } catch { copyStatus.value = '复制失败，请手动选择文本复制' } }
</script>
<template>
 <div class="research-chat">
  <div ref="scroller" class="message-scroll" @scroll.passive="trackScroll">
   <div class="message-column">
    <div v-if="!messages.length" class="chat-welcome"><span class="welcome-mark"><AppIcon :name="enablePdfUpload ? 'paper' : 'engine'" /></span><p class="eyebrow">READY WHEN YOU ARE</p><h2>{{ enablePdfUpload ? '一起读懂下一篇论文。' : '今天，想探索什么？' }}</h2><p>{{ enablePdfUpload ? '上传 PDF，或粘贴需要理解的论文片段。' : '提出研究问题，查看分析过程与最终回答。' }}</p><div class="prompt-suggestions"><button v-for="hint in (enablePdfUpload ? ['梳理论文的核心贡献', '解释方法与实验设计'] : ['比较目标检测方法的优缺点', '如何设计有效的消融实验？'])" :key="hint" @click="input = hint; textarea?.focus()">{{ hint }} <span>↗</span></button></div></div>
    <article v-for="(group, i) in groups" :key="i" class="conversation-turn">
     <div v-if="group.user" class="user-question"><div>{{ group.user.content }}</div><button v-if="group.user.attachment" class="attachment-chip" @click="emit('open-document', group.user.attachment)"><AppIcon name="paper" />{{ group.user.attachment.name }}</button></div>
     <details v-if="group.process.length" class="execution-group" :open="expanded[i] ?? (running && i === groups.length - 1)">
      <summary @click.prevent="expanded[i] = !(expanded[i] ?? (running && i === groups.length - 1))"><span class="process-indicator" :class="{ live: running && i === groups.length - 1 }"></span>{{ running && i === groups.length - 1 ? '正在执行' : '执行过程' }}<span>{{ group.process.length }} 条记录</span><span class="expand-hint">展开 / 收起</span></summary>
      <div class="execution-records"><section v-for="(step, j) in group.process" :key="j" class="execution-step" :class="{ warning: step.type === 'ai-warn' }"><strong>{{ labels[step.type] }}</strong><CodeBlock v-if="step.type === 'ai-code'" :code="step.content" /><MarkdownRenderer v-else :content="step.content" /></section></div>
     </details>
     <section v-for="(answer, j) in group.answers" :key="j" class="answer-block" :class="{ 'answer-error': answer.type === 'ai-error' }"><div class="answer-heading"><span class="mini-brand">CV</span><strong>{{ answer.type === 'ai-error' ? '未能完成' : '研究助手' }}</strong></div><MarkdownRenderer :content="answer.content" /><button v-if="answer.content && answer.type !== 'ai-error'" class="text-button copy-answer" @click="copy(answer.content)">复制回答</button></section>
    </article>
    <p v-if="running" class="running-status" role="status"><span class="process-indicator live"></span>{{ enablePdfUpload ? '正在处理请求并生成回答…' : '任务进行中，新的结果会显示在这里…' }}</p>
   </div>
  </div>
  <button v-if="!atBottom" class="latest-button" @click="bottom(true)">↓ 回到最新</button>
  <div class="composer-wrap">
   <div v-if="connectionStatus === 'error'" class="error-banner" role="alert">请求未完成，问题已保留。<button class="text-button" @click="emit('retry')" :disabled="disabled">重试上一问题</button></div>
   <p v-if="connectionStatus === 'stopped'" class="composer-note">已停止接收；后端任务可能仍在运行。</p>
   <p v-if="copyStatus" class="composer-note" role="status">{{ copyStatus }}</p>
   <p v-if="fileError" class="error-text" role="alert">{{ fileError }}</p>
   <div class="composer-box">
    <div v-if="attachment" class="selected-file"><AppIcon name="paper" /><span>{{ attachment.name }} · {{ (attachment.size / 1024 / 1024).toFixed(1) }} MB · 已选择</span><button class="icon-button" aria-label="移除文件" @click="attachment = null"><AppIcon name="close" /></button></div>
    <textarea ref="textarea" v-model="input" rows="2" :disabled="disabled" :placeholder="enablePdfUpload ? '提出精读需求，或上传一篇 PDF…' : '输入研究问题…'" aria-label="消息输入框" @keydown="keydown" @input="resize"></textarea>
    <div class="composer-toolbar"><div class="composer-tools"><template v-if="enablePdfUpload"><input ref="fileInput" type="file" accept=".pdf,application/pdf" hidden @change="choose" /><button class="text-button" :disabled="running || disabled" @click="fileInput?.click()"><AppIcon name="paper" />上传 PDF</button></template><span class="keyboard-hint">Enter 发送 · Shift + Enter 换行</span></div><button v-if="running" class="secondary-button" @click="emit('stop')">停止接收</button><button v-else class="primary-button" :disabled="disabled || (!input.trim() && !attachment)" @click="send">发送 <AppIcon name="arrow" /></button></div>
   </div>
   <p class="composer-disclaimer">AI 回答可能存在偏差，关键结论请结合原文核实。</p>
  </div>
 </div>
</template>
