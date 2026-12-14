<script setup>
import { ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { createSession } from '../api'
import { selectionFor, stageMessage } from '../workspace'
import { shouldSendOnKey } from '../chatPresentation'
import EnginePicker from './EnginePicker.vue'
import AppIcon from './AppIcon.vue'
const props = defineProps({ initialMode: { type: String, default: 'research' } })
const router = useRouter(), mode = ref(props.initialMode === 'paper' ? 'paper' : 'research'), engine = ref(mode.value === 'paper' ? 'chain' : 'react')
const message = ref(''), attachment = ref(null), fileInput = ref(null), error = ref(''), busy = ref(false), available = ref(false)
watch(mode, next => { engine.value = next === 'paper' ? 'chain' : 'react'; attachment.value = null; available.value = false; error.value = '' })
function choose(event) {
 const file = event.target.files?.[0]; event.target.value = ''; attachment.value = null; error.value = ''
 if (!file) return
 if (!/\.pdf$/i.test(file.name)) error.value = '请选择 PDF 文件'
 else if (file.size > 30 * 1024 * 1024) error.value = 'PDF 不能超过 30 MB'
 else attachment.value = { file, name: file.name, size: file.size }
}
async function start() {
 if (busy.value || !available.value) return
 const text = message.value.trim() || (attachment.value ? '请系统精读这篇论文，梳理核心方法、实验、结论与局限性。' : '')
 if (!text) { error.value = '请输入问题或选择 PDF。'; return }
 busy.value = true; error.value = ''
 try {
  const selection = selectionFor(mode.value, engine.value)
  const res = await createSession(selection.type, '新对话', { task_mode: mode.value, engine: engine.value })
  const sid = res.data.session_id
  stageMessage(sid, text, attachment.value)
  await router.push(`${selection.base}/${encodeURIComponent(sid)}`)
  window.dispatchEvent(new Event('sessions-changed'))
 } catch (e) { error.value = e.message || '创建对话失败，请重试。' }
 finally { busy.value = false }
}
function keydown(event) { if (shouldSendOnKey(event)) { event.preventDefault(); start() } }
</script>
<template>
 <section class="start-conversation" aria-label="开始新对话">
  <div class="start-tabs" role="group" aria-label="任务模式"><button type="button" :class="{ active: mode === 'research' }" @click="mode = 'research'">科研问答</button><button type="button" :class="{ active: mode === 'paper' }" @click="mode = 'paper'">论文精读</button></div>
  <div class="start-composer"><textarea v-model="message" rows="3" :disabled="busy" :placeholder="mode === 'paper' ? '输入精读需求，或选择 PDF 开始…' : '输入你的研究问题…'" aria-label="新对话问题" @keydown="keydown"></textarea>
   <div v-if="attachment" class="selected-file"><AppIcon name="paper" /><span>{{ attachment.name }} · {{ (attachment.size / 1024 / 1024).toFixed(1) }} MB</span><button class="icon-button" aria-label="移除文件" @click="attachment = null"><AppIcon name="close" /></button></div>
   <div class="start-controls"><div><EnginePicker :key="mode" v-model="engine" :disabled="busy || mode === 'paper'" @status="available = $event" /><p v-if="mode === 'paper'" class="muted mode-note">PDF 精读目前使用 Chain；其他引擎可在科研问答中选择。</p></div><button class="primary-button" :disabled="busy || !available || (!message.trim() && !attachment)" @click="start">{{ busy ? '创建中…' : '开始对话' }} <AppIcon name="arrow" /></button></div>
   <div v-if="mode === 'paper'" class="start-file"><input ref="fileInput" type="file" accept=".pdf,application/pdf" hidden @change="choose" /><button class="text-button" :disabled="busy" @click="fileInput?.click()"><AppIcon name="paper" />选择 PDF</button><span class="muted">最大 30 MB</span></div>
  </div><p v-if="error" class="error-banner" role="alert">{{ error }}</p>
 </section>
</template>
