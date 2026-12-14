<script setup>
import { ref } from 'vue'
import { useRouter } from 'vue-router'
import { renameSession, deleteSession } from '../api'
const props = defineProps({ sessionId: String, basePath: String, title: { type: String, default: '' }, disabled: Boolean })
const emit = defineEmits(['changed'])
const router = useRouter(), mode = ref(''), value = ref(''), error = ref(''), busy = ref(false)
function open(next) { mode.value = next; value.value = props.title; error.value = '' }
async function submit() {
 if (busy.value || (mode.value === 'rename' && !value.value.trim())) return
 busy.value = true; error.value = ''
 try {
  if (mode.value === 'rename') await renameSession(props.sessionId, value.value.trim())
  else await deleteSession(props.sessionId)
  window.dispatchEvent(new Event('sessions-changed')); emit('changed', value.value)
  if (mode.value === 'delete') router.push(props.basePath)
  mode.value = ''
 } catch (e) { error.value = e.message || '操作失败，请重试' } finally { busy.value = false }
}
</script>
<template>
 <div class="session-actions"><button class="secondary-button" :disabled="disabled" @click="open('rename')">重命名</button><button class="text-button" :disabled="disabled" @click="open('delete')">删除</button></div>
 <Teleport to="body"><div v-if="mode" class="dialog-overlay" @click.self="!busy && (mode = '')" @keydown.esc="!busy && (mode = '')"><form class="dialog-card" role="dialog" aria-modal="true" :aria-label="mode === 'rename' ? '重命名会话' : '删除会话'" @submit.prevent="submit"><h2>{{ mode === 'rename' ? '重命名会话' : '删除会话？' }}</h2><p class="muted">{{ mode === 'rename' ? '使用一个容易辨认的标题。' : '会话与消息将被删除，此操作无法撤销。' }}</p><input v-if="mode === 'rename'" v-model="value" autofocus maxlength="200" placeholder="输入会话标题" required /><p v-if="error" class="error-banner" role="alert">{{ error }}</p><div class="dialog-actions"><button type="button" class="secondary-button" :disabled="busy" @click="mode = ''">取消</button><button class="primary-button" :class="{ danger: mode === 'delete' }" :disabled="busy">{{ busy ? '处理中…' : '确认' }}</button></div></form></div></Teleport>
</template>
