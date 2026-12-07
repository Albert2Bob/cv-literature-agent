<script setup>
import { onMounted, ref } from 'vue'
import { ENGINES } from '../engines'
import { listEngines } from '../api'
const props = defineProps({ modelValue: String, disabled: Boolean })
const emit = defineEmits(['update:modelValue', 'status'])
const engines = ref([]), loading = ref(true), error = ref(''), details = ref(false)
const descriptions = { chain: '直接回答；适合讲解和翻译。', react: '使用工具检索与推理；适合常规科研问答。', tool_calling: '结构化调用工具；适合多步骤任务。', code: '通过 Python 编排工具和计算；适合复杂分析。' }
async function load() {
 loading.value = true; error.value = ''; engines.value = []; emit('status', false)
 try { const res = await listEngines(); engines.value = res.data || []; emit('status', isAvailable(props.modelValue)) }
 catch (e) { error.value = e.message || '引擎状态获取失败' }
 finally { loading.value = false }
}
function entry(key) { return engines.value.find(item => item.key === key) }
function isAvailable(key) { return entry(key)?.available === true }
function change(event) { emit('update:modelValue', event.target.value); emit('status', isAvailable(event.target.value)) }
onMounted(load)
</script>
<template>
 <div class="engine-picker"><label>引擎 <select :value="modelValue" :disabled="loading || !!error || disabled" @change="change"><option v-for="item in ENGINES" :key="item.key" :value="item.key" :disabled="!isAvailable(item.key)">{{ item.shortName }}{{ loading ? '（检查中）' : isAvailable(item.key) ? '' : '（不可用）' }}</option></select></label><button type="button" class="text-button" @click="details = true">了解引擎</button><span v-if="loading" class="muted">正在检查引擎状态…</span><span v-else-if="error" class="error-text">{{ error }} <button type="button" class="text-button" @click="load">重试</button></span><span v-else-if="!isAvailable(modelValue)" class="error-text">{{ entry(modelValue)?.unavailable_reason || '当前引擎不可用，请选择其他引擎。' }}</span></div>
 <Teleport to="body"><div v-if="details" class="dialog-overlay" @click.self="details = false" @keydown.esc="details = false"><section class="dialog-card engine-info" role="dialog" aria-modal="true" aria-label="引擎介绍"><div class="section-heading"><h2>选择适合的引擎</h2><button class="icon-button" aria-label="关闭" @click="details = false">×</button></div><p class="muted">引擎决定任务的执行方式；可用状态由后端返回。</p><div v-for="item in ENGINES" :key="item.key" class="engine-info-row"><strong>{{ item.name }}</strong><p>{{ descriptions[item.key] }}</p><small>{{ loading ? '检查中' : error ? '状态未知' : isAvailable(item.key) ? '可用' : entry(item.key)?.unavailable_reason || '不可用' }}</small></div><button class="secondary-button" @click="details = false">关闭</button></section></div></Teleport>
</template>
