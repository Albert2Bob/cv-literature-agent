<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { listSessions, createSession } from '../api'
import { getEngine } from '../engines'
import { persistedSelection, pathForSession } from '../workspace'
import EngineSwitcher from '../components/EngineSwitcher.vue'
import SessionActions from '../components/SessionActions.vue'
import AppIcon from '../components/AppIcon.vue'
const route = useRoute(), router = useRouter()
const sessions = ref([]), loading = ref(true), error = ref(''), busy = ref(false), keyword = ref('')
const engine = computed(() => getEngine(route.params.engine))
const paper = computed(() => route.meta.sessionKind === 'paper')
const kind = computed(() => engine.value?.chatType || (paper.value ? 'doc' : 'agent'))
const base = computed(() => engine.value ? '/engines/' + engine.value.key : paper.value ? '/paper-reader' : '/cv-agent')
const title = computed(() => engine.value?.name || (paper.value ? '论文精读' : '科研问答'))
const filtered = computed(() => sessions.value.filter(s => (s.title || '').toLowerCase().includes(keyword.value.toLowerCase())))
async function load() { loading.value = true; error.value = ''; try { const res = await listSessions(kind.value); sessions.value = res.data || [] } catch(e) { error.value = e.message || '会话加载失败' } finally { loading.value = false } }
async function start() { if (busy.value) return; busy.value = true; try { const metadata = { task_mode: paper.value ? 'paper' : 'research', engine: engine.value?.key || (paper.value ? 'chain' : 'react') }; const res = await createSession(kind.value, '新对话', metadata); router.push(base.value + '/' + res.data.session_id) } catch(e) { error.value = e.message } finally { busy.value = false } }
onMounted(load)
</script>
<template><div class="page-content"><div class="page-heading"><div><p class="eyebrow">CONVERSATIONS</p><h1>{{ title }}</h1><p class="muted">{{ paper ? '阅读论文、理解方法，积累你的研究思路。' : '从问题出发，在对话中推进研究。' }}</p></div><button class="primary-button" :disabled="busy" @click="start"><AppIcon name="plus" />新建对话</button></div><EngineSwitcher v-if="engine" :current="engine.key" label="切换引擎" /><div class="list-toolbar"><label class="search-field"><AppIcon name="search" /><input v-model="keyword" placeholder="搜索会话标题" aria-label="搜索会话" /></label><span class="muted">{{ sessions.length }} 个会话</span></div><p v-if="error" class="error-banner" role="alert">{{ error }} <button class="text-button" @click="load">重试</button></p><div v-if="loading" class="state-panel">正在加载会话…</div><div v-else-if="!filtered.length && !error" class="state-panel"><AppIcon name="chat" /><h3>{{ keyword ? '没有匹配的会话' : '开始一次新的探索' }}</h3><p>{{ keyword ? '试试其他关键词。' : '点击「新建对话」，输入你的问题。' }}</p></div><div class="session-grid"><article v-for="s in filtered" :key="s.session_id" class="session-tile"><router-link :to="persistedSelection(s) ? pathForSession(s) : base + '/' + s.session_id" class="session-tile-link"><AppIcon :name="paper ? 'paper' : 'chat'" /><h2>{{ s.title || '未命名对话' }}</h2><p>{{ s.updated_at ? new Date(s.updated_at).toLocaleString('zh-CN') : '' }}</p></router-link><SessionActions :session-id="s.session_id" :title="s.title" :base-path="base" @changed="load" /></article></div></div></template>
