<script setup>
import { computed, onMounted, ref } from 'vue'
import { loadAllSessions } from '../workspace'
import SessionActions from '../components/SessionActions.vue'
import AppIcon from '../components/AppIcon.vue'
const sessions = ref([]), loading = ref(true), error = ref(''), keyword = ref('')
const filtered = computed(() => sessions.value.filter(item => (item.title || '').toLowerCase().includes(keyword.value.trim().toLowerCase())))
async function load() { loading.value = true; error.value = ''; try { const result = await loadAllSessions(); sessions.value = result.sessions; if (result.failed) error.value = '部分会话加载失败，请重试。' } catch (e) { error.value = e.message } finally { loading.value = false } }
onMounted(load)
</script>
<template><div class="page-content"><div class="page-heading"><div><p class="eyebrow">CONVERSATIONS</p><h1>全部对话</h1><p class="muted">历史 doc 与 agent 类型分别共享“论文 / Chain”和“问答 / ReAct”，无法从记录判断原入口。</p></div><router-link to="/chat/new" class="primary-button"><AppIcon name="plus" />新建对话</router-link></div><div class="list-toolbar"><label class="search-field"><AppIcon name="search" /><input v-model="keyword" placeholder="搜索会话标题" aria-label="搜索会话" /></label><span class="muted">{{ sessions.length }} 个会话</span></div><p v-if="error" class="error-banner" role="alert">{{ error }} <button class="text-button" @click="load">重试</button></p><div v-if="loading" class="state-panel">正在加载会话…</div><div v-else-if="!filtered.length && !error" class="state-panel"><h3>{{ keyword ? '没有匹配的会话' : '还没有对话记录' }}</h3></div><div class="session-grid"><article v-for="s in filtered" :key="s.session_id" class="session-tile"><router-link :to="s.path" class="session-tile-link"><AppIcon name="chat" /><h2>{{ s.title || '未命名对话' }}</h2><span class="history-tag">{{ s.label }}</span><p>{{ s.updated_at ? new Date(s.updated_at).toLocaleString('zh-CN') : '' }}</p></router-link><SessionActions :session-id="s.session_id" :title="s.title" base-path="/conversations" @changed="load" /></article></div></div></template>
