<script setup>
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { logout } from '../api'
import { loadAllSessions } from '../workspace'
import AppIcon from './AppIcon.vue'
const route = useRoute(), router = useRouter(), opened = ref(false), recent = ref([]), error = ref(''), loading = ref(true)
const user = computed(() => { try { return JSON.parse(localStorage.getItem('user') || '{}') } catch { return {} } })
const guest = computed(() => user.value.user_type === 'guest')
// RAG 关闭时（后端 RAG_ENABLED=0）隐藏「知识库」入口，避免点进去整页报错。
// 构建时用 VITE_RAG_ENABLED=0 生效，默认开启。
const ragEnabled = import.meta.env.VITE_RAG_ENABLED !== '0'
let generation = 0
async function load() {
 const id = ++generation; loading.value = true
 try { const result = await loadAllSessions(); if (id === generation) { recent.value = result.sessions; error.value = result.failed ? '部分会话加载失败' : '' } }
 catch { if (id === generation) error.value = '会话加载失败' }
 finally { if (id === generation) loading.value = false }
}
async function signOut() { try { await logout() } catch {} finally { localStorage.removeItem('token'); localStorage.removeItem('user'); router.replace('/login') } }
async function switchAccount() { if (window.confirm('访客对话不会自动转移到正式账号，确定继续吗？')) await signOut() }
watch(() => route.fullPath, () => { opened.value = false; load() })
onMounted(() => { load(); window.addEventListener('sessions-changed', load) })
onBeforeUnmount(() => { generation++; window.removeEventListener('sessions-changed', load) })
</script>
<template>
 <div class="workspace">
  <div class="mobile-bar"><button class="icon-button" aria-label="打开导航" @click="opened = true"><AppIcon name="menu" /></button><strong>CV Research</strong></div>
  <div v-if="opened" class="sidebar-scrim" @click="opened = false"></div>
  <aside class="workspace-sidebar" :class="{ opened }">
   <router-link to="/" class="workspace-brand"><span class="brand-symbol">CV</span><div><strong>CV Research</strong><small>你的科研工作空间</small></div></router-link>
   <router-link class="primary-button sidebar-create" to="/chat/new"><AppIcon name="plus" />新建对话</router-link>
   <nav aria-label="主导航"><router-link to="/" class="nav-item" :class="{ active: route.path === '/' }"><AppIcon name="home" />工作台</router-link><router-link v-if="!guest && ragEnabled" to="/rag-documents" class="nav-item" :class="{ active: route.path.startsWith('/rag-documents') }"><AppIcon name="library" />知识库</router-link><button v-else-if="guest" class="nav-item guest-nav" @click="switchAccount"><AppIcon name="library" />登录后使用知识库</button></nav>
   <div class="recent-heading">最近对话<button class="text-button" @click="load" aria-label="刷新会话">刷新</button></div>
   <div class="sidebar-history"><p v-if="error" class="sidebar-error" role="alert">{{ error }} <button class="text-button" @click="load">重试</button></p><router-link v-for="s in recent.slice(0, 15)" :key="s.session_id" :to="s.path" class="history-link" :class="{ selected: route.params.sessionId === s.session_id }" :title="`${s.title} · ${s.label}`"><AppIcon name="chat" /><span class="history-label"><span>{{ s.title || '未命名对话' }}</span><small>{{ s.label }}</small></span></router-link><p v-if="!loading && !error && !recent.length" class="sidebar-empty">从一个问题开始新的探索</p><router-link to="/conversations" class="history-link all-history">查看全部对话 →</router-link></div>
   <div v-if="guest" class="guest-sidebar"><span>访客体验中 · 对话临时保留</span><button class="text-button" @click="switchAccount">登录 / 注册</button></div><div class="sidebar-user"><span class="user-monogram">{{ (user.nickname || '研究者').slice(0, 1) }}</span><div><strong>{{ user.nickname || '研究者' }}</strong><small>{{ guest ? '访客体验' : '科研工作台' }}</small></div><button class="icon-button" :title="guest ? '退出体验' : '退出登录'" :aria-label="guest ? '退出体验' : '退出登录'" @click="signOut"><AppIcon name="logout" /></button></div>
  </aside>
  <main class="workspace-main"><slot /></main>
 </div>
</template>
