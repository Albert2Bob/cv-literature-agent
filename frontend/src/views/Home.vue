<script setup>
import { computed, onMounted, ref } from 'vue'
import { loadAllSessions } from '../workspace'
import StartConversation from '../components/StartConversation.vue'
import AppIcon from '../components/AppIcon.vue'
const recent = ref([]), loading = ref(true), error = ref('')
const guest = computed(() => { try { return JSON.parse(localStorage.getItem('user') || '{}').user_type === 'guest' } catch { return false } })
async function load() { loading.value = true; error.value = ''; try { const data = await loadAllSessions(); recent.value = data.sessions.slice(0, 6); if (data.failed) error.value = '部分会话未能加载，请重试。' } catch (e) { error.value = e.message } finally { loading.value = false } }
onMounted(load)
</script>
<template>
 <div class="page-content dashboard"><div class="page-heading"><div><p class="eyebrow">YOUR RESEARCH SPACE</p><h1>今天，想研究什么？</h1><p class="muted">从一个问题或一篇论文开始，让研究更进一步。</p></div><router-link v-if="!guest" class="secondary-button" to="/rag-documents"><AppIcon name="library" />管理知识库</router-link></div>
  <p v-if="guest" class="guest-notice">访客模式可使用基础问答和 PDF 精读；知识库、代码执行、MCP 与技能工具暂不开放。</p><StartConversation />
  <section class="recent-panel"><div class="section-heading"><div><h2>继续最近的研究</h2><p class="muted">最近的对话，随时接着聊。</p></div><router-link class="text-button" to="/conversations">查看全部 →</router-link></div><p v-if="error" class="error-banner" role="alert">{{ error }} <button class="text-button" @click="load">重试</button></p><div v-if="loading" class="state-panel">正在加载会话…</div><div v-else-if="!recent.length && !error" class="state-panel"><AppIcon name="chat" /><h3>还没有会话记录</h3><p>在上方输入问题，开启你的研究。</p></div><router-link v-for="item in recent" :key="item.session_id" :to="item.path" class="recent-row"><AppIcon name="chat" /><strong>{{ item.title || '未命名对话' }}</strong><span class="history-tag">{{ item.label }}</span><time>{{ item.updated_at ? new Date(item.updated_at).toLocaleDateString('zh-CN') : '' }}</time><AppIcon name="arrow" /></router-link></section>
 </div>
</template>
