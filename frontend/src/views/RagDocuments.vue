<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import { listRagDocuments, getRagDocument, getRagDocumentChunks, createRagDocument, deleteRagDocument, refreshRagDocument, getRagStatus } from '../api'
import ImportDialog from '../components/ImportDialog.vue'
import MarkdownRenderer from '../components/MarkdownRenderer.vue'
import AppIcon from '../components/AppIcon.vue'
const documents = ref([]), loading = ref(true), loadError = ref(''), notice = ref(''), keyword = ref(''), importing = ref(false), busy = ref(false), indexStatus = ref(null), statusError = ref('')
const viewer = reactive({ open: false, loading: false, tab: 'document', doc: null, content: '', chunks: [], parseMeta: {}, error: '' })
const editor = reactive({ open: false, name: '', title: '', content: '', error: '' })
const pendingDelete = ref(null), deleteError = ref('')
const filtered = computed(() => documents.value.filter(d => ((d.title || '') + d.name).toLowerCase().includes(keyword.value.toLowerCase())))
const chunks = computed(() => documents.value.reduce((n,d) => n + Number(d.chunk_count || 0), 0))
let viewRequest = 0
async function loadStatus() { statusError.value = ''; indexStatus.value = null; try { const res = await getRagStatus(); indexStatus.value = res.data } catch(e) { statusError.value = e.message } }
async function load() {
 loading.value = true; loadError.value = ''
 try { const res = await listRagDocuments(); documents.value = res.data?.items || res.data || [] }
 catch(e) { documents.value = []; loadError.value = e.message }
 finally { loading.value = false }
 loadStatus()
}
async function open(doc, tab = 'document') {
 const id = ++viewRequest
 Object.assign(viewer, { open: true, loading: true, tab, doc, content: '', chunks: [], parseMeta: {}, error: '' })
 const results = await Promise.allSettled([getRagDocument(doc.name), getRagDocumentChunks(doc.name)])
 if (id !== viewRequest) return
 if (results[0].status === 'fulfilled') { const data = results[0].value.data; viewer.content = data.content || ''; viewer.parseMeta = data.parse_meta || {}; viewer.doc = { ...doc, ...data } }
 if (results[1].status === 'fulfilled') viewer.chunks = results[1].value.data?.items || []
 if (results.some(r => r.status === 'rejected')) viewer.error = '部分内容加载失败，请重试。'
 viewer.loading = false
}
function closeViewer() { viewRequest++; viewer.open = false }
async function refresh() {
 if (busy.value || !viewer.doc) return
 busy.value = true; viewer.error = ''
 try { const res = await refreshRagDocument(viewer.doc.name); notice.value = res.msg || '索引已更新'; await open(viewer.doc, viewer.tab); await load() }
 catch(e) { viewer.error = e.message } finally { busy.value = false }
}
function newDocument() { Object.assign(editor, { open: true, name: '', title: '', content: '', error: '' }) }
async function save() {
 if (busy.value) return
 if (!editor.name.trim() || !editor.title.trim() || !editor.content.trim()) { editor.error = '请完整填写文档名称、标题和正文'; return }
 if (loadError.value || loading.value) { editor.error = '请先成功加载知识库，确认文件名没有重复。'; return }
 const name = /\.[a-z0-9]+$/i.test(editor.name.trim()) ? editor.name.trim() : editor.name.trim() + '.md'
 if (documents.value.some(doc => doc.name.toLowerCase() === name.toLowerCase())) { editor.error = '已存在同名文档。为避免覆盖现有内容，请使用其他文件名。'; return }
 busy.value = true; editor.error = ''
 try { const result = await createRagDocument({ name, title: editor.title.trim(), content: editor.content }); editor.open = false; notice.value = result.msg || '文档已创建'; await load() }
 catch(e) { editor.error = e.message } finally { busy.value = false }
}
async function remove() {
 if (busy.value || !pendingDelete.value) return
 busy.value = true; deleteError.value = ''
 try { await deleteRagDocument(pendingDelete.value.name); pendingDelete.value = null; notice.value = '文档已删除'; await load() }
 catch(e) { deleteError.value = e.message } finally { busy.value = false }
}
function size(bytes) { return !bytes ? '—' : bytes < 1048576 ? (bytes / 1024).toFixed(1) + ' KB' : (bytes / 1048576).toFixed(1) + ' MB' }
function date(value) { return value ? new Date(value).toLocaleString('zh-CN') : '—' }
onMounted(load)
</script>
<template>
 <div class="page-content knowledge-page">
  <div class="page-heading"><div><p class="eyebrow">KNOWLEDGE LIBRARY</p><h1>让知识成为研究的积累。</h1><p class="muted">管理文档、查看检索片段，保持知识库索引同步。</p></div><div class="session-actions"><button class="secondary-button" @click="newDocument">新建文档</button><button class="primary-button" @click="importing = true"><AppIcon name="plus" />导入文件</button></div></div>
  <div class="knowledge-overview"><div><strong>{{ loading || loadError ? '—' : documents.length }}</strong><span>知识库文档</span></div><div><strong>{{ loading || loadError ? '—' : chunks }}</strong><span>检索片段</span></div><div class="index-summary"><span class="status-pill" :class="{ good: indexStatus?.consistent, bad: indexStatus && !indexStatus.consistent }">{{ indexStatus ? (indexStatus.consistent ? '索引一致' : '索引待检查') : statusError ? '索引状态获取失败' : '检查索引中…' }}</span><small v-if="indexStatus && !indexStatus.consistent">缺失向量 {{ indexStatus.missing_embeddings }} · 请查看并刷新相关文档</small><button v-if="statusError" class="text-button" @click="loadStatus">重试状态查询</button></div></div>
  <div class="list-toolbar"><label class="search-field"><AppIcon name="search" /><input v-model="keyword" placeholder="搜索文档名称或标题" aria-label="搜索文档" /></label><button class="text-button" @click="load">刷新列表</button></div>
  <p v-if="notice" class="success-banner" role="status">{{ notice }}<button class="text-button" @click="notice = ''">关闭</button></p>
  <p v-if="loadError" class="error-banner" role="alert">{{ loadError }} <button class="text-button" @click="load">重新加载</button></p>
  <div v-if="loading" class="state-panel">正在加载知识库…</div>
  <div v-else-if="!filtered.length && !loadError" class="state-panel"><AppIcon name="library" /><h3>{{ keyword ? '没有匹配的文档' : '知识库还没有文档' }}</h3><p>{{ keyword ? '更换关键词后再试试。' : '导入 PDF、Word、Excel 或 Markdown，积累你的研究资料。' }}</p><button v-if="!keyword" class="secondary-button" @click="importing = true">导入第一份文档</button></div>
  <div v-else-if="!loadError" class="knowledge-table-wrap"><table class="knowledge-table"><thead><tr><th>文档</th><th>格式</th><th>大小</th><th>片段</th><th>更新时间</th><th>操作</th></tr></thead><tbody><tr v-for="doc in filtered" :key="doc.name"><td><button class="document-name" @click="open(doc)"><AppIcon name="paper" /><span><strong>{{ doc.title || doc.name }}</strong><small>{{ doc.name }}</small><small v-if="doc.parse_meta?.warnings?.length" class="error-text">有解析提示</small></span></button></td><td><span class="format-tag">{{ (doc.extension || doc.name.split('.').pop()).toUpperCase() }}</span></td><td>{{ size(doc.size) }}</td><td>{{ doc.chunk_count ?? '—' }}</td><td>{{ date(doc.updated_at) }}</td><td><div class="row-actions"><button class="text-button" @click="open(doc, 'chunks')">切片</button><button class="text-button" @click="pendingDelete = doc; deleteError = ''">删除</button></div></td></tr></tbody></table></div>
 </div>
 <Teleport to="body">
  <div v-if="viewer.open" class="drawer-overlay" @click.self="!busy && closeViewer()" @keydown.esc="!busy && closeViewer()"><section class="document-drawer" role="dialog" aria-modal="true" aria-label="文档详情"><header class="drawer-header"><div><p class="eyebrow">DOCUMENT DETAILS</p><h2>{{ viewer.doc?.title || viewer.doc?.name }}</h2><p class="muted">{{ viewer.doc?.name }}</p></div><button class="icon-button" :disabled="busy" aria-label="关闭详情" @click="closeViewer"><AppIcon name="close" /></button></header><div class="drawer-tabs"><button v-for="tab in [{ key: 'document', title: '正文' }, { key: 'chunks', title: '切片' }, { key: 'meta', title: '解析信息' }]" :key="tab.key" :class="{ active: viewer.tab === tab.key }" @click="viewer.tab = tab.key">{{ tab.title }}</button></div><div class="drawer-content"><p v-if="viewer.error" class="error-banner" role="alert">{{ viewer.error }} <button class="text-button" :disabled="busy" @click="open(viewer.doc, viewer.tab)">重试</button></p><div v-if="viewer.loading" class="state-panel">正在读取内容…</div><template v-else><div v-if="viewer.tab === 'document'"><MarkdownRenderer v-if="viewer.content" :content="viewer.content" /><p v-else class="muted">暂无可显示的正文</p></div><div v-else-if="viewer.tab === 'chunks'"><p class="muted">{{ viewer.chunks.length }} 个检索片段</p><article v-for="chunk in viewer.chunks" :key="chunk.id" class="knowledge-chunk"><div class="section-heading"><strong>切片 {{ chunk.index + 1 }}</strong><small>{{ chunk.length }} 字符</small></div><MarkdownRenderer :content="chunk.content" /><p v-if="chunk.section || chunk.source" class="muted">{{ chunk.section }} · {{ chunk.source }}</p></article><p v-if="!viewer.chunks.length" class="muted">暂无切片</p></div><div v-else><dl class="parse-details"><dt>解析器</dt><dd>{{ viewer.doc?.parser || '未提供' }}</dd><dt>解析器版本</dt><dd>{{ viewer.doc?.parser_version || '未提供' }}</dd><dt>更新时间</dt><dd>{{ date(viewer.doc?.updated_at) }}</dd></dl><h3>解析提示</h3><p v-for="warning in viewer.parseMeta.warnings || []" :key="warning" class="warning-banner">{{ warning }}</p><p v-if="!viewer.parseMeta.warnings?.length" class="muted">接口未返回解析警告。</p></div></template></div><footer class="drawer-footer"><span class="muted">索引将根据保存的正文重新生成。</span><button class="secondary-button" :disabled="busy || viewer.loading" @click="refresh">{{ busy ? '正在刷新…' : '刷新本文索引' }}</button></footer></section></div>
  <div v-if="editor.open" class="dialog-overlay" @click.self="!busy && (editor.open = false)" @keydown.esc="!busy && (editor.open = false)"><form class="dialog-card document-editor" role="dialog" aria-modal="true" aria-label="新建文档" @submit.prevent="save"><h2>新建知识文档</h2><p class="muted">保存 Markdown 正文并建立检索索引。</p><label>文件名称<input v-model="editor.name" placeholder="例如：transformer-notes.md" required /></label><label>文档标题<input v-model="editor.title" placeholder="请输入标题" required /></label><label>Markdown 正文<textarea v-model="editor.content" rows="10" placeholder="# 研究笔记" required /></label><p v-if="editor.error" class="error-banner" role="alert">{{ editor.error }}</p><div class="dialog-actions"><button type="button" class="secondary-button" :disabled="busy" @click="editor.open = false">取消</button><button class="primary-button" :disabled="busy">{{ busy ? '保存中…' : '保存文档' }}</button></div></form></div>
  <div v-if="pendingDelete" class="dialog-overlay"><form class="dialog-card" role="dialog" aria-modal="true" aria-label="删除文档" @submit.prevent="remove"><h2>删除这个文档？</h2><p class="muted">“{{ pendingDelete.title || pendingDelete.name }}”及其索引将被移除，此操作无法撤销。</p><p v-if="deleteError" class="error-banner" role="alert">{{ deleteError }}</p><div class="dialog-actions"><button type="button" class="secondary-button" :disabled="busy" @click="pendingDelete = null">取消</button><button class="primary-button danger" :disabled="busy">{{ busy ? '删除中…' : '确认删除' }}</button></div></form></div>
 </Teleport>
 <ImportDialog v-model="importing" @imported="load" />
</template>
