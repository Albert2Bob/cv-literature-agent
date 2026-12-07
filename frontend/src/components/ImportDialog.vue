<template>
  <div v-if="modelValue" class="import-backdrop" @click.self="close">
    <section class="import-modal" role="dialog" aria-modal="true" aria-label="导入文档">
      <header class="import-header">
        <div>
          <h2>导入文档</h2>
          <p>支持 PDF / Word / Excel / Markdown，单文件不超过 {{ maxSizeMb }}MB，一次最多 {{ maxFiles }} 个。导入同名文件会更新现有文档及索引，请核对文件名。</p>
        </div>
        <button type="button" class="close-button" aria-label="关闭" :disabled="importing" @click="close">×</button>
      </header>

      <div
        class="drop-zone"
        :class="{ dragging, disabled: importing }"
        role="button"
        tabindex="0"
        @click="pickFiles"
        @keydown.enter.prevent="pickFiles"
        @keydown.space.prevent="pickFiles"
        @dragover.prevent="onDragOver"
        @dragleave.prevent="dragging = false"
        @drop.prevent="onDrop"
      >
        <input ref="fileInput" type="file" multiple :accept="accept" @change="onPick" />
        <span class="drop-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24"><path d="M12 16V4M7 9l5-5 5 5M5 20h14"/></svg>
        </span>
        <strong>拖拽文件到这里，或点击选择</strong>
        <span class="drop-hint">{{ availableHint }}</span>
      </div>

      <div v-if="notice" class="import-notice" :class="notice.type">{{ notice.text }}</div>

      <div v-if="files.length" class="file-list">
        <article v-for="item in files" :key="item.id" class="file-row" :class="item.status">
          <span class="file-badge">{{ item.ext.toUpperCase() }}</span>
          <div class="file-main">
            <div class="file-title">
              <strong :title="item.name">{{ item.name }}</strong>
              <span>{{ formatSize(item.size) }}</span>
            </div>
            <div class="file-status">
              <span class="status-dot"></span>
              <span>{{ statusLabel(item) }}</span>
            </div>
            <p v-if="item.error" class="file-error">{{ item.error }}</p>
            <p v-for="warning in item.warnings.slice(0, 3)" :key="warning" class="file-warning">{{ warning }}</p>
          </div>
          <div class="file-actions">
            <button
              v-if="item.status === 'failed' && !importing"
              type="button"
              class="text-button"
              @click="retry(item)"
            >重试</button>
            <button
              v-if="!importing && item.status !== 'success'"
              type="button"
              class="text-button danger"
              @click="removeFile(item)"
            >移除</button>
          </div>
        </article>
      </div>

      <div v-else class="empty-files">
        还没有选择文件。支持多选，导入时会按顺序逐个解析并写入知识库。
      </div>

      <footer class="import-footer">
        <div class="summary">
          <span v-if="files.length">共 {{ files.length }} 个 · 成功 {{ successCount }} · 失败 {{ failedCount }}</span>
          <span v-else>单文件上限 {{ maxSizeMb }}MB</span>
        </div>
        <div class="footer-actions">
          <button type="button" class="secondary-button" :disabled="importing" @click="close">取消</button>
          <button
            type="button"
            class="primary-button"
            :disabled="importing || (!canStart && !allDone)"
            @click="allDone ? close() : startImport()"
          >
            {{ importing ? '导入中…' : (allDone ? '完成' : '开始导入') }}
          </button>
        </div>
      </footer>
    </section>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { listRagFormats, uploadRagDocument } from '../api'

const props = defineProps({
  modelValue: { type: Boolean, default: false },
})

const emit = defineEmits(['update:modelValue', 'imported'])

const FALLBACK_EXTS = ['pdf', 'docx', 'doc', 'xlsx', 'xlsm', 'xls', 'md', 'markdown', 'txt']
const FALLBACK_ACCEPT = '.pdf,.docx,.doc,.xlsx,.xlsm,.xls,.md,.markdown,.txt'
const DEFAULT_MAX_SIZE = 20 * 1024 * 1024
const DEFAULT_MAX_FILES = 10

const fileInput = ref(null)
const formats = ref([])
const maxSize = ref(DEFAULT_MAX_SIZE)
const maxFiles = ref(DEFAULT_MAX_FILES)
const files = ref([])
const importing = ref(false)
const dragging = ref(false)
const notice = ref(null)
let uid = 0

const accept = computed(() => {
  if (!formats.value.length) return FALLBACK_ACCEPT
  const exts = formats.value.map(item => item.ext)
  if (!exts.includes('markdown')) exts.push('markdown')
  return exts.map(ext => `.${ext}`).join(',')
})

const availableHint = computed(() => {
  const exts = formats.value.length ? formats.value.map(item => item.ext.toUpperCase()) : ['PDF', 'WORD', 'EXCEL', 'MD']
  return `支持 ${exts.join(' / ')}；扫描版 PDF 暂不支持 OCR`
})

const maxSizeMb = computed(() => Math.round(maxSize.value / 1024 / 1024))

const pendingCount = computed(() => files.value.filter(item => ['pending', 'failed'].includes(item.status)).length)
const successCount = computed(() => files.value.filter(item => item.status === 'success').length)
const failedCount = computed(() => files.value.filter(item => item.status === 'failed').length)
const canStart = computed(() => pendingCount.value > 0 && !importing.value)
const allDone = computed(() => files.value.length > 0 && pendingCount.value === 0 && !importing.value)

function showNotice(text, type = 'error') {
  notice.value = { text, type }
}

function reset() {
  files.value = []
  notice.value = null
  importing.value = false
  dragging.value = false
}

async function loadFormats() {
  try {
    const res = await listRagFormats()
    const data = res?.data || res || {}
    if (Array.isArray(data.formats) && data.formats.length) {
      formats.value = data.formats
    }
    if (Number(data.max_size) > 0) maxSize.value = Number(data.max_size)
    if (Number(data.max_files) > 0) maxFiles.value = Number(data.max_files)
  } catch {
    // 格式接口失败不阻断导入，用静态兜底列表
  }
}

function pickFiles() {
  if (importing.value) return
  fileInput.value?.click()
}

function onPick(event) {
  const picked = Array.from(event.target.files || [])
  event.target.value = ''
  addFiles(picked)
}

function onDragOver() {
  if (!importing.value) dragging.value = true
}

function onDrop(event) {
  dragging.value = false
  if (importing.value) return
  addFiles(Array.from(event.dataTransfer?.files || []))
}

function allowedExtensions() {
  const list = formats.value.length ? formats.value.map(item => item.ext) : FALLBACK_EXTS
  return new Set([...list, 'markdown'].map(ext => ext.toLowerCase()))
}

function addFiles(list) {
  const allowed = allowedExtensions()
  for (const file of list) {
    const ext = (file.name.split('.').pop() || '').toLowerCase()
    if (!allowed.has(ext)) {
      showNotice(`暂不支持 .${ext || '未知'} 文件`)
      continue
    }
    if (file.size > maxSize.value) {
      showNotice(`“${file.name}”超过 ${maxSizeMb.value}MB 上限`)
      continue
    }
    if (files.value.length >= maxFiles.value) {
      showNotice(`一次最多导入 ${maxFiles.value} 个文件`)
      break
    }
    if (files.value.some(item => item.name === file.name && item.size === file.size)) {
      continue
    }
    files.value.push({
      id: ++uid,
      file,
      name: file.name,
      ext,
      size: file.size,
      status: 'pending',
      error: '',
      warnings: [],
      result: null,
    })
  }
}

function removeFile(item) {
  files.value = files.value.filter(entry => entry.id !== item.id)
}

function retry(item) {
  item.status = 'pending'
  item.error = ''
  item.warnings = []
  startImport()
}

async function startImport() {
  if (importing.value) return
  const queue = files.value.filter(item => ['pending', 'failed'].includes(item.status))
  if (!queue.length) return

  importing.value = true
  notice.value = null
  for (const item of queue) {
    item.status = 'uploading'
    item.error = ''
    item.warnings = []
    try {
      const res = await uploadRagDocument(item.file)
      if (res?.code === 0) {
        item.status = 'success'
        item.result = res.data || null
        item.warnings = res.data?.parse_meta?.warnings || []
      } else {
        item.status = 'failed'
        item.error = res?.msg || '导入失败'
      }
    } catch (error) {
      item.status = 'failed'
      item.error = error?.response?.data?.msg || error?.message || '导入失败'
    }
  }
  importing.value = false
  emit('imported')
  if (failedCount.value) {
    showNotice(`导入完成：成功 ${successCount.value} 个，失败 ${failedCount.value} 个`)
  } else {
    showNotice(`已导入 ${successCount.value} 个文件`, 'success')
  }
}

function close() {
  if (importing.value) return
  emit('update:modelValue', false)
}

function statusLabel(item) {
  if (item.status === 'uploading') return '解析并索引中…'
  if (item.status === 'success') {
    const count = item.result?.chunk_count
    const skipped = item.result?.skipped
    if (skipped) return '内容未变化，已跳过'
    return count ? `已索引 ${count} 个切片` : '已索引'
  }
  if (item.status === 'failed') return '导入失败'
  return '等待导入'
}

function formatSize(bytes) {
  const value = Number(bytes) || 0
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / 1024 / 1024).toFixed(1)} MB`
}

watch(() => props.modelValue, (open) => {
  if (open) {
    reset()
    loadFormats()
  }
})
</script>

<style scoped>
.import-backdrop {
  position: fixed;
  inset: 0;
  z-index: 110;
  display: grid;
  padding: 20px;
  place-items: center;
  background: rgba(17, 31, 54, .38);
  backdrop-filter: blur(3px);
}
.import-modal {
  display: flex;
  width: min(720px, 100%);
  max-height: calc(100vh - 40px);
  flex-direction: column;
  gap: 18px;
  padding: 26px;
  background: #fff;
  border: 1px solid var(--line);
  border-radius: 16px;
  box-shadow: 0 26px 70px rgba(16, 33, 63, .22);
}
.import-header { display: flex; justify-content: space-between; gap: 20px; }
.import-header h2 { margin: 0 0 6px; color: #1a3153; font-size: 20px; }
.import-header p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.7; }
.close-button {
  display: grid;
  width: 32px;
  height: 32px;
  padding: 0;
  place-items: center;
  color: #718198;
  background: transparent;
  border: 0;
  border-radius: 8px;
  font-size: 25px;
  cursor: pointer;
}
.close-button:disabled { cursor: not-allowed; opacity: .4; }
.drop-zone {
  display: flex;
  min-height: 150px;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 20px;
  color: #3c506c;
  background: #f8fafc;
  border: 1.5px dashed #cbd8e8;
  border-radius: 12px;
  cursor: pointer;
  transition: border-color .15s, background .15s;
}
.drop-zone:hover, .drop-zone.dragging { background: #f0f6ff; border-color: var(--primary); }
.drop-zone.disabled { cursor: not-allowed; opacity: .65; }
.drop-zone input { display: none; }
.drop-icon {
  display: grid;
  width: 42px;
  height: 42px;
  place-items: center;
  color: var(--primary);
  background: #eaf2ff;
  border-radius: 11px;
}
.drop-icon svg { width: 21px; height: 21px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.drop-zone strong { font-size: 14px; }
.drop-hint { color: var(--muted); font-size: 11px; text-align: center; }
.import-notice { padding: 10px 13px; color: #a83238; background: #fff1f2; border: 1px solid #ffd4d7; border-radius: 9px; font-size: 12px; }
.import-notice.success { color: #17665f; background: #e9f8f5; border-color: #caece7; }
.file-list { display: flex; min-height: 80px; flex-direction: column; gap: 9px; overflow-y: auto; }
.file-row {
  display: flex;
  align-items: flex-start;
  gap: 11px;
  padding: 11px 12px;
  background: #fbfcfe;
  border: 1px solid #e6ebf2;
  border-radius: 10px;
}
.file-row.success { background: #f7fdfb; border-color: #d7efe9; }
.file-row.failed { background: #fffafa; border-color: #f3dada; }
.file-badge {
  flex: 0 0 auto;
  padding: 4px 6px;
  color: #51647f;
  background: #eef2f7;
  border-radius: 5px;
  font-size: 9px;
  font-weight: 750;
  letter-spacing: .03em;
}
.file-main { min-width: 0; flex: 1; }
.file-title { display: flex; align-items: baseline; gap: 10px; }
.file-title strong { overflow: hidden; color: #1e3455; font-size: 12px; text-overflow: ellipsis; white-space: nowrap; }
.file-title span { flex: 0 0 auto; color: #8b98aa; font-size: 10px; }
.file-status { display: flex; align-items: center; gap: 6px; margin-top: 4px; color: #6f8098; font-size: 10px; }
.status-dot { width: 6px; height: 6px; border-radius: 50%; background: #a9b6c7; }
.file-row.uploading .status-dot { background: #d69e2e; animation: pulse 1s infinite; }
.file-row.success .status-dot { background: #18a38f; }
.file-row.failed .status-dot { background: #d9534f; }
.file-error { margin: 5px 0 0; color: #b23b40; font-size: 11px; line-height: 1.5; }
.file-warning { margin: 4px 0 0; color: #9a6a13; font-size: 10px; line-height: 1.5; }
.file-actions { display: flex; flex: 0 0 auto; gap: 4px; }
.text-button { padding: 3px 5px; color: var(--primary); background: transparent; border: 0; font-size: 11px; cursor: pointer; }
.text-button.danger { color: #b23b40; }
.empty-files { display: grid; min-height: 80px; place-items: center; color: var(--muted); font-size: 12px; text-align: center; }
.import-footer { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding-top: 2px; }
.summary { color: var(--muted); font-size: 11px; }
.footer-actions { display: flex; gap: 9px; }
.primary-button, .secondary-button {
  display: inline-flex;
  min-height: 38px;
  padding: 0 16px;
  align-items: center;
  justify-content: center;
  border-radius: 9px;
  font-size: 12px;
  font-weight: 650;
  cursor: pointer;
}
.primary-button { color: #fff; background: var(--primary); border: 1px solid var(--primary); }
.primary-button:hover:not(:disabled) { background: var(--primary-dark); }
.secondary-button { color: #3c506c; background: #fff; border: 1px solid #d6deea; }
.secondary-button:hover:not(:disabled) { background: #f7f9fc; }
.primary-button:disabled, .secondary-button:disabled { cursor: not-allowed; opacity: .55; }
@keyframes pulse { 50% { opacity: .35; } }
@media (max-width: 560px) {
  .import-backdrop { padding: 10px; }
  .import-modal { max-height: calc(100vh - 20px); padding: 18px; }
  .import-footer { align-items: stretch; flex-direction: column; }
  .footer-actions > * { flex: 1; }
}
</style>
