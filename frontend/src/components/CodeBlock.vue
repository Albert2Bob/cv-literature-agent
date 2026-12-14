<template>
  <div class="code-action">
    <div class="code-action__bar">
      <span class="code-action__lang">
        <svg class="code-action__glyph" viewBox="0 0 24 24" aria-hidden="true">
          <path d="m8 7-5 5 5 5M16 7l5 5-5 5M13.5 5l-3 14" />
        </svg>
        {{ languageLabel }}
      </span>
      <span class="code-action__meta">{{ lineCount }} 行</span>
      <button
        type="button"
        class="code-action__copy"
        :class="{ copied }"
        :title="copied ? '已复制到剪贴板' : '复制这段代码'"
        @click="copy"
      >
        <svg v-if="!copied" viewBox="0 0 24 24" aria-hidden="true">
          <rect x="9" y="9" width="11" height="11" rx="2" />
          <path d="M15 5.5H6.5A1.5 1.5 0 0 0 5 7v8.5" />
        </svg>
        <svg v-else viewBox="0 0 24 24" aria-hidden="true">
          <path d="m5 12.5 4.5 4.5L19 7" />
        </svg>
        {{ copied ? '已复制' : '复制' }}
      </button>
    </div>
    <pre class="code-action__code" tabindex="0"><code v-html="highlighted"></code></pre>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, ref } from 'vue'

const props = defineProps({
  code: { type: String, default: '' },
  language: { type: String, default: 'python' }
})

const copied = ref(false)
let copyTimer = null

// 老数据/兜底：内容可能仍带着 ``` 围栏，展示前去掉
const codeText = computed(() => {
  let text = String(props.code || '').replace(/\r\n?/g, '\n')
  const fenced = text.match(/^\s*```[^\n]*\n([\s\S]*?)\n?```\s*$/)
  if (fenced) text = fenced[1]
  return text.replace(/\s+$/, '')
})

const lineCount = computed(() => (codeText.value ? codeText.value.split('\n').length : 0))

const languageLabel = computed(() => {
  const lang = (props.language || 'python').toLowerCase()
  if (lang === 'python' || lang === 'py') return 'Python'
  return lang.charAt(0).toUpperCase() + lang.slice(1)
})

// ------------------------------------------------------------------
// 极简 Python 高亮：关键字 / 字符串 / 注释 / 数字 / 函数名
// 纯展示用，输入先 escape，token 逐个包 span，不会产生可执行 HTML
// ------------------------------------------------------------------

const KEYWORDS = new Set([
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break',
  'class', 'continue', 'def', 'del', 'elif', 'else', 'except', 'finally',
  'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal',
  'not', 'or', 'pass', 'raise', 'return', 'try', 'while', 'with', 'yield'
])

const BUILTINS = new Set([
  'abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'filter', 'float',
  'format', 'getattr', 'hasattr', 'int', 'isinstance', 'len', 'list', 'map',
  'max', 'min', 'open', 'print', 'range', 'repr', 'round', 'set', 'setattr',
  'sorted', 'str', 'sum', 'tuple', 'type', 'zip'
])

const TOKEN_RE = /("""[\s\S]*?"""|'''[\s\S]*?'''|#[^\n]*|(?:[rRbBfFuU]{0,2})"(?:\\.|[^"\\\n])*"|(?:[rRbBfFuU]{0,2})'(?:\\.|[^'\\\n])*'|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g

function escapeHtml(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

function tokenClass(token, source, endIndex) {
  if (token.startsWith('#')) return 'tok-com'
  if (/^[rRbBfFuU]{0,2}["']/.test(token)) return 'tok-str'
  if (/^\d/.test(token)) return 'tok-num'
  if (KEYWORDS.has(token)) return 'tok-kw'
  if (BUILTINS.has(token)) return 'tok-builtin'
  if (/^\s*\(/.test(source.slice(endIndex))) return 'tok-fn'
  return ''
}

function highlight(source) {
  const text = source || ''
  let html = ''
  let cursor = 0
  TOKEN_RE.lastIndex = 0

  for (let match = TOKEN_RE.exec(text); match; match = TOKEN_RE.exec(text)) {
    const token = match[0]
    html += escapeHtml(text.slice(cursor, match.index))
    cursor = match.index + token.length

    const cls = tokenClass(token, text, cursor)
    html += cls
      ? `<span class="${cls}">${escapeHtml(token)}</span>`
      : escapeHtml(token)
  }

  return html + escapeHtml(text.slice(cursor))
}

const highlighted = computed(() => highlight(codeText.value))

function legacyCopy(text) {
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  try {
    document.execCommand('copy')
  } finally {
    document.body.removeChild(area)
  }
}

async function copy() {
  const text = codeText.value
  if (!text) return
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
    } else {
      legacyCopy(text)
    }
  } catch (e) {
    try { legacyCopy(text) } catch (err) { return }
  }

  copied.value = true
  clearTimeout(copyTimer)
  copyTimer = setTimeout(() => { copied.value = false }, 1600)
}

onBeforeUnmount(() => clearTimeout(copyTimer))
</script>

<style scoped>
.code-action {
  overflow: hidden;
  background: #fbfdff;
  border: 1px solid #dbe5f1;
  border-radius: 10px;
  box-shadow: 0 1px 2px rgba(23, 52, 89, .04);
}

.code-action__bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 8px 5px 12px;
  background: #eef4fb;
  border-bottom: 1px solid #dbe5f1;
}

.code-action__lang {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: #1c4f86;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .035em;
  line-height: 1;
}

.code-action__glyph {
  width: 13px;
  height: 13px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.9;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.code-action__meta {
  color: #64748b;
  font-size: 10.5px;
  line-height: 1;
}

.code-action__copy {
  display: inline-flex;
  flex: 0 0 auto;
  margin-left: auto;
  padding: 3px 8px;
  align-items: center;
  gap: 4px;
  color: #3a5f8a;
  background: #fff;
  border: 1px solid #d3e0ee;
  border-radius: 6px;
  font-size: 11px;
  line-height: 1.4;
  cursor: pointer;
  transition: color .16s ease, background .16s ease, border-color .16s ease;
}

.code-action__copy:hover {
  color: #1553a1;
  background: #f6faff;
  border-color: #a9c7e6;
}

.code-action__copy.copied {
  color: #0f766e;
  background: #effaf7;
  border-color: #bfe3dd;
}

.code-action__copy svg {
  width: 12px;
  height: 12px;
  fill: none;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.code-action__code {
  margin: 0;
  padding: 12px 14px 13px;
  overflow-x: auto;
  color: #1b2b45;
  background: #fbfdff;
  font-family: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  font-size: 13px;
  line-height: 1.72;
  tab-size: 4;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.code-action__code code {
  padding: 0;
  color: inherit;
  background: none;
  font-family: inherit;
  font-size: inherit;
}

.code-action__code:focus-visible {
  outline: 2px solid rgba(29, 78, 216, .28);
  outline-offset: -2px;
}

.code-action__code :deep(.tok-kw) { color: #7c3aed; font-weight: 600; }
.code-action__code :deep(.tok-str) { color: #0f766e; }
.code-action__code :deep(.tok-num) { color: #b45309; }
.code-action__code :deep(.tok-com) { color: #64748b; font-style: italic; }
.code-action__code :deep(.tok-fn) { color: #1d4ed8; }
.code-action__code :deep(.tok-builtin) { color: #0e7490; }

@media (max-width: 640px) {
  .code-action__code { padding: 10px 11px 11px; font-size: 12px; }
}
</style>
