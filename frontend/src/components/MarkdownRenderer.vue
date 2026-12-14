<template>
  <div class="markdown-body" @click="copyCode" v-html="html"></div>
</template>

<script setup>
import { computed } from "vue"

const props = defineProps({
  content: { type: String, default: "" }
})

const html = computed(() => renderMarkdown(props.content || ""))

async function copyCode(event) {
  const button = event.target.closest('.markdown-copy')
  if (!button) return
  const code = button.parentElement?.querySelector('code')?.textContent || ''
  try { await navigator.clipboard.writeText(code); button.textContent = '已复制' }
  catch { button.textContent = '复制失败' }
  setTimeout(() => { button.textContent = '复制代码' }, 2000)
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
}

function inline(text) {
  let t = text
  // Inline code (must come first)
  t = t.replace(/`([^`]+)`/g, "<code>$1</code>")
  // Bold **text**
  t = t.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
  // Italic *text*  (but not ** already handled)
  t = t.replace(/\*(?!\*)(.+?)\*/g, "<em>$1</em>")
  // Links [text](url)
  t = t.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
    return /^(https?:\/\/|mailto:)/i.test(url)
      ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
      : label
  })
  return t
}

// ---------- table helpers ----------

// 形如 |---|---| 或 | :--- | ---: | 的分隔行
function isTableSeparator(line) {
  return /^\|[\s:|-]+\|$/.test(line)
}

function splitTableRow(line) {
  let t = line.trim()
  if (t.startsWith("|")) t = t.slice(1)
  if (t.endsWith("|")) t = t.slice(0, -1)
  return t.split("|").map(cell => cell.trim())
}

function renderTable(rows) {
  const body = rows
    .filter(r => !isTableSeparator(r))
    .map(splitTableRow)
  if (!body.length) return ""

  const head = body[0]
  const rest = body.slice(1)

  let html = "<table><thead><tr>"
  for (const cell of head) {
    html += "<th>" + inline(cell) + "</th>"
  }
  html += "</tr></thead>"

  if (rest.length) {
    html += "<tbody>"
    for (const row of rest) {
      html += "<tr>"
      for (let c = 0; c < head.length; c++) {
        html += "<td>" + inline(row[c] || "") + "</td>"
      }
      html += "</tr>"
    }
    html += "</tbody>"
  }

  html += "</table>"
  return html
}

// 代码块整体输出：去掉首尾多余空行，且不经过 out.join("\n")，
// 否则每一行后面会再被插入一个换行，行距直接翻倍。
function flushCode(lines) {
  const body = lines.slice()
  while (body.length && !body[body.length - 1].trim()) body.pop()
  return '<div class="markdown-code"><button type="button" class="markdown-copy">复制代码</button><pre><code>' + body.join("\n") + '</code></pre></div>'
}

function renderMarkdown(text) {
  if (!text) return ""
  const escaped = escapeHtml(text.trim())
  const lines = escaped.split("\n")

  const out = []
  let inList = null      // "ol" | "ul" | null
  let inCodeBlock = false
  let codeLines = []

  for (let i = 0; i < lines.length; i++) {
    let raw = lines[i]
    const trimmed = raw.trim()

    // ---------- code block toggle ----------
    if (trimmed.startsWith("```")) {
      if (inCodeBlock) {
        out.push(flushCode(codeLines))
        codeLines = []
        inCodeBlock = false
      } else {
        if (inList) { out.push("</" + inList + ">"); inList = null }
        inCodeBlock = true
      }
      continue
    }
    if (inCodeBlock) {
      // 原样保留缩进与空行：代码块里每一行都不做 trim
      codeLines.push(raw)
      continue
    }

    // ---------- table ----------
    // 连续以 '|' 开头的行视为一张 Markdown 表格（智能体输出的对比表）
    if (trimmed.startsWith("|")) {
      if (inList) { out.push("</" + inList + ">"); inList = null }
      const rows = []
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        rows.push(lines[i])
        i++
      }
      i-- // 抵消 for 循环的自增
      out.push(renderTable(rows))
      continue
    }

    // ---------- empty line ----------
    if (!trimmed) {
      if (inList) { out.push("</" + inList + ">"); inList = null }
      continue
    }

    // ---------- heading ----------
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)/)
    if (hMatch) {
      if (inList) { out.push("</" + inList + ">"); inList = null }
      const level = hMatch[1].length
      out.push("<h" + (level + 1) + ">" + inline(hMatch[2]) + "</h" + (level + 1) + ">")
      continue
    }

    // ---------- horizontal rule ----------
    if (/^-{3,}$/.test(trimmed)) {
      if (inList) { out.push("</" + inList + ">"); inList = null }
      out.push("<hr>")
      continue
    }

    // ---------- ordered list ----------
    const olMatch = trimmed.match(/^(\d+)\.\s+(.*)/)
    if (olMatch) {
      if (inList !== "ol") {
        if (inList) out.push("</" + inList + ">")
        out.push("<ol>")
        inList = "ol"
      }
      out.push("<li>" + inline(olMatch[2]) + "</li>")
      continue
    }

    // ---------- unordered list ----------
    const ulMatch = trimmed.match(/^[-*+]\s+(.*)/)
    if (ulMatch) {
      if (inList !== "ul") {
        if (inList) out.push("</" + inList + ">")
        out.push("<ul>")
        inList = "ul"
      }
      out.push("<li>" + inline(ulMatch[1]) + "</li>")
      continue
    }

    // ---------- paragraph ----------
    if (inList) { out.push("</" + inList + ">"); inList = null }
    out.push("<p>" + inline(raw) + "</p>")
  }

  if (inCodeBlock) out.push(flushCode(codeLines))
  if (inList) out.push("</" + inList + ">")

  return out.join("\n")
}
</script>

<style scoped>
.markdown-body {
  line-height: 1.6;
  word-break: break-word;
}
</style>

<style>
/* Global (unscoped) styles for rendered markdown HTML */
.markdown-body p {
  margin: 0.3em 0;
}
.markdown-body strong {
  font-weight: 700;
}
.markdown-body em {
  font-style: italic;
}
.markdown-body code {
  color: #174f9c;
  background: #e9f1fd;
  padding: 0.18em 0.42em;
  border-radius: 5px;
  font-size: 0.88em;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
}
.markdown-body pre {
  color: #e8f0fb;
  background: #16243b;
  padding: 14px 16px;
  border-radius: 9px;
  overflow-x: auto;
  margin: 0.5em 0;
  font-size: 0.85em;
  line-height: 1.4;
}
.markdown-body pre code {
  /* 必须继承 pre 的浅色文字：行内 code 的深蓝在深色底上几乎看不见 */
  color: inherit;
  background: none;
  padding: 0;
  border-radius: 0;
  font-size: inherit;
}
.markdown-body ol,
.markdown-body ul {
  margin: 0.3em 0;
  padding-left: 1.5em;
}
.markdown-body li {
  margin: 0.15em 0;
}
.markdown-body a {
  color: #1769e8;
  text-decoration: underline;
}
.markdown-body hr {
  border: none;
  border-top: 1px solid #dbe2ec;
  margin: 0.6em 0;
}
.markdown-body h2 { font-size: 1.2em; margin: 0.5em 0 0.3em; }
.markdown-body h3 { font-size: 1.1em; margin: 0.4em 0 0.2em; }
.markdown-body h4 { font-size: 1.05em; margin: 0.3em 0 0.2em; }

/* Markdown 表格（智能体输出的对比表） */
.markdown-body table {
  border-collapse: separate;
  border-spacing: 0;
  margin: 0.6em 0;
  max-width: 100%;
  display: block;
  overflow-x: auto;
  font-size: 0.92em;
}
.markdown-body th,
.markdown-body td {
  border-right: 1px solid #dde5ef;
  border-bottom: 1px solid #dde5ef;
  padding: 8px 11px;
  text-align: left;
  vertical-align: top;
}
.markdown-body th {
  background: #eaf0f7;
  font-weight: 700;
  white-space: nowrap;
}
.markdown-body tbody tr:nth-child(even) {
  background: #f8fafc;
}
</style>
