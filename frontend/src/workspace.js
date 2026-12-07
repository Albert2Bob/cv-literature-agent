import { listSessions } from './api'

export const SESSION_TYPES = ['doc', 'agent', 'tool_calling', 'code']
const routes = { doc: '/paper-reader', agent: '/cv-agent', tool_calling: '/engines/tool_calling', code: '/engines/code' }
const labels = { doc: '论文 / Chain', agent: '问答 / ReAct', tool_calling: 'ToolCalling', code: 'CodeAgent' }
let pending = null

export function sessionPath(type, id) {
  if (!routes[type]) return null
  return `${routes[type]}/${encodeURIComponent(id)}`
}
export function sessionLabel(type) { return labels[type] || '未知类型' }
export function persistedSelection(session) {
  if (!session.task_mode || !session.engine) return null
  try {
    const selection = selectionFor(session.task_mode, session.engine)
    return selection.type === session.chat_type ? selection : null
  } catch { return null }
}
export function pathForSession(session) {
  const selection = persistedSelection(session)
  return selection ? `${selection.base}/${encodeURIComponent(session.session_id)}` : sessionPath(session.chat_type, session.session_id)
}
export function labelForSession(session) {
  if (!persistedSelection(session)) return sessionLabel(session.chat_type)
  const engines = { chain: 'Chain', react: 'ReAct', tool_calling: 'ToolCalling', code: 'CodeAgent' }
  return `${session.task_mode === 'paper' ? '论文精读' : '科研问答'} / ${engines[session.engine]}`
}
export function selectionFor(mode, engine) {
  if (mode === 'paper' && engine === 'chain') return { type: 'doc', base: '/paper-reader' }
  if (mode !== 'research') throw new Error('不支持的任务或引擎')
  const choices = { chain: ['doc', '/engines/chain'], react: ['agent', '/cv-agent'], tool_calling: ['tool_calling', '/engines/tool_calling'], code: ['code', '/engines/code'] }
  const choice = choices[engine]
  if (!choice) throw new Error('未知引擎')
  return { type: choice[0], base: choice[1] }
}
export async function loadAllSessions(fetchSessions = listSessions) {
  const results = await Promise.allSettled(SESSION_TYPES.map(async type => {
    const response = await fetchSessions(type)
    return (response.data || []).map(session => {
      const item = { ...session, chat_type: type }
      return { ...item, path: pathForSession(item), label: labelForSession(item) }
    })
  }))
  const sessions = results.filter(result => result.status === 'fulfilled').flatMap(result => result.value)
  sessions.sort((a, b) => (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0))
  return { sessions, failed: results.some(result => result.status === 'rejected') }
}
export function stageMessage(sessionId, message, attachment) { pending = { sessionId, message, attachment } }
export function takeMessage(sessionId) {
  if (!pending || pending.sessionId !== sessionId) return null
  const result = pending; pending = null; return result
}
