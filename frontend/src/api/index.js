import axios from 'axios'

// API base URL based on environment
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

const request = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000
})

function handleExpiredSession() {
  localStorage.removeItem('token')
  localStorage.removeItem('user')
  if (!location.pathname.startsWith('/login')) location.assign('/login?redirect=' + encodeURIComponent(location.pathname + location.search))
}

request.interceptors.response.use(response => {
  if (response.data?.code !== undefined && response.data.code !== 0) {
    return Promise.reject(new Error(response.data.msg || response.data.error || '请求失败'))
  }
  return response
}, error => {
  if (error.response?.status === 401 && !/\/auth\/(login|register|guest|verify)$/.test(error.config?.url || '')) {
    handleExpiredSession()
  }
  error.message = error.response?.data?.msg || error.response?.data?.error || (error.response ? `请求失败（${error.response.status}）` : '无法连接服务，请检查后端连接后重试')
  return Promise.reject(error)
})

export const refreshRagDocument = name => request.post('/rag/documents/' + encodeURIComponent(name) + '/refresh', {}, { timeout: 180000 }).then(r => r.data)
export const getRagStatus = () => request.get('/rag/status').then(r => r.data)

// --- request interceptor: attach Bearer token -------------------
request.interceptors.request.use(config => {
  const token = localStorage.getItem('token')
  if (token) {
    config.headers.Authorization = 'Bearer ' + token
  }
  return config
})

// --- Auth API ----------------------------------------------------

export const register = (username, nickname, password) => {
  return request.post('/auth/register', { username, nickname, password }).then(r => r.data)
}

export const login = (username, password) => {
  return request.post('/auth/login', { username, password }).then(r => r.data)
}

export const guestLogin = () => request.post('/auth/guest').then(r => r.data)
export const verifySession = () => request.get('/auth/verify').then(r => r.data)

export const logout = () => {
  return request.post('/auth/logout').then(r => r.data)
}

export const fetchCurrentUser = () => {
  const token = localStorage.getItem('token')
  if (!token) return Promise.reject(new Error('no token'))
  return request.get('/auth/userinfo', {
    headers: { Authorization: 'Bearer ' + token }
    }).then(r => r.data)
}

// --- Session API -------------------------------------------------

export const listSessions = (chatType) => {
  return request.get('/session/list', { params: { chat_type: chatType } }).then(r => r.data)
}

export const createSession = (chatType, title, metadata = {}) => {
  return request.post('/session/create', { chat_type: chatType, title, ...metadata }).then(r => r.data)
}

export const getSession = sessionId => request.get('/session/' + encodeURIComponent(sessionId)).then(r => r.data)

export const renameSession = (sessionId, title) => {
  return request.put('/session/rename', { session_id: sessionId, title }).then(r => r.data)
}

export const deleteSession = (sessionId) => {
  return request.delete('/session/' + sessionId).then(r => r.data)
}

export const getSessionMessages = (sessionId) => {
  return request.get('/session/' + sessionId + '/messages').then(r => r.data)
}

export const getSessionSummary = (sessionId) => {
  return request.get('/session/' + sessionId + '/summary').then(r => r.data)
}

// --- RAG document management API -------------------------------

export const listRagDocuments = () => {
  return request.get('/rag/documents').then(r => r.data)
}

export const listRagFormats = () => {
  return request.get('/rag/formats').then(r => r.data)
}

export const getRagDocument = (name) => {
  return request.get('/rag/documents/' + encodeURIComponent(name)).then(r => r.data)
}

export const getRagDocumentChunks = (name) => {
  return request.get('/rag/documents/' + encodeURIComponent(name) + '/chunks').then(r => r.data)
}

export const createRagDocument = (document) => {
  return request.post('/rag/documents', document).then(r => r.data)
}

export const uploadRagDocument = (file, options = {}) => {
  const formData = new FormData()
  formData.append('file', file)
  if (options.title) formData.append('title', options.title)
  return request.post('/rag/documents/upload', formData, {
    timeout: options.timeout ?? 180000,
  }).then(r => r.data)
}

export const deleteRagDocument = (name) => {
  return request.delete('/rag/documents/' + encodeURIComponent(name)).then(r => r.data)
}

// --- SSE helper --------------------------------------------------

// onMessage / onError are optional: callers may also assign
// eventSource.onmessage / eventSource.onerror right after the
// EventSource has been created (the pattern used by the chat views).
export const connectSSE = (url, params, onMessage, onError) => {
  const queryString = new URLSearchParams(params).toString()
  const connection = connectStream(url + '?' + queryString, { method: 'GET' })
  if (onMessage) connection.onmessage = event => onMessage(event.data)
  if (onError) connection.onerror = onError
  return connection
}

export const connectPostSSE = (url, formData) => connectStream(url, { method: 'POST', body: formData })

const connectStream = (url, options) => {
  const controller = new AbortController()
  const connection = {
    onmessage: null,
    onerror: null,
    closed: false,
    close() {
      this.closed = true
      controller.abort()
    }
  }

  ;(async () => {
    try {
      const token = localStorage.getItem('token')
      const response = await fetch(API_BASE_URL + url, {
        method: options.method,
        headers: token ? { Authorization: 'Bearer ' + token } : {},
        body: options.body,
        signal: controller.signal
      })
      if (!response.ok) {
        if (response.status === 401) handleExpiredSession()
        let message = `请求失败（${response.status}）`
        try {
          const body = await response.json()
          message = body.error || body.msg || message
        } catch { /* response is not JSON */ }
        throw new Error(message)
      }
      if (!response.body) throw new Error('服务器未返回流式响应')

      const reader = response.body.getReader()
      const decoder = new TextDecoder('utf-8')
      let buffer = ''
      let completed = false

      const dispatch = block => {
        const data = block
          .split(/\r?\n/)
          .filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).replace(/^ /, ''))
          .join('\n')
        if (connection.closed) return
        if (data === '[DONE]') completed = true
        if (data) connection.onmessage?.({ data })
      }

      while (!connection.closed) {
        const { value, done } = await reader.read()
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done })
        const blocks = buffer.split(/\r?\n\r?\n/)
        buffer = blocks.pop() || ''
        blocks.forEach(dispatch)
        if (done) {
          if (buffer.trim()) dispatch(buffer)
          if (!completed && !connection.closed) throw new Error('响应意外结束，请重试')
          break
        }
      }
    } catch (error) {
      if (error?.name !== 'AbortError' && !connection.closed) {
        connection.onerror?.(error)
      }
    }
  })()

  return connection
}

// 论文精读助手 Chat (Chain mode, supports session_id for multi-turn)
export const chatWithPaperReader = (message, sessionId, onMessage, onError) => {
  const params = { message }
  if (sessionId) params.session_id = sessionId
  return connectSSE('/ai/paper_reader/chat/sse', params, onMessage, onError)
}

export const chatWithPaperPdf = (file, message, sessionId) => {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('message', message)
  if (sessionId) formData.append('session_id', sessionId)
  return connectPostSSE('/ai/paper_reader/pdf/sse', formData)
}

// CV 科研问答智能体 Chat (Agent mode, supports session_id for multi-turn)
export const chatWithCvAgent = (message, sessionId, onMessage, onError) => {
  const params = { message }
  if (sessionId) params.session_id = sessionId
  return connectSSE('/ai/cv_agent/chat', params, onMessage, onError)
}

// --- Agent 引擎（chain / react / tool_calling / code） -----------

// 引擎目录：后端 ENGINE_CATALOG（含完整介绍与适用场景）
export const listEngines = () => {
  return request.get('/ai/engines').then(r => r.data)
}

// 统一引擎对话入口：SSE 事件见 backend/app/agent/runtime.py 顶部说明
export const chatWithEngine = (engine, message, sessionId, onMessage, onError) => {
  const params = { engine, message }
  if (sessionId) params.session_id = sessionId
  return connectSSE('/ai/engine/chat', params, onMessage, onError)
}

export default {
  chatWithPaperReader,
  chatWithPaperPdf,
  chatWithCvAgent,
  listEngines,
  chatWithEngine
}
