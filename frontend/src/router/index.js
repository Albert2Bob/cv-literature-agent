import { createRouter, createWebHistory } from 'vue-router'
import { ENGINE_MAP } from '../engines'
import { verifySession } from '../api'

const publicRoutes = ['Login', 'Register']

const routes = [
  {
    path: '/chat/new', name: 'NewChat',
    component: () => import('../views/NewChat.vue'),
    meta: { title: '新建对话 - AI 科研问答系统' }
  },
  {
    path: '/conversations', name: 'Conversations',
    component: () => import('../views/AllSessions.vue'),
    meta: { title: '全部对话 - AI 科研问答系统' }
  },
  {
    path: '/login',
    name: 'Login',
    component: () => import('../views/Login.vue'),
    meta: { title: '登录 - AI 科研问答系统' }
  },
  {
    path: '/register',
    name: 'Register',
    component: () => import('../views/Register.vue'),
    meta: { title: '注册 - AI 科研问答系统' }
  },
  {
    path: '/paper-reader',
    name: 'PaperSessions',
    component: () => import('../views/SessionList.vue'),
    meta: {
      title: '论文精读助手 - AI 科研问答系统',
      sessionKind: 'paper'
    }
  },
  {
    path: '/paper-reader/:sessionId',
    name: 'PaperReader',
    component: () => import('../views/PaperReader.vue'),
    meta: { title: '论文精读助手 - AI 科研问答系统' }
  },
  {
    path: '/cv-agent',
    name: 'AgentSessions',
    component: () => import('../views/SessionList.vue'),
    meta: {
      title: 'CV科研问答智能体 - AI 科研问答系统',
      sessionKind: 'agent'
    }
  },
  {
    path: '/cv-agent/:sessionId',
    name: 'CvAgent',
    component: () => import('../views/CvAgent.vue'),
    meta: { title: 'CV科研问答智能体 - AI 科研问答系统' }
  },

  // ---------- Agent 引擎实验室 ----------
  // /engines                引擎总览（选引擎）
  // /engines/:engine        该引擎的会话列表（每个引擎的历史互相独立）
  // /engines/:engine/:sid   该引擎的对话页
  {
    path: '/engines',
    name: 'EngineLab',
    component: () => import('../views/EngineLab.vue'),
    meta: { title: 'Agent 引擎实验室 - AI 科研问答系统' }
  },
  {
    path: '/engines/:engine',
    name: 'EngineSessions',
    component: () => import('../views/SessionList.vue'),
    meta: {
      title: 'Agent 引擎 - 对话记录',
      sessionKind: 'engine'
    },
    beforeEnter: (to) => {
      // 未知引擎直接回总览，避免落到一个空列表页
      return ENGINE_MAP[to.params.engine] ? true : { name: 'EngineLab' }
    }
  },
  {
    path: '/engines/:engine/:sessionId',
    name: 'EngineChat',
    component: () => import('../views/EngineChat.vue'),
    meta: { title: 'Agent 引擎对话 - AI 科研问答系统' },
    beforeEnter: (to) => {
      return ENGINE_MAP[to.params.engine] ? true : { name: 'EngineLab' }
    }
  },

  {
    path: '/rag-documents',
    name: 'RagDocuments',
    component: () => import('../views/RagDocuments.vue'),
    meta: { title: 'RAG 文件管理 - AI 科研问答系统' },
    // 后端 RAG_ENABLED=0 时构建（VITE_RAG_ENABLED=0），该页面直接回首页，
    // 避免落到一个所有接口都 404 的空页面。
    beforeEnter: () => (import.meta.env.VITE_RAG_ENABLED === '0' ? { name: 'Home' } : true)
  },
  {
    path: '/',
    name: 'Home',
    component: () => import('../views/Home.vue'),
    meta: {
      title: '首页 - AI 科研问答系统',
      description: 'AI 科研问答系统面向计算机视觉与深度学习研究，提供论文精读助手、CV科研问答智能体与 Agent 引擎实验室'
    }
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

let verifiedToken = ''
router.beforeEach(async (to, from, next) => {
  if (to.meta.title) {
    document.title = to.meta.title
  }
  const token = localStorage.getItem('token')
  if (token && token !== verifiedToken) {
    try {
      const result = await verifySession()
      const user = JSON.parse(localStorage.getItem('user') || '{}')
      localStorage.setItem('user', JSON.stringify({ ...user, ...result.data }))
      verifiedToken = token
    } catch (error) {
      verifiedToken = ''
      if (error.response?.status === 401) {
        localStorage.removeItem('token'); localStorage.removeItem('user')
        if (!publicRoutes.includes(to.name)) return next({ name: 'Login', query: { redirect: to.fullPath } })
      } else if (!publicRoutes.includes(to.name)) {
        return next({ name: 'Login', query: { service: 'unavailable', redirect: to.fullPath } })
      }
      return next()
    }
  }
  if (token && to.name === 'RagDocuments') {
    try { if (JSON.parse(localStorage.getItem('user') || '{}').user_type === 'guest') return next({ name: 'Home' }) } catch {}
  }
  if (!publicRoutes.includes(to.name)) {
    if (!token) {
      return next({ name: 'Login', query: { redirect: to.fullPath } })
    }
  } else {
    if (token) {
      return next({ name: 'Home' })
    }
  }
  next()
})

export default router
