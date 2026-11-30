import { createRouter, createWebHistory } from 'vue-router'
import { ENGINE_MAP } from '../engines'

const publicRoutes = ['Login', 'Register']

const routes = [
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
    meta: { title: 'RAG 文件管理 - AI 科研问答系统' }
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

router.beforeEach((to, from, next) => {
  if (to.meta.title) {
    document.title = to.meta.title
  }
  const token = localStorage.getItem('token')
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
