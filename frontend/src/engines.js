/**
 * 引擎元数据（前端路由用）
 * ========================
 *
 * 权威来源是后端 `app/agent/runtime.py::ENGINE_CATALOG`（/api/ai/engines 返回，
 * 含完整介绍/适用场景）。这里只保留**路由与样式**需要的那几个字段：
 *
 *   - chatType：会话在数据库里的 chat_type，决定「历史记录」分在哪一组；
 *   - route：该引擎的会话列表地址；
 *   - accent：卡片与徽标的主题色。
 *
 * 注意：新增引擎时后端 `ENGINE_CATALOG` 与这里都要加一条，否则前端路由会 404。
 */
export const ENGINES = [
  {
    key: 'chain',
    name: 'Chain 直连',
    shortName: 'Chain',
    family: 'langchain',
    familyLabel: 'LangChain 引擎',
    chatType: 'doc',
    route: '/engines/chain',
    accent: 'chain',
    icon: 'M4 7h16M4 12h10M4 17h7',
  },
  {
    key: 'react',
    name: 'ReAct 文本动作',
    shortName: 'ReAct',
    family: 'langchain',
    familyLabel: 'LangChain 引擎',
    chatType: 'agent',
    route: '/engines/react',
    accent: 'react',
    icon: 'M12 3v4M12 17v4M3 12h4M17 12h4M6.3 6.3l2.8 2.8M14.9 14.9l2.8 2.8M17.7 6.3l-2.8 2.8M9.1 14.9l-2.8 2.8',
  },
  {
    key: 'tool_calling',
    name: 'ToolCallingAgent',
    shortName: 'ToolCalling',
    family: 'multistep',
    familyLabel: 'MultiStepAgent 引擎',
    chatType: 'tool_calling',
    route: '/engines/tool_calling',
    accent: 'tool',
    icon: 'M9 4v4M15 4v4M6 8h12v5a6 6 0 0 1-6 6 6 6 0 0 1-6-6z',
  },
  {
    key: 'code',
    name: 'CodeAgent',
    shortName: 'Code',
    family: 'multistep',
    familyLabel: 'MultiStepAgent 引擎',
    chatType: 'code',
    route: '/engines/code',
    accent: 'code',
    icon: 'm8 6-4 6 4 6M16 6l4 6-4 6M13 4l-2 16',
  },
]

export const ENGINE_MAP = ENGINES.reduce((acc, engine) => {
  acc[engine.key] = engine
  return acc
}, {})

export function getEngine(key) {
  return ENGINE_MAP[key] || null
}

/** 引擎 key → 会话 chat_type（找不到时退化成 agent，保证历史列表不空） */
export function engineChatType(key) {
  return ENGINE_MAP[key]?.chatType || 'agent'
}

/** chat_type → 引擎 key（历史回显时反查） */
export function engineByChatType(chatType) {
  return ENGINES.find(engine => engine.chatType === chatType)?.key || ''
}
