// Group all observations from a run with its question; final answers stay separate.
export const PROCESS_TYPES = new Set(['ai-think', 'ai-plan', 'ai-code', 'ai-step', 'ai-warn'])

export function groupMessages(messages) {
  const groups = []
  for (const message of messages) {
    if (message.isUser || !groups.length) {
      groups.push({ user: message.isUser ? message : null, process: [], answers: [] })
    }
    if (!message.isUser) {
      const group = groups[groups.length - 1]
      ;(PROCESS_TYPES.has(message.type) ? group.process : group.answers).push(message)
    }
  }
  return groups
}

export function shouldSendOnKey(event) {
  return event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229
}
