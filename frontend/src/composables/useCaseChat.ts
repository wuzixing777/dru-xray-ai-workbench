import { ref } from 'vue'
import { streamCaseChat } from '../api/client'
import type { ChatTurn } from '../types/dru'

export function useCaseChat(streamFn: typeof streamCaseChat = streamCaseChat) {
  const messages = ref<ChatTurn[]>([])
  const isStreaming = ref(false)
  const chatSource = ref<'vlm' | 'rule_fallback' | null>(null)
  const chatError = ref<string | null>(null)
  let abortCtrl: AbortController | null = null

  function stopGenerating() {
    if (abortCtrl) {
      abortCtrl.abort()
      abortCtrl = null
    }
    isStreaming.value = false
    const last = messages.value[messages.value.length - 1]
    if (last && last.streaming) {
      last.streaming = false
      if (!last.content) {
        last.content = '[已停止生成]'
      }
    }
  }

  function resetChat() {
    stopGenerating()
    messages.value = []
    chatSource.value = null
    chatError.value = null
  }

  async function sendMessage(caseId: string, text: string) {
    const trimmed = text.trim()
    if (!trimmed || isStreaming.value) return

    chatError.value = null
    const historyPayload = messages.value
      .filter((m) => !m.streaming && m.content.trim().length > 0)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }))

    messages.value.push({ role: 'user', content: trimmed })
    const assistantTurn: ChatTurn = {
      role: 'assistant',
      content: '',
      streaming: true,
    }
    messages.value.push(assistantTurn)
    const assistantIdx = messages.value.length - 1

    isStreaming.value = true
    abortCtrl = new AbortController()

    try {
      await streamFn(
        caseId,
        { message: trimmed, history: historyPayload },
        {
          onMeta: (meta) => {
            chatSource.value = meta.source
            messages.value[assistantIdx].source = meta.source
          },
          onDelta: (chunk) => {
            messages.value[assistantIdx].content += chunk
          },
          onDone: () => {
            messages.value[assistantIdx].streaming = false
          },
        },
        abortCtrl.signal,
      )
      messages.value[assistantIdx].streaming = false
    } catch (err) {
      messages.value[assistantIdx].streaming = false
      if (err instanceof Error && err.name === 'AbortError') {
        if (!messages.value[assistantIdx].content) {
          messages.value[assistantIdx].content = '[已主动中止生成]'
        }
      } else {
        chatError.value = err instanceof Error ? err.message : '流式问答失败'
        if (!messages.value[assistantIdx].content) {
          messages.value[assistantIdx].content = '生成失败，请重试。'
        }
      }
    } finally {
      isStreaming.value = false
      abortCtrl = null
    }
  }

  return {
    messages,
    isStreaming,
    chatSource,
    chatError,
    sendMessage,
    stopGenerating,
    resetChat,
  }
}
