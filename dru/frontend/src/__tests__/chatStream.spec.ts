import { describe, expect, it, vi } from 'vitest'
import { streamCaseChat } from '../api/client'
import { useCaseChat } from '../composables/useCaseChat'

describe('streamCaseChat & useCaseChat', () => {
  it('parses SSE meta, delta, and done frames from ReadableStream', async () => {
    const encoder = new TextEncoder()
    const ssePayload = [
      'event: meta\ndata: {"source":"rule_fallback","model":null}\n\n',
      'event: delta\ndata: {"content":"你好，"}\n\n',
      'event: delta\ndata: {"content":"这是骨龄解读。"}\n\n',
      'event: done\ndata: {"finish_reason":"stop","chars":10}\n\n',
    ].join('')

    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(ssePayload.slice(0, 45)))
        controller.enqueue(encoder.encode(ssePayload.slice(45)))
        controller.close()
      },
    })

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(body, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const sources: string[] = []
    const deltas: string[] = []
    let doneCalled = false

    await streamCaseChat(
      'case-1',
      { message: '解释告警', history: [] },
      {
        onMeta: (m) => sources.push(m.source),
        onDelta: (d) => deltas.push(d),
        onDone: () => {
          doneCalled = true
        },
      },
    )

    expect(sources).toEqual(['rule_fallback'])
    expect(deltas.join('')).toBe('你好，这是骨龄解读。')
    expect(doneCalled).toBe(true)
    vi.unstubAllGlobals()
  })

  it('supports aborting in-flight generation cleanly via stopGenerating', async () => {
    let capturedSignal: AbortSignal | undefined
    const chat = useCaseChat(async (_caseId, _payload, handlers, signal) => {
      capturedSignal = signal
      handlers.onMeta?.({ source: 'rule_fallback', model: null })
      handlers.onDelta('部分输出')
      await new Promise<void>((_resolve, reject) => {
        signal?.addEventListener('abort', () => {
          const err = new Error('Aborted')
          err.name = 'AbortError'
          reject(err)
        })
      })
    })

    const pending = chat.sendMessage('case-2', '测试中止')
    await Promise.resolve()
    expect(chat.isStreaming.value).toBe(true)
    chat.stopGenerating()
    await pending

    expect(capturedSignal?.aborted).toBe(true)
    expect(chat.isStreaming.value).toBe(false)
    expect(chat.messages.value[1].content).toBe('部分输出')
    expect(chat.messages.value[1].streaming).toBe(false)
  })
})
