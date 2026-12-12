import type {
  AnalyzeEnqueueResponse,
  ChatTurn,
  HealthInfo,
  ReviewCase,
  TaskEvent,
  TaskSnapshot,
} from '../types/dru'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init)
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const errBody = await resp.json()
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  return (await resp.json()) as T
}

export async function getHealth(): Promise<HealthInfo> {
  return requestJson<HealthInfo>('/health')
}

export async function analyzeImage(file: File): Promise<AnalyzeEnqueueResponse> {
  const form = new FormData()
  form.append('file', file)
  return requestJson<AnalyzeEnqueueResponse>('/tasks/analyze', {
    method: 'POST',
    body: form,
  })
}

export async function listTasks(limit = 30): Promise<TaskSnapshot[]> {
  const data = await requestJson<{ total: number; items: TaskSnapshot[] }>(
    `/tasks?limit=${limit}`,
  )
  return data.items
}

export async function getTask(taskId: string): Promise<TaskSnapshot> {
  return requestJson<TaskSnapshot>(`/tasks/${encodeURIComponent(taskId)}`)
}

export function subscribeTaskEvents(
  taskId: string,
  handlers: {
    onEvent: (ev: TaskEvent) => void
    onError?: (err: Event) => void
    onDone?: () => void
  },
  lastEventId?: string,
): () => void {
  const qs = lastEventId ? `?last_event_id=${encodeURIComponent(lastEventId)}` : ''
  const url = `/tasks/${encodeURIComponent(taskId)}/events${qs}`
  const es = new EventSource(url)
  let finished = false

  es.addEventListener('stage', (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(raw.data) as TaskEvent
      handlers.onEvent(parsed)
      if (parsed.stage === 'COMPLETED' || parsed.stage === 'FAILED') {
        finished = true
        es.close()
        handlers.onDone?.()
      }
    } catch {
      // ignore malformed frame
    }
  })

  es.onerror = (err) => {
    if (finished) return
    handlers.onError?.(err)
    if (es.readyState === EventSource.CLOSED) {
      handlers.onDone?.()
    }
  }

  return () => {
    finished = true
    es.close()
  }
}

export async function listReviews(status?: string): Promise<ReviewCase[]> {
  const qs = status ? `?status=${encodeURIComponent(status)}&limit=50` : '?limit=50'
  const data = await requestJson<{ total: number; items: ReviewCase[] }>(`/reviews${qs}`)
  return data.items
}

export async function getReviewCase(caseId: string): Promise<ReviewCase> {
  return requestJson<ReviewCase>(`/reviews/${encodeURIComponent(caseId)}`)
}

export async function claimReviewCase(
  caseId: string,
  reviewer: string,
): Promise<ReviewCase> {
  return requestJson<ReviewCase>(`/reviews/${encodeURIComponent(caseId)}/claim`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reviewer }),
  })
}

export async function submitReviewDecision(
  caseId: string,
  payload: {
    action: 'APPROVE' | 'CORRECT' | 'REJECT'
    reviewer: string
    comment: string
    final_radius_label?: number | null
    final_ulna_label?: number | null
  },
): Promise<ReviewCase> {
  return requestJson<ReviewCase>(`/reviews/${encodeURIComponent(caseId)}/decision`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export async function exportFeedbackJson(): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>('/reviews/export/feedback')
}

export type ReevaluateRoiResult =
  | { mode: 'sync'; reviewCase: ReviewCase }
  | { mode: 'async'; task: AnalyzeEnqueueResponse }

export async function reevaluateCaseRoi(
  caseId: string,
  bbox: [number, number, number, number],
  reviewer: string,
): Promise<ReevaluateRoiResult> {
  const resp = await fetch(`/reviews/${encodeURIComponent(caseId)}/reevaluate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bbox, reviewer }),
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const errBody = await resp.json()
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  const body = (await resp.json()) as Record<string, unknown>
  if (resp.status === 202 || body.async === true) {
    return { mode: 'async', task: body as unknown as AnalyzeEnqueueResponse }
  }
  return { mode: 'sync', reviewCase: body as unknown as ReviewCase }
}

export async function streamCaseChat(
  caseId: string,
  payload: {
    message: string
    history: Pick<ChatTurn, 'role' | 'content'>[]
  },
  handlers: {
    onMeta?: (meta: { source: 'vlm' | 'rule_fallback'; model?: string | null }) => void
    onDelta: (chunk: string) => void
    onDone?: () => void
  },
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`/reviews/${encodeURIComponent(caseId)}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`
    try {
      const errBody = await resp.json()
      if (errBody && typeof errBody.detail === 'string') {
        detail = errBody.detail
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail)
  }
  if (!resp.body) {
    throw new Error('Streaming response body is unavailable')
  }

  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  const dispatchBlock = (block: string) => {
    if (!block.trim()) return
    let eventName = 'message'
    const dataLines: string[] = []
    for (const rawLine of block.split(/\r?\n/)) {
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim()
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trim())
      }
    }
    if (dataLines.length === 0) return
    const dataStr = dataLines.join('\n')
    try {
      const parsed = JSON.parse(dataStr) as Record<string, unknown>
      if (eventName === 'meta') {
        handlers.onMeta?.({
          source: parsed.source === 'vlm' ? 'vlm' : 'rule_fallback',
          model: typeof parsed.model === 'string' ? parsed.model : null,
        })
      } else if (eventName === 'delta' && typeof parsed.content === 'string') {
        handlers.onDelta(parsed.content)
      } else if (eventName === 'done') {
        handlers.onDone?.()
      }
    } catch {
      // ignore malformed SSE JSON frame
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() ?? ''
      for (const block of blocks) {
        dispatchBlock(block)
      }
    }
    if (buffer.trim()) {
      dispatchBlock(buffer)
    }
  } finally {
    reader.releaseLock()
  }
}
