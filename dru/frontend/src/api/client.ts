import type {
  AnalyzeEnqueueResponse,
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
): () => void {
  const url = `/tasks/${encodeURIComponent(taskId)}/events`
  const es = new EventSource(url)

  es.addEventListener('stage', (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(raw.data) as TaskEvent
      handlers.onEvent(parsed)
      if (parsed.stage === 'COMPLETED' || parsed.stage === 'FAILED') {
        es.close()
        handlers.onDone?.()
      }
    } catch {
      // ignore malformed frame
    }
  })

  es.onerror = (err) => {
    handlers.onError?.(err)
    if (es.readyState === EventSource.CLOSED) {
      handlers.onDone?.()
    }
  }

  return () => {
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
