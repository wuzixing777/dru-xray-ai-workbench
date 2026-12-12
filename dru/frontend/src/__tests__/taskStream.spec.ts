import { describe, expect, it, vi } from 'vitest'
import { ref } from 'vue'
import { useTaskStream } from '../composables/useTaskStream'
import type { TaskEvent, TaskSnapshot } from '../types/dru'

function makeTask(taskId: string): TaskSnapshot {
  return {
    task_id: taskId,
    case_id: taskId,
    filename: 'wrist.png',
    status: 'QUEUED',
    progress: 5,
    message: 'queued',
    attempt: 1,
    stages: {},
    created_at: '2026-12-12T00:00:00Z',
    updated_at: '2026-12-12T00:00:00Z',
  }
}

describe('useTaskStream', () => {
  it('updates task stage progression and fires onCompleted', async () => {
    const tasks = ref<TaskSnapshot[]>([makeTask('t1')])
    const onCompleted = vi.fn()
    let capturedHandlers: {
      onEvent: (ev: TaskEvent) => void
      onError?: (err: Event) => void
      onDone?: () => void
    } | null = null

    const stream = useTaskStream({
      tasks,
      onCompleted,
      subscribeFn: (_taskId, handlers) => {
        capturedHandlers = handlers
        return () => {}
      },
    })

    stream.attach('t1')
    expect(capturedHandlers).not.toBeNull()

    await capturedHandlers!.onEvent({
      event_id: '1',
      task_id: 't1',
      stage: 'DETECTING',
      progress: 25,
      message: 'detected',
      timestamp: '2026-12-12T00:00:01Z',
      payload: { bbox: [1, 2, 30, 40] },
    })
    expect(tasks.value[0].status).toBe('DETECTING')
    expect(tasks.value[0].stages.DETECTING).toEqual({ bbox: [1, 2, 30, 40] })

    await capturedHandlers!.onEvent({
      event_id: '2',
      task_id: 't1',
      stage: 'COMPLETED',
      progress: 100,
      message: 'done',
      timestamp: '2026-12-12T00:00:02Z',
      payload: { case_id: 't1' },
    })
    expect(onCompleted).toHaveBeenCalledWith('t1', 't1')
    stream.dispose()
  })

  it('falls back to polling when SSE stream errors', async () => {
    vi.useFakeTimers()
    const tasks = ref<TaskSnapshot[]>([makeTask('t2')])
    const onCompleted = vi.fn()
    const onStreamError = vi.fn()
    let capturedHandlers: {
      onEvent: (ev: TaskEvent) => void
      onError?: (err: Event) => void
      onDone?: () => void
    } | null = null

    const fetchTaskFn = vi.fn().mockResolvedValue({
      ...makeTask('t2'),
      status: 'COMPLETED',
      progress: 100,
      message: 'done via poll',
    })

    const stream = useTaskStream({
      tasks,
      onCompleted,
      onStreamError,
      pollIntervalMs: 100,
      subscribeFn: (_taskId, handlers) => {
        capturedHandlers = handlers
        return () => {}
      },
      fetchTaskFn,
    })

    stream.attach('t2')
    capturedHandlers!.onError?.(new Event('error'))
    expect(onStreamError).toHaveBeenCalledOnce()

    await vi.advanceTimersByTimeAsync(120)
    expect(fetchTaskFn).toHaveBeenCalledWith('t2')
    expect(tasks.value[0].status).toBe('COMPLETED')
    expect(onCompleted).toHaveBeenCalledWith('t2', 't2')

    stream.dispose()
    vi.useRealTimers()
  })
})
