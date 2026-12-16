import type { Ref } from 'vue'
import { getTask, subscribeTaskEvents } from '../api/client'
import type { TaskEvent, TaskSnapshot } from '../types/dru'

export interface TaskStreamOptions {
  tasks: Ref<TaskSnapshot[]>
  onCompleted: (caseId: string, taskId: string) => void | Promise<void>
  onStreamError?: (taskId: string, message: string) => void
  pollIntervalMs?: number
  subscribeFn?: typeof subscribeTaskEvents
  fetchTaskFn?: typeof getTask
}

export function useTaskStream(options: TaskStreamOptions) {
  const activeSubscriptions = new Map<string, () => void>()
  const pollTimers = new Map<string, ReturnType<typeof setInterval>>()
  const lastEventIds = new Map<string, string>()
  const subscribe = options.subscribeFn ?? subscribeTaskEvents
  const fetchTask = options.fetchTaskFn ?? getTask
  const pollMs = options.pollIntervalMs ?? 1500

  function stopPolling(taskId: string) {
    const timer = pollTimers.get(taskId)
    if (timer !== undefined) {
      clearInterval(timer)
      pollTimers.delete(taskId)
    }
  }

  function applySnapshot(snap: TaskSnapshot) {
    const target = options.tasks.value.find((t) => t.task_id === snap.task_id)
    if (!target) return
    target.status = snap.status
    target.progress = snap.progress
    target.message = snap.message
    target.stages = snap.stages || target.stages
    target.error = snap.error
    target.updated_at = snap.updated_at
  }

  function startFallbackPolling(taskId: string) {
    if (pollTimers.has(taskId)) return
    const timer = setInterval(async () => {
      try {
        const snap = await fetchTask(taskId)
        applySnapshot(snap)
        if (snap.status === 'COMPLETED' || snap.status === 'FAILED') {
          stopPolling(taskId)
          if (snap.status === 'COMPLETED') {
            await options.onCompleted(snap.case_id || taskId, taskId)
          }
        }
      } catch {
        // retry on next interval
      }
    }, pollMs)
    pollTimers.set(taskId, timer)
  }

  function attach(taskId: string) {
    if (activeSubscriptions.has(taskId) || pollTimers.has(taskId)) return
    const unsub = subscribe(
      taskId,
      {
        onEvent: async (ev: TaskEvent) => {
          lastEventIds.set(taskId, ev.event_id)
          const target = options.tasks.value.find((t) => t.task_id === ev.task_id)
          if (target) {
            target.status = ev.stage
            target.progress = ev.progress
            target.message = ev.message
            target.stages = { ...target.stages, [ev.stage]: ev.payload }
          }
          if (ev.stage === 'COMPLETED') {
            stopPolling(taskId)
            const caseId = (ev.payload?.case_id as string) || ev.task_id
            await options.onCompleted(caseId, ev.task_id)
          } else if (ev.stage === 'FAILED') {
            stopPolling(taskId)
          }
        },
        onError: () => {
          const existing = activeSubscriptions.get(taskId)
          if (existing) {
            existing()
            activeSubscriptions.delete(taskId)
          }
          options.onStreamError?.(taskId, 'SSE 连接中断，已自动切换为状态轮询')
          startFallbackPolling(taskId)
        },
        onDone: () => {
          activeSubscriptions.delete(taskId)
        },
      },
      lastEventIds.get(taskId),
    )
    activeSubscriptions.set(taskId, unsub)
  }

  function dispose() {
    for (const unsub of activeSubscriptions.values()) {
      unsub()
    }
    activeSubscriptions.clear()
    for (const timer of pollTimers.values()) {
      clearInterval(timer)
    }
    pollTimers.clear()
    lastEventIds.clear()
  }

  return {
    attach,
    dispose,
    activeSubscriptions,
    pollTimers,
  }
}
