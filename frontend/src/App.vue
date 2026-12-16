<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  analyzeImage,
  claimReviewCase,
  exportFeedbackJson,
  getHealth,
  getReviewCase,
  listReviews,
  listTasks,
  reevaluateCaseRoi,
  submitReviewDecision,
} from './api/client'
import CanvasWorkbench from './components/CanvasWorkbench.vue'
import ReviewReportPanel from './components/ReviewReportPanel.vue'
import UploadQueuePanel from './components/UploadQueuePanel.vue'
import { useTaskStream } from './composables/useTaskStream'
import type { HealthInfo, ReviewCase, TaskSnapshot } from './types/dru'

const health = ref<HealthInfo | null>(null)
const tasks = ref<TaskSnapshot[]>([])
const reviews = ref<ReviewCase[]>([])
const activeCase = ref<ReviewCase | null>(null)
const activeTask = ref<TaskSnapshot | null>(null)
const activeTab = ref<'queue' | 'reviews'>('queue')
const reviewFilter = ref('')
const uploading = ref(false)
const submitting = ref(false)
const reevaluating = ref(false)
const showMonitor = ref(false)
const errorBanner = ref<string | null>(null)

const taskStream = useTaskStream({
  tasks,
  onCompleted: async (caseId, taskId) => {
    await refreshReviews()
    await refreshHealth()
    if (activeTask.value?.task_id === taskId || !activeCase.value) {
      try {
        activeCase.value = await getReviewCase(caseId)
        activeTask.value = null
      } catch {
        // ignore if not ready yet
      }
    }
  },
})

async function refreshHealth() {
  try {
    health.value = await getHealth()
  } catch {
    // non-fatal
  }
}

async function loadInitial() {
  try {
    const [h, tList, rList] = await Promise.all([
      getHealth(),
      listTasks(30),
      listReviews(reviewFilter.value || undefined),
    ])
    health.value = h
    tasks.value = tList
    reviews.value = rList
    for (const t of tList) {
      if (t.status !== 'COMPLETED' && t.status !== 'FAILED') {
        taskStream.attach(t.task_id)
      }
    }
    if (!activeCase.value && rList.length > 0) {
      activeCase.value = await getReviewCase(rList[0].case_id)
    }
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '初始化加载失败'
  }
}

async function refreshReviews() {
  try {
    reviews.value = await listReviews(reviewFilter.value || undefined)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '刷新复核队列失败'
  }
}

async function handleUploadFiles(files: File[]) {
  if (files.length === 0) return
  errorBanner.value = null
  uploading.value = true
  try {
    const settled = await Promise.allSettled(files.map((file) => analyzeImage(file)))
    const errors: string[] = []
    for (let i = 0; i < settled.length; i++) {
      const outcome = settled[i]
      if (outcome.status === 'fulfilled') {
        const res = outcome.value
        const now = new Date().toISOString()
        const newTask: TaskSnapshot = {
          task_id: res.task_id,
          case_id: res.case_id,
          filename: res.filename,
          status: 'QUEUED',
          progress: 5,
          message: '任务已入列，等待 GPU Worker 消费',
          attempt: 1,
          original_image_url: res.original_image_url,
          stages: {},
          created_at: now,
          updated_at: now,
        }
        tasks.value = [newTask, ...tasks.value]
        activeTask.value = newTask
        activeTab.value = 'queue'
        taskStream.attach(res.task_id)
      } else {
        const msg = outcome.reason instanceof Error ? outcome.reason.message : '上传失败'
        errors.push(`${files[i].name}: ${msg}`)
      }
    }
    if (errors.length > 0) {
      errorBanner.value = `部分文件入队失败：${errors.join('；')}`
    }
    await refreshHealth()
  } finally {
    uploading.value = false
  }
}

async function handleSelectTask(task: TaskSnapshot) {
  if (task.status !== 'COMPLETED') {
    activeTask.value = task
    return
  }
  activeTask.value = null
  try {
    activeCase.value = await getReviewCase(task.case_id)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '加载病例详情失败'
  }
}

async function handleSelectReview(item: ReviewCase) {
  activeTask.value = null
  try {
    activeCase.value = await getReviewCase(item.case_id)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '加载病例详情失败'
  }
}

async function handleClaim(caseId: string, reviewer: string) {
  submitting.value = true
  errorBanner.value = null
  try {
    activeCase.value = await claimReviewCase(caseId, reviewer)
    await refreshReviews()
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '认领复核失败'
  } finally {
    submitting.value = false
  }
}

async function handleDecision(
  caseId: string,
  payload: {
    action: 'APPROVE' | 'CORRECT' | 'REJECT'
    reviewer: string
    comment: string
    final_radius_label?: number | null
    final_ulna_label?: number | null
  },
) {
  submitting.value = true
  errorBanner.value = null
  try {
    activeCase.value = await submitReviewDecision(caseId, payload)
    await refreshReviews()
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '提交终审失败'
  } finally {
    submitting.value = false
  }
}

async function handleReevaluateRoi(
  caseId: string,
  bbox: [number, number, number, number],
) {
  reevaluating.value = true
  errorBanner.value = null
  try {
    const res = await reevaluateCaseRoi(
      caseId,
      bbox,
      activeCase.value?.reviewer || 'reviewer',
    )
    if (res.mode === 'sync') {
      activeCase.value = res.reviewCase
      await refreshReviews()
    } else {
      const now = new Date().toISOString()
      const newTask: TaskSnapshot = {
        task_id: res.task.task_id,
        case_id: res.task.case_id,
        filename: res.task.filename,
        status: 'QUEUED',
        progress: 5,
        message: 'ROI 重评任务已入列，等待 GPU Worker 消费',
        attempt: 1,
        original_image_url: res.task.original_image_url,
        stages: {},
        created_at: now,
        updated_at: now,
      }
      tasks.value = [newTask, ...tasks.value]
      activeTask.value = newTask
      activeTab.value = 'queue'
      taskStream.attach(res.task.task_id)
      await refreshHealth()
    }
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : 'ROI 重新推理失败'
  } finally {
    reevaluating.value = false
  }
}

async function handleExportFeedback() {
  try {
    const data = await exportFeedbackJson()
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `dru_feedback_${new Date().toISOString().slice(0, 10)}.json`
    a.click()
    URL.revokeObjectURL(url)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '导出反馈失败'
  }
}

watch(reviewFilter, () => {
  refreshReviews()
})

onMounted(() => {
  loadInitial()
})

onBeforeUnmount(() => {
  taskStream.dispose()
})
</script>

<template>
  <div class="app-shell">
    <header class="top-bar">
      <div class="brand">
        <span class="brand-dot"></span>
        <h1>DRU 骨龄智能影像审阅工作台</h1>
        <span class="brand-sub">Redis Streams + SSE + Canvas/SVG</span>
      </div>
      <div v-if="health" class="status-chips">
        <span class="chip">推理: {{ health.backend }} / {{ health.precision }}</span>
        <span class="chip">队列: {{ health.queue_backend }} ({{ health.worker_mode }})</span>
        <span class="chip">存储: {{ health.media_backend }}</span>
        <span class="chip">{{ health.vlm_configured ? 'VLM 已接入' : 'Rule Fallback' }}</span>
        <button class="tool-btn btn-sm" @click="showMonitor = !showMonitor">
          {{ showMonitor ? '收起监控' : '系统监控' }}
        </button>
      </div>
    </header>

    <div v-if="showMonitor && health" class="monitor-drawer">
      <div class="monitor-item">
        <span class="monitor-label">队列后端</span>
        <strong>{{ health.queue_stats?.backend || health.queue_backend }}</strong>
      </div>
      <div class="monitor-item">
        <span class="monitor-label">待消费队列长度</span>
        <strong>{{ health.queue_stats?.stream_length ?? 0 }}</strong>
      </div>
      <div class="monitor-item">
        <span class="monitor-label">死信队列 (DLQ)</span>
        <strong>{{ health.queue_stats?.dlq_length ?? 0 }}</strong>
      </div>
      <div class="monitor-item">
        <span class="monitor-label">动态微批</span>
        <strong>{{ health.dynamic_batching?.enabled ? '开启' : '关闭' }}</strong>
      </div>
      <div class="monitor-item">
        <span class="monitor-label">累计微批 / 平均批大小</span>
        <strong>
          {{ health.dynamic_batching?.total_batches ?? 0 }} /
          {{ health.dynamic_batching?.avg_batch_size ?? 0 }}
        </strong>
      </div>
      <div class="monitor-item">
        <span class="monitor-label">背压拒绝数</span>
        <strong>{{ health.dynamic_batching?.rejected_count ?? 0 }}</strong>
      </div>
      <button class="btn-ghost btn-sm" @click="refreshHealth">刷新指标</button>
    </div>

    <div v-if="errorBanner" class="error-banner">
      <span>{{ errorBanner }}</span>
      <button class="btn-ghost btn-sm" @click="errorBanner = null">关闭</button>
    </div>

    <main class="workbench-grid">
      <UploadQueuePanel
        v-model:active-tab="activeTab"
        v-model:review-filter="reviewFilter"
        :tasks="tasks"
        :reviews="reviews"
        :selected-case-id="activeCase?.case_id || null"
        :selected-task-id="activeTask?.task_id || null"
        :uploading="uploading"
        @upload-files="handleUploadFiles"
        @select-task="handleSelectTask"
        @select-review="handleSelectReview"
        @refresh-reviews="refreshReviews"
      />

      <CanvasWorkbench
        :active-case="activeCase"
        :active-task="activeTask"
        :reevaluating="reevaluating"
        @reevaluate-roi="handleReevaluateRoi"
      />

      <ReviewReportPanel
        :active-case="activeCase"
        :submitting="submitting"
        @claim="handleClaim"
        @decision="handleDecision"
        @export-feedback="handleExportFeedback"
      />
    </main>
  </div>
</template>
