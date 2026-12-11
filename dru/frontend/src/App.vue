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
  submitReviewDecision,
  subscribeTaskEvents,
} from './api/client'
import CanvasWorkbench from './components/CanvasWorkbench.vue'
import ReviewReportPanel from './components/ReviewReportPanel.vue'
import UploadQueuePanel from './components/UploadQueuePanel.vue'
import type { HealthInfo, ReviewCase, TaskSnapshot } from './types/dru'

const health = ref<HealthInfo | null>(null)
const tasks = ref<TaskSnapshot[]>([])
const reviews = ref<ReviewCase[]>([])
const activeCase = ref<ReviewCase | null>(null)
const activeTab = ref<'queue' | 'reviews'>('queue')
const reviewFilter = ref('')
const uploading = ref(false)
const submitting = ref(false)
const errorBanner = ref<string | null>(null)

const activeSubscriptions = new Map<string, () => void>()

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
        attachSse(t.task_id)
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

function attachSse(taskId: string) {
  if (activeSubscriptions.has(taskId)) return
  const unsub = subscribeTaskEvents(taskId, {
    onEvent: async (ev) => {
      const target = tasks.value.find((t) => t.task_id === ev.task_id)
      if (target) {
        target.status = ev.stage
        target.progress = ev.progress
        target.message = ev.message
        target.stages = { ...target.stages, [ev.stage]: ev.payload }
      }
      if (ev.stage === 'COMPLETED') {
        await refreshReviews()
        const caseId = (ev.payload?.case_id as string) || ev.task_id
        try {
          activeCase.value = await getReviewCase(caseId)
        } catch {
          // ignore if not ready yet
        }
      }
    },
    onDone: () => {
      activeSubscriptions.delete(taskId)
    },
  })
  activeSubscriptions.set(taskId, unsub)
}

async function handleUpload(file: File) {
  errorBanner.value = null
  uploading.value = true
  try {
    const res = await analyzeImage(file)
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
    activeTab.value = 'queue'
    attachSse(res.task_id)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '上传分析失败'
  } finally {
    uploading.value = false
  }
}

async function handleSelectTask(task: TaskSnapshot) {
  if (task.status !== 'COMPLETED') return
  try {
    activeCase.value = await getReviewCase(task.case_id)
  } catch (err) {
    errorBanner.value = err instanceof Error ? err.message : '加载病例详情失败'
  }
}

async function handleSelectReview(item: ReviewCase) {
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
  for (const unsub of activeSubscriptions.values()) {
    unsub()
  }
  activeSubscriptions.clear()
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
      </div>
    </header>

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
        :uploading="uploading"
        @upload="handleUpload"
        @select-task="handleSelectTask"
        @select-review="handleSelectReview"
        @refresh-reviews="refreshReviews"
      />

      <CanvasWorkbench :active-case="activeCase" />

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
