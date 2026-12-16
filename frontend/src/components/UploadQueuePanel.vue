<script setup lang="ts">
import { ref } from 'vue'
import type { ReviewCase, TaskSnapshot } from '../types/dru'

const props = defineProps<{
  tasks: TaskSnapshot[]
  reviews: ReviewCase[]
  selectedCaseId: string | null
  selectedTaskId?: string | null
  activeTab: 'queue' | 'reviews'
  reviewFilter: string
  uploading: boolean
}>()

const emit = defineEmits<{
  (e: 'upload-files', files: File[]): void
  (e: 'select-task', task: TaskSnapshot): void
  (e: 'select-review', item: ReviewCase): void
  (e: 'update:activeTab', tab: 'queue' | 'reviews'): void
  (e: 'update:reviewFilter', filter: string): void
  (e: 'refresh-reviews'): void
}>()

const fileInputRef = ref<HTMLInputElement | null>(null)
const dragOver = ref(false)

const STAGES = [
  { key: 'QUEUED', label: '排队入列' },
  { key: 'DETECTING', label: 'Faster R-CNN 定位' },
  { key: 'SEGMENTING', label: 'NestedUNet 分割' },
  { key: 'CLASSIFYING', label: 'Swin-B 分级' },
  { key: 'REPORTING', label: 'VLM 报告落库' },
] as const

const STAGE_ORDER: Record<string, number> = {
  QUEUED: 0,
  DETECTING: 1,
  SEGMENTING: 2,
  CLASSIFYING: 3,
  REPORTING: 4,
  COMPLETED: 5,
  FAILED: -1,
}

function handleFileChange(ev: Event) {
  const input = ev.target as HTMLInputElement
  const files = input.files ? Array.from(input.files) : []
  if (files.length > 0) {
    emit('upload-files', files)
    input.value = ''
  }
}

function handleDrop(ev: DragEvent) {
  dragOver.value = false
  const files = ev.dataTransfer?.files ? Array.from(ev.dataTransfer.files) : []
  if (files.length > 0) {
    emit('upload-files', files)
  }
}

function stageState(task: TaskSnapshot, idx: number): 'done' | 'active' | 'pending' | 'failed' {
  if (task.status === 'FAILED') return 'failed'
  const currentIdx = STAGE_ORDER[task.status] ?? 0
  if (task.status === 'COMPLETED' || idx < currentIdx) return 'done'
  if (idx === currentIdx) return 'active'
  return 'pending'
}

function stageTiming(task: TaskSnapshot, key: string): string | null {
  const st = task.stages?.[key]
  if (!st) return null
  if (key === 'DETECTING' && typeof st.detection_ms === 'number') return `${st.detection_ms}ms`
  if (key === 'SEGMENTING' && typeof st.segmentation_ms === 'number') return `${st.segmentation_ms}ms`
  if (key === 'CLASSIFYING' && typeof st.classification_ms === 'number') return `${st.classification_ms}ms`
  return null
}

function statusBadgeClass(status: string): string {
  switch (status) {
    case 'COMPLETED':
    case 'AUTO_APPROVED':
    case 'APPROVED':
      return 'badge-ok'
    case 'PENDING_REVIEW':
    case 'IN_REVIEW':
      return 'badge-warn'
    case 'CORRECTED':
      return 'badge-info'
    case 'FAILED':
    case 'REJECTED':
      return 'badge-err'
    default:
      return 'badge-muted'
  }
}
</script>

<template>
  <aside class="panel left-panel">
    <div
      class="upload-zone"
      :class="{ 'is-dragover': dragOver, 'is-disabled': uploading }"
      @dragover.prevent="dragOver = true"
      @dragleave.prevent="dragOver = false"
      @drop.prevent="handleDrop"
      @click="fileInputRef?.click()"
    >
      <input
        ref="fileInputRef"
        type="file"
        multiple
        accept="image/png,image/jpeg,image/bmp,image/tiff"
        style="display: none"
        @change="handleFileChange"
      />
      <div class="upload-icon">+</div>
      <div class="upload-title">{{ uploading ? '正在批量入队...' : '上传腕部 X 光片（支持多图）' }}</div>
      <div class="upload-sub">拖拽或点击选择多张 PNG / JPG / BMP / TIFF</div>
    </div>

    <div class="tab-bar">
      <button
        class="tab-btn"
        :class="{ active: activeTab === 'queue' }"
        @click="emit('update:activeTab', 'queue')"
      >
        实时队列 ({{ tasks.length }})
      </button>
      <button
        class="tab-btn"
        :class="{ active: activeTab === 'reviews' }"
        @click="emit('update:activeTab', 'reviews')"
      >
        复核病例 ({{ reviews.length }})
      </button>
    </div>

    <div v-if="activeTab === 'queue'" class="scroll-list">
      <div v-if="tasks.length === 0" class="empty-hint">
        暂无分析任务，请上传腕部 X 光片体验 SSE 实时分阶段推送。
      </div>
      <div
        v-for="task in tasks"
        :key="task.task_id"
        class="list-card"
        :class="{ selected: selectedTaskId === task.task_id || selectedCaseId === task.case_id }"
        @click="emit('select-task', task)"
      >
        <div class="card-top">
          <span class="card-title" :title="task.filename">{{ task.filename }}</span>
          <span class="badge" :class="statusBadgeClass(task.status)">{{ task.status }}</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" :style="{ width: `${task.progress}%` }"></div>
        </div>
        <div class="card-msg">{{ task.message }}</div>

        <div class="stepper">
          <div
            v-for="(st, idx) in STAGES"
            :key="st.key"
            class="step-item"
            :class="`step-${stageState(task, idx)}`"
          >
            <span class="step-dot"></span>
            <span class="step-label">{{ st.label }}</span>
            <span v-if="stageTiming(task, st.key)" class="step-ms">
              {{ stageTiming(task, st.key) }}
            </span>
          </div>
        </div>
      </div>
    </div>

    <div v-else class="reviews-tab">
      <div class="filter-row">
        <select
          class="select-input"
          :value="reviewFilter"
          @change="emit('update:reviewFilter', ($event.target as HTMLSelectElement).value)"
        >
          <option value="">全部状态</option>
          <option value="PENDING_REVIEW">待复核 (PENDING_REVIEW)</option>
          <option value="IN_REVIEW">复核中 (IN_REVIEW)</option>
          <option value="CORRECTED">已纠偏 (CORRECTED)</option>
          <option value="APPROVED">已通过 (APPROVED)</option>
          <option value="AUTO_APPROVED">自动放行 (AUTO_APPROVED)</option>
          <option value="REJECTED">已驳回 (REJECTED)</option>
        </select>
        <button class="btn-ghost btn-sm" @click="emit('refresh-reviews')">刷新</button>
      </div>

      <div class="scroll-list">
        <div v-if="reviews.length === 0" class="empty-hint">当前筛选条件下暂无病例。</div>
        <div
          v-for="item in reviews"
          :key="item.case_id"
          class="list-card"
          :class="{ selected: selectedCaseId === item.case_id }"
          @click="emit('select-review', item)"
        >
          <div class="card-top">
            <span class="card-title" :title="item.filename">{{ item.filename }}</span>
            <span class="badge" :class="statusBadgeClass(item.status)">{{ item.status }}</span>
          </div>
          <div class="card-meta">
            <span>R{{ item.ai_radius_label }} ({{ (Math.max(...item.ai_radius_probs) * 100).toFixed(1) }}%)</span>
            <span>U{{ item.ai_ulna_label }} ({{ (Math.max(...item.ai_ulna_probs) * 100).toFixed(1) }}%)</span>
            <span v-if="item.needs_review" class="warn-tag">需复核</span>
          </div>
        </div>
      </div>
    </div>
  </aside>
</template>
