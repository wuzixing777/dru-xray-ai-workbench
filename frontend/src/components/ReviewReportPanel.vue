<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useCaseChat } from '../composables/useCaseChat'
import type { ReviewCase } from '../types/dru'

const props = defineProps<{
  activeCase: ReviewCase | null
  submitting: boolean
}>()

const emit = defineEmits<{
  (e: 'claim', caseId: string, reviewer: string): void
  (
    e: 'decision',
    caseId: string,
    payload: {
      action: 'APPROVE' | 'CORRECT' | 'REJECT'
      reviewer: string
      comment: string
      final_radius_label?: number | null
      final_ulna_label?: number | null
    },
  ): void
  (e: 'export-feedback'): void
}>()

const reviewerName = ref('Dr. Zhang')
const action = ref<'APPROVE' | 'CORRECT' | 'REJECT'>('APPROVE')
const finalRadius = ref<number>(0)
const finalUlna = ref<number>(0)
const comment = ref('')

const {
  messages: chatMessages,
  isStreaming: chatStreaming,
  chatSource,
  chatError,
  sendMessage: sendChatMessage,
  stopGenerating: stopChatGenerating,
  resetChat,
} = useCaseChat()

const chatInput = ref('')
const QUICK_PROMPTS = [
  '解释复核告警原因',
  '生成家长通俗解读',
  '尺桡骨纠偏要点',
]

watch(
  () => props.activeCase?.case_id,
  () => {
    resetChat()
    if (!props.activeCase) return
    finalRadius.value = props.activeCase.ai_radius_label >= 0 ? props.activeCase.ai_radius_label : 0
    finalUlna.value = props.activeCase.ai_ulna_label >= 0 ? props.activeCase.ai_ulna_label : 0
    action.value = props.activeCase.needs_review ? 'CORRECT' : 'APPROVE'
    comment.value = ''
  },
)

onBeforeUnmount(() => {
  resetChat()
})

function handleSendChat(preset?: string) {
  if (!props.activeCase) return
  const text = preset ?? chatInput.value
  if (!text.trim()) return
  if (!preset) {
    chatInput.value = ''
  }
  void sendChatMessage(props.activeCase.case_id, text)
}

const rConf = computed(() =>
  props.activeCase ? Math.max(...props.activeCase.ai_radius_probs) : 0,
)
const uConf = computed(() =>
  props.activeCase ? Math.max(...props.activeCase.ai_ulna_probs) : 0,
)

function handleClaim() {
  if (!props.activeCase || !reviewerName.value.trim()) return
  emit('claim', props.activeCase.case_id, reviewerName.value.trim())
}

function handleSubmitDecision() {
  if (!props.activeCase || !reviewerName.value.trim()) return
  emit('decision', props.activeCase.case_id, {
    action: action.value,
    reviewer: reviewerName.value.trim(),
    comment: comment.value.trim(),
    final_radius_label: action.value === 'CORRECT' ? finalRadius.value : undefined,
    final_ulna_label: action.value === 'CORRECT' ? finalUlna.value : undefined,
  })
}
</script>

<template>
  <aside class="panel right-panel">
    <div v-if="!activeCase" class="empty-hint">
      选择任意任务或复核病例后，可在此查看分级概率、结构化临床报告与人工纠偏状态机。
    </div>

    <div v-else class="right-scroll">
      <div class="section-header">
        <div>
          <div class="case-id-label">CASE {{ activeCase.case_id.slice(0, 8) }}</div>
          <h3 class="case-filename">{{ activeCase.filename }}</h3>
        </div>
        <span class="badge badge-status">{{ activeCase.status }}</span>
      </div>

      <div class="grade-grid">
        <div class="grade-card">
          <div class="grade-head">
            <span>桡骨 Radius</span>
            <strong class="grade-val radius-text">
              {{ activeCase.ai_radius_label === -1 ? '缺失' : `R${activeCase.ai_radius_label}` }}
            </strong>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar radius-bg" :style="{ width: `${rConf * 100}%` }"></div>
            <div class="conf-threshold" title="0.85 复核阈值"></div>
          </div>
          <div class="conf-meta">置信度 {{ (rConf * 100).toFixed(1) }}%</div>
        </div>

        <div class="grade-card">
          <div class="grade-head">
            <span>尺骨 Ulna</span>
            <strong class="grade-val ulna-text">
              {{ activeCase.ai_ulna_label === -1 ? '缺失' : `U${activeCase.ai_ulna_label}` }}
            </strong>
          </div>
          <div class="conf-bar-wrap">
            <div class="conf-bar ulna-bg" :style="{ width: `${uConf * 100}%` }"></div>
            <div class="conf-threshold" title="0.85 复核阈值"></div>
          </div>
          <div class="conf-meta">置信度 {{ (uConf * 100).toFixed(1) }}%</div>
        </div>
      </div>

      <div v-if="activeCase.warnings.length > 0" class="warn-box">
        <div class="warn-title">触发低置信度/异常告警</div>
        <ul>
          <li v-for="(w, i) in activeCase.warnings" :key="i">{{ w }}</li>
        </ul>
      </div>

      <div class="report-box">
        <div class="report-head">
          <span>结构化临床辅助报告</span>
          <span class="source-pill">
            {{
              activeCase.report.report_source === 'vlm'
                ? `VLM (${activeCase.report.vlm_model || 'vision'})`
                : 'Rule Fallback'
            }}
          </span>
        </div>
        <div class="report-item">
          <label>DRU 成熟度评估</label>
          <p>{{ activeCase.report.dru_assessment.maturity_summary }}</p>
        </div>
        <div class="report-item">
          <label>桡骨所见</label>
          <p>{{ activeCase.report.findings.radius_finding }}</p>
        </div>
        <div class="report-item">
          <label>尺骨所见</label>
          <p>{{ activeCase.report.findings.ulna_finding }}</p>
        </div>
        <div class="report-item">
          <label>置信度分析</label>
          <p>{{ activeCase.report.confidence_analysis }}</p>
        </div>
        <div class="report-item">
          <label>临床建议</label>
          <ul class="sugg-list">
            <li v-for="(s, i) in activeCase.report.clinical_suggestions" :key="i">{{ s }}</li>
          </ul>
        </div>
      </div>

      <div class="fsm-box">
        <div class="report-head">
          <span>人工复核状态机 (HITL)</span>
          <button class="btn-ghost btn-sm" @click="emit('export-feedback')">
            导出纠偏反馈 JSON
          </button>
        </div>

        <div v-if="activeCase.status === 'PENDING_REVIEW'" class="fsm-actions">
          <label class="field-label">审阅医师</label>
          <div class="inline-row">
            <input v-model="reviewerName" class="text-input" placeholder="输入医师姓名" />
            <button class="btn-primary" :disabled="submitting" @click="handleClaim">
              认领复核
            </button>
          </div>
        </div>

        <div v-else-if="activeCase.status === 'IN_REVIEW'" class="fsm-actions">
          <label class="field-label">审阅医师</label>
          <input v-model="reviewerName" class="text-input" />

          <label class="field-label">复核结论</label>
          <div class="action-pills">
            <button
              class="pill-btn"
              :class="{ active: action === 'APPROVE' }"
              @click="action = 'APPROVE'"
            >
              确认一致
            </button>
            <button
              class="pill-btn"
              :class="{ active: action === 'CORRECT' }"
              @click="action = 'CORRECT'"
            >
              人工纠偏
            </button>
            <button
              class="pill-btn"
              :class="{ active: action === 'REJECT' }"
              @click="action = 'REJECT'"
            >
              驳回重拍
            </button>
          </div>

          <div v-if="action === 'CORRECT'" class="correct-grid">
            <div>
              <label class="field-label">最终桡骨</label>
              <select v-model.number="finalRadius" class="select-input">
                <option :value="0">R0 (未融合)</option>
                <option :value="1">R1 (融合成熟)</option>
              </select>
            </div>
            <div>
              <label class="field-label">最终尺骨</label>
              <select v-model.number="finalUlna" class="select-input">
                <option :value="0">U0 (未融合)</option>
                <option :value="1">U1 (融合成熟)</option>
              </select>
            </div>
          </div>

          <label class="field-label">临床意见</label>
          <textarea
            v-model="comment"
            class="text-area"
            rows="2"
            placeholder="填写复核或纠偏说明..."
          ></textarea>
          <button class="btn-primary full-width" :disabled="submitting" @click="handleSubmitDecision">
            {{ submitting ? '提交中...' : '提交终审结论' }}
          </button>
        </div>

        <div v-else class="fsm-terminal">
          <div>
            终审状态：<strong>{{ activeCase.status }}</strong>
            <span v-if="activeCase.reviewer"> · 医师：{{ activeCase.reviewer }}</span>
          </div>
          <div v-if="activeCase.final_radius_label !== null">
            最终分级：R{{ activeCase.final_radius_label }} / U{{ activeCase.final_ulna_label }}
          </div>
          <div v-if="activeCase.review_comment" class="terminal-comment">
            备注：{{ activeCase.review_comment }}
          </div>
        </div>
      </div>

      <div class="chat-box">
        <div class="report-head">
          <span>AI 影像审阅助手（SSE 流式）</span>
          <span v-if="chatSource" class="source-pill">
            {{ chatSource === 'vlm' ? 'VLM' : 'Rule Fallback' }}
          </span>
        </div>
        <div class="quick-prompts">
          <button
            v-for="qp in QUICK_PROMPTS"
            :key="qp"
            class="tool-btn btn-xs"
            :disabled="chatStreaming"
            @click="handleSendChat(qp)"
          >
            {{ qp }}
          </button>
        </div>
        <div v-if="chatMessages.length > 0" class="chat-messages">
          <div
            v-for="(msg, idx) in chatMessages"
            :key="idx"
            class="chat-bubble"
            :class="`chat-${msg.role}`"
          >
            <div class="chat-role">
              {{ msg.role === 'user' ? '医师' : 'AI 助手' }}
              <span v-if="msg.streaming" class="streaming-tag">输出中...</span>
            </div>
            <div class="chat-text">{{ msg.content || '...' }}</div>
          </div>
        </div>
        <div v-if="chatError" class="chat-error">{{ chatError }}</div>
        <div class="inline-row">
          <input
            v-model="chatInput"
            class="text-input"
            placeholder="针对当前病例提问..."
            :disabled="chatStreaming"
            @keydown.enter.prevent="handleSendChat()"
          />
          <button
            v-if="chatStreaming"
            class="btn-stop"
            @click="stopChatGenerating"
          >
            停止生成
          </button>
          <button
            v-else
            class="btn-primary"
            :disabled="!chatInput.trim()"
            @click="handleSendChat()"
          >
            发送
          </button>
        </div>
      </div>

      <div v-if="activeCase.audit_logs?.length" class="audit-box">
        <div class="report-head"><span>状态流转审计日志</span></div>
        <div v-for="log in activeCase.audit_logs" :key="log.id" class="audit-item">
          <div class="audit-line">
            <strong>{{ log.from_status || 'INIT' }} → {{ log.to_status }}</strong>
            <span>{{ log.actor }}</span>
          </div>
          <div class="audit-comment">{{ log.comment }}</div>
        </div>
      </div>
    </div>
  </aside>
</template>
