export type TaskStage =
  | 'QUEUED'
  | 'DETECTING'
  | 'SEGMENTING'
  | 'CLASSIFYING'
  | 'REPORTING'
  | 'COMPLETED'
  | 'FAILED'

export type ReviewStatus =
  | 'AUTO_APPROVED'
  | 'PENDING_REVIEW'
  | 'IN_REVIEW'
  | 'APPROVED'
  | 'CORRECTED'
  | 'REJECTED'

export interface ContoursData {
  ulna: number[][][]
  radius: number[][][]
}

export interface ImageMeta {
  image_size?: [number, number]
  roi_size?: [number, number]
  bbox?: [number, number, number, number]
}

export interface StructuredClinicalReport {
  findings: {
    radius_finding: string
    ulna_finding: string
    segmentation_quality: string
  }
  dru_assessment: {
    radius_stage: string
    ulna_stage: string
    maturity_summary: string
  }
  confidence_analysis: string
  clinical_suggestions: string[]
  disclaimer: string
  report_source: 'vlm' | 'rule_fallback'
  vlm_model?: string | null
  vlm_latency_ms: number
}

export interface AuditLog {
  id: number
  case_id: string
  from_status: string | null
  to_status: string
  actor: string
  comment: string
  detail: Record<string, unknown>
  created_at: string
}

export interface ReviewCase {
  case_id: string
  filename: string
  status: ReviewStatus
  needs_review: boolean
  detection_score: number
  bbox: [number, number, number, number]
  ai_radius_label: number
  ai_radius_probs: [number, number]
  ai_ulna_label: number
  ai_ulna_probs: [number, number]
  warnings: string[]
  report: StructuredClinicalReport
  final_radius_label: number | null
  final_ulna_label: number | null
  original_image_url?: string | null
  roi_image_url?: string | null
  ulna_mask_url?: string | null
  radius_mask_url?: string | null
  overlay_image_url?: string | null
  contours?: ContoursData
  image_meta?: ImageMeta
  reviewer?: string | null
  review_comment?: string | null
  created_at: string
  updated_at: string
  audit_logs?: AuditLog[]
}

export interface TaskEvent {
  event_id: string
  task_id: string
  stage: TaskStage
  progress: number
  message: string
  timestamp: string
  payload: Record<string, unknown>
}

export interface TaskSnapshot {
  task_id: string
  case_id: string
  filename: string
  status: TaskStage
  progress: number
  message: string
  attempt: number
  original_image_url?: string | null
  stages: Record<string, Record<string, unknown>>
  result?: Record<string, unknown> | null
  error?: string | null
  created_at: string
  updated_at: string
}

export interface AnalyzeEnqueueResponse {
  task_id: string
  case_id: string
  filename: string
  status: string
  original_image_url?: string | null
  events_url: string
  result_url: string
}

export interface QueueStats {
  backend: string
  stream_length?: number
  dlq_length?: number
  tracked_tasks?: number
}

export interface DynamicBatchingStats {
  enabled: boolean
  max_batch_size?: number
  max_wait_ms?: number
  max_queue_size?: number
  current_queue_depth?: number
  total_requests?: number
  total_batches?: number
  avg_batch_size?: number
  rejected_count?: number
}

export interface HealthInfo {
  status: string
  models_loaded: boolean
  backend: string
  precision: string
  device: string
  media_backend: string
  queue_backend: string
  worker_mode: string
  vlm_configured: boolean
  max_concurrency?: number
  queue_stats?: QueueStats
  dynamic_batching?: DynamicBatchingStats
}

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
  source?: 'vlm' | 'rule_fallback'
  streaming?: boolean
}
