<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  clampBbox,
  clientPointToImageCoords,
  computeCurtainRatioFromRect,
  useCanvasViewport,
} from '../composables/useCanvasViewport'
import type { ReviewCase, TaskSnapshot } from '../types/dru'

const props = withDefaults(
  defineProps<{
    activeCase: ReviewCase | null
    activeTask?: TaskSnapshot | null
    reevaluating?: boolean
  }>(),
  {
    activeTask: null,
    reevaluating: false,
  },
)

const emit = defineEmits<{
  (e: 'reevaluate-roi', caseId: string, bbox: [number, number, number, number]): void
}>()

type ViewMode = 'overlay' | 'full' | 'curtain'
type RoiDragKind = 'move' | 'nw' | 'ne' | 'sw' | 'se'

const mode = ref<ViewMode>('overlay')
const showUlna = ref(true)
const showRadius = ref(true)
const showContours = ref(true)
const maskOpacity = ref(55)
const brightness = ref(100)
const contrast = ref(100)
const invert = ref(false)

const { zoom, panX, panY, curtainRatio, resetView, onWheel } = useCanvasViewport()

const hoveredBone = ref<'ulna' | 'radius' | null>(null)
const isPanning = ref(false)
const isDraggingCurtain = ref(false)
const dragStart = ref({ x: 0, y: 0, panX: 0, panY: 0 })

// Plan C: manual ROI box editing state
const editRoiMode = ref(false)
const draftBbox = ref<[number, number, number, number] | null>(null)
const roiDragState = ref<{
  kind: RoiDragKind
  startPt: { x: number; y: number }
  startBbox: [number, number, number, number]
} | null>(null)

const canvasRef = ref<HTMLCanvasElement | null>(null)
const canvasSize = ref({ w: 512, h: 512 })
const imgCache = new Map<string, HTMLImageElement>()

let renderSeq = 0
let rafId: number | null = null

const isLiveTask = computed(
  () =>
    Boolean(props.activeTask) &&
    props.activeTask?.status !== 'COMPLETED' &&
    props.activeTask?.status !== 'FAILED',
)

const liveDet = computed(
  () =>
    (props.activeTask?.stages?.DETECTING as
      | {
          bbox?: [number, number, number, number]
          detection_score?: number
        }
      | undefined) ?? null,
)

const liveSeg = computed(
  () =>
    (props.activeTask?.stages?.SEGMENTING as
      | {
          contours?: { ulna?: number[][][]; radius?: number[][][] }
        }
      | undefined) ?? null,
)

const liveCls = computed(
  () =>
    (props.activeTask?.stages?.CLASSIFYING as
      | {
          radius_label?: number
          radius_probs?: number[]
          ulna_label?: number
          ulna_probs?: number[]
        }
      | undefined) ?? null,
)

function loadImg(url?: string | null): Promise<HTMLImageElement | null> {
  if (!url) return Promise.resolve(null)
  const cached = imgCache.get(url)
  if (cached && cached.complete && cached.naturalWidth > 0) {
    return Promise.resolve(cached)
  }
  return new Promise((resolve) => {
    const img = new Image()
    img.crossOrigin = 'anonymous'
    img.onload = () => {
      imgCache.set(url, img)
      resolve(img)
    }
    img.onerror = () => resolve(null)
    img.src = url
  })
}

const hasOriginal = computed(() => Boolean(props.activeCase?.original_image_url))
const hasDecoupledMasks = computed(() =>
  Boolean(props.activeCase?.ulna_mask_url || props.activeCase?.radius_mask_url),
)

const svgViewBox = computed(() => `0 0 ${canvasSize.value.w} ${canvasSize.value.h}`)

const ulnaPolygons = computed(() =>
  (props.activeCase?.contours?.ulna || []).map((pts) =>
    pts.map(([x, y]) => `${x},${y}`).join(' '),
  ),
)

const radiusPolygons = computed(() =>
  (props.activeCase?.contours?.radius || []).map((pts) =>
    pts.map(([x, y]) => `${x},${y}`).join(' '),
  ),
)

const liveUlnaPolygons = computed(() => {
  const ox = liveDet.value?.bbox?.[0] ?? 0
  const oy = liveDet.value?.bbox?.[1] ?? 0
  return (liveSeg.value?.contours?.ulna || []).map((pts) =>
    pts.map(([x, y]) => `${x + ox},${y + oy}`).join(' '),
  )
})

const liveRadiusPolygons = computed(() => {
  const ox = liveDet.value?.bbox?.[0] ?? 0
  const oy = liveDet.value?.bbox?.[1] ?? 0
  return (liveSeg.value?.contours?.radius || []).map((pts) =>
    pts.map(([x, y]) => `${x + ox},${y + oy}`).join(' '),
  )
})

const liveBboxRect = computed(() => {
  const b = liveDet.value?.bbox
  if (!b || b.length !== 4) return null
  return {
    x: b[0],
    y: b[1],
    w: Math.max(1, b[2] - b[0]),
    h: Math.max(1, b[3] - b[1]),
  }
})

const activeBbox = computed<[number, number, number, number] | null>(() => {
  if (editRoiMode.value && draftBbox.value) return draftBbox.value
  const b = props.activeCase?.bbox
  if (!b || b.length !== 4) return null
  return b
})

const bboxRect = computed(() => {
  const b = activeBbox.value
  if (!b) return null
  return {
    x: b[0],
    y: b[1],
    w: Math.max(1, b[2] - b[0]),
    h: Math.max(1, b[3] - b[1]),
  }
})

async function renderCanvas() {
  const seq = ++renderSeq
  const canvas = canvasRef.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  if (isLiveTask.value && props.activeTask) {
    const baseImg = await loadImg(props.activeTask.original_image_url)
    if (seq !== renderSeq || !baseImg) return
    const w = baseImg.naturalWidth || 512
    const h = baseImg.naturalHeight || 512
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }
    canvasSize.value = { w, h }
    ctx.clearRect(0, 0, w, h)
    ctx.save()
    ctx.filter = `brightness(${brightness.value}%) contrast(${contrast.value}%) invert(${
      invert.value ? 100 : 0
    }%)`
    ctx.drawImage(baseImg, 0, 0, w, h)
    ctx.restore()
    return
  }

  const c = props.activeCase
  if (!c) return

  const baseUrl =
    mode.value === 'full'
      ? c.original_image_url || c.roi_image_url || c.overlay_image_url
      : c.roi_image_url || c.overlay_image_url || c.original_image_url

  const baseImg = await loadImg(baseUrl)
  if (seq !== renderSeq || !baseImg) return

  const w = baseImg.naturalWidth || 512
  const h = baseImg.naturalHeight || 512
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  canvasSize.value = { w, h }

  ctx.clearRect(0, 0, w, h)
  ctx.save()
  ctx.filter = `brightness(${brightness.value}%) contrast(${contrast.value}%) invert(${
    invert.value ? 100 : 0
  }%)`
  ctx.drawImage(baseImg, 0, 0, w, h)
  ctx.restore()

  if (mode.value === 'full') return

  const [ulnaImg, radiusImg, fallbackOverlay] = await Promise.all([
    showUlna.value ? loadImg(c.ulna_mask_url) : Promise.resolve(null),
    showRadius.value ? loadImg(c.radius_mask_url) : Promise.resolve(null),
    !hasDecoupledMasks.value ? loadImg(c.overlay_image_url) : Promise.resolve(null),
  ])
  if (seq !== renderSeq) return

  const drawMasks = () => {
    ctx.save()
    ctx.globalAlpha = maskOpacity.value / 100
    if (hasDecoupledMasks.value) {
      if (ulnaImg) ctx.drawImage(ulnaImg, 0, 0, w, h)
      if (radiusImg) ctx.drawImage(radiusImg, 0, 0, w, h)
    } else if (fallbackOverlay && (showUlna.value || showRadius.value)) {
      ctx.drawImage(fallbackOverlay, 0, 0, w, h)
    }
    ctx.restore()
  }

  if (mode.value === 'overlay') {
    drawMasks()
  } else if (mode.value === 'curtain') {
    const splitX = Math.round(w * curtainRatio.value)
    ctx.save()
    ctx.beginPath()
    ctx.rect(splitX, 0, w - splitX, h)
    ctx.clip()
    drawMasks()
    ctx.restore()
  }
}

function scheduleRender() {
  if (rafId !== null) return
  rafId = requestAnimationFrame(() => {
    rafId = null
    void renderCanvas()
  })
}

function resetFilters() {
  brightness.value = 100
  contrast.value = 100
  invert.value = false
}

function enterEditRoi() {
  if (!props.activeCase?.original_image_url) return
  mode.value = 'full'
  draftBbox.value = [...props.activeCase.bbox] as [number, number, number, number]
  editRoiMode.value = true
}

function cancelEditRoi() {
  editRoiMode.value = false
  draftBbox.value = null
  roiDragState.value = null
}

function confirmReevaluateRoi() {
  if (!props.activeCase || !draftBbox.value) return
  emit('reevaluate-roi', props.activeCase.case_id, draftBbox.value)
  editRoiMode.value = false
}

function startRoiDrag(kind: RoiDragKind, ev: PointerEvent) {
  if (!editRoiMode.value || !draftBbox.value || !canvasRef.value) return
  ev.stopPropagation()
  const rect = canvasRef.value.getBoundingClientRect()
  const pt = clientPointToImageCoords(
    ev.clientX,
    ev.clientY,
    rect,
    canvasSize.value.w,
    canvasSize.value.h,
  )
  roiDragState.value = {
    kind,
    startPt: pt,
    startBbox: [...draftBbox.value] as [number, number, number, number],
  }
}

function onStagePointerDown(ev: PointerEvent) {
  if (isDraggingCurtain.value || roiDragState.value) return
  isPanning.value = true
  dragStart.value = {
    x: ev.clientX,
    y: ev.clientY,
    panX: panX.value,
    panY: panY.value,
  }
}

function onStagePointerMove(ev: PointerEvent) {
  if (roiDragState.value && canvasRef.value) {
    const rect = canvasRef.value.getBoundingClientRect()
    const pt = clientPointToImageCoords(
      ev.clientX,
      ev.clientY,
      rect,
      canvasSize.value.w,
      canvasSize.value.h,
    )
    const dx = pt.x - roiDragState.value.startPt.x
    const dy = pt.y - roiDragState.value.startPt.y
    const [sx1, sy1, sx2, sy2] = roiDragState.value.startBbox
    let next: [number, number, number, number] = [sx1, sy1, sx2, sy2]

    switch (roiDragState.value.kind) {
      case 'move':
        next = [sx1 + dx, sy1 + dy, sx2 + dx, sy2 + dy]
        break
      case 'nw':
        next = [sx1 + dx, sy1 + dy, sx2, sy2]
        break
      case 'ne':
        next = [sx1, sy1 + dy, sx2 + dx, sy2]
        break
      case 'sw':
        next = [sx1 + dx, sy1, sx2, sy2 + dy]
        break
      case 'se':
        next = [sx1, sy1, sx2 + dx, sy2 + dy]
        break
    }
    draftBbox.value = clampBbox(next, canvasSize.value.w, canvasSize.value.h)
    return
  }

  if (isDraggingCurtain.value && canvasRef.value) {
    const rect = canvasRef.value.getBoundingClientRect()
    curtainRatio.value = computeCurtainRatioFromRect(ev.clientX, rect)
    return
  }

  if (!isPanning.value) return
  panX.value = dragStart.value.panX + (ev.clientX - dragStart.value.x)
  panY.value = dragStart.value.panY + (ev.clientY - dragStart.value.y)
}

function onStagePointerUp() {
  isPanning.value = false
  isDraggingCurtain.value = false
  roiDragState.value = null
}

watch(
  () => props.activeCase?.case_id,
  () => {
    resetView()
    cancelEditRoi()
    if (!hasOriginal.value && mode.value === 'full') {
      mode.value = 'overlay'
    }
    scheduleRender()
  },
)

watch(
  () => [props.activeCase?.updated_at, props.activeTask?.task_id, props.activeTask?.status],
  () => {
    scheduleRender()
  },
)

watch(mode, (newMode) => {
  if (newMode !== 'full' && editRoiMode.value) {
    cancelEditRoi()
  }
})

watch([mode, showUlna, showRadius, maskOpacity, curtainRatio, brightness, contrast, invert], () => {
  scheduleRender()
})

onMounted(() => {
  scheduleRender()
})

onBeforeUnmount(() => {
  if (rafId !== null) {
    cancelAnimationFrame(rafId)
    rafId = null
  }
})
</script>

<template>
  <section class="panel center-panel">
    <div class="toolbar">
      <div class="mode-group">
        <button
          class="tool-btn"
          :class="{ active: mode === 'full' }"
          :disabled="!hasOriginal || isLiveTask"
          @click="mode = 'full'"
        >
          全图定位 (ROI)
        </button>
        <button
          class="tool-btn"
          :class="{ active: mode === 'overlay' }"
          :disabled="isLiveTask"
          @click="mode = 'overlay'"
        >
          图层叠加
        </button>
        <button
          class="tool-btn"
          :class="{ active: mode === 'curtain' }"
          :disabled="isLiveTask"
          @click="mode = 'curtain'"
        >
          卷帘对比
        </button>
        <button
          v-if="hasOriginal && !isLiveTask && !editRoiMode"
          class="tool-btn"
          @click="enterEditRoi"
        >
          微调 ROI 框
        </button>
        <template v-if="editRoiMode">
          <button
            class="btn-primary btn-sm"
            :disabled="reevaluating"
            @click="confirmReevaluateRoi"
          >
            {{ reevaluating ? '重评中...' : '按新 ROI 重新推理' }}
          </button>
          <button class="tool-btn" :disabled="reevaluating" @click="cancelEditRoi">取消</button>
        </template>
      </div>

      <div v-if="mode !== 'full' && !isLiveTask" class="layer-group">
        <label class="check-chip ulna-chip">
          <input v-model="showUlna" type="checkbox" />
          <span>尺骨 Ulna</span>
        </label>
        <label class="check-chip radius-chip">
          <input v-model="showRadius" type="checkbox" />
          <span>桡骨 Radius</span>
        </label>
        <label class="check-chip">
          <input v-model="showContours" type="checkbox" />
          <span>SVG 轮廓</span>
        </label>
        <label class="slider-wrap">
          <span>透明度 {{ maskOpacity }}%</span>
          <input v-model.number="maskOpacity" type="range" min="0" max="100" />
        </label>
      </div>
    </div>

    <div class="toolbar toolbar-sub">
      <label class="slider-wrap">
        <span>亮度 {{ brightness }}%</span>
        <input v-model.number="brightness" type="range" min="50" max="160" />
      </label>
      <label class="slider-wrap">
        <span>对比度 {{ contrast }}%</span>
        <input v-model.number="contrast" type="range" min="50" max="200" />
      </label>
      <button class="tool-btn" :class="{ active: invert }" @click="invert = !invert">
        反色 (负片)
      </button>
      <button class="tool-btn" @click="resetFilters">重置窗宽</button>
      <span class="zoom-readout">{{ Math.round(zoom * 100) }}%</span>
      <button class="tool-btn" @click="resetView">复位视图</button>
    </div>

    <div
      class="canvas-stage"
      @wheel="onWheel"
      @pointerdown="onStagePointerDown"
      @pointermove="onStagePointerMove"
      @pointerup="onStagePointerUp"
      @pointerleave="onStagePointerUp"
    >
      <div v-if="!activeCase && !isLiveTask" class="stage-empty">
        请在左侧上传腕部 X 光片，或选择一个复核病例进入 Canvas/SVG 审阅工作台。
      </div>

      <template v-else>
        <div v-if="isLiveTask && activeTask" class="live-hud">
          <span class="live-dot"></span>
          <span>实时推理流 · {{ activeTask.status }} ({{ activeTask.progress }}%)</span>
          <span v-if="liveCls" class="live-cls-pill">
            R{{ liveCls.radius_label }} / U{{ liveCls.ulna_label }}
          </span>
        </div>

        <div
          class="canvas-transform"
          :style="{
            transform: `translate(${panX}px, ${panY}px) scale(${zoom})`,
          }"
        >
          <canvas ref="canvasRef" class="main-canvas"></canvas>

          <svg
            v-if="isLiveTask"
            class="svg-overlay"
            :viewBox="svgViewBox"
            preserveAspectRatio="xMidYMid meet"
          >
            <g v-if="liveBboxRect">
              <rect
                :x="liveBboxRect.x"
                :y="liveBboxRect.y"
                :width="liveBboxRect.w"
                :height="liveBboxRect.h"
                fill="rgba(56, 189, 248, 0.08)"
                stroke="#38bdf8"
                stroke-width="3"
                stroke-dasharray="8 4"
              />
              <text
                :x="liveBboxRect.x"
                :y="Math.max(18, liveBboxRect.y - 8)"
                fill="#38bdf8"
                font-size="16"
                font-weight="600"
              >
                ROI {{ ((liveDet?.detection_score ?? 0) * 100).toFixed(1) }}%
              </text>
            </g>
            <g v-if="liveSeg">
              <polygon
                v-for="(pts, i) in liveUlnaPolygons"
                :key="`lu-${i}`"
                :points="pts"
                class="contour-poly contour-ulna"
              />
              <polygon
                v-for="(pts, i) in liveRadiusPolygons"
                :key="`lr-${i}`"
                :points="pts"
                class="contour-poly contour-radius"
              />
            </g>
          </svg>

          <svg
            v-else-if="mode === 'full' && bboxRect && activeCase"
            class="svg-overlay"
            :viewBox="svgViewBox"
            preserveAspectRatio="xMidYMid meet"
          >
            <rect
              :x="bboxRect.x"
              :y="bboxRect.y"
              :width="bboxRect.w"
              :height="bboxRect.h"
              :fill="editRoiMode ? 'rgba(245, 158, 11, 0.12)' : 'rgba(56, 189, 248, 0.08)'"
              :stroke="editRoiMode ? '#f59e0b' : '#38bdf8'"
              stroke-width="3"
              stroke-dasharray="8 4"
              class="roi-rect"
              @pointerdown="editRoiMode ? startRoiDrag('move', $event) : undefined"
              @click.stop="!editRoiMode ? (mode = 'overlay') : undefined"
            />
            <text
              :x="bboxRect.x"
              :y="Math.max(18, bboxRect.y - 8)"
              :fill="editRoiMode ? '#fbbf24' : '#38bdf8'"
              font-size="16"
              font-weight="600"
            >
              {{
                editRoiMode
                  ? `手动 ROI [${bboxRect.x}, ${bboxRect.y}, ${bboxRect.x + bboxRect.w}, ${bboxRect.y + bboxRect.h}]`
                  : `DRU ROI (${(activeCase.detection_score * 100).toFixed(1)}%) · 点击进入局部`
              }}
            </text>
            <g v-if="editRoiMode">
              <circle
                :cx="bboxRect.x"
                :cy="bboxRect.y"
                r="7"
                class="roi-handle roi-handle-nwse"
                @pointerdown="startRoiDrag('nw', $event)"
              />
              <circle
                :cx="bboxRect.x + bboxRect.w"
                :cy="bboxRect.y"
                r="7"
                class="roi-handle roi-handle-nesw"
                @pointerdown="startRoiDrag('ne', $event)"
              />
              <circle
                :cx="bboxRect.x"
                :cy="bboxRect.y + bboxRect.h"
                r="7"
                class="roi-handle roi-handle-nesw"
                @pointerdown="startRoiDrag('sw', $event)"
              />
              <circle
                :cx="bboxRect.x + bboxRect.w"
                :cy="bboxRect.y + bboxRect.h"
                r="7"
                class="roi-handle roi-handle-nwse"
                @pointerdown="startRoiDrag('se', $event)"
              />
            </g>
          </svg>

          <svg
            v-else-if="mode === 'overlay' && showContours && activeCase"
            class="svg-overlay"
            :viewBox="svgViewBox"
            preserveAspectRatio="xMidYMid meet"
          >
            <g v-if="showUlna">
              <polygon
                v-for="(pts, i) in ulnaPolygons"
                :key="`u-${i}`"
                :points="pts"
                class="contour-poly contour-ulna"
                :class="{ highlighted: hoveredBone === 'ulna' }"
                @mouseenter="hoveredBone = 'ulna'"
                @mouseleave="hoveredBone = null"
              />
            </g>
            <g v-if="showRadius">
              <polygon
                v-for="(pts, i) in radiusPolygons"
                :key="`r-${i}`"
                :points="pts"
                class="contour-poly contour-radius"
                :class="{ highlighted: hoveredBone === 'radius' }"
                @mouseenter="hoveredBone = 'radius'"
                @mouseleave="hoveredBone = null"
              />
            </g>
          </svg>

          <div
            v-if="mode === 'curtain' && !isLiveTask"
            class="curtain-divider"
            :style="{ left: `${curtainRatio * 100}%`, width: `${2 / zoom}px` }"
            @pointerdown.stop="isDraggingCurtain = true"
          >
            <div
              class="curtain-handle"
              :style="{ transform: `translateY(-50%) scale(${1 / zoom})` }"
            >
              ⇄
            </div>
            <span
              class="curtain-tag curtain-left"
              :style="{ transform: `scale(${1 / zoom})`, transformOrigin: 'top right' }"
            >
              原 ROI
            </span>
            <span
              class="curtain-tag curtain-right"
              :style="{ transform: `scale(${1 / zoom})`, transformOrigin: 'top left' }"
            >
              掩码叠加
            </span>
          </div>
        </div>

        <div v-if="hoveredBone && activeCase && !isLiveTask" class="hover-tooltip">
          <template v-if="hoveredBone === 'ulna'">
            尺骨 Ulna · U{{ activeCase.ai_ulna_label }} (置信度
            {{ (Math.max(...activeCase.ai_ulna_probs) * 100).toFixed(1) }}%)
          </template>
          <template v-else>
            桡骨 Radius · R{{ activeCase.ai_radius_label }} (置信度
            {{ (Math.max(...activeCase.ai_radius_probs) * 100).toFixed(1) }}%)
          </template>
        </div>
      </template>
    </div>
  </section>
</template>
