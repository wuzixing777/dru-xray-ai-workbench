<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import type { ReviewCase } from '../types/dru'

const props = defineProps<{
  activeCase: ReviewCase | null
}>()

type ViewMode = 'overlay' | 'full' | 'curtain'

const mode = ref<ViewMode>('overlay')
const showUlna = ref(true)
const showRadius = ref(true)
const showContours = ref(true)
const maskOpacity = ref(55)
const curtainRatio = ref(0.5)

const zoom = ref(1)
const panX = ref(0)
const panY = ref(0)
const brightness = ref(100)
const contrast = ref(100)
const invert = ref(false)

const hoveredBone = ref<'ulna' | 'radius' | null>(null)
const isPanning = ref(false)
const isDraggingCurtain = ref(false)
const dragStart = ref({ x: 0, y: 0, panX: 0, panY: 0 })

const stageRef = ref<HTMLDivElement | null>(null)
const canvasRef = ref<HTMLCanvasElement | null>(null)

const canvasSize = ref({ w: 512, h: 512 })
const imgCache = new Map<string, HTMLImageElement>()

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

const bboxRect = computed(() => {
  const b = props.activeCase?.bbox
  if (!b || b.length !== 4) return null
  return {
    x: b[0],
    y: b[1],
    w: Math.max(1, b[2] - b[0]),
    h: Math.max(1, b[3] - b[1]),
  }
})

async function renderCanvas() {
  const canvas = canvasRef.value
  const c = props.activeCase
  if (!canvas || !c) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  const baseUrl =
    mode.value === 'full'
      ? c.original_image_url || c.roi_image_url || c.overlay_image_url
      : c.roi_image_url || c.overlay_image_url || c.original_image_url

  const baseImg = await loadImg(baseUrl)
  if (!baseImg) return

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

function resetView() {
  zoom.value = 1
  panX.value = 0
  panY.value = 0
}

function resetFilters() {
  brightness.value = 100
  contrast.value = 100
  invert.value = false
}

function onWheel(ev: WheelEvent) {
  ev.preventDefault()
  const factor = ev.deltaY < 0 ? 1.12 : 0.89
  zoom.value = Math.min(5, Math.max(0.5, Number((zoom.value * factor).toFixed(2))))
}

function onStagePointerDown(ev: PointerEvent) {
  if (isDraggingCurtain.value) return
  isPanning.value = true
  dragStart.value = {
    x: ev.clientX,
    y: ev.clientY,
    panX: panX.value,
    panY: panY.value,
  }
}

function onStagePointerMove(ev: PointerEvent) {
  if (isDraggingCurtain.value && stageRef.value) {
    const rect = stageRef.value.getBoundingClientRect()
    const ratio = (ev.clientX - rect.left) / Math.max(1, rect.width)
    curtainRatio.value = Math.min(0.95, Math.max(0.05, ratio))
    return
  }
  if (!isPanning.value) return
  panX.value = dragStart.value.panX + (ev.clientX - dragStart.value.x)
  panY.value = dragStart.value.panY + (ev.clientY - dragStart.value.y)
}

function onStagePointerUp() {
  isPanning.value = false
  isDraggingCurtain.value = false
}

watch(
  () => props.activeCase?.case_id,
  () => {
    resetView()
    if (!hasOriginal.value && mode.value === 'full') {
      mode.value = 'overlay'
    }
    renderCanvas()
  },
)

watch([mode, showUlna, showRadius, maskOpacity, curtainRatio, brightness, contrast, invert], () => {
  renderCanvas()
})

onMounted(() => {
  renderCanvas()
})
</script>

<template>
  <section class="panel center-panel">
    <div class="toolbar">
      <div class="mode-group">
        <button
          class="tool-btn"
          :class="{ active: mode === 'full' }"
          :disabled="!hasOriginal"
          @click="mode = 'full'"
        >
          全图定位 (ROI)
        </button>
        <button
          class="tool-btn"
          :class="{ active: mode === 'overlay' }"
          @click="mode = 'overlay'"
        >
          图层叠加
        </button>
        <button
          class="tool-btn"
          :class="{ active: mode === 'curtain' }"
          @click="mode = 'curtain'"
        >
          卷帘对比
        </button>
      </div>

      <div v-if="mode !== 'full'" class="layer-group">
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
      ref="stageRef"
      class="canvas-stage"
      @wheel="onWheel"
      @pointerdown="onStagePointerDown"
      @pointermove="onStagePointerMove"
      @pointerup="onStagePointerUp"
      @pointerleave="onStagePointerUp"
    >
      <div v-if="!activeCase" class="stage-empty">
        请在左侧上传腕部 X 光片，或选择一个复核病例进入 Canvas/SVG 审阅工作台。
      </div>

      <template v-else>
        <div
          class="canvas-transform"
          :style="{
            transform: `translate(${panX}px, ${panY}px) scale(${zoom})`,
          }"
        >
          <canvas ref="canvasRef" class="main-canvas"></canvas>

          <svg
            v-if="mode === 'full' && bboxRect"
            class="svg-overlay"
            :viewBox="svgViewBox"
            preserveAspectRatio="xMidYMid meet"
          >
            <rect
              :x="bboxRect.x"
              :y="bboxRect.y"
              :width="bboxRect.w"
              :height="bboxRect.h"
              fill="rgba(56, 189, 248, 0.08)"
              stroke="#38bdf8"
              stroke-width="3"
              stroke-dasharray="8 4"
              class="roi-rect"
              @click.stop="mode = 'overlay'"
            />
            <text
              :x="bboxRect.x"
              :y="Math.max(18, bboxRect.y - 8)"
              fill="#38bdf8"
              font-size="16"
              font-weight="600"
            >
              DRU ROI ({{ (activeCase.detection_score * 100).toFixed(1) }}%) · 点击进入局部
            </text>
          </svg>

          <svg
            v-else-if="mode === 'overlay' && showContours"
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
        </div>

        <div
          v-if="mode === 'curtain'"
          class="curtain-divider"
          :style="{ left: `${curtainRatio * 100}%` }"
          @pointerdown.stop="isDraggingCurtain = true"
        >
          <div class="curtain-handle">⇄</div>
          <span class="curtain-tag curtain-left">原 ROI</span>
          <span class="curtain-tag curtain-right">掩码叠加</span>
        </div>

        <div v-if="hoveredBone && activeCase" class="hover-tooltip">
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
