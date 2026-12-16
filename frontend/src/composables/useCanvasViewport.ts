import { ref } from 'vue'

export interface RectBounds {
  left: number
  top: number
  width: number
  height: number
}

export function computeCurtainRatioFromRect(
  clientX: number,
  rect: Pick<RectBounds, 'left' | 'width'>,
): number {
  const ratio = (clientX - rect.left) / Math.max(1, rect.width)
  return Math.min(0.95, Math.max(0.05, Number(ratio.toFixed(4))))
}

export function clientPointToImageCoords(
  clientX: number,
  clientY: number,
  rect: RectBounds,
  imgW: number,
  imgH: number,
): { x: number; y: number } {
  const nx = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)))
  const ny = Math.min(1, Math.max(0, (clientY - rect.top) / Math.max(1, rect.height)))
  return {
    x: Math.round(nx * imgW),
    y: Math.round(ny * imgH),
  }
}

export function clampBbox(
  bbox: [number, number, number, number],
  imgW: number,
  imgH: number,
  minSize = 24,
): [number, number, number, number] {
  const safeW = Math.max(minSize, Math.round(imgW))
  const safeH = Math.max(minSize, Math.round(imgH))
  let [x1, y1, x2, y2] = bbox.map((v) => Math.round(v)) as [number, number, number, number]
  if (x1 > x2) [x1, x2] = [x2, x1]
  if (y1 > y2) [y1, y2] = [y2, y1]

  x1 = Math.max(0, Math.min(safeW - minSize, x1))
  y1 = Math.max(0, Math.min(safeH - minSize, y1))
  x2 = Math.max(x1 + minSize, Math.min(safeW, x2))
  y2 = Math.max(y1 + minSize, Math.min(safeH, y2))
  return [x1, y1, x2, y2]
}

export function useCanvasViewport() {
  const zoom = ref(1)
  const panX = ref(0)
  const panY = ref(0)
  const curtainRatio = ref(0.5)

  function resetView() {
    zoom.value = 1
    panX.value = 0
    panY.value = 0
  }

  function onWheel(ev: WheelEvent) {
    ev.preventDefault()
    const factor = ev.deltaY < 0 ? 1.12 : 0.89
    zoom.value = Math.min(5, Math.max(0.5, Number((zoom.value * factor).toFixed(2))))
  }

  return {
    zoom,
    panX,
    panY,
    curtainRatio,
    resetView,
    onWheel,
  }
}
