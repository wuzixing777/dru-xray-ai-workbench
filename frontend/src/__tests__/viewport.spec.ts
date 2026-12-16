import { describe, expect, it } from 'vitest'
import {
  clampBbox,
  clientPointToImageCoords,
  computeCurtainRatioFromRect,
} from '../composables/useCanvasViewport'

describe('useCanvasViewport helpers', () => {
  it('computes clamped curtain ratio relative to canvas rect', () => {
    const rect = { left: 100, width: 400 }
    expect(computeCurtainRatioFromRect(300, rect)).toBe(0.5)
    expect(computeCurtainRatioFromRect(0, rect)).toBe(0.05)
    expect(computeCurtainRatioFromRect(900, rect)).toBe(0.95)
    expect(computeCurtainRatioFromRect(200, rect)).toBe(0.25)
  })

  it('maps client pointer coordinates into image pixel coordinates', () => {
    const rect = { left: 50, top: 100, width: 200, height: 100 }
    expect(clientPointToImageCoords(150, 150, rect, 1000, 500)).toEqual({ x: 500, y: 250 })
    expect(clientPointToImageCoords(0, 0, rect, 1000, 500)).toEqual({ x: 0, y: 0 })
    expect(clientPointToImageCoords(500, 500, rect, 1000, 500)).toEqual({ x: 1000, y: 500 })
  })

  it('clamps and normalizes bbox within image bounds with minimum size', () => {
    expect(clampBbox([-10, -5, 50, 60], 200, 200, 24)).toEqual([0, 0, 50, 60])
    expect(clampBbox([190, 190, 210, 220], 200, 200, 24)).toEqual([176, 176, 200, 200])
    expect(clampBbox([80, 90, 40, 50], 200, 200, 24)).toEqual([40, 50, 80, 90])
  })
})
