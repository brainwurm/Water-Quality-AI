import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, predict } from '../api'
import type { Assessment } from '../types'

const LIVE_INTERVAL_MS = 500
const JPEG_QUALITY = 0.8
// Frames are downscaled before upload. The model sees 224px, so sending a
// full 1080p frame twice a second wastes bandwidth to no benefit.
const CAPTURE_EDGE = 640

export interface AnalyzerState {
  result: Assessment | null
  analyzing: boolean
  error: string | null
  frozen: boolean
}

export function grabFrame(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
): Promise<Blob | null> {
  const { videoWidth: w, videoHeight: h } = video
  if (!w || !h) return Promise.resolve(null)

  // Centre crop to a square, matching the square resize the model expects --
  // letterboxing a 16:9 frame would hand the model a distorted field.
  const side = Math.min(w, h)
  canvas.width = CAPTURE_EDGE
  canvas.height = CAPTURE_EDGE

  const ctx = canvas.getContext('2d')
  if (!ctx) return Promise.resolve(null)
  ctx.drawImage(
    video,
    (w - side) / 2, (h - side) / 2, side, side,
    0, 0, CAPTURE_EDGE, CAPTURE_EDGE,
  )

  return new Promise((resolve) =>
    canvas.toBlob((blob) => resolve(blob), 'image/jpeg', JPEG_QUALITY),
  )
}

export function useAnalyzer() {
  const [state, setState] = useState<AnalyzerState>({
    result: null,
    analyzing: false,
    error: null,
    frozen: false,
  })

  // Guards against queueing: if the server takes longer than the capture
  // interval, further frames are dropped rather than piling up a backlog that
  // would report results seconds out of date.
  const inFlight = useRef(false)
  const abortRef = useRef<AbortController | null>(null)
  const timerRef = useRef<number | null>(null)

  const analyze = useCallback(async (blob: Blob, { silent = false } = {}) => {
    if (inFlight.current) return
    inFlight.current = true
    abortRef.current?.abort()
    abortRef.current = new AbortController()

    if (!silent) setState((s) => ({ ...s, analyzing: true, error: null }))

    try {
      const result = await predict(blob, abortRef.current.signal)
      setState((s) => ({ ...s, result, analyzing: false, error: null }))
    } catch (err) {
      if ((err as Error).name === 'AbortError') return
      setState((s) => ({
        ...s,
        analyzing: false,
        error:
          err instanceof ApiError
            ? err.message
            : 'Could not reach the analysis service. Is the server running?',
      }))
    } finally {
      inFlight.current = false
    }
  }, [])

  const startLive = useCallback(
    (getFrame: () => Promise<Blob | null>) => {
      if (timerRef.current !== null) return
      timerRef.current = window.setInterval(async () => {
        const blob = await getFrame()
        if (blob) void analyze(blob, { silent: true })
      }, LIVE_INTERVAL_MS)
    },
    [analyze],
  )

  const stopLive = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    abortRef.current?.abort()
    inFlight.current = false
  }, [])

  const setFrozen = useCallback((frozen: boolean) => {
    setState((s) => ({ ...s, frozen }))
  }, [])

  const reset = useCallback(() => {
    setState({ result: null, analyzing: false, error: null, frozen: false })
  }, [])

  useEffect(() => () => stopLive(), [stopLive])

  return { ...state, analyze, startLive, stopLive, setFrozen, reset }
}
