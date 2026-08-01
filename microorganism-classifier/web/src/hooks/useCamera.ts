import { useCallback, useEffect, useRef, useState } from 'react'

const STORAGE_KEY = 'samplescope.deviceId'

export interface CameraDevice {
  deviceId: string
  label: string
}

export interface CameraState {
  devices: CameraDevice[]
  deviceId: string | null
  active: boolean
  error: string | null
  starting: boolean
}

/**
 * Camera access with an explicit device picker.
 *
 * The picker is not a nicety here: a microscope adapter presents as its own
 * videoinput, and `facingMode: 'environment'` will never select it. Without a
 * way to choose, the app would sit there showing the built-in webcam while the
 * microscope is plugged in.
 */
export function useCamera(videoRef: React.RefObject<HTMLVideoElement | null>) {
  const [state, setState] = useState<CameraState>({
    devices: [],
    deviceId: localStorage.getItem(STORAGE_KEY),
    active: false,
    error: null,
    starting: false,
  })
  const streamRef = useRef<MediaStream | null>(null)

  const enumerate = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return
    const all = await navigator.mediaDevices.enumerateDevices()
    const devices = all
      .filter((d) => d.kind === 'videoinput')
      .map((d, i) => ({
        deviceId: d.deviceId,
        // Labels are empty until permission is granted, so give the entries a
        // usable name either way.
        label: d.label || `Camera ${i + 1}`,
      }))
    setState((s) => ({ ...s, devices }))
  }, [])

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setState((s) => ({ ...s, active: false }))
  }, [videoRef])

  const start = useCallback(
    async (deviceId?: string) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setState((s) => ({
          ...s,
          error:
            'This browser cannot open a camera. Use the upload option instead.',
        }))
        return
      }

      setState((s) => ({ ...s, starting: true, error: null }))
      streamRef.current?.getTracks().forEach((t) => t.stop())

      const target = deviceId ?? state.deviceId ?? undefined
      const constraints: MediaStreamConstraints = {
        video: target
          ? { deviceId: { exact: target }, width: { ideal: 1920 }, height: { ideal: 1080 } }
          : { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints)
        streamRef.current = stream
        if (videoRef.current) {
          videoRef.current.srcObject = stream
          await videoRef.current.play().catch(() => {})
        }

        const active = stream.getVideoTracks()[0]?.getSettings().deviceId ?? target ?? null
        if (active) localStorage.setItem(STORAGE_KEY, active)

        setState((s) => ({
          ...s,
          deviceId: active,
          active: true,
          starting: false,
          error: null,
        }))
        // Labels only become readable once permission has been granted.
        await enumerate()
      } catch (err) {
        const e = err as DOMException
        const message =
          e.name === 'NotAllowedError'
            ? 'Camera access was blocked. Allow it in your browser settings, or upload an image instead.'
            : e.name === 'NotFoundError'
              ? 'No camera was found. Connect your microscope adapter and try again.'
              : e.name === 'NotReadableError'
                ? 'The camera is in use by another application. Close it and try again.'
                : `Could not open the camera: ${e.message}`
        setState((s) => ({ ...s, error: message, active: false, starting: false }))
      }
    },
    [enumerate, state.deviceId, videoRef],
  )

  const selectDevice = useCallback(
    (deviceId: string) => {
      localStorage.setItem(STORAGE_KEY, deviceId)
      setState((s) => ({ ...s, deviceId }))
      void start(deviceId)
    },
    [start],
  )

  useEffect(() => {
    void enumerate()
    navigator.mediaDevices?.addEventListener?.('devicechange', enumerate)
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', enumerate)
      streamRef.current?.getTracks().forEach((t) => t.stop())
    }
  }, [enumerate])

  return { ...state, start, stop, selectDevice }
}
