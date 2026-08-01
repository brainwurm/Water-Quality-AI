import { useCallback, useEffect, useRef, useState } from 'react'
import { getHealth } from './api'
import { AnalysisPanel } from './components/AnalysisPanel'
import { TierChip } from './components/TierChip'
import { TopRail } from './components/TopRail'
import { Viewport } from './components/Viewport'
import { grabFrame, useAnalyzer } from './hooks/useAnalyzer'
import { useCamera } from './hooks/useCamera'
import type { Health } from './types'

const FALLBACK_DISCLAIMER =
  'This is a screening aid, not a potability test. Do not use it as the basis ' +
  'for deciding whether water is safe to drink.'

type Theme = 'light' | 'dark'

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const camera = useCamera(videoRef)
  const analyzer = useAnalyzer()

  const [health, setHealth] = useState<Health | null>(null)
  const [uploadPreview, setUploadPreview] = useState<string | null>(null)
  const [live, setLive] = useState(false)
  const [theme, setTheme] = useState<Theme>(() =>
    (localStorage.getItem('samplescope.theme') as Theme | null) ??
    (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'),
  )

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('samplescope.theme', theme)
  }, [theme])

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth(null))
  }, [])

  // Object URLs are created here rather than inside a state updater: React
  // invokes updaters twice under StrictMode to surface impurity, which would
  // mint two blob URLs per upload and leak one of them every time.
  const previewRef = useRef<string | null>(null)
  const setPreview = useCallback((file: File | null) => {
    if (previewRef.current) URL.revokeObjectURL(previewRef.current)
    previewRef.current = file ? URL.createObjectURL(file) : null
    setUploadPreview(previewRef.current)
  }, [])

  useEffect(
    () => () => {
      if (previewRef.current) URL.revokeObjectURL(previewRef.current)
    },
    [],
  )

  const captureFrame = useCallback(async () => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas) return null
    return grabFrame(video, canvas)
  }, [])

  const toggleLive = useCallback(async () => {
    if (live) {
      analyzer.stopLive()
      setLive(false)
      return
    }
    if (!camera.active) await camera.start()
    analyzer.startLive(captureFrame)
    setLive(true)
  }, [analyzer, camera, captureFrame, live])

  const captureOnce = useCallback(async () => {
    const blob = await captureFrame()
    if (blob) await analyzer.analyze(blob)
  }, [analyzer, captureFrame])

  const handleFile = useCallback(
    async (file: File) => {
      analyzer.stopLive()
      setLive(false)
      camera.stop()

      setPreview(file)
      await analyzer.analyze(file)
    },
    [analyzer, camera, setPreview],
  )

  const startCamera = useCallback(async () => {
    setPreview(null)
    analyzer.reset()
    await camera.start()
  }, [analyzer, camera, setPreview])

  // Owned here rather than in Viewport because the placeholder that used to
  // hold it unmounts as soon as a sample loads, which left a loaded still with
  // no way back to the picker.
  const fileInputRef = useRef<HTMLInputElement>(null)
  const openFilePicker = useCallback(() => fileInputRef.current?.click(), [])

  return (
    <div className="app">
      <TopRail
        devices={camera.devices}
        deviceId={camera.deviceId}
        onSelectDevice={camera.selectDevice}
        health={health}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
      />

      <main className="stage">
        <div className="stage__viewport">
          <Viewport
            videoRef={videoRef}
            cameraActive={camera.active}
            cameraError={camera.error}
            starting={camera.starting}
            uploadPreview={uploadPreview}
            onFile={handleFile}
            onPickFile={openFilePicker}
          />

          <div className="stage__chip">
            <TierChip result={analyzer.result} analyzing={analyzer.analyzing} />
          </div>

          <div className="controls glass">
            {!camera.active ? (
              <>
                <button type="button" className="button button--primary" onClick={startCamera}>
                  Start camera
                </button>
                {/* Only once a sample is loaded -- before that the viewport
                    placeholder already offers "Choose an image", and showing
                    both at once is the same action twice on one screen. */}
                {uploadPreview && (
                  <button type="button" className="button" onClick={openFilePicker}>
                    Upload another
                  </button>
                )}
              </>
            ) : (
              <>
                <button
                  type="button"
                  className={`button ${live ? 'button--active' : 'button--primary'}`}
                  onClick={toggleLive}
                  aria-pressed={live}
                >
                  {live ? 'Stop live' : 'Analyse live'}
                </button>
                <button type="button" className="button" onClick={captureOnce}>
                  Capture
                </button>
                <button
                  type="button"
                  className="button button--quiet"
                  onClick={() => {
                    analyzer.stopLive()
                    setLive(false)
                    camera.stop()
                  }}
                >
                  Stop
                </button>
              </>
            )}
          </div>
        </div>

        <AnalysisPanel
          result={analyzer.result}
          error={analyzer.error}
          disclaimer={analyzer.result?.disclaimer ?? FALLBACK_DISCLAIMER}
        />
      </main>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="visually-hidden"
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) handleFile(file)
          // Cleared so re-picking the same file still fires onChange.
          e.target.value = ''
        }}
      />

      <canvas ref={canvasRef} className="visually-hidden" />
    </div>
  )
}
