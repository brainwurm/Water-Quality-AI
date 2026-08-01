import { type RefObject, useState } from 'react'

/**
 * The live specimen, full bleed. Everything else floats over it.
 *
 * The reticle overlay marks the square centre crop that is actually sent for
 * analysis, so what the user frames is what the model sees.
 *
 * The file input itself lives in App, not here: once a sample is loaded this
 * placeholder unmounts, and the controls bar still needs a way to open the
 * picker. One input shared by both beats two that can drift apart.
 */
export function Viewport({
  videoRef,
  cameraActive,
  cameraError,
  starting,
  uploadPreview,
  onFile,
  onPickFile,
}: {
  videoRef: RefObject<HTMLVideoElement | null>
  cameraActive: boolean
  cameraError: string | null
  starting: boolean
  uploadPreview: string | null
  onFile: (file: File) => void
  onPickFile: () => void
}) {
  const [dragging, setDragging] = useState(false)

  const showPlaceholder = !cameraActive && !uploadPreview

  return (
    <div
      className={`viewport ${dragging ? 'is-dragging' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const file = e.dataTransfer.files?.[0]
        if (file) onFile(file)
      }}
    >
      <video
        ref={videoRef}
        className="viewport__video"
        playsInline
        muted
        hidden={!cameraActive}
      />

      {uploadPreview && !cameraActive && (
        <img className="viewport__still" src={uploadPreview} alt="Uploaded sample" />
      )}

      {showPlaceholder && (
        <div className="viewport__placeholder">
          <div className="viewport__placeholder-inner">
            <p className="viewport__placeholder-title">
              {starting ? 'Opening camera…' : 'No feed'}
            </p>
            <p className="viewport__placeholder-text">
              {cameraError ??
                'Start the camera to view a slide through a microscope adapter, or drop a microscopy image here.'}
            </p>
            <button type="button" className="button button--quiet" onClick={onPickFile}>
              Choose an image
            </button>
          </div>
        </div>
      )}

      <div className="viewport__reticle" aria-hidden="true">
        <span className="viewport__corner viewport__corner--tl" />
        <span className="viewport__corner viewport__corner--tr" />
        <span className="viewport__corner viewport__corner--bl" />
        <span className="viewport__corner viewport__corner--br" />
      </div>

      {dragging && (
        <div className="viewport__drop" aria-hidden="true">
          <span>Drop to analyse</span>
        </div>
      )}
    </div>
  )
}
