import type { CameraDevice } from '../hooks/useCamera'
import type { Health } from '../types'

export function TopRail({
  devices,
  deviceId,
  onSelectDevice,
  health,
  theme,
  onToggleTheme,
}: {
  devices: CameraDevice[]
  deviceId: string | null
  onSelectDevice: (id: string) => void
  health: Health | null
  theme: 'light' | 'dark'
  onToggleTheme: () => void
}) {
  const status = !health
    ? 'connecting'
    : health.status === 'ok'
      ? 'ready'
      : 'offline'

  return (
    <header className="rail glass">
      <div className="rail__identity">
        <span className="rail__mark" aria-hidden="true" />
        <span className="rail__name">Sample Scope</span>
      </div>

      <div className="rail__controls">
        {devices.length > 0 && (
          <label className="rail__field">
            <span className="visually-hidden">Camera source</span>
            <select
              className="rail__select"
              value={deviceId ?? ''}
              onChange={(e) => onSelectDevice(e.target.value)}
            >
              {deviceId === null && <option value="">Select camera</option>}
              {devices.map((d) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>
        )}

        <button
          type="button"
          className="rail__icon-button"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? '☀' : '☾'}
        </button>

        <span className={`rail__status rail__status--${status}`}>
          <span className="rail__dot" aria-hidden="true" />
          <span className="rail__status-text">
            {status === 'ready'
              ? `${health?.quantized ? 'INT8' : 'FP32'} · ${health?.num_classes} classes`
              : status === 'offline'
                ? 'No model'
                : 'Connecting'}
          </span>
        </span>
      </div>
    </header>
  )
}
