import { useState } from 'react'
import type { Assessment } from '../types'
import { TierMark } from './TierMark'

/**
 * The glass panel: what is in the sample, and what consumption could do.
 *
 * On mobile this collapses to a peek state showing only the verdict, so the
 * viewport stays usable while the microscope is being adjusted.
 */
export function AnalysisPanel({
  result,
  error,
  disclaimer,
}: {
  result: Assessment | null
  error: string | null
  disclaimer: string
}) {
  const [expanded, setExpanded] = useState(true)
  const tier = result?.tier ?? 'inconclusive'

  return (
    <section
      className={`panel glass ${expanded ? 'is-expanded' : 'is-peek'}`}
      data-tier={tier}
      aria-label="Sample analysis"
    >
      <button
        type="button"
        className="panel__handle"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        <span className="panel__grip" aria-hidden="true" />
        <span className="visually-hidden">
          {expanded ? 'Collapse analysis' : 'Expand analysis'}
        </span>
      </button>

      <div className="panel__body" aria-live="polite">
        {error ? (
          <div className="panel__error" role="alert">
            <strong>{error}</strong>
            <p>
              Start the API with <code>uvicorn server.app:app</code>, then try
              again.
            </p>
          </div>
        ) : !result ? (
          <div className="panel__empty">
            <p className="panel__headline">Point the scope at a sample</p>
            <p className="panel__prose">
              Connect a microscope adapter and start the camera, or upload a
              microscopy image. Readings appear here as the sample comes into
              focus.
            </p>
          </div>
        ) : (
          <>
            <header className="panel__head">
              <span className="panel__mark">
                <TierMark tier={result.tier} size={18} />
              </span>
              <h2 className="panel__headline">{result.headline}</h2>
            </header>

            {result.organism && (
              <p className="panel__taxon">
                <span className="panel__taxon-name">{result.organism.name}</span>
                {result.organism.morphology && (
                  <span className="panel__taxon-meta">
                    {result.organism.morphology}
                  </span>
                )}
                {result.organism.gram && result.organism.gram !== 'n/a' && (
                  <span className="panel__tag">
                    Gram {result.organism.gram}
                  </span>
                )}
                {result.organism.waterborne && (
                  <span className="panel__tag">Waterborne</span>
                )}
              </p>
            )}

            <p className="panel__prose">{result.explanation}</p>

            {result.reasons.length > 0 && (
              <ul className="panel__reasons">
                {result.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            )}

            {result.predictions.length > 1 && (
              <details className="panel__details">
                <summary>Other candidates</summary>
                <ul className="panel__candidates">
                  {result.predictions.slice(1).map((p) => (
                    <li key={p.class_name}>
                      <span className="panel__candidate-name">
                        {p.class_name.split('/')[1] ?? p.class_name}
                      </span>
                      <span className="panel__candidate-bar" aria-hidden="true">
                        <span style={{ inlineSize: `${p.confidence * 100}%` }} />
                      </span>
                      <span className="panel__candidate-value">
                        {(p.confidence * 100).toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </>
        )}

        <p className="panel__disclaimer">{disclaimer}</p>
      </div>
    </section>
  )
}
