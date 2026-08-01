import type { Assessment } from '../types'
import { TierMark } from './TierMark'

/**
 * The verdict, pinned over the viewport.
 *
 * This is the one element on screen carrying saturated colour, and it is
 * designed to be read before any text is parsed: severity stripe, glyph, then
 * label.
 */
export function TierChip({
  result,
  analyzing,
}: {
  result: Assessment | null
  analyzing: boolean
}) {
  if (!result) {
    return (
      <div className="chip chip--idle glass" data-tier="inconclusive">
        <span className="chip__pulse" aria-hidden="true" />
        <span className="chip__label">
          {analyzing ? 'Reading sample' : 'No sample yet'}
        </span>
      </div>
    )
  }

  const { tier, tier_label, organism, confidence, class_name } = result
  const name = organism?.common ?? organism?.name ?? class_name ?? 'Unidentified'

  return (
    <div className="chip glass" data-tier={tier}>
      <span className="chip__stripe" aria-hidden="true" />
      <span className="chip__mark">
        <TierMark tier={tier} size={22} />
      </span>
      <span className="chip__text">
        <span className="chip__label">{tier_label}</span>
        <span className="chip__organism">{name}</span>
      </span>
      {confidence !== null && tier !== 'inconclusive' && (
        <span className="chip__confidence">
          <span className="chip__confidence-value">
            {Math.round(confidence * 100)}
            <span className="chip__pct">%</span>
          </span>
          <span className="chip__confidence-label">match</span>
        </span>
      )}
    </div>
  )
}
