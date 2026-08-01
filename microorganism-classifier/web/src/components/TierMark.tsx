import type { Tier } from '../types'

/**
 * Tier glyph.
 *
 * Each tier gets a distinct shape, not just a distinct colour. Red/green
 * colour blindness affects a large share of people, and this is a safety
 * readout -- colour alone is not an acceptable carrier for the one thing the
 * user most needs to read.
 */
export function TierMark({ tier, size = 20 }: { tier: Tier; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.75,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  }

  switch (tier) {
    case 'green':
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" />
          <path d="M8 12.5l2.5 2.5L16 9.5" />
        </svg>
      )
    case 'orange':
      return (
        <svg {...common}>
          <path d="M12 3.5L21.5 20H2.5L12 3.5z" />
          <path d="M12 10v4.5" />
          <circle cx="12" cy="17.4" r="0.9" fill="currentColor" stroke="none" />
        </svg>
      )
    case 'red':
      return (
        <svg {...common}>
          <path d="M8.2 2.8h7.6L21.2 8.2v7.6L15.8 21.2H8.2L2.8 15.8V8.2z" />
          <path d="M12 7.5v5.5" />
          <circle cx="12" cy="16.4" r="0.9" fill="currentColor" stroke="none" />
        </svg>
      )
    default:
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" strokeDasharray="3 3" />
          <path d="M9.4 9.4a2.7 2.7 0 1 1 3.1 3.9v1.2" />
          <circle cx="12.2" cy="17.2" r="0.9" fill="currentColor" stroke="none" />
        </svg>
      )
  }
}
