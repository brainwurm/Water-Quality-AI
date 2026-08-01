export type Tier = 'green' | 'orange' | 'red' | 'inconclusive'

export interface Prediction {
  class_name: string
  confidence: number
  class_index?: number
}

export interface Organism {
  name: string
  common?: string
  gram?: string
  morphology?: string
  waterborne?: boolean
  known: boolean
}

export interface Assessment {
  tier: Tier
  tier_label: string
  headline: string
  class_name: string | null
  confidence: number | null
  organism: Organism | null
  explanation: string
  reasons: string[]
  predictions: Prediction[]
  energy: number | null
  disclaimer: string
  latency_ms?: number
  provider?: string
  quantized?: boolean
}

export interface Health {
  status: 'ok' | 'no_model'
  detail?: string
  model?: string
  size_mb?: number
  quantized?: boolean
  num_classes?: number
  provider?: string
  calibrated?: boolean
  knowledge_version?: string
}

export const TIER_ORDER: Tier[] = ['green', 'orange', 'red', 'inconclusive']
