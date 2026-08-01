import type { Assessment, Health } from './types'

const BASE = '/api'

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message)
    this.name = 'ApiError'
  }
}

async function readError(response: Response, fallback: string): Promise<string> {
  try {
    const body = await response.json()
    return body?.detail ?? fallback
  } catch {
    return fallback
  }
}

export async function getHealth(): Promise<Health> {
  const response = await fetch(`${BASE}/health`)
  if (!response.ok) {
    throw new ApiError(
      await readError(response, 'The analysis service is not responding.'),
      response.status,
    )
  }
  return response.json()
}

export async function predict(
  blob: Blob,
  signal?: AbortSignal,
): Promise<Assessment> {
  const form = new FormData()
  form.append('file', blob, 'frame.jpg')

  const response = await fetch(`${BASE}/predict`, {
    method: 'POST',
    body: form,
    signal,
  })

  if (!response.ok) {
    throw new ApiError(
      await readError(response, `Analysis failed (${response.status}).`),
      response.status,
    )
  }
  return response.json()
}
