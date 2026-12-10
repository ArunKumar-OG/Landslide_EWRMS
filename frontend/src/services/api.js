const BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const TIMEOUT_MS = 8000

/**
 * Endpoint registry. `null` means "not implemented in the backend yet": no request is sent.
 * When an endpoint is added, set its path here and write its adapter in adapters.js.
 */
export const ENDPOINTS = {
  root: '/',
  health: '/api/v1/health',
  staticPrediction: null,
  dynamicPrediction: null,
  combinedScreening: null,
  geoData: null,
  weather: null,
  sensors: null,
  analytics: null,
  demoScreening: '/api/v1/demo/screening',
}

export class ApiError extends Error {
  /** kind: 'timeout' | 'network' | 'http' | 'invalid_input' | 'invalid_json' | 'not_implemented' */
  constructor(kind, message, status) {
    super(message)
    this.kind = kind
    this.status = status
  }
}

async function request(key, { method = 'GET', body, timeout = TIMEOUT_MS } = {}) {
  
  const path = ENDPOINTS[key]

  if (!path) throw new ApiError('not_implemented', 'This endpoint is not available yet.')

  let response
  let text
  try {
    response = await fetch(BASE_URL + path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(timeout),
    })
    text = await response.text()
  } catch (err) {
    if (err.name === 'TimeoutError') throw new ApiError('timeout', `The backend did not respond within ${TIMEOUT_MS / 1000} s.`)
    throw new ApiError('network', 'Could not reach the backend. Check that it is running and that CORS allows this page.')
  }

  if (response.status === 400 || response.status === 422) {
    throw new ApiError('invalid_input', `The backend rejected the input (HTTP ${response.status}).`, response.status)
  }
  if (!response.ok) throw new ApiError('http', `The backend returned HTTP ${response.status}.`, response.status)

  try {
    return JSON.parse(text)
  } catch {
    throw new ApiError('invalid_json', 'The backend response was not valid JSON.')
  }
}

export const api = {
  baseUrl: BASE_URL,
  getHealth: () => request('health'),
  getRoot: () => request('root'),
  // Method and body of the prediction calls are decided when the backend defines them.
  getStaticPrediction: (options) => request('staticPrediction', options),
  getDynamicPrediction: (options) => request('dynamicPrediction', options),
  getCombinedScreening: (options) => request('combinedScreening', options),
  getGeoData: (options) => request('geoData', options),
  getWeather: (options) => request('weather', options),
  getSensorReadings: (options) => request('sensors', options),
  getModelAnalytics: (options) => request('analytics', options),
  getDemoScreening: () =>
  request('demoScreening', { timeout: 100000 }),
}
