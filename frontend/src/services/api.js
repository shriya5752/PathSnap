import { demoTrips } from '../fixtures/mockData.js'

const modes = { trained: 'Trained model', geometry: 'Geometry baseline', synthetic: 'Synthetic API demo', fixture: 'Local fixture', unknown: 'Mode unavailable' }
const legacyModes = new Map([
  ['HistGradientBoostingClassifier + HMM/Viterbi', 'trained'],
  ['Geometry baseline + HMM/Viterbi', 'geometry'],
  ['Synthetic Viterbi demo', 'synthetic'],
])
export const inferenceLabel = mode => Object.hasOwn(modes, mode) ? modes[mode] : modes.unknown

export function isCoordinate(point) {
  return Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)
    && Math.abs(point[0]) <= 90 && Math.abs(point[1]) <= 180
}

export function normalizeTrips(payload) {
  const ids = Array.isArray(payload) ? payload : payload?.trip_ids
  if (!Array.isArray(ids) || !ids.every(id => typeof id === 'string' && id.trim())) {
    throw new Error('Invalid trip list from the API.')
  }
  return [...new Set(ids)]
}

export function normalizeCatalog(payload) {
  const text = ['trip_id', 'name', 'description', 'provenance', 'expected_characteristics']
  const counts = ['observation_count', 'node_count', 'directed_arc_count']
  if (!Array.isArray(payload?.trips) || !payload.trips.every(item => item
    && text.every(key => typeof item[key] === 'string' && item[key].trim())
    && counts.every(key => Number.isSafeInteger(item[key]) && item[key] > 0)
    && typeof item.reference_available === 'boolean')) {
    throw new Error('Invalid sample catalog from the API.')
  }
  return new Map(payload.trips.map(item => [item.trip_id, item]))
}

export function normalizeReadiness(payload) {
  if (payload?.status !== 'ready' || payload.inference_mode !== 'trained'
    || typeof payload.model_name !== 'string' || !payload.model_name.trim()) {
    throw new Error('Invalid trained-model readiness response.')
  }
  return payload
}

export function normalizePrediction(data, tripId) {
  if (!data || data.trip_id !== tripId || !Array.isArray(data.gps_points)
    || !data.gps_points.every(isCoordinate) || !Array.isArray(data.predicted_route)
    || !Array.isArray(data.predicted_arc_ids) || !data.predicted_arc_ids.every(id =>
      (typeof id === 'string' && id.length > 0) || Number.isSafeInteger(id))
    || typeof data.model_name !== 'string' || !data.model_name.trim()) {
    throw new Error('Invalid prediction: check the trip ID, coordinates, arc IDs and model name.')
  }
  const route = data.predicted_route
  const legacy = !route.length ? [] : route.every(isCoordinate) ? [route] : route
  const segments = data.predicted_route_blocks === undefined ? legacy : data.predicted_route_blocks
  const validSegments = blocks => Array.isArray(blocks) && blocks.every(segment =>
    Array.isArray(segment) && segment.length > 0 && segment.every(isCoordinate))
  if (!validSegments(legacy) || !validSegments(segments)) {
    throw new Error('Invalid reconstructed route coordinates.')
  }
  const metrics = data.metrics ?? {}
  if (typeof metrics !== 'object' || Array.isArray(metrics)) throw new Error('Invalid prediction metrics.')
  const roadNetwork = data.road_network ?? []
  if (!validSegments(roadNetwork) || roadNetwork.some(edge => edge.length !== 2)) {
    throw new Error('Invalid road network coordinates.')
  }
  const mode = data.inference_mode ?? legacyModes.get(data.model_name) ?? 'unknown'
  if (!Object.hasOwn(modes, mode)) throw new Error('Invalid inference mode.')
  const latency = data.inference_ms ?? null
  if (latency !== null && (!Number.isFinite(latency) || latency < 0)) throw new Error('Invalid inference latency.')
  return { ...data, segments, metrics, roadNetwork, mode, latency }
}

export function resolveApiBase(env) {
  const value = (env.VITE_API_URL ?? (env.DEV ? 'http://127.0.0.1:8000' : '')).trim().replace(/\/+$/, '')
  if (!value || /^\/(?!\/)/.test(value)) return value
  const url = new URL(value)
  if (!['https:', 'http:'].includes(url.protocol) || url.search || url.hash || url.username || url.password) {
    throw new Error('VITE_API_URL must be a web URL or a same-origin path.')
  }
  if (!env.DEV && (url.protocol !== 'https:' || /^(localhost\.?|.*\.localhost\.?|127\.|0\.0\.0\.0$|\[::1\]$)/i.test(url.hostname))) {
    throw new Error('The public API needs an HTTPS URL or a same-origin path.')
  }
  return value
}

class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
  }
}

function pause(ms, signal) {
  return new Promise((resolve, reject) => {
    function cancel() {
      clearTimeout(timer)
      reject(signal.reason)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', cancel)
      resolve()
    }, ms)
    signal?.addEventListener('abort', cancel, { once: true })
  })
}

// Only retry the idempotent readiness probe. Never replay a prediction.
export async function waitForReady(client, signal, sleep = pause) {
  for (let attempt = 0; attempt < 3; attempt++) {
    signal?.throwIfAborted()
    try {
      const ready = await client.getReady(signal)
      if (ready || !client.requireTrained) return ready
    } catch (error) {
      if (signal?.aborted || !client.requireTrained || ![0, 502, 503, 504].includes(error.status)) throw error
    }
    if (attempt < 2) await sleep(3000 * (attempt + 1), signal)
  }
  throw new Error('The trained server is still unavailable. Please retry the connection.')
}

export function createApiClient(env = {}, fetcher = globalThis.fetch) {
  const demoMode = env.DEV === true && env.VITE_DEMO_MODE === 'true'
  const requireTrained = !env.DEV

  async function request(path, { signal, ...options } = {}) {
    const base = resolveApiBase(env)
    const timeout = AbortSignal.timeout(path === '/ready' ? 60000 : 45000)
    let response
    let payload
    try {
      response = await fetcher(`${base}${path}`, { ...options, signal: signal ? AbortSignal.any([signal, timeout]) : timeout })
      payload = await response.json().catch(error => {
        if (error instanceof SyntaxError) return undefined
        throw error
      })
    } catch (error) {
      if (signal?.aborted) throw error
      throw new ApiError(timeout.aborted ? 'The API request timed out.' : 'Could not reach the API. Check the connection and retry.', 0)
    }
    if (!response.ok) {
      const detail = typeof payload?.detail === 'string' ? ` ${payload.detail}` : ''
      throw new ApiError(`API request failed (HTTP ${response.status}).${detail}`, response.status)
    }
    if (payload === undefined) throw new Error('The API did not return valid JSON.')
    return payload
  }

  return {
    demoMode,
    requireTrained,
    async getReady(signal) {
      if (demoMode) return null
      try {
        return normalizeReadiness(await request('/ready', { signal }))
      } catch (error) {
        if (error.status === 503) return null
        throw error
      }
    },
    async getTrips(signal) {
      return demoMode ? Object.keys(demoTrips) : normalizeTrips(await request('/trips', { signal }))
    },
    async getCatalog(signal) {
      if (demoMode) return new Map()
      try {
        return normalizeCatalog(await request('/catalog', { signal }))
      } catch (error) {
        if (error.status === 404) return new Map()
        throw error
      }
    },
    getPreview(tripId) {
      return demoMode ? demoTrips[tripId]?.gps_points : undefined
    },
    async predict(tripId, signal) {
      if (demoMode) {
        await new Promise(resolve => setTimeout(resolve, 350))
        signal?.throwIfAborted()
        return normalizePrediction({ ...demoTrips[tripId], inference_mode: 'fixture' }, tripId)
      }
      const result = normalizePrediction(await request('/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trip_id: tripId }), signal,
      }), tripId)
      if (requireTrained && result.mode !== 'trained') throw new Error('The public demo requires a trained prediction.')
      return result
    },
  }
}

export const api = createApiClient(import.meta.env)
