import assert from 'node:assert/strict'
import test from 'node:test'
import {
  createApiClient, inferenceLabel, normalizeCatalog, normalizePrediction,
  normalizeReadiness, normalizeTrips, resolveApiBase,
} from '../src/services/api.js'

const trip = { trip_id: '00000001', gps_points: [[12, 77]], predicted_route: [],
  predicted_arc_ids: [101, '00102'], model_name: 'Contract fixture', metrics: null }
const fixtureClient = createApiClient({ DEV: true, VITE_DEMO_MODE: 'true' })

test('accepts both catalogs, preserves leading zeros and rejects malformed IDs', () => {
  assert.deepEqual(normalizeTrips([trip.trip_id]), [trip.trip_id])
  assert.deepEqual(normalizeTrips({ trip_ids: [trip.trip_id, trip.trip_id] }), [trip.trip_id])
  assert.deepEqual(normalizeTrips([]), [])
  assert.throws(() => normalizeTrips([1]), /Invalid trip list/)
})

test('preserves arc types and handles empty geometry and unavailable metrics', () => {
  const result = normalizePrediction(trip, trip.trip_id)
  assert.deepEqual(result.segments, [])
  assert.deepEqual(result.metrics, {})
  assert.deepEqual(result.predicted_arc_ids, [101, '00102'])
  assert.deepEqual(normalizePrediction({ ...trip, metrics: undefined }, trip.trip_id).metrics, {})
})

test('normalizes flat geometry and keeps disconnected pieces separate', () => {
  const first = [[12, 77], [12.01, 77.01]]
  const second = [[13, 78], [13.01, 78.01]]
  assert.deepEqual(normalizePrediction({ ...trip, predicted_route: first }, trip.trip_id).segments, [first])
  assert.deepEqual(normalizePrediction({ ...trip, predicted_route: [first, second] }, trip.trip_id).segments, [first, second])
  const result = normalizePrediction({
    ...trip, predicted_route: first, predicted_route_blocks: [first, second],
    inference_mode: 'trained', inference_ms: 34.25, road_network: [first],
    metrics: { route_blocks: 2, accuracy: null },
  }, trip.trip_id)
  assert.deepEqual(result.segments, [first, second])
  assert.equal(result.metrics.accuracy, null)
  assert.equal(result.mode, 'trained')
  assert.equal(result.latency, 34.25)
  assert.deepEqual(result.roadNetwork, [first])
  assert.deepEqual(normalizePrediction({ ...trip, predicted_route_blocks: [[[12, 77]]] }, trip.trip_id).segments, [[[12, 77]]])
})

test('rejects malformed coordinates, unsafe numeric IDs, and stale trip IDs', () => {
  assert.throws(() => normalizePrediction({ ...trip, gps_points: [[91, 77]] }, trip.trip_id), /Invalid prediction/)
  assert.throws(() => normalizePrediction({ ...trip, predicted_route: [[12, '77']] }, trip.trip_id), /Invalid reconstructed/)
  assert.throws(() => normalizePrediction({ ...trip, predicted_arc_ids: [Number.MAX_SAFE_INTEGER + 1] }, trip.trip_id), /Invalid prediction/)
  assert.throws(() => normalizePrediction(trip, '00000002'), /Invalid prediction/)
  assert.throws(() => normalizePrediction({ ...trip, predicted_route_blocks: [[]] }, trip.trip_id), /Invalid reconstructed/)
  assert.throws(() => normalizePrediction({ ...trip, road_network: [[[12, 77]]] }, trip.trip_id), /Invalid road network/)
  assert.throws(() => normalizePrediction({ ...trip, inference_ms: -1 }, trip.trip_id), /Invalid inference latency/)
  assert.throws(() => normalizePrediction({ ...trip, inference_mode: 'something else' }, trip.trip_id), /Invalid inference mode/)
})

test('all demo trips have GPS observations and synthetic route geometry without scores', async () => {
  const ids = await fixtureClient.getTrips()
  assert.equal(ids.length, 3)
  await Promise.all(ids.map(async id => {
    const result = await fixtureClient.predict(id)
    assert.deepEqual(result.gps_points, fixtureClient.getPreview(id))
    assert.ok(result.gps_points.length && result.segments[0].length > 1)
    assert.match(result.model_name, /synthetic/i)
    assert.equal(result.mode, 'fixture')
    assert.deepEqual(result.metrics, {})
  }))
})

test('aborted demo prediction does not return a result', async () => {
  const controller = new AbortController()
  const pending = fixtureClient.predict('DEMO-01', controller.signal)
  controller.abort()
  await assert.rejects(pending, { name: 'AbortError' })
})

test('validates readiness, preserves 503 as unavailable and labels inference modes', async () => {
  const ready = { status: 'ready', inference_mode: 'trained', model_name: 'HistGradientBoostingClassifier + HMM/Viterbi' }
  assert.deepEqual(normalizeReadiness(ready), ready)
  assert.throws(() => normalizeReadiness({ ...ready, inference_mode: 'geometry' }), /Invalid trained-model/)
  const client = createApiClient({}, async path => {
    assert.equal(path, '/ready')
    return Response.json({ detail: 'Unavailable' }, { status: 503 })
  })
  assert.equal(await client.getReady(), null)
  assert.equal(inferenceLabel('trained'), 'Trained model')
  assert.equal(inferenceLabel('geometry'), 'Geometry baseline')
  assert.equal(inferenceLabel('fixture'), 'Local fixture')
  assert.equal(inferenceLabel('synthetic'), 'Synthetic API demo')
  assert.equal(normalizePrediction({ ...trip, model_name: ready.model_name }, trip.trip_id).mode, 'trained')
  assert.equal(normalizePrediction({ ...trip, model_name: 'Geometry baseline + HMM/Viterbi' }, trip.trip_id).mode, 'geometry')
})

test('production uses a same-origin API by default and rejects local builds and nontrained results', async () => {
  assert.equal(resolveApiBase({}), '')
  assert.equal(resolveApiBase({ VITE_API_URL: '/api/' }), '/api')
  assert.equal(resolveApiBase({ VITE_API_URL: 'https://api.example/' }), 'https://api.example')
  assert.equal(resolveApiBase({ DEV: true }), 'http://127.0.0.1:8000')
  assert.throws(() => resolveApiBase({ VITE_API_URL: 'https://localhost:8000' }), /public API needs/)
  assert.throws(() => resolveApiBase({ VITE_API_URL: 'http://api.example' }), /public API needs/)
  const client = createApiClient({ VITE_DEMO_MODE: 'true' }, async (path, request) => {
    assert.equal(path, '/predict')
    assert.deepEqual(JSON.parse(request.body), { trip_id: trip.trip_id })
    return Response.json({ ...trip, inference_mode: 'geometry' })
  })
  assert.equal(client.demoMode, false)
  await assert.rejects(client.predict(trip.trip_id), /requires a trained prediction/)
})

test('metadata is optional for external catalogs and validated when present', async () => {
  assert.deepEqual(normalizeCatalog({ trips: [] }), new Map())
  assert.throws(() => normalizeCatalog({ trips: [{ trip_id: trip.trip_id }] }), /Invalid sample catalog/)
  const client = createApiClient({}, async () => Response.json(null, { status: 404 }))
  assert.deepEqual(await client.getCatalog(), new Map())
})

test('an API failure never switches to fixtures', async () => {
  const client = createApiClient({ DEV: true }, async () => { throw new TypeError('Network error') })
  await assert.rejects(client.getTrips(), /Could not reach the API/)
})

test('cold startup retries temporary failures and respects cancellation', async () => {
  const { waitForReady } = await import('../src/services/api.js')
  const ready = { status: 'ready', inference_mode: 'trained', model_name: 'HistGradientBoostingClassifier + HMM/Viterbi' }
  const replies = [new Response('', { status: 502 }), new Response('', { status: 503 }), Response.json(ready)]
  const delays = []
  const client = createApiClient({}, async () => replies.shift())
  assert.deepEqual(await waitForReady(client, undefined, ms => delays.push(ms)), ready)
  assert.deepEqual(delays, [3000, 6000])
  const controller = new AbortController()
  const offline = createApiClient({}, async () => { throw new TypeError('offline') })
  await assert.rejects(waitForReady(offline, controller.signal, () => controller.abort()), { name: 'AbortError' })
  await assert.rejects(waitForReady(offline, undefined, () => {}), /still unavailable/)
  const missing = createApiClient({}, async () => new Response('', { status: 404 }))
  await assert.rejects(waitForReady(missing, undefined, assert.fail), /404/)
})
