import { useEffect, useRef, useState } from 'react'
import { ArrowDownRight, ArrowUpRight, Compass, MapPin, RotateCw } from 'lucide-react'
import RouteMap from './components/RouteMap.jsx'
import { api, inferenceLabel, waitForReady } from './services/api.js'
import './App.css'

const empty = []
const github = 'https://github.com/shriya5752/PathSnap'
const layers = [['raw', 'GPS'], ['route', 'Route'], ['overlay', 'Overlay']]
const number = value => Number.isFinite(value) ? value.toLocaleString('en-US') : 'N/A'
const percent = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : 'N/A'

const pipeline = [
  ['Find nearby roads', 'Each GPS observation is paired with nearby directed road segments.'],
  ['Measure eight features', 'Distance, heading difference, speed, segment length, time gap, projection position and two validity flags.'],
  ['Score candidates', 'The trained HistGradientBoosting classifier estimates how well each segment fits an observation.'],
  ['Connect candidates', 'HMM transitions weigh feasible road-network travel against GPS displacement.'],
  ['Decode the route', 'Viterbi chooses the best sequence and starts a new block when observations cannot be linked.'],
]

export default function App() {
  const [catalog, setCatalog] = useState({ ids: [], metadata: new Map(), status: 'loading' })
  const [readiness, setReadiness] = useState(null)
  const [attempt, setAttempt] = useState(0)
  const [selected, setSelected] = useState('')
  const [result, setResult] = useState(null)
  const [layer, setLayer] = useState('overlay')
  const [showNetwork, setShowNetwork] = useState(true)
  const [requestState, setRequestState] = useState('idle')
  const [error, setError] = useState('')
  const active = useRef(null)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const timer = setTimeout(() => {
      if (!signal.aborted) setCatalog(current => ({ ...current, warming: true }))
    }, 2500)
    async function connect() {
      const ready = await waitForReady(api, signal)
      if (signal.aborted) return
      const [ids, metadata] = await Promise.all([api.getTrips(signal), api.getCatalog(signal)])
      if (signal.aborted) return
      setCatalog({ ids, metadata, status: 'ready' })
      setReadiness(ready)
      setSelected(current => ids.includes(current) ? current : (ids[0] ?? ''))
    }
    connect().catch(reason => {
      if (!signal.aborted) setCatalog({ ids: [], metadata: new Map(), status: 'error', error: reason.message })
    }).finally(() => clearTimeout(timer))
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [attempt])

  useEffect(() => () => active.current?.abort(), [])

  function resetPrediction() {
    active.current?.abort()
    active.current = null
    setResult(null)
    setRequestState('idle')
    setError('')
    setLayer('overlay')
    setShowNetwork(true)
  }

  function selectTrip(tripId) {
    resetPrediction()
    setSelected(tripId)
  }

  function retryConnection() {
    resetPrediction()
    setReadiness(null)
    setCatalog({ ids: [], metadata: new Map(), status: 'loading' })
    setAttempt(previous => previous + 1)
  }

  async function reconstruct() {
    if (active.current || !selected || (api.requireTrained && !readiness)) return
    const controller = new AbortController()
    active.current = controller
    setRequestState('pending')
    setResult(null)
    setError('')
    try {
      const prediction = await api.predict(selected, controller.signal)
      if (controller.signal.aborted) return
      setResult(prediction)
      setLayer(prediction.segments.length && prediction.gps_points.length ? 'overlay' : prediction.segments.length ? 'route' : 'raw')
      setRequestState('complete')
    } catch (reason) {
      if (controller.signal.aborted) return
      setError(reason.message)
      setRequestState('error')
    } finally {
      if (active.current === controller) active.current = null
    }
  }

  const sample = catalog.metadata.get(selected)
  const tripName = sample?.name ?? (api.demoMode ? selected.replace('DEMO-', 'Fixture ') : selected)
  const mode = result?.mode ?? (api.demoMode ? 'fixture' : readiness?.inference_mode)
  const generated = Boolean(sample) || mode === 'fixture' || mode === 'synthetic'
  const gps = result?.gps_points ?? api.getPreview(selected) ?? empty
  const routes = result?.segments ?? empty
  const network = result?.roadNetwork ?? empty
  const metrics = result?.metrics ?? {}
  const blocks = metrics.route_blocks ?? (result?.mode === 'fixture' || result?.mode === 'synthetic' ? routes.length : null)
  const missingGeometry = Number.isInteger(blocks) && blocks > routes.length
  const unmatched = Number.isFinite(metrics.matched_observations) && metrics.matched_observations < gps.length
  const blocked = api.requireTrained && !readiness
  const busy = requestState === 'pending'
  const connection = api.demoMode ? 'Fixture mode' : catalog.status === 'loading' ? 'Checking API'
    : catalog.status === 'error' ? 'API unavailable' : readiness ? 'Trained model ready' : 'Trained readiness unavailable'
  const status = busy ? 'Reconstructing journey…' : requestState === 'error' ? 'Reconstruction failed'
    : result ? routes.length ? 'Reconstruction complete' : 'No route geometry returned' : ''
  const accuracyNote = result && !Number.isFinite(metrics.accuracy)
    ? sample?.reference_available === false ? 'This journey has no reference route.' : 'Reference evaluation is unavailable for this result.'
    : 'Accuracy compares usable reference-aligned observations.'
  const layerEnabled = { raw: gps.length > 0, route: routes.length > 0, overlay: gps.length > 0 && routes.length > 0 }

  return <>
    <a className="skip-link" href="#journeys">Skip to journey selection</a>
    <header className="masthead shell">
      <a href="#top" className="wordmark" aria-label="PathSnap home">pathsnap<span>.</span></a>
      <nav className="mast-links" aria-label="Page navigation">
        <a href="#method">Method</a><a href="#evaluation">Evaluation</a>
        <a href={github}>GitHub <ArrowUpRight size={13} aria-hidden="true" /></a>
      </nav>
    </header>
    <main id="top" className="shell">
      <section className="intro" aria-labelledby="intro-title">
        <div>
          <p className="eyebrow"><Compass size={17} strokeWidth={1.5} aria-hidden="true" /> The Route Atlas</p>
          <h1 id="intro-title">Finding the road<br />between the <em>points.</em></h1>
          <p className="subtitle">Reconstruct a journey from noisy GPS observations and see how the model connects them across a road network.</p>
        </div>
        <a className="intro-link" href="#journeys" aria-label="Explore the journeys"><ArrowDownRight size={28} strokeWidth={1.4} aria-hidden="true" /></a>
      </section>

      <section className="workspace" id="journeys" aria-label="Journey reconstruction">
        <aside className="journey-sidebar">
          <p className="eyebrow">Journey catalog</p>
          <h2>Choose a journey</h2>
          {catalog.status === 'loading' && <p className="sidebar-note" role="status">
            {catalog.warming ? 'Waiting for the inference server. It can take a minute to wake after inactivity. We’ll keep checking.' : 'Loading journeys…'}
          </p>}
          {catalog.status === 'ready' && !catalog.ids.length && <p className="sidebar-note">The API has no journeys to reconstruct.</p>}
          {catalog.ids.length > 0 && (catalog.ids.length <= 5 ?
            <fieldset className="journey-list">
              <legend className="sr-only">Journey</legend>
              {catalog.ids.map(id => {
                const item = catalog.metadata.get(id)
                return <label className="journey-choice" key={id}>
                  <input type="radio" name="journey" value={id} checked={id === selected} onChange={() => selectTrip(id)} />
                  <span className="journey-copy">
                    <strong>{item?.name ?? (api.demoMode ? id.replace('DEMO-', 'Fixture ') : id)}</strong>
                    {item && <span>{item.description}</span>}
                  </span>
                </label>
              })}
            </fieldset> :
            <label className="select-label">Journey<select value={selected} onChange={event => selectTrip(event.target.value)}>
              {catalog.ids.map(id => <option key={id} value={id}>{catalog.metadata.get(id)?.name ?? id}</option>)}
            </select></label>
          )}
          {sample && <div className="journey-facts">
            <span className="small-label">Generated sample</span>
            <p>{sample.expected_characteristics}</p>
            <small>{sample.observation_count} observations · {sample.directed_arc_count} directed arcs</small>
          </div>}
          {catalog.error && <p className="alert" role="alert">{catalog.error}</p>}
          {catalog.status === 'ready' && blocked && <p className="alert" role="alert">The API has not reported trained-model readiness.</p>}
          {catalog.status === 'error' || (catalog.status === 'ready' && (blocked || !catalog.ids.length)) ?
            <button className="action" onClick={retryConnection}>Retry connection <RotateCw size={16} aria-hidden="true" /></button> :
            <button className="action" disabled={catalog.status !== 'ready' || !selected || busy} onClick={reconstruct}>
              {busy ? 'Reconstructing…' : requestState === 'error' ? 'Retry reconstruction' : 'Reconstruct route'}
              <ArrowUpRight size={18} aria-hidden="true" />
            </button>}
          {error && <p className="alert" role="alert">{error}</p>}
          <p className="connection" role="status" data-ready={Boolean(readiness)}>{connection}</p>
        </aside>

        <section className="plate" aria-labelledby="plate-title">
          <div className="plate-heading">
            <div><p className="eyebrow">Journey plate</p><h2 id="plate-title">{tripName || 'Route map'}</h2></div>
            <div className="segments" role="group" aria-label="Map layers">{layers.map(([value, label]) =>
              <button type="button" key={value} disabled={!layerEnabled[value]} aria-pressed={layer === value}
                onClick={() => setLayer(value)}>{label}</button>)}</div>
          </div>
          <RouteMap key={selected} gps={gps} segments={routes} mode={layer} neutral={generated || !result}
            network={showNetwork ? network : empty}
            emptyMessage={busy ? 'Finding a route through the road network…' : result ? 'No geometry in this view.'
              : selected ? 'Reconstruct the journey to plot its observations and route.' : 'Select an available journey to begin.'} />
          <div className="map-caption">
            <ul aria-label="Map legend">
              <li><i className="gps-symbol" />GPS observations</li>
              <li><i className="route-symbol" />Reconstructed route</li>
              {routes.length > 1 && layer !== 'raw' && <li><i className="gap-symbol" />Block break</li>}
            </ul>
            {network.length > 0 && <label className="network-control"><input type="checkbox" checked={showNetwork}
              onChange={event => setShowNetwork(event.target.checked)} /> Generated road network</label>}
          </div>
          <div className="map-notes" aria-live="polite">
            {status && <span className="small-label">{status}</span>}
            {result && Number.isInteger(blocks) && blocks > 1 && <p>{missingGeometry
              ? `Showing ${routes.length} of ${blocks} decoded blocks. The API omitted some geometry.`
              : `${blocks} decoded blocks. The map leaves breaks unconnected.`}</p>}
            {unmatched && <p>{gps.length - metrics.matched_observations} observations could not be matched.</p>}
            {result && generated && <p>{sample ? 'Generated journey · neutral map' : 'Fixture geometry is for demonstration.'}</p>}
          </div>
        </section>
      </section>

      <section className="readout" aria-labelledby="readout-title">
        <div className="readout-heading"><div><p className="eyebrow">Live reconstruction</p><h2 id="readout-title">Journey metrics</h2></div>
          {mode && <span className="mode-tag">{inferenceLabel(mode)}</span>}</div>
        <dl className="metrics" aria-label="Reconstruction metrics">
          {[
            ['Observations', number(metrics.observations ?? (result ? gps.length : null))],
            ['Matched observations', number(metrics.matched_observations)],
            ['Unique road segments', number(result ? new Set(result.predicted_arc_ids).size : null)],
            ['Route blocks', number(blocks)],
            ['Reference accuracy', percent(metrics.accuracy)],
            ['Route continuity', percent(metrics.route_continuity)],
            ['Inference latency', result?.latency != null
              ? <>{number(result.latency)} <small className="metric-unit">ms</small></> : 'N/A'],
          ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
        </dl>
        <p className="metric-note">{accuracyNote} Continuity counts connected eligible transitions and excludes invalid timestamp gaps.
          {result?.latency != null && ' Latency is measured on the server and excludes reference evaluation and HTTP transfer.'}</p>
        <details className="details"><summary>Reconstruction details</summary>
          <dl><dt>Trip ID</dt><dd><code>{selected || 'N/A'}</code></dd>
            <dt>Input provenance</dt><dd>{sample?.provenance ?? (generated ? 'Synthetic fixture inputs.' : 'External API catalog. Input provenance was not supplied.')}</dd>
            <dt>Model</dt><dd>{result?.model_name ?? readiness?.model_name ?? 'N/A'}</dd>
            <dt>Predicted arc IDs</dt><dd><code>{result ? JSON.stringify(result.predicted_arc_ids) : 'N/A'}</code></dd>
          </dl>
        </details>
      </section>

      <section id="method" className="editorial" aria-labelledby="method-title">
        <p className="eyebrow">Methodology</p><h2 id="method-title">From points to path.</h2>
        <ol className="pipeline">{pipeline.map(([title, copy], index) => <li key={title}>
          <span aria-hidden="true">0{index + 1}</span><h3>{title}</h3><p>{copy}</p></li>)}</ol>
      </section>

      <section id="evaluation" className="editorial evaluation" aria-labelledby="evaluation-title">
        <div><p className="eyebrow">Historical academic evaluation</p><h2 id="evaluation-title">What decoding changed.</h2>
          <p>The original team evaluated the classifier with and without Viterbi on ten student-test trips. Accuracy and continuity are pooled. Sequence similarity is averaged across trips.</p>
          <a href={`${github}/blob/main/report/integration.md`}>Read the original evaluation <ArrowUpRight size={14} aria-hidden="true" /></a>
        </div>
        <table><caption className="sr-only">Historical student-test results</caption>
          <thead><tr><th scope="col">Metric</th><th scope="col">Classifier</th><th scope="col">With Viterbi</th></tr></thead>
          <tbody>
            <tr><th scope="row">Pointwise accuracy</th><td>88.45%</td><td>93.23%</td></tr>
            <tr><th scope="row">Route continuity</th><td>88.58%</td><td>99.92%</td></tr>
            <tr><th scope="row">Mean sequence similarity</th><td>42.39%</td><td>73.29%</td></tr>
          </tbody></table>
      </section>
      <section className="provenance" aria-labelledby="provenance-title">
        <MapPin size={22} aria-hidden="true" /><div><h2 id="provenance-title">Data and limitations</h2>
          <p>The public samples use procedurally generated GPS and road networks independent of the academic dataset. They demonstrate the pipeline on controlled inputs. Accuracy on generated journeys does not establish real-world performance. Ambiguous roads, missing network coverage and interrupted signals can reduce reconstruction quality.</p>
          <p>Original academic team · Shriya Mohanty, Shriya Vasundhara Singh, Shruti Choudhary and Shristi Shukla.</p>
        </div>
      </section>
    </main>
    <footer className="shell footer"><strong>pathsnap.</strong><span>The Route Atlas · Academic team project</span>
      <a href={`${github}/graphs/contributors`}>Original contributors <ArrowUpRight size={14} aria-hidden="true" /></a></footer>
  </>
}
