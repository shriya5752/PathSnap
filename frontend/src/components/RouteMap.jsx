import { useEffect, useMemo } from 'react'
import { divIcon } from 'leaflet'
import { Crosshair } from 'lucide-react'
import { CircleMarker, MapContainer, Marker, Polyline, Popup, TileLayer, useMap } from 'react-leaflet'
import 'leaflet/dist/leaflet.css'

const center = [12.975, 77.595]
const routeStyle = { color: 'var(--route)', weight: 5, opacity: 0.95 }
const networkStyle = { color: '#66766f', weight: 1.6, opacity: 0.52 }
const gpsStyle = { color: '#fffaf3', weight: 1.5, fillColor: 'var(--gps)', fillOpacity: 1 }
const gapStyle = { color: 'var(--route)', weight: 2, fillColor: '#fffaf3', fillOpacity: 1 }
const markerIcon = label => divIcon({
  html: `<span aria-hidden="true">${label}</span>`, className: 'endpoint-marker',
  iconSize: [27, 27], iconAnchor: [13.5, 13.5],
})
const icons = { start: markerIcon('S'), finish: markerIcon('E'), both: markerIcon('•') }

function fit(map, points) {
  if (!points.length) map.setView(center, 12, { animate: false })
  else if (points.length === 1) map.setView(points[0], 17, { animate: false })
  else map.fitBounds(points, { padding: [42, 42], maxZoom: 18, animate: false })
}

function MapViewport({ points }) {
  const map = useMap()
  useEffect(() => fit(map, points), [map, points])
  useEffect(() => {
    const observer = new ResizeObserver(() => map.invalidateSize({ pan: false }))
    observer.observe(map.getContainer())
    return () => observer.disconnect()
  }, [map])
  return points.length > 0 && <button type="button" className="fit-map" onClick={() => fit(map, points)}
    aria-label="Fit map to journey" title="Fit map to journey"><Crosshair size={17} aria-hidden="true" /></button>
}

export default function RouteMap({ gps, segments, mode, network, neutral, emptyMessage }) {
  const observations = mode === 'route' ? [] : gps
  const routes = mode === 'raw' ? [] : segments
  const bounds = useMemo(() => {
    if (mode === 'route') return segments.flat()
    if (mode === 'raw') return gps
    return [...gps, ...segments.flat()]
  }, [gps, mode, segments])
  const start = routes[0]?.[0] ?? observations[0]
  const finish = routes.at(-1)?.at(-1) ?? observations.at(-1)
  const shared = start && finish && start[0] === finish[0] && start[1] === finish[1]
  const kind = routes.length ? 'Route' : 'GPS'
  return <div className={`map-frame${neutral ? ' neutral-map' : ''}`} role="region" aria-label="Interactive journey map">
    <MapContainer center={center} zoom={12} scrollWheelZoom={false} zoomAnimation={false}
      fadeAnimation={false} markerZoomAnimation={false} attributionControl={!neutral} key={String(neutral)}>
      {!neutral && <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" maxZoom={19}
        attribution={'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'} />}
      <MapViewport points={bounds} />
      {network.length > 0 && <Polyline positions={network} pathOptions={networkStyle} interactive={false} />}
      {routes.map((segment, index) => segment.length > 1
        ? <Polyline key={index} positions={segment} className="atlas-route-block" pathOptions={routeStyle} interactive={false} />
        : <CircleMarker key={index} center={segment[0]} radius={5} className="atlas-route-block" pathOptions={routeStyle} interactive={false} />)}
      {observations.map((point, index) => <CircleMarker key={index} center={point} radius={4.5}
        pathOptions={gpsStyle}><Popup>GPS observation {index + 1}</Popup></CircleMarker>)}
      {routes.slice(1).map((segment, index) => <CircleMarker key={index} center={segment[0]} radius={5.5}
        className="atlas-block-break" pathOptions={gapStyle}><Popup>Start of decoded block {index + 2}</Popup></CircleMarker>)}
      {start && <Marker key={`${kind}-start-${Boolean(shared)}`} position={start} icon={shared ? icons.both : icons.start}
        title={shared ? `${kind} start and end` : `${kind} start`}>
        <Popup>{shared ? `${kind} start and end` : `${kind} start`}</Popup></Marker>}
      {finish && !shared && <Marker key={`${kind}-end`} position={finish} icon={icons.finish} title={`${kind} end`}><Popup>{kind} end</Popup></Marker>}
    </MapContainer>
    {bounds.length === 0 && <div className="map-note"><Crosshair size={22} strokeWidth={1.2} aria-hidden="true" /><p>{emptyMessage}</p></div>}
  </div>
}
