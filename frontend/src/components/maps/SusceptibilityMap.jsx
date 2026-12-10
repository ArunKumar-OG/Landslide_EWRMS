import { useEffect, useMemo, useRef, useState } from 'react'
import { CircleMarker, GeoJSON, MapContainer, Popup, TileLayer, useMap, useMapEvents } from 'react-leaflet'
import L from 'leaflet'
import { Search } from 'lucide-react'
import 'leaflet/dist/leaflet.css'
import { useData } from '../../hooks/useData'
import { MAP_CENTER, MAP_ZOOM } from '../../utils/config'
import { coords } from '../../utils/format'
import MapLegend from './MapLegend'

const LAYERS = [
  ['boundary', 'Boundary', '#38BDF8'],
  ['susceptibility', 'Susceptibility', '#94A3B8'],
  ['inventory', 'Landslide inventory', '#F97316'],
  ['stations', 'Monitoring stations', '#A78BFA'],
]

// Popup content is built as DOM text so backend strings are never parsed as HTML.
function bindPopup(feature, layer) {
  const el = document.createElement('div')
  for (const [k, v] of Object.entries(feature.properties ?? {})) {
    if (k === 'color') continue
    el.appendChild(document.createElement('div')).textContent = `${k}: ${v}`
  }
  if (el.childElementCount) layer.bindPopup(el)
}

function Controller({ target }) {
  const map = useMap()
  const { setSelectedLocation } = useData()
  useMapEvents({ click: (e) => setSelectedLocation(e.latlng.wrap()) })
  useEffect(() => {
    if (target) map.setView(target, Math.max(map.getZoom(), 12))
  }, [target, map])
  useEffect(() => {
    const observer = new ResizeObserver(() => map.invalidateSize())
    observer.observe(map.getContainer())
    return () => observer.disconnect()
  }, [map])
  return null
}

function SelectedMarker({ position }) {
  const ref = useRef(null)
  useEffect(() => {
    ref.current?.openPopup()
  }, [position])
  return (
    <CircleMarker ref={ref} center={position} radius={8} bubblingMouseEvents={false}
      pathOptions={{ color: '#0B1120', fillColor: '#E2E8F0', fillOpacity: 1 }}>
      <Popup><strong>Selected location</strong><br />{coords(position)}<br />No model output for this point.</Popup>
    </CircleMarker>
  )
}

export default function SusceptibilityMap({ heightClass = 'h-[420px]' }) {
  const { resources, selectedLocation, setSelectedLocation } = useData()
  const { data, status, error } = resources.geoData
  const [visible, setVisible] = useState({ boundary: true, susceptibility: true, inventory: true, stations: true })
  const [query, setQuery] = useState('')
  const [message, setMessage] = useState('')
  const [target, setTarget] = useState(null)

  // react-leaflet's GeoJSON ignores prop updates, so remount the layers when data changes.
  const revision = useMemo(() => crypto.randomUUID(), [data])

  const goTo = (lat, lng) => {
    const point = L.latLng(lat, lng)
    setSelectedLocation(point)
    setTarget(point)
    setMessage('')
  }

  const search = (event) => {
    event.preventDefault()
    const text = query.trim()
    const match = text.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/)
    if (match) {
      const [lat, lng] = [Number(match[1]), Number(match[2])]
      if (Math.abs(lat) <= 90 && Math.abs(lng) <= 180) return goTo(lat, lng)
      return setMessage('Latitude must be within ±90 and longitude within ±180.')
    }
    const features = LAYERS.flatMap(([key]) => data?.[key]?.features ?? [])
    const found = text && features.find((f) => f.properties?.name?.toLowerCase().includes(text.toLowerCase()))
    if (found) {
      const center = L.geoJSON(found).getBounds().getCenter()
      return goTo(center.lat, center.lng)
    }
    setMessage('Not found. Enter "latitude, longitude", or a place name from connected map data.')
  }

  return (
    <div>
      <form onSubmit={search} role="search" className="mb-3 flex gap-2">
        <input value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search location"
          placeholder="Search: latitude, longitude or place name"
          className="min-h-10 w-full min-w-0 rounded-lg border border-line bg-base px-3 text-sm placeholder:text-muted" />
        <button type="submit" className="btn" aria-label="Search"><Search size={16} /></button>
      </form>
      {message && <p role="status" className="mb-2 text-xs text-warn">{message}</p>}
      <fieldset className="mb-3 flex flex-wrap gap-x-4 text-xs">
        <legend className="sr-only">Map layers</legend>
        {LAYERS.map(([key, label]) => (
          <label key={key} className={`flex min-h-8 items-center gap-1.5 ${data?.[key] ? '' : 'text-muted'}`}>
            <input type="checkbox" disabled={!data?.[key]} checked={Boolean(data?.[key]) && visible[key]}
              onChange={() => setVisible((v) => ({ ...v, [key]: !v[key] }))} />
            {label}{!data?.[key] && ' (no data)'}
          </label>
        ))}
      </fieldset>
      {status !== 'ready' && (
        <p className="mb-2 rounded-lg border border-warn/40 px-3 py-2 text-xs text-warn">
          Illustrative map — real landslide inventory and model outputs are not connected.
          {status === 'error' && ` ${error.message}`}
          {status === 'loading' && ' Loading map data…'}
        </p>
      )}
      <div className={`isolate min-h-[350px] overflow-hidden rounded-lg border border-line ${heightClass}`}>
        <MapContainer center={MAP_CENTER} zoom={MAP_ZOOM} className="h-full w-full" worldCopyJump>
          <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' />
          {LAYERS.map(([key, , color]) => data?.[key] && visible[key] && (
            <GeoJSON key={`${key}-${revision}`} data={data[key]} onEachFeature={bindPopup} bubblingMouseEvents={false}
              style={(f) => ({ color: f.properties?.color || color, weight: 2, fillOpacity: key === 'boundary' ? 0 : 0.35 })}
              pointToLayer={(_, latlng) => L.circleMarker(latlng, { radius: 6, bubblingMouseEvents: false })} />
          ))}
          {selectedLocation && <SelectedMarker position={selectedLocation} />}
          <Controller target={target} />
        </MapContainer>
      </div>
      <MapLegend zones={data?.legend} />
    </div>
  )
}
