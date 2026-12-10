import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import EmptyState from '../common/EmptyState'
import { axis, grid, tooltip } from './chartTheme'

const VIEWS = [
  { id: 'hourly', label: 'Hourly', x: 'time' },
  { id: 'daily', label: 'Daily', x: 'time' },
  { id: 'antecedent', label: 'Antecedent', x: 'window' },
]

export default function RainfallChart({ data }) {
  const [view, setView] = useState(VIEWS[0])
  const rows = data?.[view.id] ?? []
  return (
    <div>
      <div role="group" aria-label="Rainfall view" className="mb-3 flex flex-wrap gap-2">
        {VIEWS.map((v) => (
          <button key={v.id} type="button" aria-pressed={v.id === view.id} onClick={() => setView(v)}
            className={`btn ${v.id === view.id ? 'border-info text-info' : ''}`}>{v.label}</button>
        ))}
      </div>
      {rows.length === 0
        ? <EmptyState className="h-64" title={`No ${view.label.toLowerCase()} rainfall data`} message="Values will appear in millimetres (mm) once the backend supplies weather data." />
        : (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid {...grid} />
                <XAxis dataKey={view.x} {...axis} />
                <YAxis unit=" mm" width={60} {...axis} />
                <Tooltip {...tooltip} formatter={(v) => [`${v} mm`, 'Rainfall']} />
                <Bar dataKey="mm" fill="#38BDF8" radius={[3, 3, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
    </div>
  )
}
