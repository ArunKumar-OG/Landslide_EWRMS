import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import EmptyState from '../common/EmptyState'
import { axis, grid, tooltip } from './chartTheme'

export default function SensorChart({ rows, unit, label }) {
  if (!rows?.length) return <EmptyState className="h-56" title="Sensor data unavailable" message={`No ${label.toLowerCase()} history received.`} />
  return (
    <div className="h-56">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <CartesianGrid {...grid} />
          <XAxis dataKey="time" {...axis} />
          <YAxis width={50} {...axis} />
          <Tooltip {...tooltip} formatter={(v) => [unit ? `${v} ${unit}` : v, label]} />
          <Line dataKey="value" stroke="#38BDF8" strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
