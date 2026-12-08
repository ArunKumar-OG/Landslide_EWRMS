import { show, time, withUnit } from '../../utils/format'
import Card from '../common/Card'

export default function SensorCard({ title, icon, reading, updatedAt }) {
  const available = reading && reading.value !== undefined && reading.value !== null
  return (
    <Card title={title} icon={icon}>
      <p className="break-words text-2xl font-semibold">{available ? withUnit(reading.value, reading.unit) : show()}</p>
      <p className="mt-1 text-xs text-muted">{available ? reading.interpretation : 'Sensor data unavailable'}</p>
      <p className="mt-3 text-xs text-muted">Measured: {time(updatedAt)}</p>
    </Card>
  )
}
