import Card from '../common/Card'
import { Fields } from '../common/Field'
import { DASH, show } from '../../utils/format'

export default function MetricCard({ title, icon, value, unit, note, details }) {
  const missing = show(value) === DASH
  return (
    <Card title={title} icon={icon}>
      <p className="break-words text-3xl font-semibold">{show(value)}</p>
      <p className="mb-3 mt-1 min-h-8 text-xs text-muted">{missing ? note : unit || note}</p>
      <Fields items={details} />
    </Card>
  )
}
