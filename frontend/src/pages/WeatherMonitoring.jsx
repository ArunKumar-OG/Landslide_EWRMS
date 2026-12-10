import { CalendarClock, Thermometer } from 'lucide-react'
import { useData } from '../hooks/useData'
import { withUnit } from '../utils/format'
import Card from '../components/common/Card'
import { Fields } from '../components/common/Field'
import ResourceView from '../components/common/ResourceView'
import RainfallPanel from '../components/dashboard/RainfallPanel'

function List({ items, emptyTitle }) {
  const { resources } = useData()
  return (
    <ResourceView resource={resources.weather} emptyTitle={emptyTitle}>
      {(d) => {
        const rows = items(d)
        return rows?.length ? <Fields items={rows} /> : <p className="text-sm text-muted">{emptyTitle}</p>
      }}
    </ResourceView>
  )
}

export default function WeatherMonitoring() {
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <div className="min-w-0 lg:col-span-2"><RainfallPanel /></div>
      <div className="min-w-0 space-y-4">
        <Card title="Current weather" icon={Thermometer}>
          <List emptyTitle="No current measurements" items={(d) => d.current?.map((m) => [m.label, withUnit(m.value, m.unit)])} />
        </Card>
        <Card title="Antecedent rainfall" icon={CalendarClock}>
          <List emptyTitle="No antecedent rainfall data" items={(d) => d.antecedent?.map((a) => [a.window, withUnit(a.mm, 'mm')])} />
        </Card>
      </div>
    </div>
  )
}
