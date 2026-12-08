import { Cpu, LineChart } from 'lucide-react'
import { useData } from '../hooks/useData'
import { show, time } from '../utils/format'
import SensorChart from '../components/charts/SensorChart'
import Card from '../components/common/Card'
import { Fields } from '../components/common/Field'
import SensorGrid from '../components/dashboard/SensorGrid'

export default function SensorMonitoring() {
  const { resources } = useData()
  const d = resources.sensors.data
  return (
    <div className="space-y-4">
      <Card title="ESP32 device" icon={Cpu}>
        <Fields items={[
          ['Device status', d?.deviceStatus ?? 'Not connected'],
          ['Device ID', show(d?.deviceId)],
          ['Connected sensors', d?.connectedCount ?? 0],
          ['Last communication', time(d?.updatedAt)],
          ['Data source', d?.source ?? 'Not connected'],
          ['Connection errors', d?.errors?.length ? d.errors.join('; ') : d ? 'None reported' : show()],
        ]} />
        <p className="mt-3 text-xs text-muted">Read-only. This dashboard sends no commands to the buzzer, LED or any hardware.</p>
      </Card>
      <SensorGrid />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Soil moisture history" icon={LineChart}>
          <SensorChart rows={d?.history?.soilMoisture} unit={d?.soilMoisture?.unit} label="Soil moisture" />
        </Card>
        <Card title="MPU6050 tilt history" icon={LineChart}>
          <SensorChart rows={d?.history?.tilt} unit={d?.tilt?.unit} label="Tilt" />
        </Card>
      </div>
    </div>
  )
}
