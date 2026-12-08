import { Compass, Droplets, Thermometer, Wifi } from 'lucide-react'
import { useData } from '../../hooks/useData'
import ErrorState from '../common/ErrorState'
import LoadingState from '../common/LoadingState'
import SensorCard from './SensorCard'

export default function SensorGrid() {
  const { resources, refresh } = useData()
  const { status, data, error } = resources.sensors
  if (status === 'loading') return <LoadingState />
  if (status === 'error') return <ErrorState error={error} onRetry={refresh} />
  const count = data?.connectedCount ?? 0
  const connectivity = { value: count > 0 ? 'Connected' : 'Offline', interpretation: `${count} sensor(s) connected` }
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <SensorCard title="Soil moisture" icon={Droplets} reading={data?.soilMoisture} updatedAt={data?.updatedAt} />
      <SensorCard title="MPU6050 tilt" icon={Compass} reading={data?.tilt} updatedAt={data?.updatedAt} />
      <SensorCard title="Temperature" icon={Thermometer} reading={data?.temperature} updatedAt={data?.updatedAt} />
      <SensorCard title="Connectivity" icon={Wifi} reading={connectivity} updatedAt={data?.updatedAt} />
    </div>
  )
}
