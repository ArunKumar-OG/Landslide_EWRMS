import { CloudRain, Cpu, Map, Mountain, Workflow } from 'lucide-react'
import { useData } from '../hooks/useData'
import { REGION_NAME } from '../utils/config'
import { show, time, withUnit } from '../utils/format'
import Card from '../components/common/Card'
import CombinedDecisionCard from '../components/dashboard/CombinedDecisionCard'
import MetricCard from '../components/dashboard/MetricCard'
import RainfallPanel from '../components/dashboard/RainfallPanel'
import SensorGrid from '../components/dashboard/SensorGrid'
import SusceptibilityMap from '../components/maps/SusceptibilityMap'
import ModelDemo from '../components/dashboard/ModelDemo'


export default function Overview() {
  const { resources, health, dataMode } = useData()
  const s = resources.staticPrediction.data
  const d = resources.dynamicPrediction.data
  const c = resources.combinedScreening.data
  const sensors = resources.sensors.data
  const count = sensors?.connectedCount ?? 0

  const note = (key) =>
    health.status === 'disconnected' ? 'Backend disconnected.'
      : resources[key].status === 'error' ? resources[key].error.message
        : resources[key].status === 'loading' ? 'Loading…'
          : 'Awaiting model data.'

  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard title="Static Susceptibility" icon={Mountain} value={s?.output} unit={s?.unit ?? s?.interpretation} note={note('staticPrediction')}
          details={[['Status', s?.modelStatus ?? 'Not connected'], ['Location', s?.location ?? REGION_NAME], ['Updated', time(s?.updatedAt)]]} />
        <MetricCard title="Dynamic Screening" icon={CloudRain} value={d?.output} unit={d?.unit ?? d?.interpretation} note={note('dynamicPrediction')}
          details={[['Status', d?.modelStatus ?? 'Not connected'], ['Weather', d?.rainfall?.[0] ? `${d.rainfall[0].label}: ${withUnit(d.rainfall[0].value, d.rainfall[0].unit)}` : show()], ['Updated', time(d?.updatedAt)]]} />
        <MetricCard title="Combined Screening" icon={Workflow} value={c?.result} unit={c?.category} note={note('combinedScreening')}
          details={[['Category', show(c?.category)], ['Engine', c?.engineStatus ?? 'Not connected'], ['Updated', time(c?.updatedAt)]]} />
        <MetricCard title="Connected Sensors" icon={Cpu} value={count} unit="sensor(s)"
          details={[['Status', count > 0 ? 'Connected' : 'Not connected'], ['Device', show(sensors?.deviceId)], ['Updated', time(sensors?.updatedAt)]]} />
      </div>
      {dataMode === 'Demo' ? (
        <ModelDemo />
      ) : (
        <CombinedDecisionCard />
      )}
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Susceptibility Map" icon={Map} className="xl:col-span-2"><SusceptibilityMap heightClass="h-[480px]" /></Card>
        <RainfallPanel />
      </div>
      <h2 className="pt-2 text-sm font-semibold">Sensor Monitoring</h2>
      <SensorGrid />
    </div>
  )
}
