import { CloudRain } from 'lucide-react'
import { useData } from '../../hooks/useData'
import { REGION_NAME } from '../../utils/config'
import { show, time, withUnit } from '../../utils/format'
import RainfallChart from '../charts/RainfallChart'
import Card from '../common/Card'
import ErrorState from '../common/ErrorState'
import { Fields } from '../common/Field'
import LoadingState from '../common/LoadingState'

export default function RainfallPanel() {
  const { resources, refresh } = useData()
  const resource = resources.weather
  const d = resource.data
  return (
    <Card title="Rainfall Monitoring" icon={CloudRain}>
      {resource.status === 'loading' ? <LoadingState />
        : resource.status === 'error' ? <ErrorState error={resource.error} onRetry={refresh} />
          : (
            <>
              <RainfallChart data={d} />
              <div className="mt-3">
                <Fields items={[
                  ['Current rainfall', withUnit(d?.currentRainfall, 'mm')],
                  ['Antecedent rainfall', d?.antecedent?.length ? d.antecedent.map((a) => `${a.window}: ${a.mm} mm`).join(' · ') : show()],
                  ['Time window', show(d?.timeWindow)],
                  ['Region', d?.region ?? REGION_NAME],
                  ['Data source', d?.source ?? 'Not connected'],
                  ['Last update', time(d?.updatedAt)],
                ]} />
              </div>
            </>
          )}
    </Card>
  )
}
