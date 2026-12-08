import { useData } from '../../hooks/useData'
import { show, time, withUnit } from '../../utils/format'
import Card from '../common/Card'
import EmptyState from '../common/EmptyState'
import ErrorState from '../common/ErrorState'
import { Fields } from '../common/Field'
import LoadingState from '../common/LoadingState'

function Values({ title, items }) {
  return (
    <div className="mt-4">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">{title}</h3>
      {items?.length
        ? <Fields items={items.map((i) => [i.label, withUnit(i.value, i.unit)])} />
        : <EmptyState title="Awaiting model data" className="min-h-24" />}
    </div>
  )
}

export default function ModelPredictionCard({ title, icon, resourceKey, inputsTitle, showRainfall }) {
  const { resources, refresh } = useData()
  const resource = resources[resourceKey]
  const d = resource.data
  return (
    <Card title={title} icon={icon}>
      {resource.status === 'loading' ? <LoadingState />
        : resource.status === 'error' ? <ErrorState error={resource.error} onRetry={refresh} />
          : (
            <>
              <Fields items={[
                ['Model name', show(d?.modelName)],
                ['Model status', d?.modelStatus ?? 'Not connected'],
                ['Model output', withUnit(d?.output, d?.unit)],
                ['Interpretation', d?.interpretation ?? 'Awaiting model data'],
                ['Prediction location', show(d?.location)],
                ['Last prediction', time(d?.updatedAt)],
              ]} />
              <Values title={inputsTitle} items={d?.inputs} />
              {showRainfall && <Values title="Rainfall measurements" items={d?.rainfall} />}
            </>
          )}
    </Card>
  )
}
