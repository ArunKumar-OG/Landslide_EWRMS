import { ShieldQuestion, Workflow } from 'lucide-react'
import { useData } from '../../hooks/useData'
import { CATEGORY_TONES } from '../../utils/config'
import { show, time } from '../../utils/format'
import Card from '../common/Card'
import ErrorState from '../common/ErrorState'
import { Fields } from '../common/Field'
import LoadingState from '../common/LoadingState'
import StatusBadge from '../common/StatusBadge'

const TEXT = { green: 'text-ok', yellow: 'text-warn', red: 'text-bad' }

export default function CombinedDecisionCard() {
  const { health, resources, refresh } = useData()
  const resource = resources.combinedScreening
  const d = resource.data
  const offline = health.status === 'disconnected'
  const tone = d ? CATEGORY_TONES[d.category] : undefined
  const headline = offline ? 'Decision Engine Not Connected' : d?.result ?? 'Awaiting Model Results'

  return (
    <Card title="Combined Decision" icon={Workflow} className="border-info/50"
      action={<StatusBadge tone="blue">Research prototype</StatusBadge>}>
      {resource.status === 'loading' ? <LoadingState label="Requesting decision…" />
        : resource.status === 'error' ? <ErrorState error={resource.error} onRetry={refresh} />
          : (
            <div className="grid gap-5 lg:grid-cols-2">
              <div className="flex min-h-40 flex-col items-center justify-center rounded-lg border border-line bg-base p-5 text-center" aria-live="polite">
                <ShieldQuestion size={30} className={TEXT[tone] || 'text-muted'} aria-hidden="true" />
                <p className={`mt-3 break-words text-2xl font-semibold sm:text-3xl ${TEXT[tone] || ''}`}>{headline}</p>
                {d?.category && <p className="mt-2 text-sm text-muted">Category: {d.category}</p>}
                <p className="mt-2 text-xs text-muted">Screening output only. Not an operational warning.</p>
              </div>
              <Fields items={[
                ['Static model result', show(d?.staticResult)],
                ['Dynamic model result', show(d?.dynamicResult)],
                ['Decision-engine status', offline ? 'Not connected' : d?.engineStatus ?? 'Not exposed by backend'],
                ['Decision-engine version', show(d?.engineVersion)],
                ['Input validation', show(d?.inputValidation)],
                ['Latest decision', time(d?.updatedAt)],
              ]} />
            </div>
          )}
    </Card>
  )
}
