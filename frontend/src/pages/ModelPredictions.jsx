
import { CloudRain, Mountain, Workflow } from 'lucide-react'
import { useData } from '../hooks/useData'

import CombinedDecisionCard from '../components/dashboard/CombinedDecisionCard'
import ModelPredictionCard from '../components/dashboard/ModelPredictionCard'
import ModelDemo from '../components/dashboard/ModelDemo'

function DetailRow({ label, value }) {
  return (
    <div className="flex flex-wrap justify-between gap-3 border-b border-line py-3 text-sm">
      <span className="text-muted">{label}</span>
      <span className="break-all text-right">
        {value ?? '—'}
      </span>
    </div>
  )
}

function DemoDetails({ result, health }) {
  const s = result?.static
  const d = result?.dynamic

  const colors = {
    GREEN: 'text-green-400',
    YELLOW: 'text-yellow-400',
    RED: 'text-red-400',
  }

  const status = result
    ? 'Synthetic inference completed'
    : 'Awaiting demonstration'

  const score = (value) =>
    Number.isFinite(value) ? value.toFixed(6) : '—'

  const interpretation = (value) =>
    value === 1
      ? 'Flagged'
      : value === 0
        ? 'Not flagged'
        : 'Awaiting demonstration'

  return (
    <div className="space-y-4">

      <p className="text-xs text-warn">
        Synthetic demonstration details only — not live monitoring data.
        {health.status !== 'connected' &&
          ' Backend disconnected; any displayed result is from an earlier run.'}
      </p>

      <div className="grid gap-4 lg:grid-cols-2">

        {/* Static model details */}
        <section className="rounded-xl border border-line bg-card p-5">

          <div className="mb-4 flex items-center gap-2">
            <Mountain size={20} className="text-info" />
            <h2 className="font-semibold">
              Static Model
            </h2>
          </div>

          <DetailRow
            label="Model version"
            value={s?.model_version}
          />

          <DetailRow
            label="Model status"
            value={status}
          />

          <DetailRow
            label="Model output"
            value={score(s?.susceptibility_score)}
          />

          <DetailRow
            label="Screening threshold"
            value={s?.screening_threshold}
          />

          <DetailRow
            label="Screening class"
            value={s?.screening_class}
          />

          <DetailRow
            label="Interpretation"
            value={interpretation(s?.screening_class)}
          />

          <DetailRow
            label="Prediction location"
            value="Synthetic demonstration"
          />

          <DetailRow
            label="Last prediction time"
            value="Not supplied by API"
          />

          <DetailRow
            label="Unseen category"
            value={
              s ? String(s.unseen_category) : '—'
            }
          />

          <h3 className="mb-3 mt-6 text-sm font-semibold text-muted">
            INPUT FEATURES
          </h3>

          <div className="rounded-lg border border-dashed border-line p-4 text-sm text-muted">
            The frozen inference pipeline uses synthetic
            terrain inputs. Individual feature values are
            not exposed by this API.
          </div>

        </section>

        {/* Dynamic model details */}
        <section className="rounded-xl border border-line bg-card p-5">

          <div className="mb-4 flex items-center gap-2">
            <CloudRain size={20} className="text-info" />
            <h2 className="font-semibold">
              Dynamic Model
            </h2>
          </div>

          <DetailRow
            label="Model version"
            value={d?.model_version}
          />

          <DetailRow
            label="Model status"
            value={status}
          />

          <DetailRow
            label="Event proxy score"
            value={score(d?.research_event_proxy_score)}
          />

          <DetailRow
            label="Experimental threshold"
            value={score(d?.experimental_threshold)}
          />

          <DetailRow
            label="Experimental class"
            value={d?.experimental_proxy_class}
          />

          <DetailRow
            label="Interpretation"
            value={interpretation(d?.experimental_proxy_class)}
          />

          <DetailRow
            label="Prediction location"
            value="Synthetic demonstration"
          />

          <DetailRow
            label="Last prediction time"
            value="Not supplied by API"
          />

          <DetailRow
            label="Operational approval"
            value={
              d ? String(d.operational_approval) : '—'
            }
          />

          <h3 className="mb-3 mt-6 text-sm font-semibold text-muted">
            WEATHER INPUTS
          </h3>

          <div className="rounded-lg border border-dashed border-line p-4 text-sm text-muted">
            Frozen research weather inputs are used.
            Individual weather features are not exposed
            by this API.
          </div>

          <h3 className="mb-3 mt-6 text-sm font-semibold text-muted">
            RAINFALL MEASUREMENTS
          </h3>

          <div className="rounded-lg border border-dashed border-line p-4 text-sm text-muted">
            Live rainfall data is not connected.
          </div>

        </section>
      </div>

      {/* Combined decision details */}
      <section className="rounded-xl border border-line bg-card p-5">

        <div className="mb-5 flex items-center gap-2">
          <Workflow size={20} className="text-info" />

          <h2 className="font-semibold">
            Combined Decision — Demo
          </h2>
        </div>

        <div className="grid gap-5 lg:grid-cols-2">

          <div className="flex flex-col items-center justify-center rounded-xl border border-line bg-base p-6 text-center">

            <div className="mb-5 space-y-2 rounded-xl border border-line bg-card p-3">

              <div className={`h-9 w-9 rounded-full ${
                result?.demo_color === 'RED'
                  ? 'bg-red-500'
                  : 'bg-red-500/10'
              }`} />

              <div className={`h-9 w-9 rounded-full ${
                result?.demo_color === 'YELLOW'
                  ? 'bg-yellow-400'
                  : 'bg-yellow-400/10'
              }`} />

              <div className={`h-9 w-9 rounded-full ${
                result?.demo_color === 'GREEN'
                  ? 'bg-green-500'
                  : 'bg-green-500/10'
              }`} />

            </div>

            <h3 className={`break-all text-xl font-semibold ${
              colors[result?.demo_color] || 'text-muted'
            }`}>
              {result?.display_state ??
                'Awaiting Model Demonstration'}
            </h3>

            <p className="mt-3 text-sm text-muted">
              Demo color: {result?.demo_color ?? '—'}
            </p>

            <p className="mt-3 text-xs text-warn">
              Not an operational landslide warning.
            </p>

          </div>

          <div>

            <DetailRow
              label="Static model result"
              value={s ? `Class ${s.screening_class}` : '—'}
            />

            <DetailRow
              label="Dynamic model result"
              value={d ? `Class ${d.experimental_proxy_class}` : '—'}
            />

            <DetailRow
              label="Decision-engine status"
              value={result?.status ?? 'Awaiting demonstration'}
            />

            <DetailRow
              label="Decision-engine version"
              value={result?.rules_version}
            />

            <DetailRow
              label="Input validation"
              value={result ? 'Demo accepted' : '—'}
            />

            <DetailRow
              label="Latest decision"
              value={result?.display_state}
            />

            <DetailRow
              label="Model retraining"
              value={result?.model_fits}
            />

            <DetailRow
              label="Operational approval"
              value={
                result ? String(result.operational_approval) : '—'
              }
            />

            <DetailRow
              label="Alert state"
              value={
                result ? result.alert_state ?? 'None' : '—'
              }
            />

            <DetailRow
              label="Hardware command"
              value={
                result ? result.hardware_command ?? 'None' : '—'
              }
            />

          </div>

        </div>

      </section>

    </div>
  )
}

export default function ModelPredictions() {
  const { demo, health, resources } = useData()

  const hasMonitoringData = [
    resources.staticPrediction,
    resources.dynamicPrediction,
    resources.combinedScreening,
  ].some((resource) => resource?.status === 'ready')

  return (
    <div className="space-y-4">

      <ModelDemo />

      {!hasMonitoringData ? (

        <DemoDetails
          result={demo.result}
          health={health}
        />

      ) : (

        <>
          <div className="grid gap-4 lg:grid-cols-2">

            <ModelPredictionCard
              title="Static model"
              icon={Mountain}
              resourceKey="staticPrediction"
              inputsTitle="Input features"
            />

            <ModelPredictionCard
              title="Dynamic model"
              icon={CloudRain}
              resourceKey="dynamicPrediction"
              inputsTitle="Weather inputs"
              showRainfall
            />

          </div>

          <CombinedDecisionCard />
        </>

      )}

    </div>
  )
}
