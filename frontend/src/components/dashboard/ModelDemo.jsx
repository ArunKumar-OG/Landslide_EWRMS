
import { api } from '../../services/api'
import { useData } from '../../hooks/useData'

export default function ModelDemo() {
  const { demo, setDemo, health } = useData()
  const { result, loading, error } = demo

  async function runDemo() {
    setDemo({
      result: null,
      loading: true,
      error: null,
    })

    try {
      const data = await api.getDemoScreening()

      if (
        data.status !== 'PASS_V1_DECISION_DEMO' ||
        data.input_kind !== 'SYNTHETIC_DEMO_NOT_A_REAL_SITE' ||
        data.operational_approval !== false ||
        data.alert_state !== null ||
        data.hardware_command !== null ||
        data.fusion_performed !== false ||
        data.model_fits !== 0 ||
        !Number.isFinite(data.static?.susceptibility_score) ||
        !Number.isFinite(data.dynamic?.research_event_proxy_score)
      ) {
        throw new Error('Invalid demonstration response')
      }

      setDemo({
        result: data,
        loading: false,
        error: null,
      })
    } catch (err) {
      setDemo({
        result: null,
        loading: false,
        error: err.message,
      })
    }
  }

  const colors = {
    GREEN: 'text-green-400',
    YELLOW: 'text-yellow-400',
    RED: 'text-red-400',
  }

  return (
    <section className="rounded-xl border border-line bg-card p-5">
      <h2 className="text-lg font-semibold">
        Frozen Model Demonstration
      </h2>

      <p className="mt-2 text-sm text-muted">
        Synthetic research inputs — not a real monitoring site.
      </p>

      <button
        type="button"
        className="btn mt-4"
        disabled={loading || health.status !== 'connected'}
        onClick={runDemo}
      >
        {loading ? 'Running models...' : 'Run Model Demo'}
      </button>

      {error && (
        <p role="alert" className="mt-4 text-red-400">
          {error}
        </p>
      )}

      {result && (
        <>
          <p className="mt-4 text-xs text-muted">
            Last successful synthetic demonstration
          </p>

          <div className="mt-3 grid gap-4 md:grid-cols-3">

            <div className="rounded-lg border border-line p-4">
              <p className="text-sm text-muted">
                Static Susceptibility
              </p>

              <p className="mt-2 text-3xl font-semibold">
                {result.static.susceptibility_score.toFixed(6)}
              </p>

              <p className="mt-2 text-sm">
                Threshold: {result.static.screening_threshold}
              </p>

              <p className="text-sm">
                Class: {result.static.screening_class}
              </p>
            </div>

            <div className="rounded-lg border border-line p-4">
              <p className="text-sm text-muted">
                Dynamic Event Proxy
              </p>

              <p className="mt-2 text-3xl font-semibold">
                {result.dynamic.research_event_proxy_score.toFixed(6)}
              </p>

              <p className="mt-2 text-sm">
                Threshold: {result.dynamic.experimental_threshold.toFixed(6)}
              </p>

              <p className="text-sm">
                Class: {result.dynamic.experimental_proxy_class}
              </p>
            </div>

            <div className="rounded-lg border border-line p-4">
              <p className="text-sm text-muted">
                Combined Demo Decision
              </p>

              <p className={`mt-2 break-words text-lg font-semibold ${
                colors[result.demo_color] || 'text-muted'
              }`}>
                {result.display_state}
              </p>

              <p className="mt-2 text-sm">
                Demo color: {result.demo_color}
              </p>

              <p className="text-sm text-muted">
                Rules: {result.rules_version}
              </p>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-line p-3">
            <p className="text-sm">
              Operational approval: False
            </p>
            <p className="text-sm">
              Alert state: None
            </p>
            <p className="text-sm">
              Hardware command: None
            </p>
          </div>
        </>
      )}

      <p className="mt-4 text-xs text-warn">
        Research demonstration only. Not a landslide probability,
        risk level or operational warning.
      </p>
    </section>
  )
}
