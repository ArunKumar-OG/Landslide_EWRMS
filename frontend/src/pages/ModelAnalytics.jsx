import { BarChart3 } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useData } from '../hooks/useData'
import { show, time } from '../utils/format'
import { axis, grid, tooltip } from '../components/charts/chartTheme'
import Card from '../components/common/Card'
import ResourceView from '../components/common/ResourceView'

const METRICS = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1-score'], ['rocAuc', 'ROC-AUC']]
const SPLIT_COLORS = { Training: '#64748B', Validation: '#A78BFA', Test: '#38BDF8' }

function ConfusionMatrix({ split, matrix }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-center text-sm">
        <caption className="mb-2 text-left text-xs text-muted">{split} confusion matrix (rows: actual, columns: predicted)</caption>
        <thead><tr><td />{matrix.labels.map((l) => <th key={l} scope="col" className="border border-line p-2">{l}</th>)}</tr></thead>
        <tbody>
          {matrix.values.map((row, i) => (
            <tr key={matrix.labels[i]}>
              <th scope="row" className="border border-line p-2">{matrix.labels[i]}</th>
              {row.map((v, j) => <td key={matrix.labels[j]} className="border border-line p-2">{v}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ModelReport({ model }) {
  // Metrics are plotted as returned (expected on a 0–1 scale).
  const rows = METRICS.map(([key, label]) => ({
    metric: label,
    ...Object.fromEntries(model.splits.map((s) => [s.split, s[key]])),
  }))
  return (
    <Card title={model.name} icon={BarChart3}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[28rem] text-sm">
          <thead><tr className="text-left text-muted"><th className="py-2">Measure</th>{model.splits.map((s) => <th key={s.split}>{s.split}</th>)}</tr></thead>
          <tbody className="divide-y divide-line">
            {[['size', 'Dataset size'], ...METRICS].map(([key, label]) => (
              <tr key={key}><th scope="row" className="py-2 text-left font-normal">{label}</th>{model.splits.map((s) => <td key={s.split}>{show(s[key])}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-4 h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows}>
            <CartesianGrid {...grid} />
            <XAxis dataKey="metric" {...axis} />
            <YAxis domain={[0, 1]} width={40} {...axis} />
            <Tooltip {...tooltip} />
            <Legend />
            {model.splits.map((s) => <Bar key={s.split} dataKey={s.split} fill={SPLIT_COLORS[s.split]} isAnimationActive={false} />)}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-4 grid gap-4 md:grid-cols-3">
        {model.splits.filter((s) => s.confusionMatrix).map((s) => <ConfusionMatrix key={s.split} split={s.split} matrix={s.confusionMatrix} />)}
      </div>
    </Card>
  )
}

export default function ModelAnalytics() {
  const { resources } = useData()
  return (
    <div className="space-y-4">
      <p className="text-xs text-muted">Evaluation metrics describe performance on a dataset. Training results are not real-world accuracy, and none of these are prediction probabilities.</p>
      <ResourceView resource={resources.analytics} emptyTitle="Model evaluation results unavailable.">
        {(d) => (
          <>
            <p className="text-xs text-muted">Source: {show(d.source)} · Updated: {time(d.updatedAt)}</p>
            {d.models.map((m) => <ModelReport key={m.name} model={m} />)}
          </>
        )}
      </ResourceView>
    </div>
  )
}
