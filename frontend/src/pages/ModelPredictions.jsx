import { CloudRain, Mountain } from 'lucide-react'
import CombinedDecisionCard from '../components/dashboard/CombinedDecisionCard'
import ModelPredictionCard from '../components/dashboard/ModelPredictionCard'

export default function ModelPredictions() {
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <ModelPredictionCard title="Static model" icon={Mountain} resourceKey="staticPrediction" inputsTitle="Input features" />
        <ModelPredictionCard title="Dynamic model" icon={CloudRain} resourceKey="dynamicPrediction" inputsTitle="Weather inputs" showRainfall />
      </div>
      <CombinedDecisionCard />
    </div>
  )
}
